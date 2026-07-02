"""HTTP-level compatibility shims for non-conformant gateways.

Some LiteLLM deployments (esp. private / older ones) return `usage` blocks
in the *Chat Completions* naming convention (`prompt_tokens` /
`completion_tokens`) even on the `/v1/responses` endpoint. The OpenAI Python
SDK validates responses against the strict Responses schema
(`input_tokens` / `output_tokens`) and raises `pydantic.ValidationError`.

This module implements a tiny httpx transport wrapper that rewrites the
usage field names on the fly. It is transparent to everything else and
only rewrites JSON bodies of Responses-API calls.

When `RAGENT_WIRE_LOG=1` is set, the transport also appends every request
and response to `$RAGENT_HOME/wire.log` (default `~/.ragent/wire.log`) so
you can inspect exactly what the SDK sends and what the gateway returns.
This is invaluable when diagnosing gateway bridge quirks.
"""

from __future__ import annotations

import json
import os
import re
import time
import uuid
from pathlib import Path

import httpx


def _normalize_usage(obj: object) -> bool:
    """Recursively walk `obj` and normalize any `usage` dicts.

    Returns True if any modification happened.
    """
    changed = False
    if isinstance(obj, dict):
        usage = obj.get("usage")
        if isinstance(usage, dict):
            # Map legacy names -> canonical Responses names, only if the
            # canonical field is missing or explicitly None.
            legacy_map = {
                "prompt_tokens": "input_tokens",
                "completion_tokens": "output_tokens",
            }
            for legacy, canonical in legacy_map.items():
                if usage.get(canonical) in (None, 0) and legacy in usage:
                    usage[canonical] = usage[legacy]
                    changed = True
            # Ensure required detail objects exist (SDK expects nested dicts).
            usage.setdefault("input_tokens_details", {})
            usage.setdefault(
                "output_tokens_details", {"reasoning_tokens": usage.get("reasoning_tokens", 0)}
            )

        for value in obj.values():
            if _normalize_usage(value):
                changed = True
    elif isinstance(obj, list):
        for item in obj:
            if _normalize_usage(item):
                changed = True
    return changed


def _rewrite_json_body(body: bytes) -> bytes:
    """If `body` is JSON with a `usage` block, normalize it. Otherwise return as-is."""
    if not body:
        return body
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return body
    if _normalize_usage(payload):
        return json.dumps(payload).encode("utf-8")
    return body


# ---------- Request-side normalization ----------


def _flatten_content_to_str(content: object) -> object:
    """Collapse a Responses-style content array to a plain string.

    LiteLLM's `/responses -> /chat_completions` bridge pipes assistant history
    items straight into `ChatCompletionRequest.messages[i].content` without
    translating the shape. Items like {"type": "output_text", "text": "..."}
    are not valid Chat Completions content parts and blow up validation.

    We only touch list-shaped content: extract `text` from each part and join
    with newlines. String content is left as-is.
    """
    if isinstance(content, str):
        return content
    if not isinstance(content, list):
        return content
    chunks: list[str] = []
    for part in content:
        if isinstance(part, dict):
            text = part.get("text")
            if isinstance(text, str):
                chunks.append(text)
    return "\n".join(chunks)


def _normalize_input_items(payload: dict) -> bool:
    """Flatten assistant/tool items' `content` in a Responses request body.

    Returns True if anything was rewritten. Only rewrites list-shaped content
    on non-user items, since user input is already accepted by the bridge.
    """
    items = payload.get("input")
    if not isinstance(items, list):
        return False
    changed = False
    for item in items:
        if not isinstance(item, dict):
            continue
        role = item.get("role")
        content = item.get("content")
        if role in ("assistant", "tool") and isinstance(content, list):
            flat = _flatten_content_to_str(content)
            if isinstance(flat, str):
                item["content"] = flat
                # Strip fields the bridge doesn't need and that make LiteLLM
                # unhappy when it re-emits them downstream.
                for stale in ("status", "type", "id", "logprobs", "annotations"):
                    item.pop(stale, None)
                changed = True
    return changed


def _rewrite_request_body(body: bytes) -> bytes:
    """Rewrite outbound POST body to be friendly to LiteLLM bridge."""
    if not body:
        return body
    try:
        payload = json.loads(body)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return body
    if not isinstance(payload, dict):
        return body
    if _normalize_input_items(payload):
        return json.dumps(payload, ensure_ascii=False).encode("utf-8")
    return body


def _rewrite_sse_body_usage(body: bytes) -> bytes:
    """Legacy usage-normalization pass over an SSE body."""
    if not body or b"usage" not in body:
        return body

    out_lines: list[bytes] = []
    changed_any = False
    for line in body.split(b"\n"):
        if line.startswith(b"data:") and b"usage" in line:
            raw = line[len(b"data:") :].strip()
            if raw and raw != b"[DONE]":
                try:
                    payload = json.loads(raw)
                except json.JSONDecodeError:
                    out_lines.append(line)
                    continue
                if _normalize_usage(payload):
                    line = b"data: " + json.dumps(payload).encode("utf-8")
                    changed_any = True
        out_lines.append(line)
    return b"\n".join(out_lines) if changed_any else body


def _rewrite_sse_body(body: bytes) -> bytes:
    """Full SSE rewrite: unwrap Qwen tool_calls, then normalize usage fields."""
    body = _try_unwrap_tool_call_sse(body)
    body = _rewrite_sse_body_usage(body)
    return body


# ---------- Qwen tool-call unwrapping ----------
#
# Some Qwen deployments served through LiteLLM do NOT unwrap the model's
# native `<tool_call>{"name": "...", "arguments": {...}}</tool_call>` blob
# into a Responses `function_call` output item. Instead they emit an
# assistant `message` whose `output_text` literally contains the wrapper.
#
# When that happens we rewrite the SSE stream so the SDK sees a normal
# function_call flow. A message may contain a SINGLE tool_call block or
# MULTIPLE concatenated ones (parallel-tool-calls style). In the latter
# case we split the original message into N distinct function_call
# output items, each with its own item_id / call_id / output_index.
#
# The stream also shows the original message's output_index (typically 0);
# we reuse it for the first split item and use sequential indexes for the
# rest. This is safe because we've only ever seen messages with a
# tool_call wrapper as the sole output item — response.completed.output
# is a single-element list in those cases.

# Global find of every tool_call block (used to enumerate all calls in a
# message). Deliberately NOT anchored to start/end so we can find blocks
# concatenated with newlines / whitespace between them.
_TOOL_CALL_ANY_RE = re.compile(
    r"<tool_call>\s*(?P<json>\{.*?\})\s*</tool_call>",
    re.DOTALL,
)


def _parse_tool_call_text(text: str) -> tuple[str, str] | None:
    """Return (tool_name, arguments_json_string) if `text` is a SINGLE tool_call.

    Kept as-is for callers that expect the one-block form. For messages
    with multiple concatenated blocks, use :func:`_parse_all_tool_calls`.
    """
    calls = _parse_all_tool_calls(text)
    if len(calls) != 1:
        return None
    return calls[0]


def _parse_all_tool_calls(text: str) -> list[tuple[str, str]]:
    """Return every `<tool_call>` block in ``text`` as (name, args_json).

    Returns [] if the text isn't cleanly a sequence of tool_call blocks
    (i.e. has meaningful non-whitespace content OUTSIDE any block). This
    keeps us from misinterpreting a normal assistant reply that just
    happens to quote the string ``<tool_call>``.
    """
    if not isinstance(text, str) or "<tool_call>" not in text:
        return []

    matches = list(_TOOL_CALL_ANY_RE.finditer(text))
    if not matches:
        return []

    # Reject if there's non-whitespace content outside the matched spans;
    # that means the model interleaved narration between tool_calls and
    # we shouldn't silently drop it.
    cursor = 0
    for m in matches:
        gap = text[cursor : m.start()]
        if gap.strip():
            return []
        cursor = m.end()
    if text[cursor:].strip():
        return []

    calls: list[tuple[str, str]] = []
    for m in matches:
        try:
            payload = json.loads(m.group("json"))
        except json.JSONDecodeError:
            return []
        name = payload.get("name")
        if not isinstance(name, str) or not name:
            return []
        args = payload.get("arguments", {})
        if isinstance(args, str):
            args_json = args
        else:
            try:
                args_json = json.dumps(args, ensure_ascii=False)
            except (TypeError, ValueError):
                return []
        calls.append((name, args_json))
    return calls


def _parse_sse(body: bytes) -> list[tuple[str, dict | str]]:
    """Split an SSE body into (event_name, payload_dict_or_raw) tuples.

    We only care about `data:` lines; comment / event / retry lines are
    preserved as raw strings so we can round-trip them.
    """
    parsed: list[tuple[str, dict | str]] = []
    for raw_line in body.split(b"\n"):
        line = raw_line.decode("utf-8", errors="replace")
        if not line.startswith("data:"):
            parsed.append(("raw", raw_line.decode("utf-8", errors="replace")))
            continue
        data = line[len("data:") :].strip()
        if not data:
            parsed.append(("raw", ""))
            continue
        if data == "[DONE]":
            parsed.append(("done", data))
            continue
        try:
            payload = json.loads(data)
        except json.JSONDecodeError:
            parsed.append(("raw", line))
            continue
        parsed.append((payload.get("type", ""), payload))
    return parsed


def _serialize_sse(events: list[tuple[str, dict | str]]) -> bytes:
    """Inverse of `_parse_sse`.

    Ensures every ``data:`` event is followed by at least one blank line
    before the next ``data:`` event, so downstream SSE parsers correctly
    treat them as separate events. Extra blank lines are harmless.
    """
    lines: list[str] = []
    for kind, payload in events:
        if kind == "raw":
            lines.append(payload if isinstance(payload, str) else "")
            continue
        if kind == "done":
            data_line = "data: [DONE]"
        else:
            assert isinstance(payload, dict)
            data_line = "data: " + json.dumps(payload, ensure_ascii=False)
        # Guarantee that no two `data:` lines are adjacent without a blank
        # line separator; extra blank lines are ignored by SSE parsers.
        if lines and lines[-1].startswith("data:"):
            lines.append("")
        lines.append(data_line)
    # Trailing newline mirrors the input format ('' entries reproduce blank lines).
    return "\n".join(lines).encode("utf-8")


def _try_unwrap_tool_call_sse(body: bytes) -> bytes:
    """Scan an SSE body for message items wrapping one or more
    ``<tool_call>{...}</tool_call>`` blocks and rewrite the whole stream
    as a sequence of function_call flows.

    A message with N tool_call blocks becomes N function_call output
    items with distinct ids, call_ids, and output_indexes. Non-tool_call
    events are passed through untouched.

    Returns the original bytes if nothing matched.
    """
    if b"<tool_call>" not in body:
        return body

    events = _parse_sse(body)

    # First pass: find each message whose text is one-or-more tool_calls.
    # rewrite_map[item_id] = list of (new_item_id, call_id, name, args_json, out_idx)
    # The first entry inherits the original output_index; subsequent
    # entries increment from there.
    rewrite_map: dict[str, list[tuple[str, str, str, str, int]]] = {}
    # Also collect the ORIGINAL output_index per item_id so pass 2 knows
    # what to swap. We take it from the first event that carries it.
    orig_index: dict[str, int] = {}

    for kind, payload in events:
        if not isinstance(payload, dict):
            continue
        if kind == "response.output_item.done":
            item = payload.get("item") or {}
            if item.get("type") != "message":
                continue
            content = item.get("content") or []
            texts = [
                part.get("text", "")
                for part in content
                if isinstance(part, dict) and part.get("type") == "output_text"
            ]
            full_text = "".join(texts)
            calls = _parse_all_tool_calls(full_text)
            if not calls:
                continue
            orig_item_id = item.get("id") or ""
            if not orig_item_id:
                continue
            base_index = int(payload.get("output_index", 0))
            orig_index[orig_item_id] = base_index
            entries: list[tuple[str, str, str, str, int]] = []
            for i, (name, args_json) in enumerate(calls):
                # First split-item reuses the original item_id so any
                # events keyed on it (delta/added earlier in the stream)
                # can be dropped without dangling refs elsewhere.
                new_item_id = orig_item_id if i == 0 else f"{orig_item_id}_{i}"
                call_id = f"call_{uuid.uuid4().hex[:24]}"
                entries.append((new_item_id, call_id, name, args_json, base_index + i))
            rewrite_map[orig_item_id] = entries

    if not rewrite_map:
        return body

    # Second pass: rewrite events.
    new_events: list[tuple[str, dict | str]] = []
    for kind, payload in events:
        if not isinstance(payload, dict):
            new_events.append((kind, payload))
            continue

        # Which item_id (if any) does this event target?
        item_id = payload.get("item_id")
        if not item_id and isinstance(payload.get("item"), dict):
            item_id = payload["item"].get("id")

        entries = rewrite_map.get(item_id) if item_id else None
        if entries is None:
            # Not related to a rewritten message. But response.completed carries
            # the final `output` array — we still need to patch it.
            if kind == "response.completed":
                _rewrite_completed_output(payload, rewrite_map)
            new_events.append((kind, payload))
            continue

        # From here on: `entries` is 1+ split function_call items derived
        # from a single source message. We fan out the source event into
        # one event per entry.

        # Drop noisy per-token deltas; we'll emit function_call_arguments
        # events at .done time (one bundle per split entry).
        if kind in (
            "response.output_text.delta",
            "response.content_part.added",
            "response.content_part.done",
        ):
            continue

        if kind == "response.output_item.added":
            # Emit one output_item.added per split entry. Prefix each with a
            # blank raw line so downstream SSE parsers see them as distinct
            # events regardless of whether the surrounding stream had its
            # own blank-line separators (extra blank lines are harmless).
            for new_item_id, call_id, name, _args_json, out_idx in entries:
                new_events.append(("raw", ""))
                added = dict(payload)
                added["output_index"] = out_idx
                added["item"] = _make_function_call_item(new_item_id, call_id, name, arguments="")
                new_events.append((kind, added))
            continue

        if kind == "response.output_text.done":
            # Emit function_call_arguments.delta + .done per entry. Prefix
            # every fanned-out event with a blank line for the same reason.
            for new_item_id, _call_id, _name, args_json, out_idx in entries:
                new_events.append(("raw", ""))
                new_events.append(
                    (
                        "response.function_call_arguments.delta",
                        {
                            "type": "response.function_call_arguments.delta",
                            "item_id": new_item_id,
                            "output_index": out_idx,
                            "delta": args_json,
                        },
                    )
                )
                new_events.append(("raw", ""))
                new_events.append(
                    (
                        "response.function_call_arguments.done",
                        {
                            "type": "response.function_call_arguments.done",
                            "item_id": new_item_id,
                            "output_index": out_idx,
                            "arguments": args_json,
                        },
                    )
                )
            continue

        if kind == "response.output_item.done":
            for new_item_id, call_id, name, args_json, out_idx in entries:
                new_events.append(("raw", ""))
                done = dict(payload)
                done["output_index"] = out_idx
                done["item"] = _make_function_call_item(
                    new_item_id, call_id, name, arguments=args_json
                )
                new_events.append((kind, done))
            continue

        # Fallback: pass through.
        new_events.append((kind, payload))

    return _serialize_sse(new_events)


def _make_function_call_item(item_id: str, call_id: str, name: str, arguments: str) -> dict:
    return {
        "id": item_id,
        "type": "function_call",
        "status": "completed",
        "name": name,
        "call_id": call_id,
        "arguments": arguments,
    }


def _rewrite_completed_output(
    payload: dict,
    rewrite_map: dict[str, list[tuple[str, str, str, str, int]]],
) -> None:
    """Patch the `response.output` array inside a response.completed payload.

    Each source message item that we split into N function_call items must
    be replaced in-place by those N items. We preserve list order: the
    source item's slot in ``output`` is replaced by the N split items,
    with the first split reusing the original id.
    """
    response = payload.get("response")
    if not isinstance(response, dict):
        return
    output = response.get("output")
    if not isinstance(output, list):
        return
    new_output: list[object] = []
    for item in output:
        if not isinstance(item, dict):
            new_output.append(item)
            continue
        item_id = item.get("id")
        entries = rewrite_map.get(item_id) if item_id else None
        if not entries:
            new_output.append(item)
            continue
        for new_item_id, call_id, name, args_json, _out_idx in entries:
            new_output.append(_make_function_call_item(new_item_id, call_id, name, args_json))
    output[:] = new_output


class _NormalizingTransport(httpx.AsyncBaseTransport):
    """Wrap the default transport and rewrite legacy usage naming."""

    def __init__(
        self,
        inner: httpx.AsyncBaseTransport | None = None,
        wire_log_path: Path | None = None,
    ) -> None:
        self._inner = inner or httpx.AsyncHTTPTransport()
        self._wire_log_path = wire_log_path

    def _log(self, tag: str, request: httpx.Request, body: bytes) -> None:
        """Append a labelled block to the wire log. Best-effort; swallow errors."""
        if self._wire_log_path is None:
            return
        try:
            ts = time.strftime("%Y-%m-%d %H:%M:%S")
            header = (f"\n===== {ts} {tag} {request.method} {request.url} =====\n").encode()
            self._wire_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self._wire_log_path.open("ab") as f:
                f.write(header)
                # Try to pretty-print JSON, else write raw.
                try:
                    parsed = json.loads(body)
                    f.write(json.dumps(parsed, ensure_ascii=False, indent=2).encode())
                except (json.JSONDecodeError, UnicodeDecodeError):
                    f.write(body[:64_000])
                    if len(body) > 64_000:
                        f.write(f"\n[...+{len(body) - 64_000} bytes truncated]".encode())
                f.write(b"\n")
        except OSError:
            pass

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        # Rewrite the outbound request body: flatten Responses-style content
        # arrays in assistant history items so LiteLLM's bridge doesn't choke.
        # Only touches JSON bodies on /responses; everything else passes through.
        req_body = b""
        try:
            req_body = request.content or b""
        except Exception:  # noqa: BLE001
            req_body = b""

        rewritten = _rewrite_request_body(req_body) if req_body else req_body
        if rewritten is not req_body and rewritten != req_body:
            # Drop the stale Content-Length; httpx will recompute it.
            new_headers = httpx.Headers(request.headers)
            new_headers.pop("content-length", None)
            request = httpx.Request(
                method=request.method,
                url=request.url,
                headers=new_headers,
                content=rewritten,
                extensions=request.extensions,
            )
            req_body = rewritten

        if self._wire_log_path is not None:
            self._log("REQUEST", request, req_body)

        response = await self._inner.handle_async_request(request)

        content_type = response.headers.get("content-type", "")
        if "text/event-stream" in content_type:
            # Buffer the streaming body, rewrite, then hand back a new Response.
            await response.aread()
            if self._wire_log_path is not None:
                self._log("RESPONSE(SSE)", request, response.content)
            new_body = _rewrite_sse_body(response.content)
        elif "application/json" in content_type:
            await response.aread()
            if self._wire_log_path is not None:
                self._log("RESPONSE(JSON)", request, response.content)
            new_body = _rewrite_json_body(response.content)
        else:
            return response

        # Preserve status + headers, replace body. Drop content-length so httpx
        # recomputes it correctly.
        headers = httpx.Headers(response.headers)
        headers.pop("content-length", None)
        headers.pop("content-encoding", None)
        return httpx.Response(
            status_code=response.status_code,
            headers=headers,
            content=new_body,
            request=request,
            extensions=response.extensions,
        )

    async def aclose(self) -> None:
        await self._inner.aclose()


def build_usage_normalizing_transport(
    wire_log_path: Path | None = None,
) -> httpx.AsyncBaseTransport:
    """Public factory for the transport wrapper.

    If `wire_log_path` is given (or `RAGENT_WIRE_LOG=1` env is set with a
    resolvable default path), every request/response is appended to that file.
    """
    if wire_log_path is None and os.environ.get("RAGENT_WIRE_LOG") == "1":
        wire_log_path = Path.home() / ".ragent" / "wire.log"
    return _NormalizingTransport(wire_log_path=wire_log_path)

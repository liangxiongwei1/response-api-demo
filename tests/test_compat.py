"""Tests for `ragent.config.compat` pure functions.

Only unit-level: we exercise the helpers directly instead of driving httpx.
"""

from __future__ import annotations

import json

from ragent.config.compat import (
    _flatten_content_to_str,
    _normalize_input_items,
    _normalize_usage,
    _parse_all_tool_calls,
    _parse_tool_call_text,
    _rewrite_json_body,
    _try_unwrap_tool_call_sse,
)


class TestNormalizeUsage:
    def test_rewrites_legacy_keys(self) -> None:
        payload = {"usage": {"prompt_tokens": 3, "completion_tokens": 5}}
        changed = _normalize_usage(payload)
        assert changed is True
        u = payload["usage"]
        assert u["input_tokens"] == 3
        assert u["output_tokens"] == 5
        assert u["input_tokens_details"] == {}
        assert u["output_tokens_details"] == {"reasoning_tokens": 0}

    def test_leaves_canonical_alone(self) -> None:
        payload = {"usage": {"input_tokens": 10, "output_tokens": 20}}
        _normalize_usage(payload)
        assert payload["usage"]["input_tokens"] == 10
        assert payload["usage"]["output_tokens"] == 20

    def test_deep_walk(self) -> None:
        payload = {"outer": [{"usage": {"prompt_tokens": 1}}]}
        assert _normalize_usage(payload) is True
        assert payload["outer"][0]["usage"]["input_tokens"] == 1

    def test_no_op_when_no_usage(self) -> None:
        payload = {"foo": "bar"}
        assert _normalize_usage(payload) is False


class TestFlattenContent:
    def test_string_passthrough(self) -> None:
        assert _flatten_content_to_str("hi") == "hi"

    def test_list_of_parts_joined(self) -> None:
        content = [
            {"type": "output_text", "text": "a"},
            {"type": "output_text", "text": "b"},
        ]
        assert _flatten_content_to_str(content) == "a\nb"

    def test_ignores_non_text_parts(self) -> None:
        content = [
            {"type": "output_text", "text": "hello"},
            {"type": "image", "url": "..."},
        ]
        assert _flatten_content_to_str(content) == "hello"


class TestNormalizeInputItems:
    def test_flattens_assistant_content(self) -> None:
        payload = {
            "input": [
                {"role": "user", "content": "hi"},
                {
                    "role": "assistant",
                    "type": "message",
                    "id": "msg_1",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "hey"}],
                },
            ]
        }
        assert _normalize_input_items(payload) is True
        assistant = payload["input"][1]
        assert assistant["content"] == "hey"
        # stale keys removed
        for stale in ("status", "type", "id"):
            assert stale not in assistant

    def test_leaves_user_content_alone(self) -> None:
        payload = {"input": [{"role": "user", "content": "hi"}]}
        assert _normalize_input_items(payload) is False

    def test_no_input_key(self) -> None:
        assert _normalize_input_items({"foo": 1}) is False


class TestRewriteJsonBody:
    def test_returns_original_when_no_usage(self) -> None:
        body = json.dumps({"foo": 1}).encode()
        assert _rewrite_json_body(body) == body

    def test_rewrites_when_usage_present(self) -> None:
        body = json.dumps({"usage": {"prompt_tokens": 2}}).encode()
        out = _rewrite_json_body(body)
        assert b"input_tokens" in out


class TestParseToolCallText:
    def test_valid_wrapper(self) -> None:
        raw = '<tool_call>{"name":"now","arguments":{"tz":8}}</tool_call>'
        result = _parse_tool_call_text(raw)
        assert result is not None
        name, args = result
        assert name == "now"
        assert json.loads(args) == {"tz": 8}

    def test_arguments_already_string(self) -> None:
        raw = '<tool_call>{"name":"x","arguments":"{}"}</tool_call>'
        result = _parse_tool_call_text(raw)
        assert result == ("x", "{}")

    def test_missing_name(self) -> None:
        assert _parse_tool_call_text('<tool_call>{"arguments":{}}</tool_call>') is None

    def test_not_a_wrapper(self) -> None:
        assert _parse_tool_call_text("hello world") is None

    def test_malformed_json(self) -> None:
        assert _parse_tool_call_text("<tool_call>{not json}</tool_call>") is None


class TestUnwrapToolCallSse:
    def test_no_wrapper_passthrough(self) -> None:
        body = b'data: {"type":"response.output_text.delta","delta":"hi"}\n\n'
        assert _try_unwrap_tool_call_sse(body) == body

    def test_rewrites_tool_call_message_into_function_call(self) -> None:
        # Minimal SSE with a message whose text is a <tool_call>...</tool_call>.
        events = [
            {
                "type": "response.output_item.added",
                "output_index": 0,
                "item": {"id": "item_1", "type": "message"},
            },
            {
                "type": "response.output_text.delta",
                "item_id": "item_1",
                "delta": '<tool_call>{"name":"now",',
            },
            {
                "type": "response.output_text.done",
                "item_id": "item_1",
                "output_index": 0,
                "text": '<tool_call>{"name":"now","arguments":{}}</tool_call>',
            },
            {
                "type": "response.output_item.done",
                "output_index": 0,
                "item": {
                    "id": "item_1",
                    "type": "message",
                    "content": [
                        {
                            "type": "output_text",
                            "text": '<tool_call>{"name":"now","arguments":{}}</tool_call>',
                        }
                    ],
                },
            },
            {
                "type": "response.completed",
                "response": {
                    "output": [
                        {
                            "id": "item_1",
                            "type": "message",
                            "content": [
                                {
                                    "type": "output_text",
                                    "text": '<tool_call>{"name":"now","arguments":{}}</tool_call>',
                                }
                            ],
                        }
                    ]
                },
            },
        ]
        body = b"\n".join(b"data: " + json.dumps(e).encode() for e in events)

        rewritten = _try_unwrap_tool_call_sse(body)
        assert rewritten != body

        # Parse rewritten SSE and inspect the event types.
        types: list[str] = []
        for line in rewritten.split(b"\n"):
            if line.startswith(b"data:"):
                raw = line[len(b"data:") :].strip()
                if raw and raw != b"[DONE]":
                    try:
                        payload = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    types.append(payload.get("type", ""))

        # We should see function_call_arguments.delta AND .done, and the
        # response.completed output should carry a function_call item.
        assert "response.function_call_arguments.delta" in types
        assert "response.function_call_arguments.done" in types

        # response.completed should have been patched.
        completed = None
        for line in rewritten.split(b"\n"):
            if line.startswith(b"data:"):
                raw = line[len(b"data:") :].strip()
                if raw and raw != b"[DONE]":
                    try:
                        payload = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    if payload.get("type") == "response.completed":
                        completed = payload
        assert completed is not None
        out_item = completed["response"]["output"][0]
        assert out_item["type"] == "function_call"
        assert out_item["name"] == "now"


class TestParseAllToolCalls:
    def test_single_block(self) -> None:
        raw = '<tool_call>{"name":"a","arguments":{"x":1}}</tool_call>'
        calls = _parse_all_tool_calls(raw)
        assert len(calls) == 1
        assert calls[0][0] == "a"
        assert json.loads(calls[0][1]) == {"x": 1}

    def test_multiple_blocks(self) -> None:
        raw = (
            '<tool_call>{"name":"a","arguments":{"x":1}}</tool_call>\n'
            '<tool_call>{"name":"b","arguments":{"y":2}}</tool_call>\n'
            '<tool_call>{"name":"c","arguments":{}}</tool_call>'
        )
        calls = _parse_all_tool_calls(raw)
        assert [name for name, _ in calls] == ["a", "b", "c"]
        assert json.loads(calls[1][1]) == {"y": 2}

    def test_narration_between_blocks_rejected(self) -> None:
        raw = (
            '<tool_call>{"name":"a","arguments":{}}</tool_call>'
            "some narration"
            '<tool_call>{"name":"b","arguments":{}}</tool_call>'
        )
        assert _parse_all_tool_calls(raw) == []

    def test_leading_trailing_whitespace_ok(self) -> None:
        raw = '   \n<tool_call>{"name":"a","arguments":{}}</tool_call>\n  '
        calls = _parse_all_tool_calls(raw)
        assert len(calls) == 1 and calls[0][0] == "a"

    def test_empty_and_no_wrapper(self) -> None:
        assert _parse_all_tool_calls("") == []
        assert _parse_all_tool_calls("just plain text") == []


class TestUnwrapMultiToolCall:
    def _build_sse(self, text: str, item_id: str = "item_1", out_idx: int = 0) -> bytes:
        events = [
            {
                "type": "response.output_item.added",
                "output_index": out_idx,
                "item": {"id": item_id, "type": "message"},
            },
            {
                "type": "response.output_text.done",
                "item_id": item_id,
                "output_index": out_idx,
                "text": text,
            },
            {
                "type": "response.output_item.done",
                "output_index": out_idx,
                "item": {
                    "id": item_id,
                    "type": "message",
                    "content": [{"type": "output_text", "text": text}],
                },
            },
            {
                "type": "response.completed",
                "response": {
                    "output": [
                        {
                            "id": item_id,
                            "type": "message",
                            "content": [{"type": "output_text", "text": text}],
                        }
                    ]
                },
            },
        ]
        return b"\n".join(b"data: " + json.dumps(e).encode() for e in events)

    def _payloads_by_type(self, body: bytes) -> list[dict]:
        payloads: list[dict] = []
        for line in body.split(b"\n"):
            if not line.startswith(b"data:"):
                continue
            raw = line[len(b"data:") :].strip()
            if not raw or raw == b"[DONE]":
                continue
            try:
                payloads.append(json.loads(raw))
            except json.JSONDecodeError:
                continue
        return payloads

    def test_three_tool_calls_fan_out(self) -> None:
        text = (
            '<tool_call>{"name":"spawn_subagent","arguments":{"name":"pro"}}</tool_call>\n'
            '<tool_call>{"name":"spawn_subagent","arguments":{"name":"con"}}</tool_call>\n'
            '<tool_call>{"name":"spawn_subagent","arguments":{"name":"judge"}}</tool_call>'
        )
        body = self._build_sse(text)
        rewritten = _try_unwrap_tool_call_sse(body)
        assert rewritten != body

        payloads = self._payloads_by_type(rewritten)

        # Three output_item.added, three .done, three arg.delta, three arg.done.
        added = [p for p in payloads if p.get("type") == "response.output_item.added"]
        assert len(added) == 3
        assert [p["output_index"] for p in added] == [0, 1, 2]
        assert [p["item"]["name"] for p in added] == ["spawn_subagent"] * 3

        arg_done = [p for p in payloads if p.get("type") == "response.function_call_arguments.done"]
        assert len(arg_done) == 3
        arg_names = [json.loads(p["arguments"])["name"] for p in arg_done]
        assert arg_names == ["pro", "con", "judge"]

        item_done = [p for p in payloads if p.get("type") == "response.output_item.done"]
        assert len(item_done) == 3
        assert all(p["item"]["type"] == "function_call" for p in item_done)

        # Each split entry gets a distinct item_id: first reuses original.
        item_ids = [p["item"]["id"] for p in item_done]
        assert item_ids[0] == "item_1"
        assert item_ids[1] == "item_1_1"
        assert item_ids[2] == "item_1_2"
        # And distinct call_ids.
        call_ids = [p["item"]["call_id"] for p in item_done]
        assert len(set(call_ids)) == 3

        # response.completed.output should contain 3 function_call items in
        # the same order, replacing the single source message.
        completed = next(p for p in payloads if p.get("type") == "response.completed")
        out = completed["response"]["output"]
        assert len(out) == 3
        assert [item["type"] for item in out] == ["function_call"] * 3
        assert [json.loads(item["arguments"])["name"] for item in out] == [
            "pro",
            "con",
            "judge",
        ]

    def test_two_tool_calls_offset_output_index(self) -> None:
        # Original message sat at output_index=5 in some hypothetical stream;
        # splits should occupy 5 and 6.
        text = (
            '<tool_call>{"name":"a","arguments":{}}</tool_call>'
            '<tool_call>{"name":"b","arguments":{}}</tool_call>'
        )
        body = self._build_sse(text, item_id="msg_x", out_idx=5)
        rewritten = _try_unwrap_tool_call_sse(body)
        payloads = self._payloads_by_type(rewritten)
        added = [p for p in payloads if p.get("type") == "response.output_item.added"]
        assert [p["output_index"] for p in added] == [5, 6]

    def test_consecutive_events_separated_by_blank_line(self) -> None:
        # Regression: fan-out must insert a blank line between each new SSE
        # event so downstream SSE parsers don't merge them into a single
        # event with multi-line `data:` fields (which then fails JSON parse
        # with "Extra data"). We check this by walking the raw bytes and
        # confirming no two consecutive non-empty `data:` lines appear.
        text = (
            '<tool_call>{"name":"a","arguments":{}}</tool_call>\n'
            '<tool_call>{"name":"b","arguments":{}}</tool_call>\n'
            '<tool_call>{"name":"c","arguments":{}}</tool_call>'
        )
        body = self._build_sse(text)
        rewritten = _try_unwrap_tool_call_sse(body)
        lines = rewritten.split(b"\n")
        for prev, curr in zip(lines, lines[1:], strict=False):
            # Two consecutive data lines with no blank line separator would
            # be interpreted by SSE parsers as one event with a multi-line
            # data field, which breaks JSON parsing.
            if prev.startswith(b"data:") and curr.startswith(b"data:"):
                raise AssertionError(
                    f"Two consecutive data lines with no blank separator: {prev!r} then {curr!r}"
                )

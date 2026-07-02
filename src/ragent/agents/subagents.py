"""Dynamic subagents: chat can spawn / dispatch to named sub-agents mid-session.

Design (M10, "subagent mode")
-----------------------------
The parent (`chat`) agent gets three tools:

- ``spawn_subagent(name, role, instructions, tool_names)`` — create a new
  named sub-agent on the fly with its own system prompt and tool subset.
- ``list_subagents()`` — enumerate all subagents (both preregistered
  builtins and spawned ones) with their roles and available tools.
- ``agent(name, prompt)`` — send a prompt to a specific subagent and get
  its response. This is the ONLY way to dispatch. The `name` argument
  is a runtime parameter, not part of the tool name.

Why this shape (post-refactor):

- **One dispatch tool, not N**: earlier iterations exposed one
  ``ask_<name>`` tool per subagent via ``agent.as_tool()``. Descriptions
  were nearly identical (``Delegate to subagent 'X' (role)``) so the LLM
  routinely picked the wrong one. Collapsing to a single ``agent(name,
  prompt)`` mirrors Claude Code / Codex: the model chooses *which*
  subagent via a value it can validate against ``list_subagents``,
  not by picking one of N look-alike tools.
- **Preregistered + dynamic**: builtin agents from the registry
  (researcher, coder) are auto-registered so the LLM can address them
  directly without spawning. Dynamic ``spawn_subagent`` handles the
  debate / roleplay use case where personas are defined at runtime.
- **Session-scoped lifetime**: subagents live as long as the REPL's
  ReplState / one-shot run. Explicit ``reset()`` on session change.

The plumbing bit: tools discover the parent agent + agent catalog through
``RunContextWrapper.context``, which the CLI sets to a `SessionContext`
before every turn. The ``agent()`` tool internally runs
``Runner.run_streamed`` on the target subagent and translates events
into ``SubagentCallbacks`` hooks so the UI can indent / colorize.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from agents import Agent, RunContextWrapper, Runner, function_tool
from openai.types.responses import ResponseTextDeltaEvent

from ragent.logging import get_logger

_log = get_logger("ragent.subagents")

# Cap so a runaway LLM can't OOM us by spawning 10k subagents.
_MAX_SUBAGENTS = 16

# Registry agents that are automatically registered as subagents of chat.
# `chat` excludes itself. `triage` is a handoff router, not a task worker.
# `summarizer` / `compactor` are internal utility agents driven by the CLI,
# not something the user should dispatch to conversationally.
_AUTO_REGISTER_FROM_REGISTRY = frozenset({"researcher", "coder"})


SubagentSource = Literal["builtin", "spawned"]


@dataclass
class SubagentCallbacks:
    """UI hooks fired as a subagent runs mid-turn.

    All optional. The REPL wires these to a Rich renderer that draws each
    subagent's output with an indent + name badge. Non-interactive callers
    (JSON / no-stream `ragent run`) can leave every field as None.

    Contract:
    - `on_start(name)` fires exactly once per ``agent()`` invocation, before
      any text or tool events. Renderer uses it to open a fresh "block".
    - `on_text_delta(name, delta)` fires per streamed text token.
    - `on_text_end(name)` fires on each transition FROM text streaming to
      a non-text event (tool call) OR at the end of the invocation, so
      renderers can close the current text block.
    - `on_tool_called(name, tool, args)` / `on_tool_output(name, tool, out)`
      mirror the parent's tool events but scoped to the subagent.
    """

    on_start: Any = None  # Callable[[str], None]
    on_text_delta: Any = None  # Callable[[str, str], None]
    on_text_end: Any = None  # Callable[[str], None]
    on_tool_called: Any = None  # Callable[[str, str, str | None], None]
    on_tool_output: Any = None  # Callable[[str, str, str], None]


@dataclass
class SubagentRecord:
    """A registered subagent + metadata for listing / debug.

    ``source`` distinguishes preregistered registry agents ("builtin")
    from dynamically ``spawn_subagent``-created ones ("spawned"). Both
    are addressable via ``agent(name, prompt)`` identically; the tag is
    for observability + so ``reset()`` can be selective (spawned agents
    are wiped on session boundary; builtin ones persist).
    """

    name: str
    role: str
    tool_names: list[str]
    agent: Agent
    source: SubagentSource = "spawned"


@dataclass
class SessionContext:
    """Per-session state shared with tools via `RunContextWrapper.context`.

    Lifecycle: one SessionContext per REPL session. When the user starts a
    fresh session (via `/session new` or `/session load`), the REPL rebuilds
    the SessionContext and calls :meth:`reset` — spawned subagents are
    dropped; builtin ones are preserved (they're stateless factories).

    - `parent_agent`: the chat agent (mostly informational now; we no
      longer mutate its ``.tools``).
    - `available_tools`: name → FunctionTool catalog. `spawn_subagent`
      looks up each requested tool name here.
    - `subagents`: name → record. Populated eagerly with builtin agents
      at construction time and mutated by ``spawn_subagent`` / ``reset``.
    - `model`: default model to use for new subagents (usually inherited
      from the parent).
    - `callbacks`: UI hooks fired while a subagent runs (see :class:`SubagentCallbacks`).
    """

    parent_agent: Agent
    available_tools: dict[str, Any] = field(default_factory=dict)
    subagents: dict[str, SubagentRecord] = field(default_factory=dict)
    model: str = ""
    callbacks: SubagentCallbacks = field(default_factory=lambda: SubagentCallbacks())

    def register(self, record: SubagentRecord) -> None:
        self.subagents[record.name] = record

    def has(self, name: str) -> bool:
        return name in self.subagents

    def reset(self) -> None:
        """Drop spawned subagents; keep builtin ones intact.

        Builtin agents are stateless (freshly built each session via the
        registry factory), so re-preserving them across a session boundary
        is safe and gives the LLM continuity: ``agent("researcher", ...)``
        works out of the box in every new session.
        """
        self.subagents = {
            name: rec for name, rec in self.subagents.items() if rec.source == "builtin"
        }


def build_session_context(
    parent_agent: Agent,
    *,
    model: str = "",
    callbacks: SubagentCallbacks | None = None,
    registry: Any = None,
) -> SessionContext:
    """Construct a SessionContext from a parent agent.

    Derives the ``available_tools`` catalog from ``parent_agent.tools``
    (excluding the subagent-management tools themselves — a subagent
    should not further spawn subagents, keeping the tree flat).

    If ``registry`` is provided, agents listed in ``_AUTO_REGISTER_FROM_REGISTRY``
    are pre-registered as builtin subagents. This lets the LLM address them
    directly (``agent("researcher", ...)``) without a preliminary spawn.

    ``callbacks`` are optional UI hooks that fire when subagents run. The
    REPL passes a set of Rich renderers; ``ragent run --json`` passes
    nothing so subagents run silently.
    """
    catalog: dict[str, Any] = {}
    exclude = {"spawn_subagent", "list_subagents", "agent"}
    for tool in parent_agent.tools:
        tool_name = getattr(tool, "name", None)
        if not tool_name or tool_name in exclude:
            continue
        catalog[tool_name] = tool

    ctx = SessionContext(
        parent_agent=parent_agent,
        available_tools=catalog,
        model=model,
        callbacks=callbacks or SubagentCallbacks(),
    )

    if registry is not None:
        _preregister_builtin_subagents(ctx, registry, parent_agent)

    return ctx


def _preregister_builtin_subagents(
    ctx: SessionContext,
    registry: Any,
    parent_agent: Agent,
) -> None:
    """Register task-oriented registry agents so the LLM can dispatch to them.

    Skips agents already in the registry entry list but not in the
    curated allowlist, and skips the parent itself. Descriptions come
    from the registry entry so ``list_subagents`` mirrors ``/agents list``.
    """
    for entry in registry.entries():
        if entry.name == parent_agent.name:
            continue
        if entry.name not in _AUTO_REGISTER_FROM_REGISTRY:
            continue
        try:
            built = registry.get(entry.name)
        except KeyError:
            continue
        tool_names = [getattr(t, "name", "") for t in built.tools if getattr(t, "name", None)]
        ctx.register(
            SubagentRecord(
                name=entry.name,
                role=entry.description,
                tool_names=tool_names,
                agent=built,
                source="builtin",
            )
        )


# --- validation helpers -------------------------------------------------


def _validate_name(name: str) -> str | None:
    """Return an error string if the name is unusable, else None.

    Kept strict (ASCII alnum + underscore, 1..32 chars) because names
    become the parameter value for ``agent()`` and are used in logs / UI
    where non-ASCII would be awkward.
    """
    if not name or not name.strip():
        return "name cannot be empty"
    if len(name) > 32:
        return f"name too long ({len(name)} > 32)"
    if not all(c.isascii() and (c.isalnum() or c == "_") for c in name):
        return f"name must be ASCII alphanumeric or underscore: {name!r}"
    return None


# --- spawn_subagent -----------------------------------------------------


@function_tool
def spawn_subagent(
    ctx: RunContextWrapper[SessionContext],
    name: str,
    role: str,
    instructions: str,
    tool_names: list[str] | None = None,
) -> str:
    """Create a sub-agent that lives for the rest of this session.

    After spawning, dispatch to the sub-agent with ``agent(name="<name>",
    prompt="...")``. Use it in the same turn or later turns to delegate
    a focused task.

    Args:
        name: Short identifier, alphanumeric/underscore only, max 32
            chars. Used as the ``name`` argument to the ``agent`` tool.
        role: One-sentence persona label (e.g. "正方辩手", "code reviewer").
            Shown in listings; DOES NOT drive behaviour by itself.
        instructions: The subagent's system prompt. Write it as if
            addressing the subagent directly.
        tool_names: Optional list of tool names (from the parent's
            catalog) the subagent may call. Unknown names are rejected
            and no subagent is created.

    Returns:
        A status message the LLM can quote back.
    """
    session_ctx = ctx.context
    if session_ctx is None:
        return "[error] spawn_subagent called without a SessionContext; wiring bug."

    err = _validate_name(name)
    if err:
        return f"[error] {err}"

    if session_ctx.has(name):
        return f"[error] subagent '{name}' already exists"

    if len(session_ctx.subagents) >= _MAX_SUBAGENTS:
        return f"[error] subagent limit reached ({_MAX_SUBAGENTS}); cannot spawn more this session"

    requested_tools = list(tool_names or [])
    unknown = [t for t in requested_tools if t not in session_ctx.available_tools]
    if unknown:
        return (
            f"[error] unknown tool(s): {unknown}. Available: {sorted(session_ctx.available_tools)}"
        )
    resolved_tools = [session_ctx.available_tools[t] for t in requested_tools]

    subagent = Agent(
        name=name,
        instructions=instructions,
        model=session_ctx.model or session_ctx.parent_agent.model,
        tools=resolved_tools,
    )

    session_ctx.register(
        SubagentRecord(
            name=name,
            role=role,
            tool_names=requested_tools,
            agent=subagent,
            source="spawned",
        )
    )

    _log.info(
        "subagent.spawned",
        name=name,
        role=role,
        tools=requested_tools,
        total=len(session_ctx.subagents),
    )

    return (
        f"spawned subagent '{name}' (role: {role}); "
        f"dispatch via `agent(name='{name}', prompt=...)`. "
        f"Tools it can use: {requested_tools or '(none)'}."
    )


# --- list_subagents -----------------------------------------------------


@function_tool
def list_subagents(ctx: RunContextWrapper[SessionContext]) -> str:
    """List all subagents available in this session (builtin + spawned)."""
    session_ctx = ctx.context
    if session_ctx is None or not session_ctx.subagents:
        return "(no subagents registered; use spawn_subagent to create one)"
    lines = [f"{len(session_ctx.subagents)} subagent(s):"]
    for rec in session_ctx.subagents.values():
        tools = ", ".join(rec.tool_names) if rec.tool_names else "(no tools)"
        lines.append(f"  - {rec.name} [{rec.source}] ({rec.role}) [tools: {tools}]")
    return "\n".join(lines)


# --- agent (dispatch) ---------------------------------------------------


@function_tool
async def agent(
    ctx: RunContextWrapper[SessionContext],
    name: str,
    prompt: str,
) -> str:
    """Send a prompt to a subagent and return its final response.

    This is the ONE dispatch tool. The ``name`` argument selects which
    subagent handles the prompt — it must match a name shown by
    ``list_subagents``. Use ``spawn_subagent`` first if the subagent
    you want doesn't exist yet.

    Isolation contract (important):
        The subagent runs in a FRESH conversation each call. It cannot see
        prior ``agent()`` invocations, other subagents' outputs, or the
        user's original message. It only sees ``prompt`` plus its own
        persistent ``instructions``. If your task needs cross-subagent
        awareness (a debate, a review round-robin, a judge summarising
        others' arguments), YOU must paste the relevant prior statements
        into ``prompt``. Just saying "please summarise the debate" leaves
        the subagent with nothing to summarise.

    Args:
        name: Subagent name (as shown by ``list_subagents``). Must be one
            of the currently registered subagents.
        prompt: The full instruction / question / turn to send to the
            subagent. Include any prior context the subagent needs —
            quotes from other subagents, the user's original request,
            constraints, output format expectations.

    Returns:
        The subagent's final text output (its ``final_output``). Streamed
        to the UI while running via ``SubagentCallbacks``.
    """
    session_ctx = ctx.context
    if session_ctx is None:
        return "[error] agent() called without a SessionContext; wiring bug."

    record = session_ctx.subagents.get(name)
    if record is None:
        available = sorted(session_ctx.subagents.keys())
        return (
            f"[error] no subagent named '{name}'. Available: {available or '(none)'}. "
            f"Use spawn_subagent to create one first."
        )

    return await _dispatch_to_subagent(record, prompt, session_ctx.callbacks)


async def _dispatch_to_subagent(
    record: SubagentRecord,
    prompt: str,
    callbacks: SubagentCallbacks,
) -> str:
    """Run ``record.agent`` on ``prompt`` and stream events to ``callbacks``.

    Kept as a standalone async function (rather than nested inside ``agent``)
    so unit tests can exercise the dispatch path directly with a fake
    Runner stream.
    """
    result = Runner.run_streamed(record.agent, input=prompt)

    on_start = callbacks.on_start
    on_text_delta = callbacks.on_text_delta
    on_text_end = callbacks.on_text_end
    on_tool_called = callbacks.on_tool_called
    on_tool_output = callbacks.on_tool_output

    if on_start is not None:
        on_start(record.name)

    text_open = False

    async for event in result.stream_events():
        etype = getattr(event, "type", None)

        if etype == "raw_response_event":
            data = getattr(event, "data", None)
            if isinstance(data, ResponseTextDeltaEvent):
                if on_text_delta is not None:
                    on_text_delta(record.name, data.delta)
                text_open = True
            continue

        # Any non-text event ends the current text streak so the UI can
        # break out of the streaming pane before rendering a tool panel.
        if text_open:
            if on_text_end is not None:
                on_text_end(record.name)
            text_open = False

        if etype == "run_item_stream_event":
            ev_name = getattr(event, "name", None)
            item = getattr(event, "item", None)
            if ev_name == "tool_called":
                raw = getattr(item, "raw_item", None)
                tool_name = getattr(raw, "name", None) or "tool"
                arguments = getattr(raw, "arguments", None)
                if on_tool_called is not None:
                    on_tool_called(record.name, tool_name, arguments)
            elif ev_name == "tool_output":
                raw = getattr(item, "raw_item", None)
                tool_name = None
                if isinstance(raw, dict):
                    tool_name = raw.get("name")
                if not tool_name:
                    origin = getattr(item, "tool_origin", None)
                    tool_name = getattr(origin, "name", None) or "tool"
                output = getattr(item, "output", None)
                output_str = str(output) if output is not None else ""
                if on_tool_output is not None:
                    on_tool_output(record.name, tool_name, output_str)

    # Final flush: if the subagent's last emission was streaming text and
    # nothing after it, we still need to close the text block for the UI.
    if text_open and on_text_end is not None:
        on_text_end(record.name)

    final = getattr(result, "final_output", "") or ""
    return str(final)


SUBAGENT_TOOLS = [spawn_subagent, list_subagents, agent]


__all__ = [
    "SUBAGENT_TOOLS",
    "SessionContext",
    "SubagentCallbacks",
    "SubagentRecord",
    "agent",
    "build_session_context",
    "list_subagents",
    "spawn_subagent",
]

"""Interactive REPL loop for `ragent chat`.

M2 特性：
- SessionManager 提供磁盘持久化会话
- 斜杠命令通过 cli.commands.dispatch 统一分发
- 流式渲染文本 + 工具调用/结果面板

M1 遗留：多轮对话经 LiteLLM `/responses` → `/chat/completions` bridge 会因
assistant 历史 items 校验失败；这需要在 config/compat.py 层做请求体规范化。
本文件保持不感知该问题，交由 transport 层处理。
"""

from __future__ import annotations

import asyncio
from pathlib import Path

import structlog
from agents.exceptions import MaxTurnsExceeded
from openai import APIConnectionError, APIError, APITimeoutError
from prompt_toolkit import PromptSession
from prompt_toolkit.formatted_text import ANSI
from prompt_toolkit.history import FileHistory
from prompt_toolkit.patch_stdout import patch_stdout

from ragent.agents import AgentRegistry
from ragent.cli.approval import interactive_approver
from ragent.cli.commands import ReplState, dispatch
from ragent.cli.render import (
    StreamingAssistantRenderer,
    SubagentStreamPrinter,
    console,
    print_banner,
    print_error,
    print_info,
    render_agent_switch,
    render_approval_decision,
)
from ragent.cli.turn import TurnCallbacks, build_compaction_policy_from_settings, run_agent_turn
from ragent.config.settings import Settings
from ragent.errors import MCPError, RagentError
from ragent.logging import get_logger
from ragent.mcp import MCPServerConfig, open_mcp_servers
from ragent.sessions import SessionManager

HISTORY_PATH = Path.home() / ".ragent" / "history"

_log = get_logger("ragent.repl")


def _make_prompt_session() -> PromptSession[str]:
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    return PromptSession(history=FileHistory(str(HISTORY_PATH)))


async def _run_turn(state: ReplState, user_input: str, settings: Settings) -> None:
    """Drive one user turn through the shared runner and render events.

    Wires ``run_agent_turn`` to Rich renderers, and syncs ``state.agent`` when
    a handoff / agent switch happens so subsequent turns start from the new
    agent instead of looping back through triage.

    Also enables pre-turn session compaction using the ``compactor`` agent
    from the registry, driven by ``RAGENT_COMPACT_*`` settings.

    Subagent streams (M10) share the same chatroom surface: each
    subagent prints ``name: ...`` lines at the same level as the main
    agent. We terminate the parent's current line before letting the
    subagent renderer emit its own so the two speakers don't collide on
    a single line.

    Chat-surface style
    ------------------
    Every speaker (user, main agent, subagents) shows as a ``name:``
    prefixed line. No Rich panels around chat lines — just a stable
    coloured header + streamed text. The main agent's speaker label is
    ``state.agent_name`` at the time the turn starts (so a handoff mid-
    turn is announced separately via ``_on_agent_switch``; subsequent
    text after the switch will still be attributed to the pre-switch
    speaker for this turn, which is intentional — the label reflects
    "who was talking when this stream started").

    Tool call / output panels (parent and subagent) are intentionally NOT
    rendered to the interactive console — they clutter the chat surface
    and duplicate what the model summarises in its own reply. Every tool
    invocation and its output are still recorded to ``~/.ragent/ragent.log``
    as ``tool.called`` / ``tool.output`` events (see `ragent stats`).
    """
    renderer = StreamingAssistantRenderer(speaker=state.agent_name)
    renderer_active = False
    subagent_printer = SubagentStreamPrinter()

    def _close_parent_renderer() -> None:
        nonlocal renderer_active
        if renderer_active:
            renderer.__exit__(None, None, None)
            renderer_active = False

    def _on_text_delta(delta: str) -> None:
        nonlocal renderer_active
        if not renderer_active:
            renderer.__enter__()
            renderer_active = True
        renderer.feed(delta)

    def _on_text_end() -> None:
        _close_parent_renderer()

    def _on_tool_call(_name: str, _arguments: str | None) -> None:
        # No console output — the log captures tool.called with full args.
        # We still terminate any open chat line so the next speaker (or a
        # follow-up from this speaker) starts fresh.
        _close_parent_renderer()

    def _on_handoff(src: str, dst: str) -> None:
        render_agent_switch(src, dst, reason="handoff")

    def _on_agent_switch(src: str, dst: str) -> None:
        # `handoff_occured` may or may not fire depending on gateway support;
        # `agent_updated_stream_event` always does. If both fired we'd render
        # twice, but in practice this gateway only emits the latter.
        render_agent_switch(src, dst, reason="handoff")

    callbacks = TurnCallbacks(
        on_text_delta=_on_text_delta,
        on_text_end=_on_text_end,
        on_tool_call=_on_tool_call,
        # on_tool_output intentionally omitted: tool results are logged,
        # not rendered.  Cleaner chat surface + no duplicate info.
        on_handoff=_on_handoff,
        on_agent_switch=_on_agent_switch,
        on_approval_decision=render_approval_decision,
    )

    # Wire subagent stream callbacks. Text streaming stays (that's the
    # conversation surface); tool events are silent for the same reason
    # as the parent.
    if state.session_ctx is not None:

        def _sub_on_start(sub_name: str) -> None:
            _close_parent_renderer()
            subagent_printer.on_start(sub_name)

        def _sub_on_text_delta(sub_name: str, delta: str) -> None:
            _close_parent_renderer()
            subagent_printer.on_text_delta(sub_name, delta)

        def _sub_on_text_end(sub_name: str) -> None:
            subagent_printer.on_text_end(sub_name)

        def _sub_on_tool_called(_sub_name: str, _tool: str, _args: str | None) -> None:
            # Close the Live panel so any subsequent text stream reopens
            # cleanly. No panel is rendered — see the module-level rationale.
            _close_parent_renderer()

        state.session_ctx.callbacks.on_start = _sub_on_start
        state.session_ctx.callbacks.on_text_delta = _sub_on_text_delta
        state.session_ctx.callbacks.on_text_end = _sub_on_text_end
        state.session_ctx.callbacks.on_tool_called = _sub_on_tool_called
        # on_tool_output intentionally left unset.

    def _on_compaction(res) -> None:
        print_info(
            f"compacted session: {res.items_before} → {res.items_after} items "
            f"(summary {res.summary_chars} chars)"
        )

    policy = build_compaction_policy_from_settings(settings)
    compactor = state.registry.get("compactor") if state.registry.has("compactor") else None

    result = await run_agent_turn(
        agent=state.agent,
        agent_name=state.agent_name,
        session=state.session,
        session_id=state.session_id,
        user_input=user_input,
        callbacks=callbacks,
        compactor=compactor,
        compaction_policy=policy,
        on_compaction=_on_compaction,
        approver=interactive_approver,
        context=state.session_ctx,
    )

    if result.final_agent_name != state.agent_name:
        state.agent = state.registry.get(result.final_agent_name)
        state.agent_name = result.final_agent_name
        # New active agent → new tool baseline. Preserves subagent isolation
        # across handoffs (a researcher shouldn't inherit chat's `ask_pro`).
        state.rebuild_session_ctx(model=settings.ragent_model)


def _classify_and_report(exc: BaseException, log: structlog.stdlib.BoundLogger) -> None:
    """Render an error panel + log the exception with a classifier.

    Keeps the REPL alive: this never re-raises.
    """
    # openai APIError family: gateway / network problems.
    if isinstance(exc, (APIConnectionError, APITimeoutError)):
        log.warning("gateway.unreachable", error=type(exc).__name__, detail=str(exc))
        print_error(
            f"gateway unreachable ({type(exc).__name__}): {exc}\n"
            "  hint: check OPENAI_BASE_URL / your network / try again."
        )
        return
    if isinstance(exc, APIError):
        status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
        log.warning("gateway.api_error", status=status, detail=str(exc))
        print_error(f"gateway API error (status={status}): {exc}")
        return
    if isinstance(exc, MCPError):
        log.error("mcp.error", detail=str(exc))
        print_error(f"MCP: {exc}")
        return
    if isinstance(exc, MaxTurnsExceeded):
        log.warning("turn.max_turns_exceeded", detail=str(exc))
        print_error(
            f"{exc}\n"
            "  hint: raise the cap with RAGENT_MAX_TURNS=<N> (default 50) or\n"
            "  simplify the request. Complex subagent workflows may need more turns."
        )
        return
    if isinstance(exc, RagentError):
        log.error("ragent.error", kind=type(exc).__name__, detail=str(exc))
        print_error(f"{type(exc).__name__}: {exc}")
        return

    # Unexpected: keep the traceback in the log, show a compact message.
    log.exception("turn.unexpected", error=type(exc).__name__, detail=str(exc))
    print_error(
        f"{type(exc).__name__}: {exc}\n"
        "  hint: run again with RAGENT_LOG_LEVEL=DEBUG or RAGENT_WIRE_LOG=1 to inspect."
    )


def _resolve_startup_session(
    manager: SessionManager,
    resume: str | None,
    start_new: bool,
) -> tuple[str, str]:
    """Decide which session to open on startup.

    Returns (session_id, status) where status is one of:
      - "resumed_latest" : resumed most recent session on disk
      - "resumed"        : resumed an explicitly-specified session
      - "new"            : started a fresh session
      - "resume_missing" : requested id didn't exist, fell back to new
    """
    if start_new:
        return manager.new_session_id(), "new"

    if resume:
        if manager.exists(resume):
            return resume, "resumed"
        return manager.new_session_id(), "resume_missing"

    latest = manager.latest_id()
    if latest is not None:
        return latest, "resumed_latest"
    return manager.new_session_id(), "new"


async def chat_loop(
    settings: Settings,
    registry: AgentRegistry,
    initial_agent: str,
    resume: str | None = None,
    start_new: bool = False,
    mcp_configs: list[MCPServerConfig] | None = None,
) -> None:
    """Main REPL. Returns when the user exits via Ctrl+D, Ctrl+C, or /exit."""
    manager = SessionManager(db_path=settings.sessions_db_path())
    session_id, status = _resolve_startup_session(manager, resume, start_new)
    session = manager.open(session_id)

    async with open_mcp_servers(mcp_configs or []) as bundle:
        if bundle.servers:
            print_info(f"MCP servers connected: {', '.join(s.name for s in bundle.servers)}")
            registry.attach_mcp_servers(bundle.servers)

        agent = registry.get(initial_agent)
        state = ReplState(
            agent=agent,
            agent_name=initial_agent,
            registry=registry,
            session=session,
            session_id=session_id,
            manager=manager,
        )
        # Build the SessionContext AFTER ReplState so `session_ctx` exists
        # from turn 1 (spawn_subagent needs it in the ctx wrapper).
        state.rebuild_session_ctx(model=settings.ragent_model)

        print_banner(
            model=settings.ragent_model,
            base_url=settings.openai_base_url,
            api_mode=settings.openai_api_mode,
            session_id=session_id,
        )
        print_info(f"active agent: {initial_agent} (/agent list to see others)")
        if status == "resumed_latest":
            print_info("resumed most recent session; type /session new to start fresh.")
        elif status == "resumed":
            print_info(f"resumed session '{session_id}'.")
        elif status == "resume_missing":
            print_info(f"no such session '{resume}', started a new one.")
        else:
            print_info("started a new session.")

        prompt_session = _make_prompt_session()

        try:
            while not state.should_exit:
                try:
                    with patch_stdout():
                        # Bold bright-white "you:" to match Rich's speaker
                        # header style in render.py (_SPEAKER_FIXED_COLORS).
                        user_input = await prompt_session.prompt_async(
                            ANSI("\x1b[1;97myou:\x1b[0m ")
                        )
                except (EOFError, KeyboardInterrupt):
                    console.print("\n[dim]bye.[/dim]")
                    return

                text = user_input.strip()
                if not text:
                    continue

                # Slash commands take precedence over chat.
                result = await dispatch(state, text)
                if result.handled:
                    continue

                try:
                    await _run_turn(state, text, settings)
                except (KeyboardInterrupt, asyncio.CancelledError):
                    print_info("cancelled")
                except Exception as exc:  # noqa: BLE001 — classify + keep REPL alive
                    _classify_and_report(
                        exc,
                        _log.bind(session_id=state.session_id, agent=state.agent_name),
                    )
        finally:
            state.session.close()


def run_chat(
    settings: Settings,
    registry: AgentRegistry,
    initial_agent: str = "chat",
    resume: str | None = None,
    start_new: bool = False,
    mcp_configs: list[MCPServerConfig] | None = None,
) -> None:
    """Sync entry used by the Typer command."""
    try:
        asyncio.run(
            chat_loop(
                settings,
                registry,
                initial_agent=initial_agent,
                resume=resume,
                start_new=start_new,
                mcp_configs=mcp_configs,
            )
        )
    except KeyboardInterrupt:
        pass

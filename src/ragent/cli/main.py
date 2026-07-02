"""Typer CLI entry point."""

from __future__ import annotations

import asyncio
import json
import sys
from pathlib import Path
from typing import Any

import typer
from agents.exceptions import MaxTurnsExceeded
from openai import APIConnectionError, APIError, APITimeoutError

from ragent.agents import AgentRegistry, build_default_registry, build_session_context
from ragent.cli.approval import Approver, interactive_approver, static_approver
from ragent.cli.render import (
    console,
    print_error,
    print_info,
    render_agent_list,
    render_approval_decision,
    render_session_list,
    render_stats,
)
from ragent.cli.repl import run_chat
from ragent.cli.turn import TurnCallbacks, build_compaction_policy_from_settings, run_agent_turn
from ragent.config import bootstrap
from ragent.config.settings import Settings
from ragent.errors import ConfigError, MCPError, RagentError
from ragent.mcp import MCPServerConfig, load_mcp_config, open_mcp_servers
from ragent.sessions import SessionManager

app = typer.Typer(
    name="ragent",
    help="CLI agent based on OpenAI Responses API + openai-agents SDK.",
    no_args_is_help=True,
    add_completion=False,
)

sessions_app = typer.Typer(help="Inspect and manage persisted chat sessions.")
app.add_typer(sessions_app, name="sessions")

agents_app = typer.Typer(help="Inspect built-in agents.")
app.add_typer(agents_app, name="agents")


# --- shared helpers ---


def _require_api_key(settings: Settings) -> None:
    if settings.openai_api_key:
        return
    print_error(
        "OPENAI_API_KEY is not set. Copy .env.example to .env and fill it in, "
        "or export the variable in your shell."
    )
    raise typer.Exit(code=1)


def _load_mcp(
    settings: Settings,
    mcp_config: Path | None,
    no_mcp: bool,
    *,
    quiet: bool = False,
) -> list[MCPServerConfig]:
    """Load MCP configs unless disabled. Prints one info line unless quiet."""
    if no_mcp:
        return []
    cfg_path = mcp_config or settings.mcp_config_path()
    try:
        configs = load_mcp_config(cfg_path)
    except ConfigError as exc:
        print_error(f"MCP config error: {exc}")
        raise typer.Exit(code=1) from exc
    if configs and not quiet:
        names = ", ".join(c.name for c in configs if c.enabled)
        print_info(f"MCP config: {cfg_path} ({names or 'all disabled'})")
    return configs


def _build_registry(
    settings: Settings,
    *,
    model_override: str | None,
    with_tools: bool,
    agent_name: str,
) -> tuple[AgentRegistry, str]:
    """Build the registry and validate the requested agent name.

    Returns (registry, effective_model). Exits with code 1 on unknown agent.
    """
    effective_model = model_override or settings.ragent_model
    settings.ragent_model = effective_model
    registry = build_default_registry(default_model=effective_model, with_tools=with_tools)
    if not registry.has(agent_name):
        print_error(f"unknown agent: {agent_name}. Available: {', '.join(registry.names())}")
        raise typer.Exit(code=1)
    return registry, effective_model


# --- chat ---


@app.command("chat")
def chat_cmd(
    model: str | None = typer.Option(
        None,
        "--model",
        "-m",
        help="Override the default model (falls back to RAGENT_MODEL env var).",
    ),
    agent_name: str = typer.Option(
        "chat",
        "--agent",
        "-a",
        help="Which agent to start with (chat, triage, researcher, coder).",
    ),
    no_tools: bool = typer.Option(
        False,
        "--no-tools",
        help="Start the default chat agent without built-in tools (ignored for other agents).",
    ),
    resume: str | None = typer.Option(
        None,
        "--resume",
        "-r",
        help="Resume a specific session id. Default is to resume the most recent one.",
    ),
    start_new: bool = typer.Option(
        False,
        "--new",
        "-n",
        help="Start a fresh session instead of resuming the most recent one.",
    ),
    mcp_config: Path | None = typer.Option(
        None,
        "--mcp-config",
        help="Path to an MCP servers TOML config. Defaults to ~/.ragent/mcp.toml if present.",
    ),
    no_mcp: bool = typer.Option(
        False,
        "--no-mcp",
        help="Skip loading MCP servers even if a config file exists.",
    ),
) -> None:
    """Start an interactive chat REPL.

    By default, resumes your most recent session. Pass --new for a clean slate
    or --resume <id> to pick a specific one. Use --agent to pick a starting
    agent; you can also switch inside the REPL with /agent use <name>.
    """
    settings = bootstrap()
    _require_api_key(settings)

    if resume and start_new:
        print_error("--resume and --new are mutually exclusive.")
        raise typer.Exit(code=1)

    registry, _ = _build_registry(
        settings,
        model_override=model,
        with_tools=not no_tools,
        agent_name=agent_name,
    )
    mcp_configs = _load_mcp(settings, mcp_config, no_mcp)

    run_chat(
        settings,
        registry,
        initial_agent=agent_name,
        resume=resume,
        start_new=start_new,
        mcp_configs=mcp_configs,
    )


# --- run (one-shot) ---


@app.command("run")
def run_cmd(
    task: str | None = typer.Argument(
        None,
        help="The task/prompt to send. If omitted and stdin is a pipe, reads stdin.",
    ),
    model: str | None = typer.Option(None, "--model", "-m", help="Override default model."),
    agent_name: str = typer.Option(
        "chat",
        "--agent",
        "-a",
        help="Which agent runs the task (chat / triage / researcher / coder / summarizer).",
    ),
    no_tools: bool = typer.Option(
        False,
        "--no-tools",
        help="Start chat agent without built-in tools (ignored for other agents).",
    ),
    session_id: str | None = typer.Option(
        None,
        "--session",
        "-s",
        help="Persist to this session id (creates if missing). Default: in-memory only.",
    ),
    resume: str | None = typer.Option(
        None,
        "--resume",
        "-r",
        help="Persist to an existing session id. Errors if it does not exist.",
    ),
    as_json: bool = typer.Option(
        False,
        "--json",
        help="Emit machine-readable JSON on stdout instead of streaming.",
    ),
    no_stream: bool = typer.Option(
        False,
        "--no-stream",
        help="Print only the final answer to stdout, no incremental tokens or panels.",
    ),
    mcp_config: Path | None = typer.Option(
        None,
        "--mcp-config",
        help="Path to MCP servers TOML (default: ~/.ragent/mcp.toml if present).",
    ),
    no_mcp: bool = typer.Option(False, "--no-mcp", help="Skip loading MCP servers."),
    yes: bool = typer.Option(
        False,
        "--yes",
        "-y",
        help="Auto-approve all tool calls that need approval (dangerous).",
    ),
) -> None:
    """Run a single task non-interactively.

    Reads TASK from arg or stdin. Streams tokens to stdout by default; use
    --no-stream for silent-until-done, or --json for a structured payload
    ({final, agent, tool_calls, handoffs, duration_ms, tokens, tool_call_log}).

    Sessions are in-memory by default — pass --session <id> to persist to
    ~/.ragent/sessions.db, or --resume <id> to continue an existing one.
    """
    settings = bootstrap()
    _require_api_key(settings)

    if session_id and resume:
        print_error("--session and --resume are mutually exclusive.")
        raise typer.Exit(code=1)

    prompt = task
    if prompt is None:
        if sys.stdin.isatty():
            print_error("no task given. Pass it as an argument or pipe via stdin.")
            raise typer.Exit(code=1)
        prompt = sys.stdin.read().strip()
    if not prompt:
        print_error("task is empty.")
        raise typer.Exit(code=1)

    registry, _ = _build_registry(
        settings,
        model_override=model,
        with_tools=not no_tools,
        agent_name=agent_name,
    )
    mcp_configs = _load_mcp(settings, mcp_config, no_mcp, quiet=as_json)

    exit_code = asyncio.run(
        _run_one_shot(
            settings=settings,
            registry=registry,
            agent_name=agent_name,
            prompt=prompt,
            session_id=session_id,
            resume=resume,
            as_json=as_json,
            no_stream=no_stream,
            mcp_configs=mcp_configs,
            approver=_pick_run_approver(as_json=as_json, no_stream=no_stream, yes=yes),
        )
    )
    if exit_code != 0:
        raise typer.Exit(code=exit_code)


async def _run_one_shot(
    *,
    settings: Settings,
    registry: AgentRegistry,
    agent_name: str,
    prompt: str,
    session_id: str | None,
    resume: str | None,
    as_json: bool,
    no_stream: bool,
    mcp_configs: list[MCPServerConfig],
    approver: Approver,
) -> int:
    """Async body of `ragent run`. Returns process exit code."""
    manager = SessionManager(db_path=settings.sessions_db_path())

    if resume:
        if not manager.exists(resume):
            print_error(f"no such session: {resume}")
            return 1
        session = manager.open(resume)
        effective_session_id = resume
    elif session_id:
        session = manager.open(session_id)  # creates on first use
        effective_session_id = session_id
    else:
        # In-memory session: not persisted, not visible to `sessions list`.
        from agents import SQLiteSession

        effective_session_id = "one-shot"
        session = SQLiteSession(session_id=effective_session_id, db_path=":memory:")

    try:
        async with open_mcp_servers(mcp_configs) as bundle:
            if bundle.servers:
                registry.attach_mcp_servers(bundle.servers)
            agent = registry.get(agent_name)
            compactor = registry.get("compactor") if registry.has("compactor") else None
            policy = build_compaction_policy_from_settings(settings)
            # Even in one-shot mode we build a SessionContext so the agent can
            # spawn+use a subagent within the same turn (SDK re-reads
            # agent.tools between model calls inside the same run).
            session_ctx = build_session_context(
                agent, model=settings.ragent_model, registry=registry
            )
            _wire_run_subagent_callbacks(session_ctx, as_json=as_json, no_stream=no_stream)

            callbacks = _build_run_callbacks(
                agent_name=agent_name, as_json=as_json, no_stream=no_stream
            )
            try:
                result = await run_agent_turn(
                    agent=agent,
                    agent_name=agent_name,
                    session=session,
                    session_id=effective_session_id,
                    user_input=prompt,
                    callbacks=callbacks,
                    compactor=compactor,
                    compaction_policy=policy,
                    approver=approver,
                    context=session_ctx,
                )
            except (APIConnectionError, APITimeoutError) as exc:
                print_error(
                    f"gateway unreachable ({type(exc).__name__}): {exc}\n"
                    "  hint: check OPENAI_BASE_URL / network."
                )
                return 2
            except APIError as exc:
                status = getattr(exc, "status_code", None) or getattr(exc, "code", None)
                print_error(f"gateway API error (status={status}): {exc}")
                return 2
            except MaxTurnsExceeded as exc:
                print_error(f"{exc}\n  hint: raise the cap with RAGENT_MAX_TURNS=<N> (default 50).")
                return 2
            except (MCPError, RagentError) as exc:
                print_error(f"{type(exc).__name__}: {exc}")
                return 1

        if as_json:
            payload: dict[str, Any] = {
                "final": result.final_output,
                "agent": result.final_agent_name,
                "session_id": effective_session_id,
                "persisted": bool(session_id or resume),
                "tool_calls": result.tool_calls,
                "handoffs": result.handoffs,
                "duration_ms": result.duration_ms,
                "tokens": result.tokens,
                "tool_call_log": result.tool_call_log,
                "approvals_granted": result.approvals_granted,
                "approvals_denied": result.approvals_denied,
                "compaction": (
                    {
                        "ran": result.compaction.ran,
                        "reason": result.compaction.reason,
                        "items_before": result.compaction.items_before,
                        "items_after": result.compaction.items_after,
                        "summary_chars": result.compaction.summary_chars,
                    }
                    if result.compaction is not None
                    else None
                ),
            }
            print(json.dumps(payload, ensure_ascii=False))
        elif no_stream:
            # Streaming was suppressed; print the final answer once.
            print(result.final_output)
        # In default (streaming) mode the answer was already flushed to stdout
        # by the callbacks; nothing else to print.

        return 0
    finally:
        session.close()


def _build_run_callbacks(*, agent_name: str, as_json: bool, no_stream: bool) -> TurnCallbacks:
    """Wire callbacks appropriate for the requested output mode.

    - json: silent (result assembled and dumped once at the end)
    - no-stream: silent (final printed after the turn completes)
    - default: stream text deltas to stdout as chatroom-style lines
      (``<agent_name>: ...``); announce handoffs on stderr so pipes
      that redirect only stdout still stay clean.

    Tool call / output events are intentionally NOT written to stderr in
    the default streaming mode. They cluttered the surface with duplicate
    info the model already reflects in its answer. Everything is still
    captured in ``~/.ragent/ragent.log`` (``tool.called`` / ``tool.output``
    events) and in the ``--json`` payload's ``tool_call_log``.
    """
    if as_json or no_stream:
        return TurnCallbacks()

    # `text_open` mirrors the REPL renderer: emit the "name: " header on
    # the first delta of a block; a text_end / tool_call closes it with
    # a newline so the next block or line starts fresh.
    state = {"open": False}

    def _on_text_delta(delta: str) -> None:
        if not state["open"]:
            sys.stdout.write(f"{agent_name}: ")
            state["open"] = True
        sys.stdout.write(delta)
        sys.stdout.flush()

    def _on_text_end() -> None:
        if state["open"]:
            sys.stdout.write("\n")
            sys.stdout.flush()
            state["open"] = False

    def _on_tool_call(_name: str, _arguments: str | None) -> None:
        # Log-only surface; still close the running line so the next
        # utterance from this or another speaker starts on a fresh line.
        _on_text_end()

    def _on_agent_switch(src: str, dst: str) -> None:
        # The prefix for subsequent text is captured at build time
        # (``agent_name``), so a mid-run handoff won't retroactively
        # relabel — we announce it explicitly on stderr instead.
        sys.stderr.write(f"[handoff] {src} → {dst}\n")
        sys.stderr.flush()

    return TurnCallbacks(
        on_text_delta=_on_text_delta,
        on_text_end=_on_text_end,
        on_tool_call=_on_tool_call,
        on_agent_switch=_on_agent_switch,
        on_approval_decision=render_approval_decision,
    )


def _wire_run_subagent_callbacks(session_ctx, *, as_json: bool, no_stream: bool) -> None:
    """Attach subagent stream callbacks appropriate for `ragent run` output mode.

    - json / no-stream: silent — the parent's final answer is what matters,
      subagent chatter would clobber the pipe. Leave callbacks blank so
      the dispatch loop short-circuits and doesn't emit anything.
    - default streaming: write subagent deltas to stdout as chatroom
      lines (``<sub_name>: ...``), same shape as the parent's output so
      the transcript reads as a single flat conversation.

    Tool events from subagents are silenced by design (log-only), matching
    the parent's behaviour. See `_build_run_callbacks` for the rationale.
    """
    if as_json or no_stream:
        return  # SubagentCallbacks default already blank

    # Per-name flag: has the current line been opened with the header?
    text_open: dict[str, bool] = {}

    def _on_start(name: str) -> None:
        text_open[name] = False

    def _on_text_delta(name: str, delta: str) -> None:
        if not text_open.get(name):
            sys.stdout.write(f"{name}: ")
            text_open[name] = True
        sys.stdout.write(delta)
        sys.stdout.flush()

    def _on_text_end(name: str) -> None:
        if text_open.get(name):
            sys.stdout.write("\n")
            sys.stdout.flush()
            text_open[name] = False

    def _on_tool_called(name: str, _tool: str, _args: str | None) -> None:
        # Close the running text stream so any subsequent text starts on a
        # fresh line, but do not surface the call itself — logs have it.
        _on_text_end(name)

    session_ctx.callbacks.on_start = _on_start
    session_ctx.callbacks.on_text_delta = _on_text_delta
    session_ctx.callbacks.on_text_end = _on_text_end
    session_ctx.callbacks.on_tool_called = _on_tool_called
    # on_tool_output intentionally unset.


def _pick_run_approver(*, as_json: bool, no_stream: bool, yes: bool) -> Approver:
    """Choose an approver for ``ragent run`` given the output mode.

    Precedence:
    - ``--yes`` — auto-approve everything (loud footgun, opt-in only).
    - json / no-stream / non-tty stdin — auto-deny (a blocking prompt would
      deadlock a pipe or CI).
    - otherwise — interactive y/N in the terminal.
    """
    if yes:
        return static_approver(True)
    if as_json or no_stream:
        return static_approver(False)
    if not sys.stdin.isatty():
        return static_approver(False)
    return interactive_approver


# --- agents ---


@agents_app.command("list")
def agents_list_cmd() -> None:
    """List built-in agents and their tools/handoffs."""
    settings = bootstrap()
    registry = build_default_registry(default_model=settings.ragent_model)
    render_agent_list(registry.entries(), current=None)


# --- sessions ---


def _manager() -> SessionManager:
    settings = bootstrap()
    return SessionManager(db_path=settings.sessions_db_path())


@sessions_app.command("list")
def sessions_list_cmd() -> None:
    """List all persisted sessions."""
    render_session_list(_manager().list())


@sessions_app.command("show")
def sessions_show_cmd(session_id: str = typer.Argument(...)) -> None:
    """Print a session as Markdown to stdout."""
    try:
        md = _manager().export_markdown(session_id)
    except FileNotFoundError as exc:
        print_error(str(exc))
        raise typer.Exit(code=1) from exc
    console.print(md)


@sessions_app.command("delete")
def sessions_delete_cmd(session_id: str = typer.Argument(...)) -> None:
    """Delete a persisted session."""
    if _manager().delete(session_id):
        print_info(f"deleted '{session_id}'")
    else:
        print_error(f"no such session: {session_id}")
        raise typer.Exit(code=1)


@sessions_app.command("export")
def sessions_export_cmd(
    session_id: str = typer.Argument(...),
    output: Path = typer.Option(..., "--output", "-o", help="Output .md file path."),
) -> None:
    """Export a session to a Markdown file."""
    try:
        md = _manager().export_markdown(session_id)
    except FileNotFoundError as exc:
        print_error(str(exc))
        raise typer.Exit(code=1) from exc
    output.expanduser().write_text(md, encoding="utf-8")
    print_info(f"wrote {output}")


# --- version ---


@app.command("version")
def version_cmd() -> None:
    """Print ragent version."""
    from ragent import __version__

    typer.echo(f"ragent {__version__}")


# --- stats ---


@app.command("stats")
def stats_cmd() -> None:
    """Summarise ~/.ragent/ragent.log: turns, tokens, tool calls, top sessions."""
    from ragent.stats import aggregate, load_events

    settings = bootstrap()
    log_path = settings.log_path()
    events = load_events(log_path)
    stats = aggregate(events)
    render_stats(stats, log_path)


if __name__ == "__main__":
    app()

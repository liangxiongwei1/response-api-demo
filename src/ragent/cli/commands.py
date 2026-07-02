"""Slash-command dispatch for the REPL.

Design:
- `ReplState` is the single mutable object shared between REPL and commands.
- Each command receives (state, args) and returns a `CommandResult`.
- The REPL only knows about `dispatch()`; it doesn't hard-code any command.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from dataclasses import dataclass

from agents import Agent, SQLiteSession

from ragent.agents import AgentRegistry, SessionContext, build_session_context
from ragent.cli.render import (
    console,
    print_error,
    print_info,
    render_agent_list,
    render_agent_switch,
    render_session_list,
    render_tools_list,
)
from ragent.sessions import SessionManager


@dataclass
class ReplState:
    """Shared mutable state between the REPL loop and slash commands."""

    agent: Agent
    agent_name: str
    registry: AgentRegistry
    session: SQLiteSession
    session_id: str
    manager: SessionManager
    session_ctx: SessionContext | None = None
    should_exit: bool = False

    def rebuild_session_ctx(self, model: str = "") -> None:
        """Rebuild `session_ctx` from the current agent.

        Called at REPL startup and when the session boundary changes
        (`/session new`, `/session load`, `/agent use`). Also resets any
        spawned subagents that had accumulated on the previous chat instance
        (builtin subagents are preserved — they're stateless registry
        factories so re-adding them each session is free).
        """
        # Wipe any leftover spawned subagents on the previously-active agent
        # before we cut ties with its SessionContext.
        if self.session_ctx is not None:
            self.session_ctx.reset()
        self.session_ctx = build_session_context(
            self.agent,
            model=model,
            registry=self.registry,
        )


@dataclass
class CommandResult:
    """Signals back to the REPL what happened."""

    handled: bool = True  # False -> not a slash command, treat as chat
    consume_turn: bool = True  # True -> skip LLM call this iteration


Handler = Callable[[ReplState, list[str]], Awaitable[CommandResult]]

# --- Individual command handlers ---


async def _cmd_exit(state: ReplState, _args: list[str]) -> CommandResult:
    state.should_exit = True
    console.print("[dim]bye.[/dim]")
    return CommandResult()


async def _cmd_clear(state: ReplState, _args: list[str]) -> CommandResult:
    await state.session.clear_session()
    # Clearing the transcript should also drop any subagents that were spawned
    # in it, otherwise the LLM sees an empty history but keeps `ask_pro` tools
    # dangling.
    if state.session_ctx is not None:
        state.session_ctx.reset()
    print_info(f"session '{state.session_id}' cleared.")
    return CommandResult()


async def _cmd_tools(state: ReplState, _args: list[str]) -> CommandResult:
    render_tools_list(state.agent)
    return CommandResult()


async def _cmd_session(state: ReplState, args: list[str]) -> CommandResult:
    """`/session [new|list|load <id>|delete <id>|show]`"""
    sub = args[0] if args else "show"

    if sub == "show":
        print_info(f"current session: {state.session_id}")
        return CommandResult()

    if sub == "list":
        infos = state.manager.list()
        render_session_list(infos, current=state.session_id)
        return CommandResult()

    if sub == "new":
        # Close old session; opens a fresh one with a timestamp id.
        state.session.close()
        state.session_id = state.manager.new_session_id()
        state.session = state.manager.open(state.session_id)
        state.rebuild_session_ctx()
        print_info(f"started new session '{state.session_id}'")
        return CommandResult()

    if sub == "load":
        if len(args) < 2:
            print_error("usage: /session load <id>")
            return CommandResult()
        target = args[1]
        state.session.close()
        state.session_id = target
        state.session = state.manager.open(target)
        state.rebuild_session_ctx()
        print_info(f"loaded session '{target}'")
        return CommandResult()

    if sub == "delete":
        if len(args) < 2:
            print_error("usage: /session delete <id>")
            return CommandResult()
        target = args[1]
        if target == state.session_id:
            print_error("cannot delete the currently active session; /session new first.")
            return CommandResult()
        ok = state.manager.delete(target)
        if ok:
            print_info(f"deleted session '{target}'")
        else:
            print_error(f"no such session: {target}")
        return CommandResult()

    print_error(f"unknown /session subcommand: {sub}")
    return CommandResult()


async def _cmd_agent(state: ReplState, args: list[str]) -> CommandResult:
    """`/agent [show|list|use <name>]`

    Switches the active agent driving the REPL. Session history is preserved
    across switches; the new agent will see the same conversation transcript.
    """
    sub = args[0] if args else "show"

    if sub == "show":
        print_info(f"active agent: {state.agent_name}")
        return CommandResult()

    if sub == "list":
        render_agent_list(state.registry.entries(), current=state.agent_name)
        return CommandResult()

    if sub == "use":
        if len(args) < 2:
            print_error("usage: /agent use <name>")
            return CommandResult()
        target = args[1]
        if not state.registry.has(target):
            print_error(f"unknown agent: {target}. Try /agent list.")
            return CommandResult()
        if target == state.agent_name:
            print_info(f"already on '{target}'.")
            return CommandResult()
        render_agent_switch(state.agent_name, target, reason="switch")
        state.agent = state.registry.get(target)
        state.agent_name = target
        state.rebuild_session_ctx()
        return CommandResult()

    print_error(f"unknown /agent subcommand: {sub}")
    return CommandResult()


async def _cmd_help(_state: ReplState, _args: list[str]) -> CommandResult:
    console.print(
        "[bold]slash commands[/bold]\n"
        "  /help                       show this help\n"
        "  /exit  /quit                leave the REPL\n"
        "  /clear                      clear current session history\n"
        "  /tools                      list tools on the current agent\n"
        "  /agent show                 show current agent\n"
        "  /agent list                 list available agents\n"
        "  /agent use <name>           switch to another agent\n"
        "  /session show               show current session id\n"
        "  /session list               list persisted sessions\n"
        "  /session new                start a new session\n"
        "  /session load <id>          switch to an existing session\n"
        "  /session delete <id>        delete a persisted session"
    )
    return CommandResult()


_COMMANDS: dict[str, Handler] = {
    "/exit": _cmd_exit,
    "/quit": _cmd_exit,
    "/clear": _cmd_clear,
    "/tools": _cmd_tools,
    "/agent": _cmd_agent,
    "/session": _cmd_session,
    "/help": _cmd_help,
    "/?": _cmd_help,
}


async def dispatch(state: ReplState, line: str) -> CommandResult:
    """Route a raw input line to a slash-command handler.

    Returns `handled=False` when `line` doesn't start with '/', signalling the
    caller to treat it as a normal chat turn.
    """
    if not line.startswith("/"):
        return CommandResult(handled=False, consume_turn=False)

    parts = line.split()
    name, args = parts[0], parts[1:]
    handler = _COMMANDS.get(name)
    if handler is None:
        print_error(f"unknown command: {name}. Try /help.")
        return CommandResult()
    return await handler(state, args)

"""Rich-based renderers for CLI output.

Chat-surface style
------------------
The interactive REPL renders the conversation as a flat chatroom log:

    you: 你好
    chat: 你好, 请问有什么可以帮你的?
    pro: 内卷加剧,躺平是理性抵抗。
    con: 躺平是对社会责任的逃避。

Every speaker (user, main agent, each subagent) gets a stable coloured
``name:`` prefix and prints inline; there is no Rich ``Panel`` or ``Live``
frame around chat messages. This keeps subagent output at the same
visual level as the main agent (chatroom feel) and avoids the parent's
Live panel fighting subagent prints for the terminal.

Non-chat surfaces (banner, tables, approval prompts, errors) still use
Rich panels/tables — they're commands / meta-info, not "speech".
"""

from __future__ import annotations

import json
from collections.abc import Iterable

from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

console = Console()


# --- Banners & status ---


def print_banner(model: str, base_url: str | None, api_mode: str, session_id: str) -> None:
    """Print startup banner with runtime info."""
    endpoint = base_url or "https://api.openai.com/v1 (direct)"
    body = Text.assemble(
        ("model     ", "dim"),
        (f"{model}\n", "cyan"),
        ("endpoint  ", "dim"),
        (f"{endpoint}\n", "cyan"),
        ("api_mode  ", "dim"),
        (f"{api_mode}\n", "cyan"),
        ("session   ", "dim"),
        (f"{session_id}", "cyan"),
    )
    console.print(Panel(body, title="[bold green]ragent[/]", border_style="green", expand=False))
    console.print("[dim]Type your message. /help for commands. Ctrl+D or /exit to quit.[/]\n")


# --- Speakers (chat surface) ---


# Stable colour palette for named speakers. `you` and `chat` get fixed
# picks so the primary two participants read consistently across turns;
# other agents (handoff targets, subagents) hash into the pool.
_SPEAKER_COLOR_POOL = ["magenta", "blue", "cyan", "yellow", "green", "red"]
_SPEAKER_FIXED_COLORS = {
    "you": "bright_white",
    "chat": "cyan",
}


def _color_for_speaker(name: str) -> str:
    fixed = _SPEAKER_FIXED_COLORS.get(name)
    if fixed is not None:
        return fixed
    return _SPEAKER_COLOR_POOL[hash(name) % len(_SPEAKER_COLOR_POOL)]


def _print_speaker_header(name: str) -> None:
    """Print the ``name:`` prefix for a new speech block, no trailing newline."""
    color = _color_for_speaker(name)
    console.print(f"[bold {color}]{name}:[/]", end=" ", highlight=False)


def render_user_input(text: str) -> None:
    """Echo the user's input as a chat entry ``you: ...``.

    prompt_toolkit already showed a ``you: `` prompt to accept input, so
    this is only used when we want to re-emit the user's message (e.g. in
    tests or a future ``/replay``). Not called on the normal REPL path.
    """
    _print_speaker_header("you")
    console.print(text, highlight=False)


class StreamingAssistantRenderer:
    """Render the active agent's streaming output as ``name: ...`` chat lines.

    Behaviour:
    - Opens a new line with ``name: `` on the first delta, then streams
      raw tokens to stdout. No Markdown reparse: chatroom style is
      inherently line-oriented and Markdown blocks (headers, lists) still
      display readably as plain text.
    - Terminates the line with a newline on exit / ``__exit__``.
    - The speaker name is fixed for the lifetime of one renderer instance;
      handoffs create a new renderer with the new agent's name.

    Compared to the previous Panel + Live implementation: no frame, no
    truncation of the assistant's markdown to a bordered box; the chat
    surface stays flat and mixes cleanly with subagent lines.
    """

    def __init__(self, speaker: str = "assistant") -> None:
        self._speaker = speaker
        self._open = False

    def __enter__(self) -> StreamingAssistantRenderer:
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        # Close the current line if any streaming happened.
        if self._open:
            console.print()  # newline
            self._open = False

    def feed(self, delta: str) -> None:
        if not delta:
            return
        if not self._open:
            _print_speaker_header(self._speaker)
            self._open = True
        # Raw stream: no markup interpretation on the model's output so
        # incidental ``[foo]`` in the reply isn't eaten by Rich.
        console.print(delta, end="", markup=False, highlight=False, soft_wrap=True)


# --- Tool call panels ---


def render_tool_call(tool_name: str, arguments: str | dict | None) -> None:
    """Render a tool invocation with its arguments."""
    args_repr = _format_arguments(arguments)
    body = Text.assemble(
        ("args\n", "dim"),
        (args_repr, "yellow"),
    )
    console.print(
        Panel(
            body,
            title=f"[bold yellow]tool → {tool_name}[/]",
            border_style="yellow",
            expand=False,
        )
    )


def render_tool_result(tool_name: str, output: str) -> None:
    """Render a tool's return value."""
    # Truncate very long outputs so the panel stays readable.
    display = output if len(output) <= 800 else output[:800] + f"\n[...+{len(output) - 800} chars]"
    console.print(
        Panel(
            Text(display, style="green"),
            title=f"[bold green]tool ← {tool_name}[/]",
            border_style="green",
            expand=False,
        )
    )


# --- Subagent streaming ---


class SubagentStreamPrinter:
    """Render streaming events from spawned subagents as chatroom lines.

    Each subagent gets a stable ``name: `` header (same colour palette as
    the main agent) and streams inline text at the SAME visual level as
    the main agent — no indent, no badge frame, no border. This matches
    the "chatroom" surface: every participant reads as one line per
    contribution.

    State is per subagent name:
    ``_text_open[name]`` tracks whether we're mid-text-block. Tool events
    are silent (see :mod:`ragent.cli.repl` — the REPL only forwards them
    so a Live frame can be closed, not to render anything). We keep the
    ``on_tool_called`` / ``on_tool_output`` hooks so callers relying on
    the full :class:`SubagentCallbacks` contract still compile; they
    just close the text stream and return.
    """

    def __init__(self) -> None:
        self._text_open: dict[str, bool] = {}

    def on_start(self, name: str) -> None:
        # New invocation. Nothing to print yet: we wait for the first
        # delta so the header lines up with actual output.
        self._text_open[name] = False

    def on_text_delta(self, name: str, delta: str) -> None:
        if not delta:
            return
        if not self._text_open.get(name):
            _print_speaker_header(name)
            self._text_open[name] = True
        console.print(delta, end="", markup=False, highlight=False, soft_wrap=True)

    def on_text_end(self, name: str) -> None:
        if self._text_open.get(name):
            console.print()  # newline closes the chat line
            self._text_open[name] = False

    def on_tool_called(self, name: str, _tool_name: str, _arguments: str | None) -> None:
        # No panel; just make sure any streaming text is closed so the
        # next block starts cleanly.
        self.on_text_end(name)

    def on_tool_output(self, name: str, _tool_name: str, _output: str) -> None:
        # Same: silence on the chat surface, log has the full output.
        self.on_text_end(name)


def _format_arguments(arguments: str | dict | None) -> str:
    if arguments is None:
        return "(none)"
    if isinstance(arguments, dict):
        return json.dumps(arguments, ensure_ascii=False, indent=2)
    # `arguments` from the SDK is typically a JSON string; try to prettify.
    try:
        parsed = json.loads(arguments)
    except (TypeError, ValueError):
        return str(arguments)
    return json.dumps(parsed, ensure_ascii=False, indent=2)


# --- List renderers used by slash commands ---


def render_tools_list(agent) -> None:
    """Render `agent.tools` as a small table."""
    tools = getattr(agent, "tools", None) or []
    if not tools:
        console.print("[dim](no tools registered on current agent)[/dim]")
        return
    table = Table(title=f"tools on '{agent.name}'", show_lines=False)
    table.add_column("name", style="cyan", no_wrap=True)
    table.add_column("description", style="white")
    for tool in tools:
        name = getattr(tool, "name", type(tool).__name__)
        desc = getattr(tool, "description", "") or ""
        # Trim to a single line.
        desc = desc.strip().splitlines()[0] if desc else ""
        table.add_row(name, desc)
    console.print(table)


def render_agent_list(entries: Iterable, current: str | None = None) -> None:
    """Render agents registered in the AgentRegistry."""
    entries = list(entries)
    if not entries:
        console.print("[dim](no agents registered)[/dim]")
        return
    table = Table(title="agents", show_lines=False)
    table.add_column("name", style="cyan", no_wrap=True)
    table.add_column("description", style="white")
    for entry in entries:
        marker = "* " if entry.name == current else "  "
        table.add_row(f"{marker}{entry.name}", entry.description)
    console.print(table)


def render_agent_switch(from_name: str, to_name: str, reason: str = "handoff") -> None:
    """Announce an in-run agent change (handoff or explicit /agent switch)."""
    console.print(f"[magenta]↪ {reason}: [bold]{from_name}[/] → [bold]{to_name}[/][/magenta]")


def render_session_list(infos: Iterable, current: str | None = None) -> None:
    """Render session listing produced by SessionManager.list()."""
    infos = list(infos)
    if not infos:
        console.print("[dim](no persisted sessions yet)[/dim]")
        return
    table = Table(title="sessions", show_lines=False)
    table.add_column("id", style="cyan", no_wrap=True)
    table.add_column("messages", justify="right", style="white")
    table.add_column("updated_at", style="white")
    for info in infos:
        marker = "* " if info.session_id == current else "  "
        table.add_row(f"{marker}{info.session_id}", str(info.message_count), info.updated_at)
    console.print(table)


# --- Approval prompts (M6) ---


def render_approval_prompt(tool_name: str, args_repr: str | None) -> None:
    """Show what a tool wants to do so the user can decide y/N.

    Kept visually distinct (bright yellow, bold title) so a burst of tool
    panels can't disguise an approval request as an ordinary call.
    """
    args_display = _format_arguments(args_repr) if args_repr else "(none)"
    body = Text.assemble(
        ("tool wants to run — approval required\n", "bold yellow"),
        ("args\n", "dim"),
        (args_display, "yellow"),
    )
    console.print(
        Panel(
            body,
            title=f"[bold yellow]APPROVE? → {tool_name}[/]",
            border_style="bright_yellow",
            expand=False,
        )
    )


def render_approval_decision(tool_name: str, granted: bool) -> None:
    """Print a one-line confirmation after the user answers."""
    verb, style = ("approved", "green") if granted else ("denied", "red")
    console.print(f"[{style}]  \u21b3 {tool_name} {verb}.[/{style}]")


# --- Stats ---


def render_stats(stats, log_path, top_sessions: int = 5) -> None:
    """Render an aggregated `Stats` snapshot as a set of Rich tables.

    `stats` is a `ragent.stats.Stats`; kept untyped here so this module does
    not import from `ragent.stats` (avoids a cycle if stats ever needs to
    render itself).
    """
    if stats.turns == 0:
        console.print(f"[dim](no `turn.done` events found in {log_path})[/dim]")
        return

    overview = Table(title=f"ragent stats — {log_path}", show_header=False, show_lines=False)
    overview.add_column("field", style="dim", no_wrap=True)
    overview.add_column("value", style="cyan")
    overview.add_row("turns", str(stats.turns))
    overview.add_row("sessions", str(len(stats.sessions_seen)))
    overview.add_row("tool_calls", str(stats.tool_calls))
    overview.add_row("handoffs", str(stats.handoffs))
    overview.add_row("compactions", str(stats.compactions))
    overview.add_row("input_tokens", f"{stats.total_input_tokens:,}")
    overview.add_row("output_tokens", f"{stats.total_output_tokens:,}")
    overview.add_row("total_tokens", f"{stats.total_tokens:,}")
    overview.add_row("avg duration", f"{stats.avg_duration_ms:.0f} ms")
    overview.add_row("median duration", f"{stats.median_duration_ms} ms")
    console.print(overview)

    if stats.by_agent:
        agents_tbl = Table(title="turns by agent", show_lines=False)
        agents_tbl.add_column("agent", style="cyan", no_wrap=True)
        agents_tbl.add_column("turns", justify="right", style="white")
        for name, count in stats.by_agent.most_common():
            agents_tbl.add_row(name, str(count))
        console.print(agents_tbl)

    if stats.by_session:
        sess_tbl = Table(title=f"top {top_sessions} sessions", show_lines=False)
        sess_tbl.add_column("session_id", style="cyan", no_wrap=True)
        sess_tbl.add_column("turns", justify="right", style="white")
        for sid, count in stats.by_session.most_common(top_sessions):
            sess_tbl.add_row(sid, str(count))
        console.print(sess_tbl)


# --- Simple helpers ---


def print_error(message: str) -> None:
    console.print(Panel(f"[red]{message}[/red]", title="error", border_style="red"))


def print_info(message: str) -> None:
    console.print(f"[dim]{message}[/dim]")

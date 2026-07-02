# ragent

A CLI agent built on **OpenAI Responses API** and the **openai-agents SDK**.
Works against OpenAI directly or via a **LiteLLM gateway** (v1.63.8+ recommended).

## Status

| Milestone | Content | Status |
|---|---|---|
| **M1** | pyproject / config / minimal REPL / single-agent streaming | ✅ |
| **M2** | Custom tools / `SQLiteSession` / slash commands / Rich UI | ✅ |
| **M3** | Multi-agent handoff / MCP loader / structured output | ✅ |
| **M4** | Structured logging / error handling / pytest / ruff / docs | ✅ |
| **M5** | Non-interactive `ragent run` / `ragent agents list` / usage tokens | ✅ |
| **M6** | `shell` tool with allowlist + approval hook (chat/coder) | ✅ |
| **M8** | Session history compaction (auto-summarize at threshold) | ✅ |
| **M9-2** | `ragent stats` — turns / tokens / duration / by-agent / top sessions | ✅ |
| **M10** | Dynamic subagents — `spawn_subagent` / `list_subagents` / `agent(name, prompt)` | ✅ |

See `TECHNICAL_DESIGN.md` for architecture details.

## Quick start

Requires Python 3.10+.

```bash
# 1. Install (editable)
pip install -e .
# or:  uv pip install -e .

# 2. Configure
cp .env.example .env
$EDITOR .env   # set OPENAI_API_KEY (and OPENAI_BASE_URL if using LiteLLM)

# 3. Chat
ragent chat
```

By default, `ragent chat` resumes your most recent session. Use `-n` for a fresh
one, or `-r <id>` to pick a specific session.

## CLI

```bash
ragent chat [OPTIONS]                # interactive REPL
ragent run "task" [OPTIONS]          # one-shot, non-interactive
ragent agents list                   # list built-in agents
ragent sessions list                 # list persisted sessions
ragent sessions show <id>            # print a session as Markdown
ragent sessions export <id> -o out.md
ragent sessions delete <id>
ragent stats                         # summarise ~/.ragent/ragent.log
ragent version
```

`ragent chat` options:

| Option | Default | Meaning |
|---|---|---|
| `--model, -m` | `RAGENT_MODEL` | Override model for this run. |
| `--agent, -a` | `chat` | Which agent starts the conversation. One of `chat`, `triage`, `researcher`, `coder`, `summarizer`. |
| `--no-tools` | — | Start `chat` without built-in local tools. |
| `--resume, -r <id>` | — | Resume a specific session. |
| `--new, -n` | — | Start a fresh session instead of auto-resuming. |
| `--mcp-config <path>` | `~/.ragent/mcp.toml` | Load MCP servers from this TOML file. |
| `--no-mcp` | — | Skip loading MCP servers even if the config exists. |

`ragent run` options (any option above marked with `[chat]` behaves the same):

| Option | Default | Meaning |
|---|---|---|
| `TASK` (arg) | — | Prompt to send. If omitted and stdin is a pipe, reads stdin. |
| `--model, -m`, `--agent, -a`, `--no-tools`, `--mcp-config`, `--no-mcp` | [chat] | Same as chat. |
| `--session, -s <id>` | — | Persist to a session id (creates on first use). |
| `--resume, -r <id>` | — | Persist to an existing session id. Fails if missing. |
| `--json` | — | Emit `{final, agent, session_id, persisted, tool_calls, handoffs, duration_ms, tokens, tool_call_log, approvals_granted, approvals_denied, compaction}` on stdout. |
| `--no-stream` | — | Print only the final answer to stdout (no incremental tokens). |
| `--yes, -y` | — | Auto-approve every tool call that would otherwise need approval. Dangerous — script/CI only. |

Default session mode for `run` is **in-memory** (not persisted, invisible to
`sessions list`). Exit codes: `0` success, `1` bad usage / MCP / config,
`2` gateway unreachable / API error.

### Shell tool & approval (M6)

The `chat` and `coder` agents can invoke a `shell` tool for local
commands. Behaviour:

- **Allowlisted** commands (`ls`, `cat`, `pwd`, `grep`, `rg`, `python`,
  `pytest`, `git` is **not** on the list, etc.) run immediately.
- **Anything else** — including `git`, `rm`, `curl`, `sed -i`, unknown
  binaries — pauses the turn and asks the user in the REPL. In
  `ragent run`, the default is **auto-deny** unless you pass `--yes`
  (or run interactively — TTY-attached streaming mode prompts).
- `cd` / `pushd` / `popd` are rejected outright; each shell call is a
  fresh subprocess, so state changes wouldn't survive anyway.
- The working directory is fixed to wherever ragent was launched,
  timeout defaults to 30s, stdout/stderr each capped at 4 KiB.
- Every decision is logged (`shell.approved` / `shell.denied` events);
  `ragent stats` will surface these in a future revision.

Piping / scripting examples:

```bash
# One-shot streaming, no session:
ragent run "explain SSE in one sentence" --no-mcp

# Machine-readable payload, feed downstream:
ragent run "reply just: ok" --json --no-mcp | jq .tokens

# Read from stdin, resume a persisted session:
cat prompt.txt | ragent run --resume s-20260702-... --no-stream
```

## Chat surface

The REPL renders the conversation as a flat chatroom log — every speaker
(you, the active agent, each subagent) gets a stable coloured `name:`
prefix and streams inline on its own line:

```
you: 我们来办一场辩论会,题目躺平是当代年轻人合理的选择。
chat: 好, 我先分派给正反双方。
pro: 内卷加剧,资源分配不均,躺平是理性抵抗。
con: 躺平是对社会责任的逃避,削弱社会创新力。
judge: 双方各有侧重, 应在个体选择与社会责任之间寻求平衡。
chat: 正方主张理性抵抗, 反方强调集体责任, 裁判倾向调和。
```

There are no Rich panels or borders around chat lines. Tool calls happen
silently (logged, not rendered — see [Observability](#observability)),
so the transcript reads like an IRC log rather than a dashboard.

## Slash commands (inside REPL)

```
/help                       show help
/exit  /quit                leave the REPL (Ctrl+D works too)
/clear                      clear current session history
/tools                      list tools on the active agent
/agent show                 show active agent
/agent list                 list registered agents
/agent use <name>           switch active agent (session is preserved)
/session show               show current session id
/session list               list persisted sessions
/session new                start a new session
/session load <id>          switch to an existing session
/session delete <id>        delete a persisted session
```

## Agents

| Name | Purpose | Handoffs | Tools |
|---|---|---|---|
| `chat` | General assistant (default) | — | all built-ins **+ subagent tools** (`spawn_subagent`, `list_subagents`, `agent`) |
| `triage` | Router that dispatches to a specialist | `researcher`, `coder` | — |
| `researcher` | Fact-finding & note-taking | — | `now`, `read_text_file`, `save_note` |
| `coder` | Programming & debugging | — | `list_directory`, `read_text_file`, `save_note` |
| `summarizer` | Free-form text → structured JSON summary | — | — |

Handoff is triggered automatically by the LLM: ask triage a coding question and
it calls `transfer_to_coder` under the hood.

### Dynamic subagents (M10)

Only the `chat` agent gets the subagent toolset. It can create named
personae mid-session and dispatch prompts to them without a full handoff:

- `spawn_subagent(name, role, instructions, tool_names=None)` — create a
  new subagent. `name` is ASCII alnum/underscore, ≤32 chars, unique per
  session. `tool_names` must be a subset of the parent's local tool
  catalog (unknown names are rejected).
- `list_subagents()` — enumerate every addressable subagent, tagged
  `[builtin]` (auto-registered from `researcher` / `coder`) or
  `[spawned]` (created this session).
- `agent(name, prompt)` — dispatch. **Single dispatch tool**; the LLM
  picks *which* subagent via the `name` argument (mirrors Claude Code
  and Codex). Streams the subagent's tokens live to the REPL as a
  chatroom line prefixed by `<name>:` (same visual level as the main
  agent's own reply), each speaker in a stable colour.

Subagents live as long as the REPL session or one-shot `ragent run`
process. Switching sessions (`/session new`, `/session load`) drops
**spawned** subagents but preserves the **builtin** ones — `researcher`
/ `coder` are always dispatchable without a preliminary spawn. Cap is
16 subagents per session to bound blast radius.

Under the hood the parent runs a single agent loop that treats
subagents as tools; the SDK's default `max_turns=10` is not enough
once a debate or multi-role task kicks in, so `ragent` bumps the
default to 50 (override via `RAGENT_MAX_TURNS`).

## Configuration

All settings via environment variables or `.env`:

| Variable | Default | Description |
|---|---|---|
| `OPENAI_API_KEY` | — | **Required.** Key for OpenAI or your LiteLLM gateway. |
| `OPENAI_BASE_URL` | *(empty)* | Point to LiteLLM (e.g. `https://litellm.example.com/v1`). Leave empty for direct OpenAI. |
| `OPENAI_API_MODE` | `responses` | `responses` for Responses API; `chat_completions` for legacy gateways. |
| `RAGENT_MODEL` | `gpt-4o` | Default model name. Must match a model exposed by your endpoint / LiteLLM `model_list`. |
| `RAGENT_EXTRA_HEADERS` | *(empty)* | Extra HTTP headers as `Key1: Value1, Key2: Value2`. |
| `RAGENT_TRACING` | `disabled` | `disabled` / `openai` / `logfire`. |
| `RAGENT_HOME` | `~/.ragent` | Directory for sessions DB, notes, logs, MCP config. |
| `RAGENT_LOG_LEVEL` | `INFO` | `DEBUG` / `INFO` / `WARNING` / `ERROR`. |
| `RAGENT_LOG_CONSOLE` | *(unset)* | `=1` mirrors logs to stderr. Off by default so REPL stays clean. |
| `RAGENT_WIRE_LOG` | *(unset)* | `=1` dumps every request/response to `~/.ragent/wire.log` for gateway debugging. |
| `RAGENT_MAX_TURNS` | `50` | Max turns per `Runner.run_streamed` call. Bumped over the SDK default of 10 so subagent chains (spawn → dispatch × N → synthesise) don't hit `MaxTurnsExceeded`. Ignored if non-positive / non-integer. |

### Private LiteLLM gateway example

```env
OPENAI_API_KEY=sk-xxx
OPENAI_BASE_URL=http://litellm.internal.corp/v1
OPENAI_API_MODE=responses
RAGENT_MODEL=ittmp-Qwen3-VL-32B-Instruct
RAGENT_EXTRA_HEADERS=AIGC-USER: ITTMP_ACCOUNT_EDP
```

### Compatibility shims

Some private LiteLLM deployments have quirks on the Responses API path:

- `usage` block returned with Chat Completions naming (`prompt_tokens` /
  `completion_tokens`)
- Assistant history items with array-shaped `content` broken by the bridge
- Qwen models emit `<tool_call>{...}</tool_call>` as plain text instead of
  structured `function_call` items

`ragent` installs a transparent httpx transport wrapper that normalizes all
three cases on the fly. No configuration needed. Turn on `RAGENT_WIRE_LOG=1`
to inspect exactly what the SDK sends and receives.

## MCP servers

Optional. Drop a `~/.ragent/mcp.toml` and every agent gets those tools.

```toml
# ~/.ragent/mcp.toml
[[servers]]
name = "filesystem"
command = "npx"
args = ["-y", "@modelcontextprotocol/server-filesystem", "/tmp/sandbox"]

# optional per-server fields:
# env = { NODE_OPTIONS = "--max-old-space-size=512" }
# cwd = "/tmp"
# enabled = false                # skip loading this one
# cache_tools = true             # cache the tool list per SDK
# connect_timeout_seconds = 60   # bump if the first npx download is slow
```

Only stdio transport is supported for now. See `mcp.toml.example` for a
minimal starter file.

## Observability

Every run writes structured JSON lines to `~/.ragent/ragent.log`:

```json
{"event":"turn.start","level":"info","session_id":"s-20260702-...","agent":"chat","input_chars":42,"ts":"..."}
{"event":"tool.called","tool":"now",...}
{"event":"tool.output","tool":"now","output_chars":25,...}
{"event":"turn.done","duration_ms":812,"tool_calls":1,"handoffs":0,"input_tokens":710,"output_tokens":18,"total_tokens":728,...}
```

`turn.done` carries usage tokens whenever the gateway reports them (Responses
API `usage` block). If the gateway is silent, the token fields are `null` —
everything else stays populated.

Filter with `jq` or `grep`. Everything is dumped to file, not stderr, so the
REPL rendering stays clean. Set `RAGENT_LOG_CONSOLE=1` to also mirror to stderr.

**Tool call visibility.** Neither the `chat` REPL nor `ragent run`'s default
streaming mode render tool call / output panels on the console — they cluttered
the conversation surface. Every invocation is captured as `tool.called` /
`tool.output` events in `~/.ragent/ragent.log`, aggregated by `ragent stats`,
and also embedded verbatim in the `--json` payload's `tool_call_log`. Tail
the log file for a live view:

```bash
tail -f ~/.ragent/ragent.log | jq -c 'select(.event | startswith("tool."))'
```

## Project layout

```
src/ragent/
├── config/          # settings + SDK bootstrap + httpx compat shim
├── agents/          # chat / triage / researcher / coder / summarizer + registry + subagents (M10)
├── tools/           # built-in local tools (now, save_note, read_text_file, list_directory)
├── mcp/             # MCP TOML loader + async bundle lifecycle
├── sessions/        # SQLiteSession-backed persistence + list/export/delete
├── cli/             # Typer entry, REPL, slash commands, Rich renderer, shared turn runner
├── logging.py       # structlog config
└── errors.py        # RagentError hierarchy (Config/Gateway/MCP/Session)
tests/               # pytest suites (mocked, no real gateway calls)
examples/            # smoke_*.py scripts that DO hit the gateway
```

## Development

```bash
# Install with dev deps
pip install -e . && pip install pytest pytest-asyncio pytest-mock ruff structlog

# Tests (no network)
pytest

# Lint / format
ruff check src/ tests/ examples/
ruff format src/ tests/ examples/

# Real-gateway smokes (require valid .env)
python examples/smoke_multiturn_tools.py
python examples/smoke_triage.py
python examples/smoke_summarizer.py
python examples/smoke_mcp.py           # needs `npx` on PATH
python examples/smoke_debate.py        # M10 dynamic subagents (pro/con/judge)
```

## Troubleshooting

**`OPENAI_API_KEY is not set`** — copy `.env.example` to `.env` and fill it in.

**Gateway returns 4xx / times out** — enable `RAGENT_WIRE_LOG=1` and inspect
`~/.ragent/wire.log`. The compat shim only rewrites known problems; anything
else is passed through unchanged.

**MCP server times out on first launch** — bump `connect_timeout_seconds` in
`mcp.toml`. `npx -y` needs to download the package on the first run and 5s
(the SDK default) is often not enough.

**REPL shows nothing / hangs after "you »"** — check `~/.ragent/ragent.log`
for the last `turn.start` event; if there's no `turn.done`, the gateway hasn't
responded yet.

**Structured summarizer output failed to parse** — the private LiteLLM
gateway strips `text.format.type=json_schema` from Responses requests, so we
use prompt-driven JSON instead. `parse_summary` tolerates code fences and
surrounding prose, but if the model wanders too far it will raise. Retry, or
tighten the instructions in `agents/summarizer.py`.

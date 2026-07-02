# 基于 OpenAI Responses API 的 Agent 技术方案

> 版本：v1.2
> 更新时间：2026-07-02
> 目标：设计并实现一个基于 OpenAI Responses API 的 Python CLI Agent 产品，底层复用 `openai-agents` SDK，可对接 OpenAI 官方或 LiteLLM 网关。
>
> v1.2 修订：新增 M10 动态 subagent 机制（`spawn_subagent` / `list_subagents` / `agent(name, prompt)` 单一 dispatch），参考 Claude Code / Codex 设计；引入 `RAGENT_MAX_TURNS`（默认 50，覆盖 SDK 的 10）。
>
> v1.1 修订：修正 LiteLLM 对 Responses API 的支持描述 —— **LiteLLM 自 v1.63.8 起已原生支持 `/v1/responses`**，覆盖 OpenAI/Azure/Anthropic/Bedrock/Vertex/Gemini 等全部主流 provider，并对不支持 Responses 协议的后端自动 bridge 到 `/chat/completions`。

---

## 1. 背景与目标

### 1.1 背景

OpenAI 在 2025 年推出了 Responses API（`/v1/responses`），相比传统 Chat Completions 提供了：

- 服务端状态管理（`previous_response_id`）
- 内置托管工具（web_search / file_search / code_interpreter / 远程 MCP）
- 原生结构化输出与推理模型 token 复用
- 单次请求内的多步规划与工具调用

但 Responses API **本身不是 Agent**，它只是"更适合做 Agent 的 LLM 接口"。核心的 Agent Loop、本地工具执行、多 Agent 协作、会话持久化仍需应用层实现。

### 1.2 目标

构建一个：

- **面向 CLI 使用者**的交互式 Agent 产品
- **底层基于 `openai-agents` SDK**，避免重复造轮子
- **可接入 OpenAI 官方 API 或 LiteLLM 网关**（LiteLLM ≥ 1.63.8 已原生支持 Responses API）
- **模块化、可扩展**，方便二次开发业务 Agent 与工具

### 1.3 非目标

- 不重新实现 Agent 框架（Loop / State / Tracing 全部委托 SDK）
- 不做 Web UI，只做 CLI
- 不做多语言支持，仅 Python 3.10+

---

## 2. 关键决策与理由

### 2.1 为什么不直接调 Responses API 自己写 Loop

Responses API 只解决了协议层与内置工具托管，**没有解决**：

- 本地 Function Tool 必须客户端执行（发请求 → 收 `function_call` → 本地跑 → 回传结果）
- 应用层控制：人工审批、超时/预算、并发调度、失败重试
- 多 Agent 编排（Handoff）
- 会话持久化、多用户隔离、审计日志

这些"骨架"逻辑**必然由应用层承担**，因此需要一个 Agent 框架。

### 2.2 为什么用 `openai-agents` SDK 而不是自研

| 维度 | 自研 | openai-agents SDK |
|---|---|---|
| 开发周期 | 2–4 周 | 3–4 天 |
| 代码量 | 800–1500 行 | 200–400 行 |
| Bug 风险 | 高（SSE / 并发 / 状态链易踩坑） | 低（官方维护） |
| API 演进 | 自己跟 | SDK 自动跟进 |
| Tracing | 自己接 | 内置 |
| Handoff / MCP / Session | 自己实现 | 一等公民 |

**结论**：除非明确需要深度定制或不能引入依赖，SDK 是更理性的选择。我们的价值应体现在 **CLI 体验、业务 Agent 设计、工具生态**，而非 Agent 框架本身。

### 2.3 LiteLLM 对 Responses API 的支持现状

**LiteLLM 从 v1.63.8 起已原生支持 `/v1/responses` 端点**，无需降级到 Chat Completions。要点：

- **覆盖 provider**：OpenAI / Azure / Azure AI / Anthropic / AWS Bedrock / Vertex AI / Google AI Studio (Gemini) 等全部主流后端
- **自动桥接**：对于原生不支持 Responses 协议的后端（如 Anthropic、Gemini、Bedrock），LiteLLM 在网关内部自动把请求 bridge 到 `/chat/completions`，**对客户端完全透明**
- **完整能力**：Streaming、Multi-turn（`previous_response_id`）、Response 的 GET/DELETE/CANCEL、Session 路由亲和性、WebSocket 模式、Cost Tracking、Guardrails
- **参数支持**：OpenAI/Azure 完整支持所有 Responses 参数；其他 provider 支持通用参数子集

因此本方案默认走 **Responses API 模式**，同时兼容以下两种极端情况：

1. **旧版 LiteLLM (< 1.63.8) 或自研网关只暴露 `/v1/chat/completions`**：通过 `set_default_openai_api("chat_completions")` 一键降级，SDK 层的 Loop / Handoff / Session / 结构化输出全部保留
2. **LiteLLM 后端本身不支持某些 Responses 特有能力**：在网关层由 LiteLLM 处理协议差异，客户端无感

> **结论**：使用者在应用层几乎不需要为"接 OpenAI 还是接 LiteLLM"做代码差异化，只需切换 `base_url` 和 `api_key`。

---

## 3. 系统架构

### 3.1 分层视图

```
┌──────────────────────────────────────────────────┐
│  CLI Layer  (Typer + Rich + prompt_toolkit)      │
│  · REPL 交互模式                                 │
│  · 斜杠命令 (/agent, /session, /tools)           │
│  · Rich 渲染 (Markdown / 代码 / 工具面板)        │
└─────────────────────┬────────────────────────────┘
                      │
┌─────────────────────▼────────────────────────────┐
│  App Layer  (本项目核心代码)                     │
│  ├─ agents/     业务 Agent 定义                  │
│  ├─ tools/     Function Tools                    │
│  ├─ sessions/  会话管理封装                      │
│  ├─ mcp/       MCP 服务器配置加载                │
│  └─ config/    模型 / 密钥 / 预设                │
└─────────────────────┬────────────────────────────┘
                      │
┌─────────────────────▼────────────────────────────┐
│  openai-agents SDK                               │
│  Agent / Runner / Handoffs / Tracing / MCP       │
└─────────────────────┬────────────────────────────┘
                      │
┌─────────────────────▼────────────────────────────┐
│  Model Provider                                  │
│  · OpenAI Responses API (直连)                   │
│  · LiteLLM Gateway (v1.63.8+ 原生 /responses,    │
│    对不支持后端自动 bridge 到 /chat/completions) │
└──────────────────────────────────────────────────┘
```

### 3.2 请求流转

以"用户询问天气"为例，端到端流程：

```
User "杭州天气?"
      │
      ▼
CLI REPL → 组装 Runner.run_streamed(agent, input, session=...)
      │
      ▼
SDK Runner 内部 Loop:
  ① 调 model.stream_response()  ── HTTP → LiteLLM / OpenAI
  ② SSE 事件流 → text.delta / tool_call / completed
  ③ 若 function_call → 本地执行 tool → 拼 tool_output
  ④ 回到 ①，直到 response.completed
      │
      ▼
Rich Renderer 实时渲染流式输出、工具面板、Token 计数
      │
      ▼
Session 自动持久化到 SQLite
```

---

## 4. 模块设计

### 4.1 `agents/` — 业务 Agent 定义

每个 Agent 是一份"人设 + 工具集 + 可切换目标"的静态声明：

```python
# src/ragent/agents/researcher.py
from agents import Agent
from ragent.tools.custom import save_note, web_search

researcher = Agent(
    name="researcher",
    instructions="你是资料研究员，负责搜索与整理信息。",
    model="gpt-4o",
    tools=[web_search, save_note],
)
```

预置 Agent：

| Agent | 定位 | 关键工具 |
|---|---|---|
| `chat` | 默认对话 | 全部本地工具 + subagent 工具集（`spawn_subagent` / `list_subagents` / `agent`） |
| `researcher` | 联网研究 | web_search / save_note |
| `coder` | 编码辅助 | shell (审批) / read_file / write_file |
| `triage` | 分诊路由 | handoffs=[researcher, coder] |

Subagent 模式（详见 §9.3）：`chat` 是唯一能动态孵化命名 subagent 的入口，`researcher` / `coder` 会被自动预注册为 builtin subagent，可直接 `agent(name="researcher", prompt=...)` 分派。

### 4.2 `tools/` — 自定义工具

统一用 SDK 的 `@function_tool` 装饰器，自动从类型注解生成 JSON Schema：

```python
# src/ragent/tools/notes.py
from agents import function_tool

@function_tool
def save_note(title: str, content: str) -> str:
    """把笔记保存到本地 Markdown 文件。"""
    ...
```

工具分类：

- **纯本地工具**：文件读写、笔记、时间、计算
- **需审批工具**：shell 执行、写敏感文件（通过 `is_enabled` 或 hook 拦截）
- **外部 API 工具**：web_search（Tavily）、weather、翻译
- **MCP 工具**：由 `mcp/` 加载器统一注入

### 4.3 `sessions/` — 会话持久化

直接复用 SDK 的 `SQLiteSession`，再加一层管理封装：

```python
# src/ragent/sessions/manager.py
from agents import SQLiteSession
from pathlib import Path

class SessionManager:
    def __init__(self, db_path: Path):
        self.db_path = db_path

    def open(self, session_id: str) -> SQLiteSession:
        return SQLiteSession(session_id=session_id, db_path=str(self.db_path))

    def list(self) -> list[str]: ...
    def delete(self, session_id: str) -> None: ...
    def export_markdown(self, session_id: str) -> str: ...
```

### 4.4 `mcp/` — MCP 集成

配置文件驱动，启动时加载：

```yaml
# ~/.ragent/mcp.yaml
servers:
  - name: filesystem
    type: stdio
    command: npx
    args: ["-y", "@modelcontextprotocol/server-filesystem", "/tmp"]
  - name: github
    type: sse
    url: https://mcp.example.com/github
```

```python
# src/ragent/mcp/loader.py
from agents.mcp import MCPServerStdio, MCPServerSse

def load_mcp_servers(config: dict) -> list:
    servers = []
    for cfg in config.get("servers", []):
        if cfg["type"] == "stdio":
            servers.append(MCPServerStdio(...))
        elif cfg["type"] == "sse":
            servers.append(MCPServerSse(...))
    return servers
```

注入到 Agent：

```python
agent = Agent(name="x", model="gpt-4o", mcp_servers=[fs_server, gh_server])
```

### 4.5 `cli/` — 命令行入口

基于 `Typer`（命令）+ `prompt_toolkit`（REPL）+ `Rich`（渲染）三件套。

命令列表：

| 命令 | 说明 |
|---|---|
| `ragent chat` | 进入 REPL 交互模式 |
| `ragent run "task" --agent researcher` | 单次任务执行 |
| `ragent agents list` | 查看已注册 Agent |
| `ragent sessions list/show/delete/export` | 会话管理 |
| `ragent trace` | 打开本地 tracing 页面（可选） |

REPL 内置斜杠命令：

| 命令 | 说明 |
|---|---|
| `/agent <name>` | 切换当前 Agent |
| `/session new\|list\|load <id>` | 会话操作 |
| `/tools` | 查看当前 Agent 工具 |
| `/stream on\|off` | 切换流式输出 |
| `/clear` `/exit` | 清屏 / 退出 |

Rich 渲染要点：

- 用户 / Agent 消息用不同颜色边框区分
- 工具调用折叠面板展示参数 + 结果
- 流式 token 逐字输出
- 底部状态栏显示：当前 Agent / Session / Token 用量

### 4.6 `config/` — 配置管理

- `.env` → 密钥、base_url
- `~/.ragent/config.yaml` → 默认 Agent、UI 偏好
- `~/.ragent/mcp.yaml` → MCP 服务器列表

关键环境变量：

```env
OPENAI_API_KEY=sk-...
OPENAI_BASE_URL=https://your-litellm/v1     # 可选，指向 LiteLLM (v1.63.8+)
OPENAI_API_MODE=responses                   # responses | chat_completions（默认 responses）
RAGENT_TRACING=disabled                     # disabled | openai | logfire
RAGENT_MAX_TURNS=50                         # 单次 turn 内 model call 上限；subagent 场景需要 >10
```

---

## 5. 模型接入方案

### 5.1 接入模式对照

| 场景 | 后端 | 客户端配置 | 内置工具 | 说明 |
|---|---|---|---|---|
| 直连 OpenAI | `api.openai.com` | 默认（responses 模式） | ✅ 全部可用 | 官方托管，能力最全 |
| **LiteLLM ≥ 1.63.8 (推荐)** | LiteLLM Gateway | `base_url=...` + responses 模式 | ⚠️ 视后端而定 | 原生 `/v1/responses`，对不支持的后端自动 bridge |
| LiteLLM < 1.63.8 / 私有网关 | 仅 Chat Completions | `base_url=...` + `chat_completions` 模式 | ❌ 用第三方替代 | SDK 层降级，Loop/Handoff 等仍可用 |

**LiteLLM 后端能力速览**（v1.63.8+）：

| Provider (LiteLLM 后端) | `/v1/responses` | Streaming | previous_response_id | 桥接方式 |
|---|---|---|---|---|
| `openai` | ✅ 原生 | ✅ | ✅ | 直传 |
| `azure` / `azure_ai` | ✅ 原生 | ✅ | ✅ | 直传 |
| `anthropic` | ✅ 兼容 | ✅ | ✅ | LiteLLM 内部 bridge 到 Anthropic Messages API |
| `bedrock` | ✅ 兼容 | ✅ | ✅ | LiteLLM 内部 bridge |
| `vertex_ai` / `gemini` | ✅ 兼容 | ✅ | ✅ | LiteLLM 内部 bridge |
| 其他 provider | ✅ 兼容 | ✅ | ✅ | 通过 `/chat/completions` bridge |

### 5.2 推荐接入代码（LiteLLM 网关，Responses 模式）

```python
# src/ragent/config/bootstrap.py
from openai import AsyncOpenAI
from agents import (
    set_default_openai_client,
    set_default_openai_api,
    set_tracing_disabled,
)

def bootstrap(settings):
    client = AsyncOpenAI(
        base_url=settings.openai_base_url,   # e.g. https://your-litellm/v1
        api_key=settings.openai_api_key,
    )
    set_default_openai_client(client)

    # 默认走 Responses API；对接 LiteLLM ≥ 1.63.8 时可直接使用
    set_default_openai_api(settings.openai_api_mode)  # "responses" | "chat_completions"

    # LiteLLM 场景关闭 OpenAI 官方 tracing（走 Logfire / 本地日志）
    if settings.tracing_disabled:
        set_tracing_disabled(True)
```

对应 LiteLLM 网关侧的最小 `config.yaml`：

```yaml
model_list:
  - model_name: gpt-4o
    litellm_params:
      model: openai/gpt-4o
      api_key: os.environ/OPENAI_API_KEY
  - model_name: claude-sonnet
    litellm_params:
      model: anthropic/claude-3-5-sonnet-20240620
      api_key: os.environ/ANTHROPIC_API_KEY
  - model_name: gemini-flash
    litellm_params:
      model: gemini/gemini-1.5-flash
      api_key: os.environ/GEMINI_API_KEY

# 多部署时启用会话亲和，保证 previous_response_id 路由回同一后端
router_settings:
  optional_pre_call_checks:
    - responses_api_deployment_check
    - encrypted_content_affinity        # 推荐：仅在含加密内容时才 pin
```

### 5.3 降级路径：仅 Chat Completions

如果确认后端只暴露 `/v1/chat/completions`（旧 LiteLLM、自研网关、某些私有部署），只需切换一个配置项：

```python
set_default_openai_api("chat_completions")
```

其余业务代码无需改动。降级后的能力矩阵：

| 能力 | 状态 | 说明 |
|---|---|---|
| Function Calling 循环 | ✅ | SDK Loop 提供 |
| Handoff | ✅ | 用 tool call 语义实现，与协议无关 |
| Streaming | ✅ | SSE |
| Session | ✅ | 本地 SQLite 维护 messages 数组 |
| 结构化输出 | ✅ | `response_format` / `output_type` |
| 客户端 MCP (stdio/sse) | ✅ | MCP 通信不经过模型 API |
| OpenAI 服务端内置工具 | ❌ | 需第三方替代 |
| 服务端 `previous_response_id` | ❌ | 用本地 Session 替代 |
| OpenAI 官方 Tracing | ❌ | 用 Logfire / Langfuse |

### 5.4 OpenAI 服务端内置工具替代

**注意**：`web_search` / `file_search` / `code_interpreter` 是 **OpenAI 服务端托管能力**，仅在直连 OpenAI 或 LiteLLM 后端确实是 OpenAI 时才真正可用。路由到 Anthropic / Gemini 等其他后端时不生效，此时用以下方案替代：

| 原内置工具 | 替代实现 |
|---|---|
| `web_search` | Tavily / Serper / Bing Web Search API → `@function_tool` |
| `file_search` | Chroma / Qdrant / pgvector + `@function_tool` |
| `code_interpreter` | 本地 subprocess / Docker / e2b.dev SDK |

---

## 6. 项目结构

```
response-api-demo/
├── pyproject.toml
├── .env.example
├── README.md
├── TECHNICAL_DESIGN.md         # 本文档
├── src/ragent/
│   ├── __init__.py
│   ├── config/
│   │   ├── __init__.py
│   │   ├── settings.py         # Pydantic Settings
│   │   └── bootstrap.py        # SDK 全局初始化
│   ├── agents/
│   │   ├── __init__.py
│   │   ├── chat.py
│   │   ├── researcher.py
│   │   ├── coder.py
│   │   └── triage.py           # handoff 示例
│   ├── tools/
│   │   ├── __init__.py
│   │   ├── files.py
│   │   ├── notes.py
│   │   ├── shell.py            # 带审批
│   │   ├── time.py
│   │   └── web_search.py       # Tavily 封装
│   ├── sessions/
│   │   ├── __init__.py
│   │   └── manager.py
│   ├── mcp/
│   │   ├── __init__.py
│   │   └── loader.py
│   ├── cli/
│   │   ├── __init__.py
│   │   ├── main.py             # Typer 入口
│   │   ├── repl.py             # REPL 交互
│   │   ├── render.py           # Rich 渲染
│   │   └── commands.py         # 斜杠命令
│   └── output/
│       └── schemas.py          # 结构化输出 Pydantic 示例
├── examples/
│   ├── 01_hello_agent.py
│   ├── 02_with_tools.py
│   ├── 03_handoff.py
│   ├── 04_structured_output.py
│   ├── 05_mcp.py
│   └── 06_streaming.py
└── tests/
    ├── test_tools.py
    ├── test_sessions.py
    └── test_agents.py
```

---

## 7. 依赖清单

```toml
[project]
name = "ragent"
version = "0.1.0"
requires-python = ">=3.10"
dependencies = [
    "openai-agents>=0.1.0",
    "openai>=1.50",
    "typer>=0.12",
    "rich>=13.7",
    "prompt-toolkit>=3.0",
    "pydantic>=2.7",
    "pydantic-settings>=2.3",
    "pyyaml>=6.0",
    "python-dotenv>=1.0",
    "structlog>=24.1",
]

[project.optional-dependencies]
search = ["tavily-python>=0.3"]
mcp = ["mcp>=1.0"]

[dependency-groups]
dev = [
    "pytest>=8.0",
    "pytest-asyncio>=0.23",
    "respx>=0.21",
    "ruff>=0.5",
]

[project.scripts]
ragent = "ragent.cli.main:app"
```

---

## 8. 关键数据流

### 8.1 一次带工具调用的完整对话

```
用户输入 "杭州天气"
    │
    ▼
Runner.run_streamed(agent, "杭州天气", session=sqlite_session)
    │
    ▼
① 组装请求（SDK 内部）
    model: gpt-4o
    input: [<历史messages>, "杭州天气"]
    tools: [get_weather, web_search]
    stream: true
    │
    ▼
② HTTP → LiteLLM / OpenAI
    │
    ▼
③ SSE 事件流
    - response.output_text.delta  → Rich 实时打印
    - response.function_call      → 收集 call_id + args
    - response.completed
    │
    ▼
④ 本地执行 get_weather(city="杭州") → "25°C"
    │
    ▼
⑤ 拼接 tool_output → 回到 ①
    input: [..., tool_call, tool_output]
    │
    ▼
⑥ 模型基于工具结果生成最终回答，流式输出
    │
    ▼
⑦ SQLiteSession 自动追加所有轮次的消息
```

### 8.2 Handoff 流程

```
User → triage_agent
    │
    ▼
triage 判断需要研究 → 触发 handoff tool: transfer_to_researcher
    │
    ▼
SDK Runner 切换当前 Agent 为 researcher，继承上下文
    │
    ▼
researcher 执行搜索 → 返回结果
    │
    ▼
（可选）researcher 通过 handoff 交回 triage 或直接结束
```

---

## 9. 里程碑规划

| 阶段 | 内容 | 工作量 | 验收标准 | 状态 |
|---|---|---|---|---|
| **M1 骨架** | pyproject / 配置 / 最小 REPL / 单 Agent 流式对话 | 0.5 天 | `ragent chat` 能与模型对话，流式输出 | ✅ |
| **M2 工具与会话** | 自定义工具 / SQLiteSession / 斜杠命令 / Rich 渲染 | 1 天 | 支持工具调用、会话切换、工具面板显示 | ✅ |
| **M3 多 Agent 与 MCP** | Handoff / MCP 加载 / 结构化输出示例 | 1 天 | triage → coder 可切换；MCP 工具可枚举；summarizer 结构化输出可解析 | ✅ |
| **M4 打磨** | 结构化日志 / 错误处理 / pytest / ruff / 文档 | 1 天 | pytest 全绿；ruff clean；README 覆盖 CLI/斜杠/MCP/排障 | ✅ |
| **M5 非交互 CLI** | `ragent run` 一次性任务 / `ragent agents list` / usage tokens 入日志 | 0.5 天 | 支持 --json / --no-stream / --session；单测 mock Runner；smoke_run 三种输出模式端到端过 | ✅ |
| **M6 shell + 审批** | shell 工具（白名单免审 + 其余审批）挂 chat/coder；REPL 阻塞 y/N；run 默认 deny + `--yes` 兜底 | 1 天 | 22 shell + 15 approval + 5 turn 单测；smoke_shell 三场景端到端过；SDK 的 interruption→approve/reject→resume 循环稳定 | ✅ |
| **M8 历史压缩** | Compactor agent / `should_compact` / `maybe_compact` / REPL & run 自动注入 | 0.5 天 | 阈值触发；保留最近 N 条；失败降级；smoke_compaction 42→21 端到端过 | ✅ |
| **M9-2 stats** | `ragent stats` 聚合 ragent.log；turns / tokens / duration / by-agent / top sessions | 0.5 天 | `load_events` 跳过坏行；聚合纯函数；13 单测；真日志渲染 OK | ✅ |
| **M10 动态 subagent** | `spawn_subagent` / `list_subagents` / `agent(name, prompt)` 单一 dispatch 工具；builtin 预注册；`RAGENT_MAX_TURNS` | 1 天 | 25 subagent 单测 + smoke_debate 真网关辩论会 pro/con/judge 正确分派、防 mode-collapse 断言过 | ✅ |
| **M11 Group Chat** | 共享 transcript / 父 orchestrator 决定发言人 / `group_start` + `group_speak` 两工具 / 每个 subagent 自动看到平面群聊记录 | 1 天 | 新 group 单测 ≥ 15 个 + `smoke_group_debate.py` 真网关三人群聊「谁做家务」pro/con/judge 各自能看到并回应对方原话 | 🚧 |

**总计：6.5–7.5 个工作日**

### 9.1 M3 落地要点（实测）

**已实现能力**

- **多 Agent 分工**：`chat` / `triage` / `researcher` / `coder` / `summarizer` 五个内置 agent，由 `AgentRegistry` 惰性构造并缓存。
- **Handoff**：`triage` 挂了 `researcher` + `coder` 两个专家。SDK 通过 `transfer_to_<agent>` 自动生成 function tool；网关只需正确 unwrap Qwen 的 `<tool_call>` 文本，handoff 就免费跑通。REPL 通过 `agent_updated_stream_event` 感知切换并把 `state.agent_name` 更新到目标 agent，避免每轮都从 triage 起跑。
- **MCP stdio 集成**：`ragent/mcp/loader.py` 从 TOML 配置（默认 `~/.ragent/mcp.toml`）加载 servers。`MCPServerBundle` 以 async context manager 管生命周期，chat_loop 入口 open、退出时 cleanup。`AgentRegistry.attach_mcp_servers` 用 `Agent.clone(mcp_servers=...)` 给所有 agent 挂上。
- **结构化输出（prompt-based）**：网关会吞掉 `text.format.type=json_schema`，导致 SDK-native 的 `Agent.output_type` 走不通。改为在 instructions 里内联字段名和 JSON 格式要求，运行侧用 Pydantic 手动解析（`parse_summary`），容错 Markdown 代码块与包围散文。

**斜杠命令 & CLI 扩展**

- REPL：新增 `/agent show|list|use <name>` 用于运行时切换 agent。
- CLI：`ragent chat` 新增 `--agent/-a`、`--mcp-config`、`--no-mcp`。

**故意不做**

- **不依赖 SDK 的 json_schema 强制**：网关不 forward 该字段，强上会造成响应 `text.format.type` 不匹配、SDK 报错。等网关升级或换直连 OpenAI 再启用。
- **MCP 不共享连接池**：每次 `ragent chat` 启动都重连一次；MCP 是本地 stdio，成本可忽略。

### 9.2 M5 落地要点

**核心抽象**：REPL 里原本盘踞的 `_run_turn` 被抽出到 `src/ragent/cli/turn.py::run_agent_turn`，接受 `TurnCallbacks`（`on_text_delta` / `on_tool_call` / ... 共 6 个可选 hook）并返回 `TurnResult`（`final_output`/`final_agent_name`/`tool_calls`/`handoffs`/`duration_ms`/`tokens`/`tool_call_log`）。REPL 与 `ragent run` 走同一条路径，只是把渲染钩子换成 Rich 面板 or stdout print。

**`ragent run` 的三种输出模式**

- 默认：token 直接 flush 到 stdout；工具/handoff 打到 stderr（`[tool] name(args)` 一行）方便管道 grep
- `--no-stream`：静默，最后一次性 print `final_output`
- `--json`：静默 + stdout 一行 JSON payload（`{final, agent, session_id, persisted, tool_calls, handoffs, duration_ms, tokens, tool_call_log}`）

**Session 语义**：默认 in-memory（`SQLiteSession(":memory:")`），不落盘也不出现在 `sessions list`；`--session <id>` 磁盘持久化（不存在则创建）；`--resume <id>` 磁盘持久化（不存在则 exit 1）；`--session` 与 `--resume` 互斥。

**Usage tokens 白送**：`turn.py._extract_tokens` 从 `Runner.run_streamed().context_wrapper.usage` 里抠 `input_tokens/output_tokens/total_tokens`。SDK 已经聚合了整个 turn 的所有 model call，直接可用。全零视为"网关未上报"返回 None。已同步落到 `turn.done` 日志字段。这对应 §11 观测的 M9-1 目标，本轮顺手交付。

**Exit codes**：0 成功；1 用户/配置错（missing task / MCP config / unknown agent / mutually exclusive flags）；2 gateway 不可达 or API error。

**新命令**

- `ragent run` — 见上
- `ragent agents list` — 复用 REPL 内 `/agent list` 用过的 `render_agent_list`，无 side effect（bootstrap 只加载 settings）

### 9.3 M10 落地要点（动态 subagent）

**动机**：让 `chat` 能在同一会话内按需生成命名子 agent（辩手 / 评审 / 专项工人），并在同一轮 turn 里把 prompt 分派给它们，收其输出后综合。相比 SDK 原生 `handoff` 更轻：不切换主 agent、不改变会话状态，父 agent 只把 subagent 当作可参数化的工具用。

**关键抽象**（`src/ragent/agents/subagents.py`）

- **`SessionContext`**：每个 REPL session 一个，跟随 `RunContextWrapper.context` 注入。持有 `parent_agent` / `available_tools`（父的本地工具目录，供 spawn 挑选）/ `subagents` 字典 / `model` 缺省 / `callbacks`（UI 钩子）。
- **`SubagentRecord`**：`name` / `role` / `tool_names` / `agent`（真正的 `Agent` 实例）/ `source: "builtin" | "spawned"`。
- **`SubagentCallbacks`**：5 个可选 hook（`on_start`/`on_text_delta`/`on_text_end`/`on_tool_called`/`on_tool_output`），REPL 里接 Rich，`ragent run --json` 传 blank 静默运行。

**三个工具**（都是 `@function_tool`，只挂在 `chat` 上）

- `spawn_subagent(name, role, instructions, tool_names=None)` — 建 subagent。`name` 校验 ASCII alnum + underscore，≤32 字符；`tool_names` 必须是父目录子集；单会话上限 16 个防 OOM。
- `list_subagents()` — 打印 `name [source] (role) [tools: ...]` 一行一个。
- `agent(name, prompt)` — **唯一** dispatch 入口。参数 `name` 选目标，`prompt` 传给它。内部走 `Runner.run_streamed(record.agent, input=prompt)`，把 SDK 事件翻译成 `SubagentCallbacks` 通知 UI。子 agent 只看到当次 prompt + 自己的 instructions，**不共享父的会话历史**（有意为之，避免污染与 token 爆炸）。

**为什么是"一个 dispatch 工具"而不是"N 个 `ask_<name>` 工具"**

前一版本用 SDK 的 `agent.as_tool()` 给每个 subagent 生成一个 `ask_<name>` 工具。真网关跑辩论测试暴露问题：三个工具的 description 几乎一致（`Delegate to subagent 'X' (role)`），Qwen3-VL 在正/反两方都该发言时全部 collapse 到 `ask_judge`。参考 Claude Code 的 `Agent`/`Task` 工具和 Codex 的 subagent 设计后改为单一 `agent(name, prompt)`：LLM 用 `list_subagents` 拿到名字，再在 `name` 参数里写。routing decision 从"选工具"变成"选参数值"，配上 chat instructions 里的清单引导，模型分派准确率显著提高。

**Builtin subagent 预注册**

`build_session_context(chat, registry=...)` 时会用白名单 `_AUTO_REGISTER_FROM_REGISTRY = {"researcher", "coder"}` 从注册表拉 agent，用 `source="builtin"` 预注册。这样 `chat` 不必先 `spawn_subagent` 就能直接 `agent(name="researcher", prompt=...)`。`triage`/`summarizer`/`compactor` 被排除（router / 内部工具型不适合会话式分派）。

**Session 边界**

`SessionContext.reset()` 只清 `source="spawned"` 的记录，保留 builtin。因为 builtin 是 registry factory 每次生成的无状态 `Agent`，跨会话保留完全安全，且能保证"研究员始终可用"这条契约对 LLM 稳定。

**`RAGENT_MAX_TURNS`**

SDK 默认 `DEFAULT_MAX_TURNS=10`，一次 turn 内的 model call 上限。M10 之前普通对话/handoff 场景够用；加上 subagent 后一个 turn 里可能出现 `spawn × 3` + `agent × 3` + 最终综合共 7+ 次 model call，10 步就顶到 `MaxTurnsExceeded`。`turn.py::_resolve_max_turns` 读 `RAGENT_MAX_TURNS`（默认 50），非正整数或解析失败回落到 50。`repl.py` 对 `MaxTurnsExceeded` 单独 catch 并给用户提示"提高 `RAGENT_MAX_TURNS` 重试"。

**LLM 兼容性 shim**

`compat.py` 之前只处理"一条 assistant message 里一个 `<tool_call>`"，但真辩论中 Qwen3-VL 会把 3 次连续调用塞进一条 message：`<tool_call>{...}</tool_call><tool_call>{...}</tool_call><tool_call>{...}</tool_call>`。M10 顺手扩了正则改成 iterator，按顺序拆成多个 SDK 期望的 `function_call` item，同时保证 SSE 事件之间分隔正确（补 `\n\n`）。

**验收**

- 单测：`tests/test_subagents.py` 25 个（catalog 排除三工具、spawn 幂等 & 上限、tool_names 校验、`list_subagents` 源标签、`reset` 保留 builtin、`agent` 未知名字报错、`_dispatch_to_subagent` 流式事件转发、blank callbacks 不崩）+ `tests/test_commands.py::TestSubagentLifecycle` 断言 `session_ctx.subagents` 而非 parent tools。
- 真网关：`examples/smoke_debate.py` 用「躺平是当代年轻人合理的选择」题目让 chat 生成 pro/con/judge 三人辩论。断言 spawn ≥ 2、dispatch ≥ 2、**dispatch 到 ≥ 2 个 distinct name**（防塌陷）。真跑通过，dispatch 精确路由到 `['pro', 'con', 'judge']`。

**故意不做**

- **subagent 不能进一步 spawn subagent**：`build_session_context` 的 catalog 显式排除 `spawn_subagent` / `list_subagents` / `agent`，让 subagent 树保持扁平。避免递归失控，也让 debug 更容易。
- **subagent 不共享父 session 历史**：每次 `agent(name, prompt)` 都是 `Runner.run_streamed` 独立调用，不带父 session。父 agent 负责在 prompt 里塞必要 context。
- **不做声明式定义**：Claude Code 有 `.claude/agents/*.md` frontmatter。当前只做运行时 spawn；未来可加 `.ragent/agents/*.md` 作为额外来源，与 builtin 预注册同路径。

---

### 9.4 M11 落地要点（Group Chat — 共享 transcript）

**动机（M10 复盘）**

M10 debate smoke 揭露的根本盲区：subagent 之间互不可见，只能靠父 chat agent 手动 relay。真跑「躺平是当代年轻人合理的选择」时 —— judge 在没 relay 时给出 `"请提供辩论内容"` 空评，父 agent 死循环反复调 judge。当前修复走了"父 agent instructions + isolation contract"路线，能压住简单场景但存在两个内在问题：

1. **父 agent 是唯一有全局视野的角色，token 全压在 chat 会话里**。debate 里 pro/con 各自输出 ~1500 字，父 relay 时必须把它们塞进 judge 的 prompt。三轮下来单个 turn 塞进 chat context 的历史长度会滚雪球。
2. **模型是否 relay 靠 prompt 纪律约束**。真辩论跑通了，但辩论一变复杂（4 人以上、跨轮 rebuttal）就容易掉链子。

M11 把"父手动 relay"升级为"共享 transcript + 平面群聊"：subagent 每次被调度前自动看到当前 group 的完整发言序列，父 agent 只决定 *谁* 发言，不再手动搬内容。

**关键抽象**（`src/ragent/agents/group_chat.py`，新文件）

- **`GroupTurn`**：一个 speaker 的一次发言。字段 `speaker: str`（subagent 名 or `"user"`）、`text: str`、`ts: float`（time.monotonic）。immutable dataclass。
- **`GroupChat`**：一场群聊。字段 `topic: str` / `members: list[str]`（有序 subagent 名单，创建时冻结）/ `turns: list[GroupTurn]`（append-only）/ `max_rounds: int`（每个成员最多发言几次，防死循环，默认 3）/ `created_at: float`。方法 `append(turn)`、`speaker_count(name) -> int`、`format_for(name) -> str`（把 transcript 塑形成给 `name` 看的字符串，标明自己 vs 他人；见下）、`is_exhausted() -> bool`。
- **`GroupChatRegistry`**：挂在 `SessionContext` 上（新加字段 `groups: dict[str, GroupChat]`）。key 是 group id。REPL session 边界 `reset()` 时同 spawned subagent 一起清空。
- **`format_for(name)` 塑形约定**：给下一个发言人的 transcript 视图是纯文本
    ```
    Group chat "<topic>" — members: pro, con, judge. You are <name>.
    You speak in {native language of topic}.

    [user] 请就"躺平是否合理"展开辩论。
    [pro] 我方主张…（正方立论全文）
    [con] 反方回应…（反方立论全文）

    Your turn (<name>): <向该 speaker 派发的具体指令>
    ```
    自己历史发言用 `[you as <name>]` 标注，其他成员用 `[<name>]`，避免模型把自己当第三人称。

**两个新工具**（挂在 `chat` 上，与 M10 三工具并列）

- **`group_start(topic, members, max_rounds=3) -> group_id`**
  - 校验 `members` 中每个名字都已注册（builtin 或先 spawn 过），去重后保序。
  - `topic` 塞进 GroupChat.topic，会出现在每次 format_for 的顶部。
  - 立即返回 `group_id`（UUID4 前 8 位）用于后续 `group_speak`。
  - 副作用：把用户当前 turn 的原始请求作为第一条 `GroupTurn(speaker="user", text=...)` 追加进去，让 subagent 自然看到「用户在问什么」。用户原始请求从哪拿？—— 见下"用户 prompt 传递"。
- **`group_speak(group_id, speaker, instruction) -> str`**
  - 定位 group + 确认 `speaker` 在 `members` 里 + 未超过 `max_rounds`（否则返 error）。
  - 调 `GroupChat.format_for(speaker)`，把 `instruction` 塞到末尾 `Your turn (<name>): ...` 位置。
  - 走 `Runner.run_streamed(record.agent, input=formatted)`（复用 M10 的 `_dispatch_to_subagent` 主体，只是 prompt 是塑形后的完整 transcript view）。
  - subagent 返回 final_output 后，自动 `group.append(GroupTurn(speaker, final_output, time.monotonic()))`。
  - 返回 subagent 的 final_output 给父 chat，父可以选择继续 group_speak 下一个人 or 综合。

**与 M10 的关系**

- M10 的 `spawn_subagent` / `list_subagents` / `agent(name, prompt)` **全部保留、不改语义**。`agent()` 仍是"星型"一对一 dispatch，适合 relay by parent；`group_speak` 是"平面群聊"，适合多人协作。
- `_dispatch_to_subagent` 抽出成公共 helper（`_run_subagent(record, input, callbacks)`），M10 `agent()` 直传原始 prompt，M11 `group_speak` 传 formatted transcript。
- SubagentCallbacks 复用，UI 侧不区分：pro/con 都是 `[pro]: ...` `[con]: ...` 的聊天室展示。
- 用户从终端看是同一个聊天室层级，不需要额外 UI（不像 M10 之前的 Panel 缩进）。

**用户 prompt 传递（关键细节）**

`group_start` 要拿到"用户当前 turn 的原文"塞进 GroupChat 首条。三个选项：

1. LLM 显式传（在 `group_start` 加个 `user_message` 参数）。缺点：模型可能改写。
2. 从 `RunContextWrapper` 里拿。SDK 目前不暴露原始 input，需要 `SessionContext` 里加 `current_user_input` 字段，由 `turn.py::run_agent_turn` 在启动前塞进去。**推荐**。
3. 让父 chat 在 group_start 后立即 group_speak(user, 原文)。绕，且模型可能忘。

选 (2)：`turn.py` 已经在 REPL / run 入口有原始 user message 字符串，加一行 `session_ctx.current_user_input = user_input` 即可。

**决策：为什么不做去中心化的"subagent 自判是否发言"**

- 需要每个 subagent instructions 里都注入 turn budget 判断逻辑，模型很难稳定遵守。
- 需要额外协调器决定停止条件，等于把 orchestrator 反过来塞回每个 subagent。
- 父 orchestrator 已经有全局视野（M10 就是这么活的），沿用即可。父发号施令 + subagent 只管发言、看群聊记录 —— 分工干净。

**决策：为什么 transcript 存内存不落盘**

- 与 M10 subagent lifecycle 保持一致（重启不带记忆）。
- 落盘会碰 privacy / 位置 / 清理策略等一堆边界。用户如需回放，走 `RAGENT_WIRE_LOG=1` 或 `~/.ragent/ragent.log`（每条 group_speak 会产生 `group.speak` 结构化日志事件）。
- 未来 `--record` 落 JSONL 可以后加，不阻塞 M11。

**Instructions 更新**

`chat.py::DEFAULT_INSTRUCTIONS` 增加一段 "Group chat workflow"：

- 何时用 group vs one-shot `agent()`：多人互相反驳 / 需要看别人原话 → group；单点咨询 / 汇总一份答案 → `agent()`。
- 顺序：先 `spawn_subagent` 造齐 personas → `group_start(topic, members)` → 循环 `group_speak(group_id, speaker, instruction)` → 达到目标后 stop 并写 final summary。
- **父 agent 依然是 orchestrator**：决定谁发言、发言指令是什么。**不再需要**手动 relay 内容（transcript 自动可见）。
- Loop control 保留：`is_exhausted()` 触发时父会拿到 error string，应当停止再调 group_speak，直接给用户写综合。

**观测**

- `group.started` 日志：`group_id` / `topic` / `members` / `max_rounds`
- `group.speak.start` 日志：`group_id` / `speaker` / `round_index` / `instruction_preview`
- `group.speak.done` 日志：`group_id` / `speaker` / `chars` / `duration_ms`
- 在 `TurnResult.tool_call_log` 里 group_start / group_speak 也会作为 tool_calls 出现（走 SDK 的 function_tool 通道自动记录）

**验收**

- **单测**（`tests/test_group_chat.py`，目标 ≥ 15 个）：
  - GroupChat 构造 / append / speaker_count / max_rounds 耗尽
  - format_for 视图：自己 vs 他人前缀正确、topic 出现在顶部、instruction 出现在末尾
  - group_start 成员校验（未注册 subagent、重复 members、空 members）
  - group_start 用户原文注入（依赖 `SessionContext.current_user_input`）
  - group_speak 未知 group_id / 未知 speaker / 超 max_rounds 各自返 error 字符串
  - group_speak 成功路径：mock `_run_subagent` 返回固定文本，断言 transcript 追加了一条
  - SessionContext.reset 清空 groups
- **契约测试**：现有 25 subagent 单测 + 45 chat commands 单测全绿，M10 行为不变
- **真网关**（`examples/smoke_group_debate.py`）：三人群聊「谁应该做家务：夫妻分担 vs 一方主导」拓扑 pro → con → pro → con → judge。断言：
  - `group_start` 调用 1 次、`group_speak` 调用 5 次
  - `judge` 的 final_output 里包含 pro 和 con 各自最近一轮的关键论点关键词（表明 transcript 真的传给 judge 了，不是空评）
  - 父 agent 最终给用户的综合汇报里同时出现两方立场（不塌陷）

**故意不做**

- **不做多 group 并发**：一个 turn 里可能有多个 group（父串行开启），但 subagent 不会同时被两个 group 调用（SDK 单线程 async 已保证）。
- **不做 group 内工具调用可见性**：subagent 在群里说话时如果调工具，工具输入输出 **不** 写进 group transcript，只在 log 里。避免污染。
- **不做 subagent 主动请求发言（"wave hand"）**：始终由父决定 turn-taking。
- **不做 group 记录跨 turn 累积清理策略**：REPL session reset 时清；单 turn 内累积不上限（靠 max_rounds 限制）。

---

## 10. 风险与应对

| 风险 | 影响 | 应对 |
|---|---|---|
| LiteLLM 版本过旧（< 1.63.8）无 `/responses` | 中 | 升级 LiteLLM；或切 `chat_completions` 模式降级 |
| LiteLLM 后端模型不支持 function calling | 高 | 配置层限制可选模型；启动时探测能力 |
| LiteLLM bridge 到 chat_completions 时特性衰减（reasoning tokens 等） | 中 | 关键场景直连 OpenAI；文档提示能力差异 |
| 长会话 token 超限 | 中 | Session 层加窗口裁剪 / 摘要压缩 |
| 工具执行阻塞 REPL | 中 | 所有工具异步化；加超时 |
| 敏感工具（shell）误执行 | 高 | 强制审批 hook；白名单 |
| SDK 版本升级破坏兼容 | 中 | 锁定 minor 版本；CI 跑集成测试 |

---

## 11. 可观测性

- **日志**：`structlog` 输出 JSON，字段含 `session_id` / `agent` / `tool` / `duration_ms` / `tokens`
- **Tracing**：
  - 直连 OpenAI 时启用官方 Tracing Dashboard
  - LiteLLM 场景用 Logfire 或本地 JSON trace 文件
- **Metrics**：Token 用量、工具调用次数、平均延迟（本地 SQLite 汇总）

---

## 12. 参考资料

- OpenAI Responses API 官方文档
- openai-agents Python SDK 官方仓库与文档
- LiteLLM Proxy 部署文档
- Model Context Protocol 规范

---

## 附录 A：最小可运行示例

```python
# examples/01_hello_agent.py
import asyncio
from openai import AsyncOpenAI
from agents import (
    Agent, Runner, function_tool,
    set_default_openai_client,
    set_default_openai_api,
    set_tracing_disabled,
)

# 接入 LiteLLM 网关（v1.63.8+ 已原生支持 Responses API）
client = AsyncOpenAI(
    base_url="https://your-litellm/v1",
    api_key="sk-litellm-xxx",
)
set_default_openai_client(client)
set_default_openai_api("responses")           # 默认即可；旧网关改为 "chat_completions"
set_tracing_disabled(True)                    # LiteLLM 场景关闭 OpenAI 官方 tracing

@function_tool
def get_weather(city: str) -> str:
    """返回城市天气。"""
    return f"{city} 25°C 晴"

agent = Agent(
    name="assistant",
    instructions="You are a helpful assistant.",
    model="gpt-4o",
    tools=[get_weather],
)

async def main():
    result = await Runner.run(agent, "杭州天气怎么样?")
    print(result.final_output)

if __name__ == "__main__":
    asyncio.run(main())
```

## 附录 B：能力矩阵速查

> 说明：LiteLLM 列指 **v1.63.8+**。是否可用取决于 LiteLLM 后端模型（例如内置工具仅在后端为 OpenAI 时真正生效）。

| 能力 | 直连 OpenAI | LiteLLM (v1.63.8+) | LiteLLM (旧版本) |
|---|---|---|---|
| Function Calling | ✅ | ✅ | ✅ |
| Streaming | ✅ | ✅ | ✅ |
| Handoff | ✅ | ✅ | ✅ |
| Session (SDK 本地) | ✅ | ✅ | ✅ |
| 结构化输出 | ✅ | ✅ | ✅ |
| 客户端 MCP | ✅ | ✅ | ✅ |
| `/v1/responses` 端点 | ✅ | ✅ | ❌（走 chat_completions） |
| `previous_response_id` | ✅ | ✅ | ❌ |
| WebSocket 模式 | ⚠️ (Realtime) | ✅ | ❌ |
| web_search 内置 | ✅ | ⚠️ 仅 OpenAI 后端 | ❌ |
| file_search 内置 | ✅ | ⚠️ 仅 OpenAI 后端 | ❌ |
| code_interpreter 内置 | ✅ | ⚠️ 仅 OpenAI 后端 | ❌ |
| 远程托管 MCP | ✅ | ⚠️ 仅 OpenAI 后端 | ❌ |
| Reasoning token 复用 | ✅ | ⚠️ 仅 OpenAI/Azure | ❌ |
| OpenAI Tracing Dashboard | ✅ | ❌ | ❌ |
| LiteLLM Cost Tracking / Guardrails | — | ✅ | ✅ |

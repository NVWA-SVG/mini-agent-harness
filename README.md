# mini-agent-harness

> 从零用 Python 实现的最小可用 Agent Harness（**零 Agent 框架依赖**，无 LangGraph / OpenHands / OpenClaw / LangChain）。  
> 对应《2026年 Agent harness 技术笔试题》Part 1 实战代码交付，并与 Part 2 架构设计答卷严格互证。  
> Part 2 架构设计答卷（五模块各选一题）：[docs/architecture_design.md](./docs/architecture_design.md) ｜ 黑白阅读版 PDF：[架构设计题.pdf](./架构设计题.pdf)  
> AI Prompt 与问题解决记录：[docs/ai_workflow.md](./docs/ai_workflow.md)

## 核心特性

- **原生 OpenAI-compatible Tool Calling**：基于 `openai` SDK 对接 DeepSeek（或任意 OpenAI-compatible 接口），支持多工具调用、指数退避重试与 `reasoning_content` 提取。
- **RBAC 级多 Session 物理隔离**：`todo` 等工具的 JSON Schema **绝不暴露 `session_id` / `user_id`**，身份参数由 Runtime 通过 `ToolContext` 在代码层强注入；窗口对话与待办分别按 `(user_id, session_id)` 物理落盘至独立文件，重启可无缝续聊。
- **KV Cache 友好型上下文管理**：静态 System Prompt + 按名称固定排序的 Tool Schema 置顶（L1–L6 命中区）；动态记忆召回与步数预算提醒放在请求副本尾部（L7–L8 增量区）；高水位低频批量压缩，按完整回合切分绝不劈裂 `assistant(tool_calls)` ↔ `tool` 配对。
- **防翻车止损套件与观测**：内置 `max_steps` 硬上限 + 剩余步数收敛提示、`LoopDetector` 重复调用熔断、结构化错误回灌自愈、单条输出 60/40 Bounded Output 截断，以及 `trace.jsonl` 全链路观测日志。
- **离线全量评测与安全门禁**：提供 `MockLLMProvider` 驱动的 `eval_cases.jsonl`（T01–T08）数据驱动评测集 + `test_security.py` 静态密钥与 Schema 泄漏扫描，**无需 API Key 一键跑通全部离线测试**。

---

## 快速开始与运行方式

### 1. 环境准备

要求 Python `3.11+`（本地验证环境：`Python 3.12.4` / `pytest 9.0.3`）。

```bash
cd mini-agent-harness
pip install -e ".[dev]"
```

> [!CAUTION]
> **安全红线**：**千万不要在代码、测试或 Git 提交中写入真实 LLM API Key。**  
> 本项目仅从操作系统环境变量或本地未跟踪的 `.env` 文件读取密钥（`.env` 已列入 `.gitignore`）。

```bash
cp .env.example .env
# 在本地 .env 中填入你的 DEEPSEEK_API_KEY，切勿提交 .env
```

或在终端临时注入环境变量（PowerShell 示例）：

```powershell
$env:DEEPSEEK_API_KEY="your_local_key"
```

### 2. 运行测试

```bash
# 1) 离线全套测试（默认跳过 live，无需 API Key）
pytest -v

# 2) 可选：真实 DeepSeek API 多窗口冒烟测试
pytest -v -m live tests/test_live_deepseek.py
```

最近一次实测结果：
- 离线套件：`33 passed, 1 deselected`
- 真机冒烟：`1 passed`（跨 `win1`/`win2` 真实调用 `weather` + `todo` 并校验隔离）

### 3. 启动可视化 Web 控制台（FastAPI + 实时 SSE 三栏界面）

```bash
# 连接真实 DeepSeek API（前后端同源，零构建）
python server.py --host 127.0.0.1 --port 8000

# 离线 Mock 演示模式
python server.py --host 127.0.0.1 --port 8000 --mock
```

打开浏览器访问 `http://127.0.0.1:8000`：
- **左栏（会话区）**：切换 `user_id`、新建/切换会话（支持中文与特殊字符，零碰撞隔离）。
- **中栏（对话区）**：通过 `POST /api/chat/stream`（SSE）实时流式展示每一步 `llm` / `tool` / `compaction` / `loop_break` / `final` 事件，历史消息支持折叠查看工具轨迹。
- **右栏（状态与可观测面板）**：当前会话隔离 Todo 增删改查、Context Token 水位条与 75% 阈值标线、`prompt_cache_hit_tokens` 命中率统计、`running_summary` 预览、「手动压缩」按钮与最近 Trace 时间线。

后端并发与流式边界说明：
- `/api/chat/stream` 当前为 **Step 级 Trace SSE**（实时推送 `llm` / `tool` / `compaction` / `loop_break` / `final` 事件），并非 LLM Token 级流式输出；
- 同步路由使用普通 `def` 交由线程池执行，SSE 路由使用独立工作线程 + `asyncio.Queue`（`call_soon_threadsafe`），绝不阻塞事件循环；
- `SessionLockPool` 为进程内按 `(user_id, session_id)` 划分的细粒度互斥锁（同会话串行写、跨会话并发互不影响），`RunTracer` 写文件加锁并通过 `run_turn(..., on_event=...)` 做单请求回调隔离；生产级 `CancellationToken`、锁回收与分布式 Actor 演进设计见 [architecture_design.md](./docs/architecture_design.md) 模块四・题 2。

主要 API 接口：

| 方法与路径 | 说明 |
| :--- | :--- |
| `GET /api/health` | 健康检查、运行模式（live/mock）与工具清单 |
| `GET /api/sessions?user_id=...` | 列出指定用户的所有会话 |
| `POST /api/sessions` | 新建会话 |
| `GET /api/sessions/{session_id}/history?user_id=...` | 读取会话历史、`running_summary`、Context/Cache 统计与最近 Trace |
| `GET/POST/PATCH/DELETE /api/sessions/{session_id}/todos...` | 当前会话物理隔离的 Todo CRUD |
| `POST /api/sessions/{session_id}/compact` | 手动触发高水位压缩并持久化 |
| `POST /api/chat` | V1 同步对话接口 |
| `POST /api/chat/stream` | V2 实时 SSE 流式对话接口 |

### 4. 启动交互式多窗口 CLI

#### 启动时指定用户与对话窗口

```bash
# 连接真实 DeepSeek API（带 --verbose 实时打印每步 trace）
python cli.py --user user_a --session win1 --verbose

# 以另一个用户、另一个窗口启动（完全隔离）
python cli.py --user user_b --session 周报 --verbose

# 离线演示模式（不消耗 API Token）
python cli.py --user user_a --session win1 --mock --verbose
```

#### 交互过程中切换对话与用户

进入 CLI 后，可直接输入斜杠命令随时新建/切换对话窗口或切换用户，提示符会实时显示当前 `[user_id/session_id]`：

| 命令 | 说明 |
| :--- | :--- |
| `/new [id]` | 为当前用户新建并切换到一个对话窗口（不填 `id` 自动生成，支持中文窗口名） |
| `/switch <id>` | 切换到指定 `session_id`（已存在则恢复历史与待办，不存在则新建） |
| `/sessions` | 列出当前用户的全部对话窗口、回合数与已压缩回合数（`*` 标记当前窗口） |
| `/user <user_id>` | 切换当前 `user_id`，并自动载入该用户的首个已有会话（无会话时创建 `win1`） |
| `/todos` | 查看当前 `(user_id, session_id)` 隔离的待办列表 |
| `/compact` | 手动触发上下文压缩（满足最少回合数时生效） |
| `/trace` | 显示 `trace.jsonl` 日志文件的完整路径 |
| `/help` | 查看命令帮助 |
| `/exit` | 退出 CLI（也可输入 `/quit`） |

多窗口与多用户切换示例：

```text
[user_a/win1] > 查广州明天天气并记带伞待办
[user_a/win1] > /new 周报
Switched to new session: 周报
[user_a/周报] > 帮我记下周五前完成周报初稿
[user_a/周报] > /sessions
 * 周报 | turns=1 compacted=0 active_msgs=...
   win1 | turns=1 compacted=0 active_msgs=...
[user_a/周报] > /switch win1
Switched to session: win1
[user_a/win1] > /todos          # 只会看到 win1 的带伞待办
[user_a/win1] > /user user_b
Switched to user: user_b | session: win1
[user_b/win1] > /todos          # 与 user_a 完全隔离
```

---

## 系统架构设计

```mermaid
flowchart TB
    CLI["cli.py / Caller"] --> Runtime["AgentRuntime (src/mini_agent/runtime.py)"]
    Runtime --> Session["SessionManager (JSONL 多窗口隔离)"]
    Runtime --> Context["ContextManager (L1-L6 静态前缀 / 高水位原子压缩 / L7-L8 尾部注入)"]
    Runtime --> MemoryHook["memory_retriever Hook (可选 Pre-turn 轻索引召回)"]
    Runtime --> LLM["LLMProvider (DeepSeekProvider / MockLLMProvider)"]
    LLM --> Parser["parser.py (thought 剥离 + tool_calls JSON 容错)"]
    Runtime --> Registry["ToolRegistry (稳定排序 Schema + Pydantic 校验 + Bounded Output)"]
    Registry --> Tools["Tools: todo / calculator(AST) / weather / search / read_docs"]
    Session --> TodoStore["TodoStore (按 user_id/session_id 物理隔离)"]
    Runtime --> Tracer["RunTracer (logs/trace.jsonl)"]
```

### 模块职责索引

| 模块 | 文件路径 | 职责与核心不变量 |
| :--- | :--- | :--- |
| 配置与类型 | [config.py](./src/mini_agent/config.py), [types.py](./src/mini_agent/types.py) | 环境变量加载（`api_key` 设 `repr=False`）；统一消息/工具/状态/Trace 数据结构 |
| LLM 适配 | [deepseek.py](./src/mini_agent/llm/deepseek.py), [mock.py](./src/mini_agent/llm/mock.py) | 原生 `tools/tool_calls`、指数退避重试、思考内容提取、确定性快照 Mock |
| 输出解析 | [parser.py](./src/mini_agent/parser.py) | 提取 `reasoning_content` 与 `<thought>`/`<think>`（仅落 Trace），畸形 JSON 不崩溃 |
| 工具系统 | [base.py](./src/mini_agent/tools/base.py), [registry.py](./src/mini_agent/tools/registry.py) | 工具名固定排序、结构化错误回灌、60/40 输出截断、`ToolContext` 代码层强注入 |
| 内置工具 | [todo.py](./src/mini_agent/tools/todo.py), [calculator.py](./src/mini_agent/tools/calculator.py), [weather.py](./src/mini_agent/tools/weather.py), [search.py](./src/mini_agent/tools/search.py) | 物理隔离 Todo CRUD、AST 安全计算器（禁 `eval`）、Mock 天气与搜索、`read_docs` 防路径穿越 |
| 会话管理 | [manager.py](./src/mini_agent/session/manager.py) | `(user_id, session_id)` 唯一隔离，JSONL 事件流持久化（`meta`/`message`/`compaction`） |
| 上下文管理 | [context.py](./src/mini_agent/context.py) | KV Cache 分层组装、高水位低频压缩、完整 Turn 切分、`validate_tool_call_pairing` 校验 |
| 主循环与观测 | [runtime.py](./src/mini_agent/runtime.py), [tracer.py](./src/mini_agent/tracer.py) | Step 1–4 Loop、`max_steps` 预算收尾、`LoopDetector` 熔断、`trace.jsonl` 落盘 |

---

## Context 信息入栈与压缩策略

| 信息类型 | 是否进入跨轮 Context | 放置位置 / 处理策略 | 原因 |
| :--- | :--- | :--- | :--- |
| System Prompt + Tool Schemas | 是 | **L1–L6 静态前缀**（工具名固定排序） | 不含时间/动态 Todo，最大化 Prefix / KV Cache 命中 |
| 历史压缩摘要 `running_summary` | 是（高水位触发后） | 紧随 System 之后，成对 `user`/`assistant` 消息 | 低频批量更新（默认 75% 水位 / 12 轮触发；前 2–4 轮超高水位爆窗时降级保留最近 1 轮紧急折叠），摘要输入/输出均有界截断 |
| 近期完整对话链（`user`/`assistant`/`tool`） | 是（保留最近 K 轮） | 活跃历史区 | 保障纯对话与带工具指代追问流畅、协议配对合法 |
| 模型思考过程（`reasoning_content` / `<thought>`） | **否** | **仅写入 `trace.jsonl`**，不写入 `Message` | 防止跨厂商回填报错、减少 Token 浪费与上下文污染 |
| 超长工具输出（>2000 字符） | 是（截断后） | **60% 头 + 40% 尾 Bounded Output** | 保留关键开头结构与尾部汇总，防止单次返回打爆窗口 |
| 剩余步数提醒 `budget_hint` | 仅当前请求副本 | **L7–L8 尾部**（追加在最新 `tool` 或 `user` 消息） | 严格遵循 OpenAI/DeepSeek 角色交替，不污染静态前缀与持久化历史 |

> **参数口径说明**：“最大轮次限制”在本项目中拆成两个清晰维度——① **单 Turn 最大工具步数** `max_steps=8`（防止单次提问死循环；触顶后会再发起 1 次禁工具的优雅总结调用，故 `trace.jsonl` 中可能看到 `step=9`，返回的 `steps` 仍记为 `8`）；② **活跃窗口压缩阈值** `compact_turn_threshold=12` / `compact_high_watermark=0.75`。

---

## Memory 的召回时机与放置方式说明

> 对应题目「提交内容」专项要求，并与 [docs/architecture_design.md](./docs/architecture_design.md) 模块二・题 1 互证。

### 1. 召回时机：双轨制

- **Pre-turn 自动轻索引召回（已预留钩子）**：在每轮用户输入落盘前、高水位压缩检查之后，由 `AgentRuntime` 调用注入的 `memory_retriever(user_id, session_id, user_input)`（见 [runtime.py](./src/mini_agent/runtime.py)），适合注入高置信度、低 Token 占用的用户长期偏好或近期关键背景（Top-3）。*说明：最小 Agent 默认 CLI/Web 入口未强绑外部向量库，该能力已通过钩子解耦并在单元测试中验证 L7–L8 尾部注入与静态前缀不可变。*
- **Agentic Tool 按需深召回（生产扩展位）**：当历史跨度大（如半个月前的细节）、轻索引不足以回答时，可注册 `memory_search` 工具由模型自主决定何时查库、查哪个时间范围。
- **Query 前置改写与重排原则**：在接入外部记忆库时，应先结合近期 2 轮对话完成指代消解再检索，避免“上次那个多少钱”直接空召回；采用 **BM25 + Dense Vector 混合检索 + RRF 融合**，并叠加**分类型时间衰减**与**事实型 `Supersede` 冲突消解**（只召回 `status=active` 最新事实，旧记录保留追溯但不直接误导回答）。

### 2. 放置方式：严格放在 L7–L8 尾部动态区

```text
[L1-L6 静态命中区]   system_prompt  +  sorted tool schemas       <- 字节级冻结，保 KV Cache
[半静态摘要区]       running_summary (user/assistant pair)       <- 仅高水位触发时更新
[活跃对话区]         recent K complete turns (user/assistant/tool)
[L7-L8 动态尾部区]   <memory_context>...</memory_context>        <- 仅注入请求副本最新 user 消息
                     + user_input (+ optional budget_hint)
```

关键实现保障（见 [context.py](./src/mini_agent/context.py)）：
1. **绝不塞进 System Prompt**：避免每轮记忆召回变动击穿整个前缀的 KV Cache。
2. **不污染持久化历史**：`<memory_context>` 仅在 `build_messages()` 生成的请求副本中前置拼接到最新 `user` 消息上，`state.messages` 与 JSONL 磁盘记录始终保持纯净的原始用户输入，防止历史召回内容在后续轮次里反复堆叠。
3. **显式标签边界**：用 `<memory_context>` 包裹并与当前提问清晰分隔，便于模型区分“历史背景”与“当前指令”。

---

## 测试覆盖与 Trace 样例

### 离线评测矩阵（`tests/eval_cases.jsonl`）

| 用例 | 场景 | 核心断言 |
| :--- | :--- | :--- |
| `T01` | 纯对话直出 | 无工具调用、直接回复、`reasoning_content` 不回填 |
| `T02` | 单步工具调用 | `calculator` 正常执行与结果回填 |
| `T03` | 多步工具链 | `weather` → `todo` 两步串联 |
| `T04` | 多窗口物理隔离 | 用户 A 在 `win1` 查天气记待办 ↔ `win2` 写周报记待办交替追问并重载验证零串台 |
| `T05` | 追问场景 | 纯对话指代追问 + 带工具指代追问 |
| `T06` | 高水位压缩 | 触发压缩、体积收敛、摘要保留关键事实、`tool_call_id` 配对合法 |
| `T07` | 异常自愈 | 畸形 JSON / 未知工具 / 除零异常均回灌结构化错误并自纠正成功 |
| `T08` | 止损熔断 | `max_steps` 优雅收尾与 `LoopDetector` 重复调用熔断 |
| 安全 | [test_security.py](./tests/test_security.py) | 静态扫描仓库零硬编码密钥；所有 Tool Schema 不含 `session_id` / `user_id` |

### `trace.jsonl` 输出样例（真实格式）

```json
{"trace_id": "848c5f210a48", "user_id": "user_a", "session_id": "win1", "turn_id": 1, "step": 1, "event_type": "llm", "timestamp": "2026-12-23T12:27:15.343919+00:00", "llm_ms": 998.23, "usage": {"prompt_tokens": 1012, "completion_tokens": 22, "total_tokens": 1034}, "detail": "tool_calls=0"}
{"trace_id": "848c5f210a48", "user_id": "user_a", "session_id": "win1", "turn_id": 1, "step": 1, "event_type": "final", "timestamp": "2026-12-23T12:27:15.347432+00:00", "detail": "completed"}
```

当触发工具调用或压缩时，同一 `trace_id` 下还会追加 `event_type="tool"`（含 `tool_call`、`tool_result`、`tool_ms`、`error_type`）与 `event_type="compaction"` 事件；`llm` 事件的 `usage` 同时记录 `prompt_cache_hit_tokens` / `prompt_cache_miss_tokens`（兼容 OpenAI `prompt_tokens_details.cached_tokens`），用于量化验证 KV Cache 命中效果。

---

## 文档导航

- [架构设计题答卷（五模块各选一题 · Markdown）](./docs/architecture_design.md)
- [架构设计题答卷（黑白阅读版 PDF）](./架构设计题.pdf)
- [AI Prompt 与问题解决记录](./docs/ai_workflow.md)

# AI Prompt 与问题解决记录

> 本文档真实记录在完成《2026年 Agent harness 技术笔试题》过程中，我如何用 AI 辅助设计推演、代码生成、审校抓 Bug 与收敛实现。核心分工：**人定硬不变量、做审查拍板；AI 负责快速落地、补测与结构化整理。**

---

## 一、关键 Prompt 原文片段（节选）

### 1. 规划与不变量锁定（开工阶段）
> “我希望通过 Python 实现，使用本环境下的 DeepSeek API Key，五个模块的问题我都想学习一下。先别写代码，把规划写成 `PLAN.md`，每次对话先读一次以防忘记。核心约束：零 Agent 框架、代码层强注入 `session_id`（不让 LLM 填 ID）、高水位低频压缩保 KV Cache、用 Mock LLM 写 JSONL 离线评测集。”

### 2. 代码审查与缺陷清零（加固阶段）
> “检查整个仓库的真实 Bug 和安全边界：重点看 `cli.py` Rich 渲染是否吞方括号或误解析模型输出、中文/特殊字符 `session_id` 是否会文件碰撞、`LLMProviderError` 后是否留下悬空消息、`calculator.py` 是否有链式乘方 DoS、`LoopDetector` 能否抓交替死循环、Trace 是否记录 DeepSeek 的 `prompt_cache_hit_tokens`。”

### 3. 可视化改造并发约束（Web UI 阶段）
> “在现有核心引擎基础上接 FastAPI + SSE 三栏界面，必须处理三个坑：同步 `run_turn` 不能放进 `async def` 卡死事件循环；按 `(user_id, session_id)` 加细粒度锁防止连点并发写坏 JSONL；`RunTracer` 的 `on_event` 不能全局共享导致多请求事件串台。”

### 4. 交付复盘与终检（提交前）
> “对照飞书笔试题和真实 `logs/trace.jsonl` 再做一次挑刺 Review：检查 `search` 中文匹配是否误召回、前几轮单次爆窗是否触发压缩、手动 `/compact` 是否写 Trace、README 和 PDF 指向是否一致、以及架构题是否有漏洞。”

---

## 二、真实发现并修复的 6 个工程缺陷（一手排错记录）

| # | AI 初版缺陷 | 我是怎么发现的 | 修复方案与代码落点 | 回归验证 |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **`search` 中文单字误召回**：真实调用 `search(query="红楼梦 作者")` 竟返回了“高效周报写作模板” | 翻查本地 `logs/trace.jsonl` 第 10 行，发现单个“作”字撞上了“写**作**模板”，且 `score > 0` 即命中 | 在 [search.py](../src/mini_agent/tools/search.py) 改为 ASCII 词（>=2 字符）+ 中文 **2-gram（双字切词）** + 最低分阈值 `score >= 2`（仅单字查询回退单字匹配） | `test_search_chinese_bigram_prevents_single_char_false_positive` |
| **2** | **中文/特殊字符会话名碰撞**：`/new 测试` 与 `/new 周报` 清洗后都变成 `__`，落进同一个 `.jsonl` 和 Todo `.json`，直接破坏多窗口隔离 | 审查 `todo.py` 中 `sanitize_path_segment()` 的正则替换逻辑时发现 | 改为「可读 ASCII 前缀 + 原始字符串 SHA-256 前 10 位」（[todo.py](../src/mini_agent/tools/todo.py)），并将 `TodoStore._save` 改为临时文件 + `os.replace()` 原子写入 | `test_unicode_session_ids_do_not_collide` |
| **3** | **Rich 终端吞日志前缀 & 未转义模型输出**：终端打印 `[llm]` 被当成样式标签吞掉，且回复含方括号可能误解析 | 实跑 `cli.py --verbose` 时发现输出变成 `step=1 (998.2ms)`，前面的 `[llm]` 消失 | 在 [cli.py](../cli.py) 统一转义 `\[llm]`/`\[tool]`/`\[compact]`，并对 `result.answer`、会话名、待办标题等动态文本调用 `rich.markup.escape()`；新增 `/user` 切换与启动缺失 Key 友好提示 | 手工实跑 CLI + `pytest` |
| **4** | **`calculator` 链式乘方 DoS 风险**：只限单次指数 `<= 1000`，仍可执行 `(10 ** 1000) ** 1000` 或超深嵌套表达式 | 安全边界审查 AST 求值器时发现 | 增加表达式长度（256）、AST 节点数（64）、嵌套深度（12）、`exp * log10(|base|) <= 100` 与 `math.isfinite` 检查（[calculator.py](../src/mini_agent/tools/calculator.py)） | `test_calculator_dos_protections`（测试途中还顺手踩到 Python `ast.parse` 会折叠纯括号与左结合链式加法优先撞深度限制） |
| **5** | **异常悬空回合 + 前几轮爆窗 + 手动压缩漏 Trace**：① `LLMProviderError` 直接返回导致连续两条 `user`；② 前 2–4 轮超大文档不触发压缩且 LLM 摘要无长度上限；③ 手动 `/compact` 不落 `trace.jsonl` | 代码 Review + 对照观测日志逐项核查 | ① 报错时补写闭合 `assistant` 消息（[runtime.py](../src/mini_agent/runtime.py)）；② `should_compact`/`compact` 增前几轮超高水位紧急保留 1 轮兜底，`_llm_summarize` 加输入/输出有界截断（[context.py](../src/mini_agent/context.py)）；③ CLI & Server 手动 `/compact` 补写 `event_type="compaction"` Trace | `test_llm_provider_error_closes_turn_cleanly`、`test_early_turn_token_overflow_triggers_emergency_compaction_and_llm_summary_bounded`、`test_sync_chat_sse_stream_and_compact` |
| **6** | **Web 并发写竞态与 Trace 串台**：原 `RunTracer` 无写入锁且仅支持全局 `on_event`；同步 `run_turn` 若放进 `async def` 会卡死事件循环 | 接入 FastAPI + SSE 前的架构评审 | `RunTracer` 加文件写锁与 `extra_on_event`；`runtime.run_turn(..., on_event=...)` 支持单请求回调隔离；`SessionLockPool` 按 `(user_id, session_id)` 串行锁；SSE 用工作线程 + `loop.call_soon_threadsafe` 投递队列（[server.py](../src/mini_agent/server.py)） | `test_same_session_serialized_and_cross_session_traces_isolated` |

---

## 三、交付前自检与纠偏（把关动作）

1. **修正交付文档一致性**：发现仓库根目录最初误导出了拓展学习笔记 PDF，且 README 措辞不够聚焦——立即改为从精选 5 题主答卷 [architecture_design.md](./architecture_design.md) 重新导出黑白打印版 [架构设计题.pdf](../架构设计题.pdf)，并将拓展笔记移出公开仓库（仅留本地学习），严格呼应笔试“每模块选一题”。
2. **修正架构题 3 处技术盲区**：补齐模块二・题 1 的“时效敏感型重查 vs 稳定偏好复用”语义分流；补齐模块四・题 2 的“外部不可逆副作用工具 Interrupt 后标记 `interrupted_unknown_side_effect`”；修正模块五・题 1 中关于“协议封装形态 vs 模型/服务端能力现状”的归因。
3. **测试与安全基准**：
   - 离线测试：`pytest -v`（含 `eval_cases.jsonl` T01–T08、FastAPI/SSE 并发测试、`test_security.py` 静态密钥与 Schema 泄漏扫描）→ **`33 passed, 1 deselected`**；
   - 真机冒烟：`pytest -v -m live tests/test_live_deepseek.py`（环境变量注入 `DEEPSEEK_API_KEY`，跨窗口真实调用 `weather` + `todo`）→ **`1 passed`**；
   - Git 历史与暂存区扫描确认**零密钥、零 `.env` / `data/` / `logs/` / 个人无关文件**。

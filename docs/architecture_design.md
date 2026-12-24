# 架构设计题答卷（五模块各选一题）

> 本文档对应《2026年 Agent harness 技术笔试题》第二部分，五个模块各选一道核心工程题作答。所有设计均强调**工程约束、真实 Trade-off 与边界处理**，并与本仓库 [`mini-agent-harness`](../README.md) 的代码实现互相印证。

---

## 模块一・题 2：一个 session 连续聊了 200 轮，context 快爆了，怎么做压缩？如何确保压缩后的对话仍然流畅？

### 1. 核心矛盾

200 轮压缩面临的是**三难权衡**：
- **不失忆**：目标、约束、关键工具结论与已确认实体不能丢；
- **对话流畅**：不能刚聊到一半就失忆或突然改变语气/指代断裂，也不能破坏 `assistant(tool_calls)` ↔ `tool` 的协议配对；
- **成本与延迟可控**：**每次压缩都会修改历史前缀，直接击穿 Prefix / KV Cache**。如果每轮都滚动微调摘要，反而比偶尔批量折叠更贵、TTFT 更慢。

### 2. 三层组合拳方案

```mermaid
flowchart LR
    Raw["Raw History (200 Turns)"] --> Watermark{"高水位触发? (如 >=75% 窗口)"}
    Watermark -->|No| CacheHit["保持前缀字节不变 (满血 KV Cache 命中)"]
    Watermark -->|Yes| Split["按完整 User Turn 边界切分"]
    Split --> Older["旧回合 (Older Turns)"]
    Split --> Recent["近期 K 轮原文 (完整 tool_call 配对)"]
    Older --> Extract["Extract & Elevate (升格目标/决策/已确认实体)"]
    Older --> Fold["Compact & Fold (折叠高噪工具原文 + 保留 JSONL 指针)"]
    Extract --> Summary["结构化 running_summary (有界长度)"]
    Fold --> Archive["原始 JSONL 档案 (可按需回查)"]
    Summary --> Payload["组装: 静态 System -> 摘要对 -> 近期原文 -> 尾部动态区"]
    Recent --> Payload
```

1. **状态动静分离（Extract & Elevate + Compact & Fold）**
   - 不做笼统的“一句话总结前 150 轮”，而是分槽位升格高价值状态：`核心目标 / 硬约束 / 已确认实体与参数 / 关键决策 / 未闭环待办`；
   - 对大段网页抓取、长日志、搜索结果等高噪工具原文执行 **Compact & Fold**，只保留关键结论 + 原始记录指针（落盘在 JSONL 事件流中），需要精查时再按指针回捞，避免信息永久蒸发。
   - **单条工具输出提前截断**：在写入 Context 之前先做 Bounded Output（如 60% 头 + 40% 尾），从源头推迟爆窗。

2. **原子边界保护 + 保留近期原文窗口（保流畅度）**
   - 切分压缩边界时，严格按**完整用户回合（User Turn）**切分，**绝不劈开成对的 `assistant(tool_calls)` 与对应的 `tool_call_id` 观察结果**（否则 OpenAI/DeepSeek API 直接报 400 协议错）。
   - 原样保留最近 K 轮（如 4–6 轮）完整对话原文，确保代词指代、写作风格、刚才刚查到的工具结果完全不断裂。
   - 压缩后的 `running_summary` 以稳定成对的 `user("[Earlier Conversation Summary]...")` + `assistant("Understood...")` 放入历史区，避免在对话中部插入非法 `system` role，也减少模型的“断片感”。

3. **高水位低频批量触发（保 KV Cache）**
   - 绝不在每轮做滑动窗口剔除或滚动改写摘要。
   - 设定**高水位阈值（如 75% 窗口预算或 N 轮阈值）**，一旦触顶，一次性将旧回合压缩至 ~35%–40% 水位（形成迟滞区间 Hysteresis）。用**一次 Prefix Cache 失效**，换取接下来几十轮的满血缓存命中。

### 3. 关键 Trade-off 与边界处理

| 维度 | 取舍与兜底策略 |
| :--- | :--- |
| **摘要本身无限膨胀** | 对 `running_summary` 设长度上限；超 200 轮时触发**二次折叠**（保留锚点槽位，合并早期细节），并在 JSONL 中留存不可变原记录。 |
| **摘要丢失精确数字/代码** | 精确值（价格、ID、文件名、参数）由结构化提取规则或独立状态表锁死，不完全交给自由文本摘要。 |
| **摘要器 LLM 失败/超时** | 降级到确定性规则摘要兜底（提取每轮 User 意图、关键工具名与输出首段、Assistant 结论），保证主链路不炸。 |

> **代码印证**：上述高水位触发（`compact_high_watermark=0.75`，且在前 2–4 轮超高水位爆窗时自动降级保留最近 1 轮紧急折叠）、完整回合切分（`split_into_turns`）、配对校验（`validate_tool_call_pairing`）、`running_summary` 与摘要输入有界截断、以及 60/40 Bounded Output 已在本仓库 [context.py](../src/mini_agent/context.py) 与 [registry.py](../src/mini_agent/tools/registry.py) 中落地。

---

## 模块二・题 1：和聊天 Agent 熟悉半个月后，用户问了一个以前问过的问题，如何做 Memory 召回更合理？

### 1. 问题本质

半个月后的“再问旧问题”有 3 个典型坑：
1. **口语省略导致检索空召回**：用户常问“上次那个方案多少钱？”“还是按我之前的偏好来”，直接拿原话做向量检索，十有八九召回失败；
2. **新旧记忆冲突导致“刻舟求剑”**：半个月前用户说“我住在广州、预算 5000”，一周前改成“已搬到厦门、预算 8000”，纯按相似度检索会把旧事实一起捞出来误导模型；
3. **放置位置错导致缓存全盘击穿**：召回结果若塞进 System Prompt（L1–L2），每轮记忆一变就击穿整个 Prefix Cache。

### 2. 合理召回与放置架构

```mermaid
flowchart TD
    Q["User Input (如: 去广州出差穿什么? / 上次那个方案多少钱?)"] --> Rewrite["Step 1: 结合近期对话做指代消解 / Query 改写"]
    Rewrite --> Intent{"Step 2: 语义分流 (时效敏感重查 vs 历史回忆)"}
    Intent -->|"实时/时效敏感 (天气/股价/票价)"| LiveTool["重调实时工具 + 仅从 Memory 复用稳定偏好 (如怕冷/直飞)"]
    Intent -->|"回忆旧决策/个人偏好/历史方案"| Hybrid["Step 3: 混合检索 (BM25 + Dense Vector + RRF)"]
    Hybrid --> Rank["Step 4: 分类型时间衰减 + 强化频次重排"]
    Rank --> Resolve["Step 5: 冲突消解 (仅取 active, 过滤 superseded 旧事实)"]
    Resolve --> Tail["Step 6: 注入 L7-L8 尾部动态区 (memory_context 标签)"]
    LiveTool --> Tail
    Tail --> Reply["自然衔接回答 (对陈旧事实轻量确认, 避免突兀)"]
```

0. **核心前提：时效敏感型重查 vs 个人偏好复用（语义分流）**
   - 半个月前问过“去广州穿什么 / 某只股票多少钱”，半个月后再问并不是要从 Memory 里翻出半个月前的旧天气或旧价格；
   - **正确做法是把“实时事实”和“稳定偏好”拆开**：实时事实必须重新调用 `weather` / `search` 工具获取最新值，只从 Memory 召回用户稳定偏好（如“怕冷”“偏好直飞”“回答简洁”）用来个性化组织答案。

1. **召回时机：双轨制**
   - **Pre-turn 轻索引自动召回**：回合开始前先做一次低延迟检索，只注入高置信度 Top-3 条摘要或偏好标签（控制 Token 预算，如 ≤300 tokens）。
   - **Agentic Tool 按需深召回**：暴露 `memory_search(query, time_range)` 工具，当模型发现指代不明或轻量记忆不够时主动拉取详细片段与原始出处。

2. **检索与重排：指代改写 + 混合检索 + 时间衰减**
   - **Query 改写**：用轻量规则或小模型结合最近 2 轮对话补全省略实体，区分“检索器没找对”和“状态槽位丢失”。
   - **混合检索**：BM25 兜底专有名词、ID、精确金额，向量检索兜底同义改写，用 **RRF（Reciprocal Rank Fusion）** 融合。
   - **分类型时间衰减**：
     - 稳定偏好/长期画像（如“回答要简洁”）半衰期长，命中次数越多权重越高；
     - 临时事件/状态（如“本周出差上海”）半衰期短，随时间快速衰减。

3. **冲突消解：事实型 Supersede 状态机**
   - 入库时将记忆分为**偏好型 / 事实型 / 事件型**，每条带 `valid_from`、`status (active | superseded)`、`supersedes_id`、`confidence`。
   - 新事实写入时若与旧事实同实体同属性且值冲突，**不物理删除历史，而是将旧记录标为 `superseded`**；在线召回默认仅查 `status=active`，必要时才回溯变更轨迹（如回答“我之前改过什么决定？”）。

4. **放置方式：严格放 L7–L8 尾部动态区**
   - **绝不拼进 System Prompt 头部**，避免破坏 L1–L6 的 KV Cache。
   - 以 `<memory_context>...</memory_context>` 块挂载在**本轮最新 `user` 消息的请求副本中**（不污染磁盘持久化的原始用户消息），既保持前缀稳定，又离当前生成位置最近，减少“Lost in the Middle”。

5. **交互体验兜底**
   - 召回不等于强行断言：涉及可能过期的旧事实（超过 14 天且低频提及）时，模型应**轻量确认**（“按你两周前定的 5000 预算来算，如果现在有调整告诉我”），避免产生“自以为很懂/偷窥感”的翻车体验。

> **代码印证**：本仓库 [runtime.py](../src/mini_agent/runtime.py) 已预留 `memory_retriever` 钩子，[context.py](../src/mini_agent/context.py) 已实现将 `<memory_context>` 仅注入请求副本最新 `user` 消息、确保 `state.messages` 与 L1–L6 `system` 前缀完全不变。

---

## 模块三・题 1：对于长程任务，大模型执行一段时间可能会忘掉目标，有哪些解决方案及优缺点？

### 1. 为什么会忘目标？

根因有三类：① **Lost in the Middle**——随着工具调用与观察结果堆叠，初始用户目标被推到几十轮前的中部低注意力区；② **上下文噪声稀释**——某次 `search` / `read_docs` / 报错栈瞬间灌入数千 Token，局部排错压过了全局任务；③ **压缩损耗**——触发摘要时若未保护目标锚点，约束条件在二次折叠中逐步退化。

### 2. 四类主流方案优缺点对比

| 方案 | 核心做法 | 优点 | 缺点 / 隐藏坑 | 适用场景 |
| :--- | :--- | :--- | :--- | :--- |
| **1. 目标锚点 & 尾部复述（Recitation）** | 不变北极星目标锁在头部；每步在上下文**尾部**刷新当前进度/剩余 Todo 与预算 | 零额外模型调用、极度对抗 Lost in the Middle、实现最轻 | 若把动态 Todo **直接拼进 System Prompt 尾部**，每改一次 Todo 就会击穿前面静态前缀的 KV Cache | 单 Agent 多步工具链（最推荐基础层） |
| **2. 外置状态机 / Plan-and-Execute** | 把目标、步骤 DAG、验收标准外置到数据库/`HarnessState`，Planner 与 Executor 分离 | 目标不随上下文漂移、支持断点续跑与 HITL 人工审批 | 流程偏刚性，遇探索性任务需要频繁 Re-plan，编排代码更重 | 流程清晰、合规要求高的工作流 |
| **3. Sub-agent 上下文隔离（Extract-and-Discard）** | 把高噪子任务（如查 20 个网页/读大日志）派给子 Agent，主 Agent **只收精炼结论，丢弃过程噪声** | 主线 Context 极其干净，天然防污染、可并行提速 | 子 Agent 摘要可能漏掉关键细节；多 Agent 调用成本与调试复杂度上升 | 调研、大型代码库探索、多源信息汇总 |
| **4. 确定性 Hooks / 预算刹车 / Critic 校验** | 用代码层硬规则卡住 `max_steps`、重复调用熔断、验收检查；必要时定期调用轻量 Critic 核对是否偏航 | 确定性兜底（不靠 LLM 自觉），成本可控、可观测 | 纯规则无法判断语义跑偏；Critic 频率过高会增加延迟与 Token 开销 | 所有生产级长程 Agent 的安全底线 |

### 3. 生产级组合拳（与一个常见隐蔽坑）

```mermaid
flowchart TB
    Static["L1-L6 静态区: 北极星目标 + 固定规则 + 排序稳定 Tool Schema"]
    Dynamic["L7-L8 尾部动态区: 当前 Todo 进度 Recitation + 剩余步数预算"]
    Main["Main Agent (仅维护主线规划与最终汇总)"]
    Sub["Sub-agent (独立 Context 执行高噪检索/阅读)"]
    Guard["确定性 Harness 刹车: max_steps + LoopDetector + Hooks 验收"]

    Static --> Main
    Dynamic --> Main
    Main -->|"派发高噪子任务"| Sub
    Sub -->|"Extract-and-Discard: 仅回传结论"| Main
    Main --> Guard
    Guard -->|"未偏航/有预算"| Main
    Guard -->|"触顶/死循环 -> 强制收敛总结"| Done["交付结果"]
```

- **隐蔽坑点破（KV Cache 冲突）**：不少框架为了防漂移，会把实时更新的 `todos` 动态拼接在 System Prompt 尾部。但从缓存视角看，**Prefix Cache 是字节级严格前缀匹配**，Todo 每勾选一项，其后乃至整个请求的复用收益就会受损。**更优解是动静分离**：把不变的北极星目标留在静态 System 前缀，把动态变化的进度清单、剩余步数提醒以**增量块形式追加在上下文尾部（L7–L8 Recitation）**。
- **代码印证**：[runtime.py](../src/mini_agent/runtime.py) 的最后 2 步 `budget_hint` 注入与 `LoopDetector` 熔断，以及 [context.py](../src/mini_agent/context.py) 尾部挂载策略，正是这一组合拳的最小实现。

---

## 模块四・题 2：如果 Session state 为 `busy`，此时用户又发来新消息，或者异步工具完成事件也到达，Runtime 应该如何处理？

### 1. 风险分析

如果允许多个入口同时读写同一个 `SessionState`：
- **状态竞态与历史分叉**：两条 LLM 调用并发写 `messages`，覆盖或交错写入导致对话乱序；
- **协议崩溃**：异步工具结果在当前 LLM 正等另一个 `tool_call_id` 返回时硬插进来，直接破坏 `assistant(tool_calls)` ↔ `tool` 严格配对，下一次调用必报 400；
- **过期回调污染（Zombie Event）**：用户早已切换意图或取消了任务，旧的异步任务完成回调仍把过时结果塞进新任务上下文。

### 2. 核心架构：Single-Writer Actor + 双通道邮箱 + 原子安全点

```mermaid
stateDiagram-v2
    [*] --> Idle
    Idle --> Busy: 取出 User Turn 开始执行

    state Busy {
        [*] --> LLM_Calling
        LLM_Calling --> Tool_Executing: 发出 tool_calls
        Tool_Executing --> SafePoint: 所有本步 tool_calls 配对闭合
        LLM_Calling --> SafePoint: 收到 Stop / 可抢占边界
        SafePoint --> DrainInbox: 批量合并 tool_event_inbox 与 Steer 消息
        DrainInbox --> LLM_Calling: 继续下一 Step
    }

    Busy --> Idle: 本轮完成 / CancellationToken 优雅取消
    Busy --> Idle: 优雅收尾 (补齐未完成 tool_call 为 cancelled)
```

每条 `session_id` 对应**唯一一个写协程（Single-Writer Actor）**，所有外部事件禁止直接改写 `SessionState`，必须先投递至该 Session 的持久化邮箱（Mailbox），按**事件类型与优先级**分发：

1. **异步工具完成事件（写入 `tool_event_inbox`）**
   - **绝不打断**正在进行的流式生成或同步工具执行；
   - 入箱前做两道校验：① 按 `(task_id, attempt)` **幂等去重**；② 对比 `generation / task_status`，**丢弃已取消或已超时的幽灵回调**；
   - 仅当 Runtime 到达**原子安全点（Safe Point）**——即当前 `assistant(tool_calls)` 的全部同步 `tool` 结果均已写入、协议序列完全合法时——统一从邮箱批量取出，以独立的 `<async_tool_result task_id="...">` 事件消息注入下一轮上下文（若此时 Session 已回归 `Idle`，则主动唤醒一轮轻量 follow-up 通知用户）。

2. **用户新消息（按意图分三态调度，不搞一刀切）**

| 策略 | 触发信号 / 判定 | Runtime 行为 | 协议安全保障 |
| :--- | :--- | :--- | :--- |
| **Queue（排队）** | 默认安全策略；独立新话题或“顺便问一句” | 暂存 `user_queue`，向前端回 ACK（“已收到，当前任务完成后处理”），等本 Turn 进入 `Idle` 后 FIFO 执行 | 零并发写，天然安全 |
| **Steer（安全点注入）** | 补充约束/纠偏（如“对了只查明天”“别用方案 A 了”） | 暂存 `steer_buffer`；在下一个 **Safe Point**（当前 step 工具闭合后）注入上下文，调整后续决策而不重头再来 | 不撕裂进行中的工具调用 |
| **Interrupt（打断取消）** | 显式停止/强改目标（“停下”“算了换成查北京”） | 触发共享 **`CancellationToken`**，中止 SSE 流与挂起的子协程（`task.cancel()` + `await` 防野协程泄漏）；若已有 `assistant(tool_calls)` 落盘但部分工具未返回，按副作用属性补写占位结果 | **区分副作用**：只读/幂等工具补 `status="cancelled"`；已发出的**外部不可逆写工具**（发邮件、下单、扣费）进程内取消无法撤回远端状态，必须补写 `status="interrupted_unknown_side_effect"` + `idempotency_key` 查单指引，严防模型盲目重试导致双发 |

3. **工程补充边界**
   - **防抖合并**：用户 2 秒内连发 3 条短消息时，合并成一个批次消费，避免连续触发 3 轮重复 LLM 调用。
   - **多实例路由**：分布式部署时按 `session_id` 做一致性哈希路由或租约锁（Lease Lock），确保同一时刻集群内只有一个节点持有该 Session 的写权。

---

## 模块五・题 1：Claude Code 的工具输出方式和国内 GLM / 豆包等 OpenAI-compatible function calling 有什么不同？各自优缺点是什么？

### 1. 底层协议与哲学差异（四个核心维度）

```mermaid
flowchart LR
    subgraph Anthropic["Claude Code (Anthropic Messages API)"]
        A1["assistant.content: 异构交错 Content Blocks"]
        A2["thinking -> text -> tool_use (原生 JSON 对象) -> tool_result"]
        A3["显式 cache_control 断点 + 极简高组合原语 (Bash/Read/Edit/Grep)"]
        A1 --> A2 --> A3
    end

    subgraph OpenAI["GLM / 豆包 / DeepSeek (OpenAI-compatible FC)"]
        B1["assistant: content + 独立 tool_calls 数组"]
        B2["function.arguments: 二次转义 JSON 字符串"]
        B3["reasoning_content 扩展字段各家碎片化 + 业务 Function Schema 易膨胀"]
        B1 --> B2 --> B3
    end
```

| 对比维度 | Claude Code（Anthropic Messages API） | 国内 GLM / 豆包 / DeepSeek（OpenAI-compatible FC） |
| :--- | :--- | :--- |
| **消息与思考结构** | 原生异构 **`content` Blocks 数组**，`thinking` / `text` / `tool_use` / `tool_result` 可在同一条消息内自然交错；`tool_result` 直接作为 `user` 消息内的块严格关联 `tool_use_id` | 顶层平铺 `content` + 独立 `tool_calls` 列表；思考内容通常外挂在非标准的 `reasoning_content`（不同厂商字段名、是否回传要求各异，容易出现协议兼容坑） |
| **参数载体与转义稳定性** | 底层解码仍生成 JSON token 流，但由服务端解析并封装为原生 `tool_use.input` 对象（流式走 `input_json_delta`）；配合局部 `Edit` 等原子原语替代整文件重写，显著降低大文本转义报错率 | `function.arguments` 直接暴露为**字符串化 JSON**；但翻车根因不只是“封装形态”，更取决于模型本身的长结构化输出能力与工具设计——当强迫模型单次塞入数千行代码/引号/反斜杠时更易出现未闭合或截断 |
| **缓存控制与上下文纪律** | 协议提供**显式 `cache_control` 断点**，Harness 可精准冻结工具定义、系统规范与项目说明；配合大输出截断落盘 + 按需 `Grep/Read`，KV Cache 命中可控 | 早期多为隐式自动前缀缓存，但近年 DeepSeek / GLM / 豆包等也已陆续支持上下文缓存（如本仓库 `trace.jsonl` 实测 DeepSeek 返回 `prompt_cache_hit_tokens`）与结构化约束输出；主要痛点在于**跨厂商字段与行为差异** |
| **工具粒度设计哲学** | **极简高组合原语**（如 Shell、Read、Edit、Grep、Glob）+ Hooks 外挂护栏，把“怎么组合工具”交给强推理模型，Schema Token 极省 | 常见生态习惯偏向**细碎业务 Function Calling**（几十上百个垂直 API Schema），上手直观、权限好切分，但易造成 Schema 膨胀与决策混淆 |

### 2. 各自优缺点与工程选型建议

- **Claude Code 范式**
  - *优点*：思考与行动交错表达自然、显式缓存经济性极强、工具原语少而通用（跨任务泛化强）、局部 Edit 避开大文本整块转义痛点。
  - *缺点*：强依赖强模型与原生 Anthropic 协议，模型替换成本高；Shell 类高权限原语必须搭配严格的沙箱、权限确认与 Hooks 护栏。
- **OpenAI-compatible FC 范式**
  - *优点*：事实上的跨厂商通用标准，一套代码可无缝切换 DeepSeek / GLM / 豆包 / Qwen / GPT；结构化参数易于对接企业既有微服务与严格审计。
  - *缺点*：厂商差异导致 `reasoning_content`、并行 `tool_calls`、Strict Schema 兼容性碎片化；大段代码写入易踩 JSON 转义坑；若缺乏容错解析，单次畸形 JSON 就会打断主循环。

> **补充客观区分**：谈两者差异时，应把**“协议范式差异”**（Content Blocks + 显式断点 vs `tool_calls` + 跨厂商扩展字段）与**“模型/服务端能力现状”**（长 JSON 稳定性、缓存支持度）分开看——避免将单一厂商工程体验简单归因于协议封装形式。

### 3. 实用工程落地原则

1. **协议隔离层**：像本仓库 [deepseek.py](../src/mini_agent/llm/deepseek.py) 与 [parser.py](../src/mini_agent/parser.py) 一样，把厂商差异收敛在 `LLMProvider` + `parse_llm_response` 中；**跨用户回合不回填 `reasoning_content`**，只落 Trace；畸形 JSON 捕获为 `arg_parse_error` 回灌模型自愈。
2. **避开 JSON 转义重灾区**：写大文件/长代码时优先设计局部 Diff/Patch 工具或独立文本边界协议，减少单次 `arguments` 塞入数千行转义字符串的压力。
3. **工具 Schema 做减法 + 稳定排序**：控制单次注入的工具数量（或按领域渐进披露），并在序列化前按工具名固定排序（如 [registry.py](../src/mini_agent/tools/registry.py) 中的 `get_schemas()`），保住各家隐式前缀缓存。

# AI Prompt 与问题解决记录

> 本文档记录在完成《2026年 Agent harness 技术笔试题》过程中，如何借助 AI 进行**架构推演、代码生成、测试设计与问题定位**。核心原则是：**人定不变量与取舍，AI 加速实现与反推验证**。

---

## 一、协作原则

1. **先写约束再写代码**：把安全红线（零密钥入库、Schema 不暴露 `session_id`）、协议红线（OpenAI-compatible `tool_calls` 严格配对、`reasoning_content` 不跨轮回填）与缓存红线（L1–L6 静态前缀冻结、高水位低频压缩）固化为规划文件（`PLAN.md`），每次对话先读规划再动手。
2. **可运行验收优先**：所有设计都落到最小可执行代码与确定性离线测试（`eval_cases.jsonl`），避免停留在纸面描述。
3. **架构题与代码互证**：用自己踩过的协议与缓存问题反哺五道架构题，而不是让 AI 生成空泛八股。

---

## 二、四个关键阶段的代表性 Prompt 与决策演进

### 阶段 1：题目拆解与个人资产盘点
- **Prompt 思路**：完整读取飞书笔试题后，结合既有学习笔记（KV Cache 分层、DeerFlow 动静分离压缩、Stage 5 JSONL 评测集、Stage 6 `RunRecorder` 与止损熔断），识别可直接复用的强项与真正需要补齐的 3 个知识短板（Memory 衰减/冲突消解、Session Actor 并发调度、Anthropic vs OpenAI-compatible 底层协议差异）。
- **关键决策**：将模块一选题调整为**题 2（200 轮对话压缩与流畅度）**，让 `context.py` 与架构答卷形成闭环；其余 5 题也沉淀为自用学习笔记防面试追问。

### 阶段 2：核心 Harness 不变量约束与代码骨架搭建
- **Prompt 思路**：明确禁止使用任何 Agent 框架；要求按 `config / types / llm / parser / tools / session / context / runtime / tracer / cli` 分层实现，并指定 4 条硬不变量：
  1. `todo` 工具的 Pydantic Schema 中严禁出现 `session_id` / `user_id`，必须由 `ToolContext` 代码层强注入；
  2. `ToolRegistry.get_schemas()` 按工具名排序，保证 Prefix Cache 稳定；
  3. 压缩必须按完整用户回合切分，切分前校验 `validate_tool_call_pairing()`；
  4. `DEEPSEEK_API_KEY` 仅从环境变量加载且 `repr=False`，绝不打印或提交。
- **产出**：一次性落地 18 个源码与配置文件，无多余框架依赖。

### 阶段 3：Stage 5 风格离线评测与安全门禁
- **Prompt 思路**：引入 `MockLLMProvider`（深拷贝每次请求快照以断言前缀不可变与无 `reasoning_content` 泄漏），构建数据驱动的 `eval_cases.jsonl`（T01–T08），并增加静态安全扫描 `test_security.py` 与 `@pytest.mark.live` 可选真机冒烟测试。
- **产出**：`pytest -v` 离线 20 项全绿（1.96s），`pytest -v -m live` 真机 DeepSeek 多窗口 `weather` + `todo` 隔离验证一次通过（5.97s）。

### 阶段 4：架构设计题精写与文档收口
- **Prompt 思路**：拒绝流水账与名词堆砌，每道提交题强制按“核心瓶颈 → Mermaid 架构/状态图 → 关键 Trade-off → 边界与代码印证”组织；将“Memory 召回时机与放置方式”同步写入 `README.md` 专项章节。

---

## 三、关键工程问题与解决闭环（5 个真实踩坑点）

| # | 问题 / 风险 | 根因分析 | 解决方案与代码落点 | 验证方式 |
| :--- | :--- | :--- | :--- | :--- |
| **1** | **多窗口 Todo 串台与越权风险** | 若把 `session_id` 放进 Tool Schema 让 LLM 自己填，模型幻觉或上下文混淆时极易把窗口 1 待办写进窗口 2 | 搬迁 RBAC 隔离铁律：从 `TodoArgs` 彻底剔除身份字段，由 `AgentRuntime` 构造 `ToolContext(user_id, session_id)` 强注入，落盘路径按 `{user_id}/{session_id}.json` 物理隔离（[todo.py](../src/mini_agent/tools/todo.py)） | `test_todo_physical_isolation_and_persistence_reload`、`T04`、`test_no_identity_fields_leaked_in_tool_schemas` 与真机 DeepSeek 测试 |
| **2** | **动态注入破坏角色顺序与 KV Cache** | 若在历史中部插入 `system` role 塞步数提示或记忆召回，OpenAI/DeepSeek 严格校验可能报错，同时字节变化会击穿 L1–L6 Prefix Cache | 静动分离：`system` 前缀保持字节不变；`memory_context` 与 `budget_hint` 仅在 `build_messages()` 返回的**请求副本**中挂载到最新 `user` / `tool` 消息上，不改动磁盘持久化历史（[context.py](../src/mini_agent/context.py)） | `test_build_messages_keeps_static_prefix_immutable_with_tail_injections` |
| **3** | **上下文压缩劈裂工具调用配对** | 若按固定消息条数 `messages[-N:]` 截断，很可能把 `assistant(tool_calls)` 切走而留下孤立的 `tool` 消息，导致后续 LLM 请求 400 | 先按 `user` 消息边界 `split_into_turns()` 分组，再在变更 `state.messages` 前强制执行 `validate_tool_call_pairing()` 校验，配合高水位低频触发（[context.py](../src/mini_agent/context.py)） | `test_tool_call_pairing_validation`、`test_high_watermark_compaction_preserves_atomic_tool_pairs_and_hysteresis`、`T06` |
| **4** | **思考内容跨轮污染与单次畸形 JSON 崩盘** | 推理模型返回的 `reasoning_content` 或 `<thought>` 若回填到下一轮易触发兼容报错并浪费 Token；模型偶发畸形 JSON 参数若直接 `json.loads` 抛异常会炸掉主循环 | `parser.py` 剥离思考文本并只写入 `StepTrace.reasoning`，`Message.to_openai_dict()` 永不输出 `reasoning_content`；JSON 解析失败、未知工具、校验错误、工具异常全部包装为结构化错误 Observation 回灌模型自愈（[parser.py](../src/mini_agent/parser.py)、[registry.py](../src/mini_agent/tools/registry.py)） | `test_reasoning_content_never_echoed_across_turns`、`T07` |
| **5** | **工作区混杂个人文件防误提交** | 初始工作目录中包含个人简历预览图与本地规划笔记，若直接 `git init` 极易误提交无关文件或敏感信息 | 将所有可交付代码与文档完全隔离在独立子目录 `mini-agent-harness/` 下，配置 `.gitignore` 忽略 `.env`、`data/`、`logs/`，并编写 `test_security.py` 扫描硬编码密钥 | `test_no_hardcoded_api_keys_in_repo` 与最终提交前 `git status` / `git log -p` 复核 |

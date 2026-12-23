# Agent Harness 最小工程指南

Agent Harness 是围绕大语言模型构建的执行外壳（Runtime），负责以下核心职责：

1. **工具协议与隔离**：通过 JSON Schema 描述工具能力，并在代码层强注入 `user_id`、`session_id` 等安全上下文，避免模型幻觉或越权访问其他会话的数据。
2. **上下文分层与 KV Cache 友好压缩**：将静态 System Prompt 与排序稳定的 Tool Schema 置顶（命中区），动态记忆召回与步数预算提醒放在尾部增量区；当上下文到达高水位阈值时按完整回合批量折叠，绝不拆散成对的 `assistant(tool_calls)` 与 `tool` 消息。
3. **止损与可观测性**：通过 `max_steps` 预算提醒、重复调用熔断（LoopDetector）和结构化 `trace.jsonl` 日志，保证异常可自愈、轨迹可回放、成本可控。

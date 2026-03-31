# LangGraph Study Project

一个从基础到进阶的 LangGraph 学习模板，包含多个可运行版本：

- `main.py`：基础版（节点 + 条件路由）
- `main_v2_stream.py`：版本2（`stream()` 流式输出节点结果）
- `main_v3_tools.py`：版本3（LLM 工具调用）
- `main_v4_memory.py`：版本4（会话记忆）
- `main_v5_rag.py`：版本5（RAG 检索增强）
- `main_print_graph.py`：打印基础图结构（Mermaid）
- `main_v6_mcp.py`：版本6（LangGraph + MCP 工具调用）
- `main_v7_multi_step_qa.py`：版本7（多步骤问答：检索、总结、校验）
- `main_v8_state_flow.py`：版本8（状态持续流转：订单处理）
- `main_v9_skills_router.py`：版本9（Skills Router：按意图选择能力）
- `main_v10_grep_qa.py`：版本10（grep/rg 关键词检索知识库 + 问答）
- `main_v11_human_in_loop.py`：版本11（Human-in-the-loop：人工审批与返工）
- `main_v12_memory_summary.py`：版本12（记忆增强：长期摘要记忆 + 短期上下文）
- `main_v13_persistent_memory.py`：版本13（持久记忆：跨重启延续会话摘要）

## 1. 安装

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## 2. 配置环境变量

```bash
cp .env.example .env
```

编辑 `.env`，填入你的密钥：

```env
OPENAI_API_KEY=your_real_key
MODEL_NAME=gpt-4o-mini
```

## 3. 运行

### 基础版

```bash
python src/main.py
```

### 版本2：流式输出

```bash
python src/main_v2_stream.py
```

### 版本3：工具调用

```bash
python src/main_v3_tools.py
```

### 版本4：会话记忆

```bash
python src/main_v4_memory.py
```

### 版本5：RAG 检索增强

默认读取 `knowledge/langgraph_notes.txt` 作为知识库：

```bash
python src/main_v5_rag.py
```

可通过环境变量指定自定义知识文件：

```bash
RAG_DATA_PATH=knowledge/langgraph_notes.txt python src/main_v5_rag.py
```

### 打印 Graph 结构

终端打印 Mermaid：

```bash
python src/main_print_graph.py
```

保存为 `.mmd` 文件：

```bash
python src/main_print_graph.py --output graph.mmd
```

### 版本6：MCP 工具调用

这个例子会通过 `npx` 启动官方 filesystem MCP server，并让 LangGraph Agent 调用它。

先确认本机有 Node.js / npx：

```bash
node -v
npx -v
```

运行：

```bash
python src/main_v6_mcp.py --mcp-root knowledge
```

可尝试问题：

- `knowledge 目录下有哪些文件？`
- `读取 langgraph_notes.txt，给我总结三点`

### 版本7：多步骤问答（检索、总结、校验）

这个版本把问答拆成 3 个显式步骤：

1. `retrieve`：检索相关文本片段
2. `summarize`：先做中间总结
3. `validate_and_answer`：对总结进行校验并生成最终答案 + 置信度

运行：

```bash
python src/main_v7_multi_step_qa.py
```

可通过环境变量指定知识文件：

```bash
RAG_DATA_PATH=knowledge/langgraph_notes.txt python src/main_v7_multi_step_qa.py
```

### 版本8：状态持续流转（订单处理）

这个版本强调“同一个 State 在多个节点里持续更新”，包含：

1. `check_inventory`：检查库存
2. `calculate_total`：计算总价/折扣/应付金额
3. `approval`：审批是否允许支付
4. `payment`：支付（余额不足时进入充值）
5. `topup`：充值后回到支付节点，直到成功或结束

运行：

```bash
python src/main_v8_state_flow.py
```

### 版本9：Skills Router（按意图选择能力）

这个版本演示如何在 LangGraph 里实现“技能化”：

1. `router` 节点根据用户输入选择技能
2. `summarize` / `plan` / `quiz` 三个技能节点分别执行
3. 在 `state.history` 中记录路由与执行轨迹

运行：

```bash
python src/main_v9_skills_router.py
```

### 版本10：grep/rg 检索知识库文档

这个版本使用 `rg`（ripgrep）对 `knowledge/` 做关键词检索，再让 LLM 基于命中行回答问题。

运行（交互输入问题和关键词）：

```bash
python src/main_v10_grep_qa.py
```

指定知识库目录：

```bash
python src/main_v10_grep_qa.py --kb-root knowledge
```

固定关键词（每轮无需重复输入）：

```bash
python src/main_v10_grep_qa.py --keyword StateGraph
```

### 版本11：Human-in-the-loop（人工介入）

这个版本演示“先生成方案，再人工审批”的典型流程：

1. `draft`：先产出初稿
2. `human_review`：人工决策（`approve` / `revise` / `reject`）
3. `revise`：根据人工意见修改后回到审批
4. `execute` / `reject`：审批通过执行；拒绝则终止

运行：

```bash
python src/main_v11_human_in_loop.py
```

### 版本12：记忆增强（长期摘要 + 短期上下文）

这个版本在 `thread_id` 会话记忆基础上，增加“定期摘要压缩”机制：

1. 短期记忆：保留最近几轮消息作为即时上下文  
2. 长期记忆：每 N 轮把历史压缩成摘要（默认 4 轮）  
3. 可在对话中输入 `/summary` 查看当前记忆摘要

运行：

```bash
python src/main_v12_memory_summary.py
```

调整摘要频率（每 6 轮摘要一次）：

```bash
SUMMARY_EVERY_TURNS=6 python src/main_v12_memory_summary.py
```

### 版本13：持久记忆（跨重启延续）

这个版本把长期摘要记忆保存到本地 JSON（默认 `knowledge/memory_store.json`），实现：

1. 重启程序后，使用同一 `thread_id` 继续记忆  
2. 每轮自动保存最新摘要与轮次  
3. 命令支持：`/summary` 查看摘要，`/save` 立即落盘

运行：

```bash
python src/main_v13_persistent_memory.py
```

自定义存储文件路径：

```bash
PERSIST_MEMORY_PATH=knowledge/my_memory.json python src/main_v13_persistent_memory.py
```

## 4. 代码说明

- `src/state.py`：全局状态定义
- `src/nodes.py`：节点逻辑、工具定义、工具调用逻辑
- `src/graph_builder.py`：基础图构建
- `knowledge/langgraph_notes.txt`：RAG 示例知识库文本
- `src/main_v6_mcp.py`：MCP 调用示例（filesystem server）
- `src/main_v7_multi_step_qa.py`：多步骤问答示例（检索 -> 总结 -> 校验）
- `src/main_v8_state_flow.py`：状态持续流转示例（订单处理）
- `src/main_v9_skills_router.py`：Skills Router 示例（路由选择 summarize/plan/quiz）
- `src/main_v10_grep_qa.py`：grep/rg 关键词检索 + 问答示例
- `src/main_v11_human_in_loop.py`：人工审批与返工闭环示例
- `src/main_v12_memory_summary.py`：记忆增强示例（短期上下文 + 长期摘要记忆）
- `src/main_v13_persistent_memory.py`：持久记忆示例（本地 JSON 跨重启延续）

## 5. 学习建议

1. 先跑 `main.py` 理解 State 和条件边。
2. 再跑 `main_v2_stream.py` 观察图执行过程。
3. 然后跑 `main_v3_tools.py` 体验工具调用流程。
4. 最后跑 `main_v4_memory.py` 体验同一会话 ID 的记忆延续。
5. 再跑 `main_v5_rag.py` 体验本地知识检索问答。
6. 跑 `main_v6_mcp.py` 体验 MCP 工具集成。
7. 跑 `main_v7_multi_step_qa.py` 体验显式多步骤问答链路。
8. 跑 `main_v8_state_flow.py` 观察状态在多节点中的持续演进。
9. 跑 `main_v9_skills_router.py` 体验“路由 + 技能节点”的技能化设计。
10. 跑 `main_v10_grep_qa.py` 体验关键词检索知识库后再回答。
11. 跑 `main_v11_human_in_loop.py` 体验人工审批、返工、通过执行的闭环。
12. 跑 `main_v12_memory_summary.py` 体验“短期窗口 + 长期摘要”的记忆策略。
13. 跑 `main_v13_persistent_memory.py` 体验“本地落盘 + 跨重启”的持久记忆。

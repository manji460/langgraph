import os
from typing import Annotated, Any, Dict, List, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AnyMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from nodes import get_llm


class MemorySummaryState(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]
    summary: str
    turn_count: int


def build_memory_summary_graph(model_name: str, summary_every: int = 4) -> Any:
    """Build a memory graph with periodic conversation summarization."""
    llm = get_llm(model_name, temperature=0.2)
    graph = StateGraph(MemorySummaryState)

    def chat_node(state: MemorySummaryState) -> Dict[str, Any]:
        """Answer with recent context + long-term summary memory."""
        existing_summary = state.get("summary", "").strip()
        recent_messages = state["messages"][-8:]

        prompt_messages: List[AnyMessage] = []
        if existing_summary:
            prompt_messages.append(
                SystemMessage(
                    content=(
                        "以下是你与用户的历史对话摘要，请在回答时保持上下文连续性：\n"
                        f"{existing_summary}"
                    )
                )
            )
        prompt_messages.extend(recent_messages)
        response = llm.invoke(prompt_messages)

        return {
            "messages": [response],
            "turn_count": state.get("turn_count", 0) + 1,
        }

    def summarize_node(state: MemorySummaryState) -> Dict[str, str]:
        """Compress long conversation into reusable memory summary."""
        old_summary = state.get("summary", "").strip()
        window = state["messages"][-12:]

        transcript = []
        for msg in window:
            role = "用户" if msg.type == "human" else "助手"
            transcript.append(f"{role}: {msg.content}")

        prompt = f"""
你是对话记忆压缩助手。请把“旧摘要 + 新对话片段”合并成一个更好的摘要。
要求：
1. 只保留对后续对话有用的信息（偏好、约束、长期目标、已确认结论）
2. 删除重复信息和寒暄
3. 控制在 6 条以内，中文输出

旧摘要：
{old_summary or "（暂无）"}

新对话片段：
{chr(10).join(transcript)}
"""
        resp = llm.invoke(prompt)
        return {"summary": resp.content.strip()}

    def route_after_chat(state: MemorySummaryState) -> str:
        """Summarize every N turns to prevent context overflow."""
        turns = state.get("turn_count", 0)
        return "summarize" if turns > 0 and turns % summary_every == 0 else END

    graph.add_node("chat", chat_node)
    graph.add_node("summarize", summarize_node)

    graph.add_edge(START, "chat")
    graph.add_conditional_edges("chat", route_after_chat, {"summarize": "summarize", END: END})
    graph.add_edge("summarize", END)

    return graph.compile(checkpointer=MemorySaver())


def main() -> None:
    """Run memory + summary CLI demo."""
    load_dotenv()
    model_name = os.getenv("MODEL_NAME", "gpt-4o-mini")
    summary_every = int(os.getenv("SUMMARY_EVERY_TURNS", "4"))
    app = build_memory_summary_graph(model_name=model_name, summary_every=summary_every)

    thread_id = input("输入会话ID（相同ID延续记忆）: ").strip() or "study-memory-1"
    config = {"configurable": {"thread_id": thread_id}}

    print("\n输入 exit 退出，输入 /summary 查看当前记忆摘要。")
    while True:
        user_text = input("\n你: ").strip()
        if user_text.lower() in {"exit", "quit"}:
            break

        if user_text == "/summary":
            snapshot = app.get_state(config)
            values = snapshot.values if snapshot else {}
            print("当前摘要:\n", values.get("summary", "（暂无摘要）"))
            continue

        result = app.invoke({"messages": [("user", user_text)]}, config=config)
        print("助手:", result["messages"][-1].content)


if __name__ == "__main__":
    main()

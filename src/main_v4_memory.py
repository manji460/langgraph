import os
from typing import Any, Dict

from dotenv import load_dotenv
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, MessagesState, StateGraph

from nodes import get_llm


def build_memory_graph(model_name: str) -> Any:
    """Build a chat graph with thread-based memory checkpointing."""
    llm = get_llm(model_name)
    graph = StateGraph(MessagesState)

    def chat_node(state: MessagesState) -> Dict[str, list[Any]]:
        """Call LLM with message history and append assistant reply."""
        response = llm.invoke(state["messages"])
        return {"messages": [response]}

    graph.add_node("chat", chat_node)
    graph.add_edge(START, "chat")
    graph.add_edge("chat", END)
    return graph.compile(checkpointer=MemorySaver())


def main() -> None:
    """Run the memory-enabled chat demo."""
    load_dotenv()
    model_name = os.getenv("MODEL_NAME", "gpt-4o-mini")
    app = build_memory_graph(model_name)

    thread_id = input("输入会话ID（相同ID可延续记忆）: ").strip() or "study-session-1"
    config = {"configurable": {"thread_id": thread_id}}

    print("\n输入 exit 退出。")
    while True:
        user_text = input("\n你: ").strip()
        if user_text.lower() in {"exit", "quit"}:
            break

        result = app.invoke({"messages": [("user", user_text)]}, config=config)
        print("助手:", result["messages"][-1].content)


if __name__ == "__main__":
    main()

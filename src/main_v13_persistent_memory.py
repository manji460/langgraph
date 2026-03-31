import json
import os
from pathlib import Path
from typing import Annotated, Any, Dict, List, TypedDict

from dotenv import load_dotenv
from langchain_core.messages import AnyMessage, SystemMessage
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages

from nodes import get_llm


class PersistentMemoryState(TypedDict):
    messages: Annotated[List[AnyMessage], add_messages]
    summary: str
    turn_count: int
    thread_id: str


def load_store(path: Path) -> Dict[str, Any]:
    """Load local memory store from JSON file."""
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return {}


def save_store(path: Path, data: Dict[str, Any]) -> None:
    """Persist local memory store to JSON file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")


def build_persistent_memory_graph(model_name: str, summary_every: int = 4) -> Any:
    """Build memory graph with periodic summary updates."""
    llm = get_llm(model_name, temperature=0.2)
    graph = StateGraph(PersistentMemoryState)

    def chat_node(state: PersistentMemoryState) -> Dict[str, Any]:
        """Answer with summary memory and recent turns."""
        summary = state.get("summary", "").strip()
        recent = state["messages"][-8:]

        prompt_messages: List[AnyMessage] = []
        if summary:
            prompt_messages.append(
                SystemMessage(
                    content=(
                        "以下是历史记忆摘要，请在回答时保持连续性并遵守用户偏好：\n"
                        f"{summary}"
                    )
                )
            )
        prompt_messages.extend(recent)
        resp = llm.invoke(prompt_messages)

        return {"messages": [resp], "turn_count": state.get("turn_count", 0) + 1}

    def summarize_node(state: PersistentMemoryState) -> Dict[str, str]:
        """Merge old summary and recent dialogue into new summary."""
        old_summary = state.get("summary", "").strip()
        transcript: List[str] = []
        for msg in state["messages"][-12:]:
            role = "用户" if msg.type == "human" else "助手"
            transcript.append(f"{role}: {msg.content}")

        prompt = f"""
你是对话记忆压缩助手。请合并旧摘要和新片段，输出更短、更有用的中文摘要。
要求：
1. 保留：用户偏好、约束、长期目标、已确认事实
2. 删除：寒暄、重复、临时噪声
3. 输出 5 条以内

旧摘要：
{old_summary or "（暂无）"}

新片段：
{chr(10).join(transcript)}
"""
        resp = llm.invoke(prompt)
        return {"summary": resp.content.strip()}

    def route_after_chat(state: PersistentMemoryState) -> str:
        turns = state.get("turn_count", 0)
        return "summarize" if turns > 0 and turns % summary_every == 0 else END

    graph.add_node("chat", chat_node)
    graph.add_node("summarize", summarize_node)
    graph.add_edge(START, "chat")
    graph.add_conditional_edges("chat", route_after_chat, {"summarize": "summarize", END: END})
    graph.add_edge("summarize", END)
    return graph.compile(checkpointer=MemorySaver())


def main() -> None:
    """Run persistent memory demo."""
    load_dotenv()
    model_name = os.getenv("MODEL_NAME", "gpt-4o-mini")
    summary_every = int(os.getenv("SUMMARY_EVERY_TURNS", "4"))
    store_path = Path(os.getenv("PERSIST_MEMORY_PATH", "knowledge/memory_store.json"))
    app = build_persistent_memory_graph(model_name=model_name, summary_every=summary_every)

    thread_id = input("输入会话ID（相同ID可跨重启延续记忆）: ").strip() or "study-persistent-1"
    config = {"configurable": {"thread_id": thread_id}}

    store = load_store(store_path)
    saved = store.get(thread_id, {})
    persisted_summary = saved.get("summary", "")
    persisted_turns = int(saved.get("turn_count", 0))

    print(f"\n已加载历史摘要长度: {len(persisted_summary)} 字符")
    print("输入 exit 退出，输入 /summary 查看摘要，输入 /save 立即落盘。")

    while True:
        user_text = input("\n你: ").strip()
        if user_text.lower() in {"exit", "quit"}:
            break

        if user_text == "/summary":
            snapshot = app.get_state(config)
            values = snapshot.values if snapshot else {}
            current = values.get("summary", persisted_summary) or "（暂无摘要）"
            print("当前摘要:\n", current)
            continue

        if user_text == "/save":
            snapshot = app.get_state(config)
            values = snapshot.values if snapshot else {}
            current_summary = values.get("summary", persisted_summary)
            current_turns = int(values.get("turn_count", persisted_turns))
            store[thread_id] = {"summary": current_summary, "turn_count": current_turns}
            save_store(store_path, store)
            print(f"已保存到: {store_path}")
            continue

        input_state: Dict[str, Any] = {
            "messages": [("user", user_text)],
            "summary": persisted_summary,
            "turn_count": persisted_turns,
            "thread_id": thread_id,
        }
        result = app.invoke(input_state, config=config)
        print("助手:", result["messages"][-1].content)

        persisted_summary = result.get("summary", persisted_summary)
        persisted_turns = int(result.get("turn_count", persisted_turns))
        store[thread_id] = {"summary": persisted_summary, "turn_count": persisted_turns}
        save_store(store_path, store)


if __name__ == "__main__":
    main()

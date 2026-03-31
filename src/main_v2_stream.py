import os

from dotenv import load_dotenv

from graph_builder import build_graph


def main() -> None:
    """Run graph execution in stream mode and print node outputs."""
    load_dotenv()
    model_name = os.getenv("MODEL_NAME", "gpt-4o-mini")
    graph = build_graph(model_name)

    init_state = {
        "topic": input("请输入学习主题: ").strip() or "LangGraph",
        "level": input("请输入当前水平: ").strip() or "初学者",
        "plan": "",
        "tasks": [],
        "quiz": [],
        "user_score": int(input("请输入自测分数(0-100): ").strip() or "70"),
        "feedback": "",
        "final_advice": "",
        "tool_result": "",
    }

    print("\n===== 流式输出每个节点结果 =====")
    final_state = None
    for event in graph.stream(init_state):
        for node_name, payload in event.items():
            print(f"\n[{node_name}]")
            for k, v in payload.items():
                print(f"- {k}: {v}")
            final_state = payload

    print("\n===== 流式执行结束 =====")
    if final_state:
        print("最后一个节点输出已展示。")


if __name__ == "__main__":
    main()

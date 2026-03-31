import os

from dotenv import load_dotenv

from graph_builder import build_graph


def main() -> None:
    """Run the main study-planning graph demo."""
    load_dotenv()
    model_name = os.getenv("MODEL_NAME", "gpt-4o-mini")
    graph = build_graph(model_name)

    topic = input("请输入学习主题（如 LangGraph）: ").strip() or "LangGraph"
    level = input("请输入当前水平（初学者/有基础）: ").strip() or "初学者"
    try:
        user_score = int(input("请输入一次自测分数（0-100）: ").strip() or "60")
    except ValueError:
        user_score = 60

    init_state = {
        "topic": topic,
        "level": level,
        "plan": "",
        "tasks": [],
        "quiz": [],
        "user_score": user_score,
        "feedback": "",
        "final_advice": "",
        "tool_result": "",
    }

    result = graph.invoke(init_state)

    print("\n===== 学习计划 =====")
    print(result["plan"])
    print("\n===== 今日任务 =====")
    for i, task in enumerate(result["tasks"], 1):
        print(f"{i}. {task}")
    print("\n===== 自测题 =====")
    for i, q in enumerate(result["quiz"], 1):
        print(f"{i}. {q}")
    print("\n===== 反馈 =====")
    print(result["feedback"])
    print("\n===== 下一步建议 =====")
    print(result["final_advice"])


if __name__ == "__main__":
    main()

import os

from dotenv import load_dotenv

from nodes import run_tools_with_model


def main() -> None:
    """Run tool-calling demo with a single user query."""
    load_dotenv()
    model_name = os.getenv("MODEL_NAME", "gpt-4o-mini")

    query = (
        input("输入你的学习问题（例如：我今晚怎么安排 LangGraph 学习？）: ").strip()
        or "我今晚怎么安排 LangGraph 学习？"
    )
    result = run_tools_with_model(query, model_name)
    print("\n===== 工具调用结果 =====")
    print(result)


if __name__ == "__main__":
    main()

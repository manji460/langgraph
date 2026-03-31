from typing import Any, Dict, List, Literal, TypedDict

from langgraph.graph import END, START, StateGraph


SkillName = Literal["summarize", "plan", "quiz"]


class SkillsState(TypedDict):
    user_input: str
    selected_skill: SkillName
    result: str
    history: List[str]


def add_history(state: SkillsState, event: str) -> List[str]:
    """Append a skill-routing event to history."""
    return [*state["history"], event]


def route_skill_node(state: SkillsState) -> Dict[str, Any]:
    """Select target skill by user intent keywords."""
    text = state["user_input"].lower()

    if "总结" in state["user_input"] or "summary" in text or "summarize" in text:
        skill: SkillName = "summarize"
    elif "计划" in state["user_input"] or "plan" in text:
        skill = "plan"
    else:
        skill = "quiz"

    return {
        "selected_skill": skill,
        "history": add_history(state, f"route_skill -> {skill}"),
    }


def summarize_skill_node(state: SkillsState) -> Dict[str, Any]:
    """Return a fixed summary-style guidance response."""
    result = (
        "【总结技能】\n"
        "1) 先明确目标与约束；\n"
        "2) 提炼 3 个关键信息点；\n"
        "3) 输出一段可执行结论。"
    )
    return {
        "result": result,
        "history": add_history(state, "summarize_skill -> done"),
    }


def plan_skill_node(state: SkillsState) -> Dict[str, Any]:
    """Return a fixed 3-day plan response."""
    result = (
        "【计划技能】\n"
        "Day1: 搭最小 StateGraph；\n"
        "Day2: 加条件路由；\n"
        "Day3: 加工具调用并记录状态变化。"
    )
    return {
        "result": result,
        "history": add_history(state, "plan_skill -> done"),
    }


def quiz_skill_node(state: SkillsState) -> Dict[str, Any]:
    """Return a fixed quiz question set."""
    result = (
        "【测验技能】\n"
        "Q1: START/END 有什么作用？\n"
        "Q2: 条件边何时使用？\n"
        "Q3: 为什么要设计可追踪的 State？"
    )
    return {
        "result": result,
        "history": add_history(state, "quiz_skill -> done"),
    }


def route_after_selector(state: SkillsState) -> str:
    """Map selected skill value to downstream node name."""
    return state["selected_skill"]


def build_skills_graph() -> Any:
    """Build and compile the skill-router graph."""
    graph = StateGraph(SkillsState)

    graph.add_node("router", route_skill_node)
    graph.add_node("summarize", summarize_skill_node)
    graph.add_node("plan", plan_skill_node)
    graph.add_node("quiz", quiz_skill_node)

    graph.add_edge(START, "router")
    graph.add_conditional_edges(
        "router",
        route_after_selector,
        {
            "summarize": "summarize",
            "plan": "plan",
            "quiz": "quiz",
        },
    )
    graph.add_edge("summarize", END)
    graph.add_edge("plan", END)
    graph.add_edge("quiz", END)

    return graph.compile()


def main() -> None:
    """Run the skills router CLI demo."""
    app = build_skills_graph()
    print("===== Skills Router 示例 =====")
    print("输入示例：")
    print("- 帮我总结 langgraph 的状态设计")
    print("- 给我一个 3 天学习计划")
    print("- 出 3 道测验题")
    print("输入 exit 退出。")

    while True:
        user_input = input("\n你: ").strip()
        if user_input.lower() in {"exit", "quit"}:
            break
        if not user_input:
            continue

        init_state: SkillsState = {
            "user_input": user_input,
            "selected_skill": "quiz",
            "result": "",
            "history": [],
        }

        print("\n--- 节点流式输出 ---")
        for event in app.stream(init_state):
            for node_name, payload in event.items():
                print(f"[{node_name}] {payload}")

        final_state = app.invoke(init_state)
        print("\n--- 最终结果 ---")
        print(f"selected_skill: {final_state['selected_skill']}")
        print(final_state["result"])
        print("history:", " -> ".join(final_state["history"]))


if __name__ == "__main__":
    main()

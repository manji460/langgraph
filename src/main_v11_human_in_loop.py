from typing import Any, Dict, List, Literal, TypedDict

from langgraph.graph import END, START, StateGraph


ReviewDecision = Literal["approve", "revise", "reject"]


class HumanLoopState(TypedDict):
    user_requirement: str
    draft_plan: str
    revised_times: int
    review_decision: ReviewDecision
    execution_result: str
    history: List[str]


def add_history(state: HumanLoopState, event: str) -> List[str]:
    """Append one event to flow history."""
    return [*state["history"], event]


def draft_node(state: HumanLoopState) -> Dict[str, Any]:
    """Create an initial draft plan for user requirement."""
    requirement = state["user_requirement"]
    draft = (
        "【初稿方案】\n"
        f"- 目标: 完成「{requirement}」\n"
        "- 步骤1: 先定义最小可运行状态结构\n"
        "- 步骤2: 拆分节点并增加条件路由\n"
        "- 步骤3: 增加日志与结果校验\n"
    )
    return {
        "draft_plan": draft,
        "history": add_history(state, "draft -> initial proposal ready"),
    }


def human_review_node(state: HumanLoopState) -> Dict[str, Any]:
    """Pause for human decision: approve / revise / reject."""
    print("\n===== Human Review（人工介入）=====")
    print(state["draft_plan"])
    print("可选：approve（通过）/ revise（修改）/ reject（拒绝）")
    raw = input("你的决定: ").strip().lower()

    if raw in {"a", "approve", "通过"}:
        decision: ReviewDecision = "approve"
    elif raw in {"r", "revise", "修改"}:
        decision = "revise"
    else:
        decision = "reject"

    return {
        "review_decision": decision,
        "history": add_history(state, f"human_review -> {decision}"),
    }


def revise_node(state: HumanLoopState) -> Dict[str, Any]:
    """Revise plan based on human feedback input."""
    feedback = input("请输入修改意见（可留空）: ").strip() or "强调可执行性和验收标准。"
    revised_times = state["revised_times"] + 1
    revised_plan = (
        f"{state['draft_plan']}\n"
        "【修改说明】\n"
        f"- 第 {revised_times} 次修改\n"
        f"- 人工反馈: {feedback}\n"
        "- 补充验收: 每一步都要有可观察输出\n"
    )
    return {
        "draft_plan": revised_plan,
        "revised_times": revised_times,
        "history": add_history(state, f"revise -> round {revised_times}"),
    }


def execute_node(state: HumanLoopState) -> Dict[str, Any]:
    """Execute after human approval."""
    result = (
        "已执行通过后的方案：\n"
        "1) 初始化状态\n"
        "2) 运行节点链路\n"
        "3) 输出最终结果与执行轨迹"
    )
    return {
        "execution_result": result,
        "history": add_history(state, "execute -> done"),
    }


def reject_node(state: HumanLoopState) -> Dict[str, Any]:
    """Stop flow when human rejects plan."""
    return {
        "execution_result": "流程已终止：人工拒绝当前方案。",
        "history": add_history(state, "reject -> terminated"),
    }


def route_after_review(state: HumanLoopState) -> str:
    """Route by human decision."""
    return state["review_decision"]


def build_human_loop_graph() -> Any:
    """Build graph with explicit human-in-the-loop checkpoint."""
    graph = StateGraph(HumanLoopState)

    graph.add_node("draft", draft_node)
    graph.add_node("human_review", human_review_node)
    graph.add_node("revise", revise_node)
    graph.add_node("execute", execute_node)
    graph.add_node("reject", reject_node)

    graph.add_edge(START, "draft")
    graph.add_edge("draft", "human_review")
    graph.add_conditional_edges(
        "human_review",
        route_after_review,
        {
            "approve": "execute",
            "revise": "revise",
            "reject": "reject",
        },
    )
    graph.add_edge("revise", "human_review")
    graph.add_edge("execute", END)
    graph.add_edge("reject", END)

    return graph.compile()


def main() -> None:
    """Run human-in-the-loop demo from CLI."""
    app = build_human_loop_graph()

    requirement = input("请输入你的任务目标: ").strip() or "设计一个 LangGraph 工作流"
    init_state: HumanLoopState = {
        "user_requirement": requirement,
        "draft_plan": "",
        "revised_times": 0,
        "review_decision": "revise",
        "execution_result": "",
        "history": [],
    }

    print("\n===== Human-in-the-loop 示例 =====")
    final_state = app.invoke(init_state)

    print("\n===== 最终结果 =====")
    print(final_state["execution_result"])
    print(f"修改次数: {final_state['revised_times']}")
    print("history:", " -> ".join(final_state["history"]))


if __name__ == "__main__":
    main()

from typing import Any

from langgraph.graph import END, START, StateGraph

from nodes import (
    advanced_advice,
    basic_advice,
    evaluate_score,
    generate_plan,
    generate_quiz,
    generate_tasks,
    route_by_score,
)
from state import StudyState


def build_graph(model_name: str) -> Any:
    """Assemble and compile the end-to-end study workflow graph."""
    builder = StateGraph(StudyState)

    builder.add_node("plan", lambda s: generate_plan(s, model_name))
    builder.add_node("tasks", lambda s: generate_tasks(s, model_name))
    builder.add_node("quiz", lambda s: generate_quiz(s, model_name))
    builder.add_node("score_eval", evaluate_score)
    builder.add_node("advanced_advice", lambda s: advanced_advice(s, model_name))
    builder.add_node("basic_advice", basic_advice)

    builder.add_edge(START, "plan")
    builder.add_edge("plan", "tasks")
    builder.add_edge("tasks", "quiz")
    builder.add_edge("quiz", "score_eval")
    builder.add_conditional_edges(
        "score_eval",
        route_by_score,
        {
            "advanced_advice": "advanced_advice",
            "basic_advice": "basic_advice",
        },
    )
    builder.add_edge("advanced_advice", END)
    builder.add_edge("basic_advice", END)

    return builder.compile()

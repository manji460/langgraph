from typing import Any, Dict, List, TypedDict

from langgraph.graph import END, START, StateGraph


class OrderState(TypedDict):
    order_id: str
    user: str
    items: List[Dict[str, Any]]
    inventory_ok: bool
    total_amount: float
    discount: float
    final_amount: float
    balance: float
    approved: bool
    payment_result: str
    status: str
    step_history: List[str]


def add_history(state: OrderState, message: str) -> List[str]:
    """Append a status message to the step history."""
    return [*state["step_history"], message]


def check_inventory_node(state: OrderState) -> Dict[str, Any]:
    """Validate whether all ordered items are in stock."""
    inventory_ok = all(item["qty"] <= item["stock"] for item in state["items"])
    status = "库存通过" if inventory_ok else "库存不足"
    return {
        "inventory_ok": inventory_ok,
        "status": status,
        "step_history": add_history(state, f"check_inventory -> {status}"),
    }


def calculate_total_node(state: OrderState) -> Dict[str, Any]:
    """Calculate total price, discount, and final payable amount."""
    total = sum(item["price"] * item["qty"] for item in state["items"])
    discount = 0.1 if total >= 200 else 0.0
    final_amount = round(total * (1 - discount), 2)
    return {
        "total_amount": round(total, 2),
        "discount": discount,
        "final_amount": final_amount,
        "status": "金额已计算",
        "step_history": add_history(
            state,
            f"calculate_total -> total={total:.2f}, discount={discount:.0%}, final={final_amount:.2f}",
        ),
    }


def approval_node(state: OrderState) -> Dict[str, Any]:
    """Approve large orders based on a simple amount threshold."""
    approved = state["final_amount"] <= 500
    status = "审批通过" if approved else "审批拒绝"
    return {
        "approved": approved,
        "status": status,
        "step_history": add_history(state, f"approval -> {status}"),
    }


def topup_node(state: OrderState) -> Dict[str, Any]:
    """Simulate balance top-up so payment can retry."""
    # 示例中模拟充值，保证流程能继续流转到支付节点。
    new_balance = round(state["balance"] + 200, 2)
    return {
        "balance": new_balance,
        "status": "余额已充值",
        "step_history": add_history(state, f"topup -> balance={new_balance:.2f}"),
    }


def payment_node(state: OrderState) -> Dict[str, Any]:
    """Attempt payment and update balance plus order status."""
    if state["balance"] >= state["final_amount"]:
        new_balance = round(state["balance"] - state["final_amount"], 2)
        payment_result = "支付成功"
        status = "已完成"
    else:
        new_balance = state["balance"]
        payment_result = "支付失败：余额不足"
        status = "待补款"

    return {
        "balance": new_balance,
        "payment_result": payment_result,
        "status": status,
        "step_history": add_history(
            state,
            f"payment -> {payment_result}, balance={new_balance:.2f}",
        ),
    }


def route_inventory(state: OrderState) -> str:
    """Route to amount calculation only when inventory is valid."""
    return "calculate_total" if state["inventory_ok"] else "end"


def route_approval(state: OrderState) -> str:
    """Route to payment only for approved orders."""
    return "payment" if state["approved"] else "end"


def route_payment(state: OrderState) -> str:
    """End on successful payment, otherwise retry after top-up."""
    return "end" if state["payment_result"] == "支付成功" else "topup"


def build_state_flow_graph() -> Any:
    """Build and compile the order state-flow graph."""
    graph = StateGraph(OrderState)

    graph.add_node("check_inventory", check_inventory_node)
    graph.add_node("calculate_total", calculate_total_node)
    graph.add_node("approval", approval_node)
    graph.add_node("payment", payment_node)
    graph.add_node("topup", topup_node)

    graph.add_edge(START, "check_inventory")
    graph.add_conditional_edges(
        "check_inventory",
        route_inventory,
        {"calculate_total": "calculate_total", "end": END},
    )
    graph.add_edge("calculate_total", "approval")
    graph.add_conditional_edges(
        "approval",
        route_approval,
        {"payment": "payment", "end": END},
    )
    graph.add_conditional_edges(
        "payment",
        route_payment,
        {"topup": "topup", "end": END},
    )
    graph.add_edge("topup", "payment")

    return graph.compile()


def main() -> None:
    """Run the order-processing graph demo from CLI."""
    app = build_state_flow_graph()

    init_state: OrderState = {
        "order_id": "ORD-20260331-001",
        "user": "alice",
        "items": [
            {"name": "Python实战课", "price": 120.0, "qty": 1, "stock": 10},
            {"name": "LangGraph工作坊", "price": 180.0, "qty": 1, "stock": 8},
        ],
        "inventory_ok": False,
        "total_amount": 0.0,
        "discount": 0.0,
        "final_amount": 0.0,
        "balance": 100.0,
        "approved": False,
        "payment_result": "",
        "status": "初始化",
        "step_history": [],
    }

    print("===== 状态持续流转示例（订单处理） =====")
    print("初始状态:", init_state["status"])
    print("初始余额:", init_state["balance"])
    print("--------------------------------------")

    for event in app.stream(init_state):
        for node_name, payload in event.items():
            print(f"\n[{node_name}]")
            if "status" in payload:
                print(f"- status: {payload['status']}")
            if "balance" in payload:
                print(f"- balance: {payload['balance']}")
            if "final_amount" in payload:
                print(f"- final_amount: {payload['final_amount']}")
            if "payment_result" in payload:
                print(f"- payment_result: {payload['payment_result']}")

    final_state = app.invoke(init_state)

    print("\n===== 最终状态 =====")
    print(f"order_id: {final_state['order_id']}")
    print(f"status: {final_state['status']}")
    print(f"final_amount: {final_state['final_amount']}")
    print(f"balance: {final_state['balance']}")
    print(f"payment_result: {final_state['payment_result']}")
    print("\n状态轨迹：")
    for i, step in enumerate(final_state["step_history"], 1):
        print(f"{i}. {step}")


if __name__ == "__main__":
    main()

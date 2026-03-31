import json
from datetime import datetime
from typing import Any, Dict, List

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langchain_openai import ChatOpenAI


def get_llm(model_name: str = "gpt-4o-mini", temperature: float = 0.3) -> ChatOpenAI:
    """Create a ChatOpenAI client with shared defaults."""
    return ChatOpenAI(model=model_name, temperature=temperature)


def generate_plan(state: Dict[str, Any], model_name: str) -> Dict[str, Any]:
    """Generate a concise study plan from topic and level."""
    llm = get_llm(model_name)
    prompt = f"""
你是学习规划助手。请根据以下信息生成一份简洁的学习计划（4-6条）：
主题：{state["topic"]}
当前水平：{state["level"]}

要求：
1. 每条计划可执行
2. 由浅入深
3. 使用中文输出
"""
    resp = llm.invoke([HumanMessage(content=prompt)])
    return {"plan": resp.content.strip()}


def generate_tasks(state: Dict[str, Any], model_name: str) -> Dict[str, Any]:
    """Generate today's executable tasks from the study plan."""
    llm = get_llm(model_name)
    prompt = f"""
基于以下学习计划，为今天生成3个可执行任务，返回 JSON 数组（仅数组）：
学习计划：
{state["plan"]}

示例格式：
["任务1", "任务2", "任务3"]
"""
    resp = llm.invoke([HumanMessage(content=prompt)])
    text = resp.content.strip()
    try:
        tasks = json.loads(text)
        if not isinstance(tasks, list):
            tasks = [str(tasks)]
    except Exception:
        tasks = [line.strip("- ").strip() for line in text.splitlines() if line.strip()][:3]
    if not tasks:
        tasks = [
            "阅读官方文档并记录3个核心概念",
            "写一个最小可运行 LangGraph 示例",
            "总结今天学习内容",
        ]
    return {"tasks": tasks}


def generate_quiz(state: Dict[str, Any], model_name: str) -> Dict[str, Any]:
    """Generate three short-answer quiz questions."""
    llm = get_llm(model_name)
    prompt = f"""
根据主题“{state["topic"]}”和学习计划，生成3道自测题（简答题），返回 JSON 数组（仅数组）。
"""
    resp = llm.invoke([HumanMessage(content=prompt)])
    text = resp.content.strip()
    try:
        quiz = json.loads(text)
        if not isinstance(quiz, list):
            quiz = [str(quiz)]
    except Exception:
        quiz = [line.strip("- ").strip() for line in text.splitlines() if line.strip()][:3]
    if not quiz:
        quiz = [
            "什么是 StateGraph？",
            "START 和 END 的作用是什么？",
            "条件边适合解决什么问题？",
        ]
    return {"quiz": quiz}


def evaluate_score(state: Dict[str, Any]) -> Dict[str, Any]:
    """Map user score to textual learning feedback."""
    score = int(state.get("user_score", 0))
    if score >= 80:
        feedback = "掌握良好，可以进入进阶实践（工具调用、记忆、循环Agent）。"
    elif score >= 60:
        feedback = "基础还可以，建议加强状态设计和条件路由练习。"
    else:
        feedback = "建议回到基础：先写最小图，再逐步加节点和分支。"
    return {"feedback": feedback}


def route_by_score(state: Dict[str, Any]) -> str:
    """Route high score users to advanced advice path."""
    score = int(state.get("user_score", 0))
    return "advanced_advice" if score >= 80 else "basic_advice"


def advanced_advice(state: Dict[str, Any], model_name: str) -> Dict[str, Any]:
    """Generate focused advanced next-step suggestions."""
    llm = get_llm(model_name)
    prompt = f"""
用户学习主题：{state["topic"]}
当前反馈：{state["feedback"]}

请给出下一阶段的进阶建议（3条以内，中文，具体可执行）。
"""
    resp = llm.invoke([HumanMessage(content=prompt)])
    return {"final_advice": resp.content.strip()}


def basic_advice(state: Dict[str, Any]) -> Dict[str, Any]:
    """Return deterministic beginner-friendly next steps."""
    advice = (
        "下一步建议：\n"
        "1) 先完成一个 2-3 节点的最小 LangGraph。\n"
        "2) 增加一个条件分支（例如按问题长度路由）。\n"
        "3) 每次仅新增一个能力并验证输出。"
    )
    return {"final_advice": advice}


@tool
def current_time_tool() -> str:
    """Return current local time for study scheduling."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S")


@tool
def topic_hint_tool(topic: str) -> str:
    """Return a quick learning hint for a topic."""
    hints = {
        "langgraph": "先掌握 StateGraph + 条件边，再做工具调用和记忆。",
        "langchain": "先学 PromptTemplate、Model、OutputParser 三件套。",
        "python": "先练函数、类型注解和异常处理。",
    }
    return hints.get(topic.lower(), f"{topic}: 建议先做最小可运行示例，再逐步扩展。")


def run_tools_with_model(query: str, model_name: str) -> str:
    """Answer a query with optional tool-calling round-trip."""
    llm = get_llm(model_name, temperature=0)
    tools = [current_time_tool, topic_hint_tool]
    llm_with_tools = llm.bind_tools(tools)

    first = llm_with_tools.invoke(
        [
            SystemMessage(content="你是学习助手，可根据需要调用工具后再给出中文结论。"),
            HumanMessage(content=query),
        ]
    )

    tool_outputs: List[str] = []
    if isinstance(first, AIMessage) and first.tool_calls:
        for call in first.tool_calls:
            name = call["name"]
            args = call.get("args", {})
            if name == "current_time_tool":
                result = current_time_tool.invoke({})
            elif name == "topic_hint_tool":
                result = topic_hint_tool.invoke(args)
            else:
                result = "未知工具"
            tool_outputs.append(f"{name}: {result}")

        follow_up = llm.invoke(
            [
                SystemMessage(content="根据工具结果给出简洁学习建议，中文输出。"),
                HumanMessage(content=f"用户问题：{query}\n工具结果：\n" + "\n".join(tool_outputs)),
            ]
        )
        return follow_up.content.strip()

    return first.content if isinstance(first, AIMessage) else str(first)

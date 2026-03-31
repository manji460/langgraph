from typing import List, TypedDict


class StudyState(TypedDict):
    topic: str
    level: str
    plan: str
    tasks: List[str]
    quiz: List[str]
    user_score: int
    feedback: str
    final_advice: str
    tool_result: str

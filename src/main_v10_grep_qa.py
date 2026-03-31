import argparse
import os
import subprocess
from typing import Any, Dict, List, TypedDict

from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, StateGraph


class GrepQAState(TypedDict):
    query: str
    grep_keyword: str
    grep_hits: List[str]
    context: str
    answer: str


def run_rg_search(root: str, keyword: str, max_hits: int = 20) -> List[str]:
    """Run ripgrep search and return matched lines with file and line number."""
    if not keyword.strip():
        return []

    cmd = [
        "rg",
        "--line-number",
        "--color",
        "never",
        "--max-count",
        str(max_hits),
        keyword,
        root,
    ]
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, check=False)
    except FileNotFoundError:
        return ["[error] 未检测到 rg，请先安装 ripgrep。"]

    if result.returncode not in (0, 1):
        err = result.stderr.strip() or "unknown rg error"
        return [f"[error] rg 检索失败: {err}"]

    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    return lines[:max_hits]


def build_grep_qa_graph(model_name: str, kb_root: str) -> Any:
    """Build a grep-retrieve then answer graph."""
    llm = ChatOpenAI(model=model_name, temperature=0)
    graph = StateGraph(GrepQAState)

    def grep_node(state: GrepQAState) -> Dict[str, Any]:
        """Search keyword in local knowledge directory with rg."""
        hits = run_rg_search(kb_root, state["grep_keyword"], max_hits=20)
        context = "\n".join(hits)
        return {"grep_hits": hits, "context": context}

    def answer_node(state: GrepQAState) -> Dict[str, str]:
        """Answer user query based on grep hit lines only."""
        if not state["grep_hits"]:
            return {
                "answer": "没有检索到相关内容。请换一个关键词，或确认知识库目录/文件是否正确。"
            }

        prompt = f"""
你是一个严谨的知识库助手。仅基于下面 grep 命中内容回答问题。
如果命中内容不足，请明确说明信息不足，并建议新的检索关键词。

用户问题:
{state["query"]}

grep关键词:
{state["grep_keyword"]}

grep命中:
{state["context"]}
"""
        resp = llm.invoke(prompt)
        return {"answer": resp.content.strip()}

    graph.add_node("grep", grep_node)
    graph.add_node("answer", answer_node)
    graph.add_edge(START, "grep")
    graph.add_edge("grep", "answer")
    graph.add_edge("answer", END)
    return graph.compile()


def main() -> None:
    """Run CLI demo for grep-based knowledge search and QA."""
    parser = argparse.ArgumentParser(description="Grep-based knowledge QA demo")
    parser.add_argument(
        "--kb-root",
        default=os.getenv("KB_ROOT", "knowledge"),
        help="Knowledge directory to search (default: knowledge or KB_ROOT env)",
    )
    parser.add_argument(
        "--keyword",
        default="",
        help="Optional fixed grep keyword; if empty, prompt each round",
    )
    args = parser.parse_args()

    load_dotenv()
    model_name = os.getenv("MODEL_NAME", "gpt-4o-mini")
    kb_root = args.kb_root
    app = build_grep_qa_graph(model_name, kb_root)

    print("===== Grep 知识库检索问答 =====")
    print(f"知识库目录: {kb_root}")
    print("输入 exit 退出。")

    while True:
        query = input("\n你(问题): ").strip()
        if query.lower() in {"exit", "quit"}:
            break
        if not query:
            continue

        keyword = args.keyword or input("你(关键词): ").strip()
        if keyword.lower() in {"exit", "quit"}:
            break

        result = app.invoke(
            {
                "query": query,
                "grep_keyword": keyword,
                "grep_hits": [],
                "context": "",
                "answer": "",
            }
        )

        print("\n===== grep命中(前几条) =====")
        for i, line in enumerate(result["grep_hits"][:8], 1):
            print(f"{i}. {line}")
        print("\n===== 助手回答 =====")
        print(result["answer"])


if __name__ == "__main__":
    main()

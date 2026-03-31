import os
from typing import Any, Dict, List, TypedDict

from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.graph import END, START, StateGraph


class MultiStepQAState(TypedDict):
    query: str
    retrieved_chunks: List[str]
    summary: str
    answer: str
    confidence: str
    check_notes: str


def build_vectorstore(data_path: str) -> Any:
    """Load local text and build a FAISS vector store."""
    loader = TextLoader(data_path, encoding="utf-8")
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
    chunks = splitter.split_documents(docs)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return FAISS.from_documents(chunks, embeddings)


def build_multi_step_qa_graph(vectorstore: Any, model_name: str) -> Any:
    """Build a retrieve-summarize-validate QA workflow graph."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})
    llm = ChatOpenAI(model=model_name, temperature=0)
    graph = StateGraph(MultiStepQAState)

    def retrieve_node(state: MultiStepQAState) -> Dict[str, List[str]]:
        """Retrieve top-k chunks relevant to the user query."""
        docs = retriever.invoke(state["query"])
        chunks = [doc.page_content for doc in docs]
        return {"retrieved_chunks": chunks}

    def summarize_node(state: MultiStepQAState) -> Dict[str, str]:
        """Create a compressed summary from retrieved chunks."""
        context = "\n\n".join(state["retrieved_chunks"])
        prompt = f"""
你是信息整理助手。请根据检索结果先做压缩总结：

要求：
1. 提炼与问题最相关的 3-5 个要点
2. 不要编造检索结果中不存在的信息
3. 使用中文，简洁输出

用户问题：
{state["query"]}

检索结果：
{context}
"""
        resp = llm.invoke(prompt)
        return {"summary": resp.content.strip()}

    def validate_and_answer_node(state: MultiStepQAState) -> Dict[str, str]:
        """Validate summary support and produce final answer with confidence."""
        context = "\n\n".join(state["retrieved_chunks"])
        prompt = f"""
你是严谨的问答校验助手。你会收到用户问题、检索内容、以及中间总结。
请执行两件事：

A) 先校验总结是否被检索内容支持，写出校验说明；
B) 再给出最终答案，并给出置信度（高/中/低）。

输出格式（严格遵守）：
[校验说明]
...你的校验说明...

[最终答案]
...你的最终答案...

[置信度]
高/中/低

用户问题：
{state["query"]}

检索内容：
{context}

中间总结：
{state["summary"]}
"""
        resp = llm.invoke(prompt).content.strip()

        check_notes = "未解析到校验说明"
        answer = "未解析到最终答案"
        confidence = "低"

        if "[校验说明]" in resp and "[最终答案]" in resp and "[置信度]" in resp:
            try:
                after_check = resp.split("[校验说明]", 1)[1]
                check_part, rest = after_check.split("[最终答案]", 1)
                answer_part, confidence_part = rest.split("[置信度]", 1)
                check_notes = check_part.strip()
                answer = answer_part.strip()
                parsed_conf = confidence_part.strip().splitlines()[0].strip()
                if parsed_conf in {"高", "中", "低"}:
                    confidence = parsed_conf
            except Exception:
                answer = resp
        else:
            answer = resp

        return {
            "check_notes": check_notes,
            "answer": answer,
            "confidence": confidence,
        }

    graph.add_node("retrieve", retrieve_node)
    graph.add_node("summarize", summarize_node)
    graph.add_node("validate_and_answer", validate_and_answer_node)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "summarize")
    graph.add_edge("summarize", "validate_and_answer")
    graph.add_edge("validate_and_answer", END)
    return graph.compile()


def main() -> None:
    """Run the multi-step QA CLI demo."""
    load_dotenv()
    model_name = os.getenv("MODEL_NAME", "gpt-4o-mini")
    data_path = os.getenv("RAG_DATA_PATH", "knowledge/langgraph_notes.txt")

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"知识文件不存在: {data_path}")

    print("正在构建多步骤问答索引...")
    vectorstore = build_vectorstore(data_path)
    app = build_multi_step_qa_graph(vectorstore, model_name)
    print("准备完成。输入 exit 退出。")

    while True:
        query = input("\n你: ").strip()
        if query.lower() in {"exit", "quit"}:
            break
        if not query:
            continue

        result = app.invoke(
            {
                "query": query,
                "retrieved_chunks": [],
                "summary": "",
                "answer": "",
                "confidence": "",
                "check_notes": "",
            }
        )

        print("\n===== 检索摘要 =====")
        print(result["summary"])
        print("\n===== 校验说明 =====")
        print(result["check_notes"])
        print("\n===== 最终答案 =====")
        print(result["answer"])
        print("\n===== 置信度 =====")
        print(result["confidence"])


if __name__ == "__main__":
    main()

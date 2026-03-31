import os
from typing import Any, Dict, TypedDict

from dotenv import load_dotenv
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langgraph.graph import END, START, StateGraph


class RagState(TypedDict):
    query: str
    context: str
    answer: str


def build_vectorstore(data_path: str, model_name: str) -> Any:
    """Build a FAISS index from local knowledge text."""
    loader = TextLoader(data_path, encoding="utf-8")
    docs = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=80)
    chunks = splitter.split_documents(docs)

    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    return FAISS.from_documents(chunks, embeddings)


def build_rag_graph(vectorstore: Any, model_name: str) -> Any:
    """Build a simple retrieve-then-answer RAG graph."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})
    llm = ChatOpenAI(model=model_name, temperature=0)
    graph = StateGraph(RagState)

    def retrieve_node(state: RagState) -> Dict[str, str]:
        """Retrieve context passages for current query."""
        docs = retriever.invoke(state["query"])
        context = "\n\n".join(d.page_content for d in docs)
        return {"context": context}

    def answer_node(state: RagState) -> Dict[str, str]:
        """Generate answer strictly from retrieved context."""
        prompt = f"""
你是一个严谨的学习助手。仅基于提供的上下文回答用户问题。
如果上下文信息不足，请明确说明信息不足，并给出下一步建议。

上下文:
{state["context"]}

用户问题:
{state["query"]}
"""
        resp = llm.invoke(prompt)
        return {"answer": resp.content.strip()}

    graph.add_node("retrieve", retrieve_node)
    graph.add_node("answer", answer_node)
    graph.add_edge(START, "retrieve")
    graph.add_edge("retrieve", "answer")
    graph.add_edge("answer", END)
    return graph.compile()


def main() -> None:
    """Run the RAG CLI demo."""
    load_dotenv()
    model_name = os.getenv("MODEL_NAME", "gpt-4o-mini")
    data_path = os.getenv("RAG_DATA_PATH", "knowledge/langgraph_notes.txt")

    if not os.path.exists(data_path):
        raise FileNotFoundError(f"RAG 数据文件不存在: {data_path}")

    print("正在构建向量索引...")
    vectorstore = build_vectorstore(data_path, model_name)
    app = build_rag_graph(vectorstore, model_name)
    print("索引构建完成。输入 exit 退出。")

    while True:
        query = input("\n你: ").strip()
        if query.lower() in {"exit", "quit"}:
            break

        result = app.invoke({"query": query, "context": "", "answer": ""})
        print("\n助手:", result["answer"])


if __name__ == "__main__":
    main()

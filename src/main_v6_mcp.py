import argparse
import asyncio
import os

from dotenv import load_dotenv
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent


async def run() -> None:
    """Run MCP-enabled ReAct agent with filesystem server."""
    parser = argparse.ArgumentParser(description="LangGraph + MCP demo")
    parser.add_argument(
        "--mcp-root",
        default="knowledge",
        help="Directory exposed to filesystem MCP server",
    )
    args = parser.parse_args()

    load_dotenv()
    model_name = os.getenv("MODEL_NAME", "gpt-4o-mini")

    # Start a filesystem MCP server via stdio and expose `--mcp-root`.
    # Requires Node.js and npx on your machine.
    client = MultiServerMCPClient(
        {
            "filesystem": {
                "command": "npx",
                "args": [
                    "-y",
                    "@modelcontextprotocol/server-filesystem",
                    args.mcp_root,
                ],
                "transport": "stdio",
            }
        }
    )

    tools = await client.get_tools()
    llm = ChatOpenAI(model=model_name, temperature=0)
    agent = create_react_agent(llm, tools)

    print("MCP tools loaded:")
    for t in tools:
        print(f"- {t.name}")

    print("\n输入 exit 退出。你可以问：knowledge 目录下有哪些文件？")
    while True:
        user_text = input("\n你: ").strip()
        if user_text.lower() in {"exit", "quit"}:
            break

        result = await agent.ainvoke({"messages": [("user", user_text)]})
        print("助手:", result["messages"][-1].content)


if __name__ == "__main__":
    asyncio.run(run())

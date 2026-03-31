import argparse
import os

from dotenv import load_dotenv

from graph_builder import build_graph


def main() -> None:
    """Print Mermaid graph text and optionally save to file."""
    parser = argparse.ArgumentParser(description="Print LangGraph Mermaid diagram.")
    parser.add_argument(
        "--output",
        default="",
        help="Optional output file path, e.g. graph.mmd",
    )
    args = parser.parse_args()

    load_dotenv()
    model_name = os.getenv("MODEL_NAME", "gpt-4o-mini")
    graph = build_graph(model_name)

    mermaid = graph.get_graph().draw_mermaid()
    print("\n===== Mermaid Graph =====\n")
    print(mermaid)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(mermaid)
        print(f"\nGraph saved to: {args.output}")


if __name__ == "__main__":
    main()

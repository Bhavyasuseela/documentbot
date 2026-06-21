"""
main.py

Interactive command-line interface for the Document Q&A Bot.

Run with:
    python -m src.main
"""
from src.query import query_rag_pipeline


def format_citations(citations: list[dict]) -> str:
    """De-duplicates and formats citations for display."""
    seen = set()
    unique = []
    for c in citations:
        key = (c["source"], c["page"])
        if key not in seen:
            seen.add(key)
            unique.append(c)
    return ", ".join(f"{c['source']} (Page {c['page']})" for c in unique)


def main():
    print("=" * 60)
    print(" Document Q&A Bot  (RAG-powered, grounded in your documents)")
    print(" Type a question and press Enter. Type 'exit' to quit.")
    print("=" * 60)

    while True:
        user_query = input("\nYour question: ").strip()
        if user_query.lower() in {"exit", "quit"}:
            print("Goodbye!")
            break
        if not user_query:
            continue

        try:
            result = query_rag_pipeline(user_query)
        except Exception as e:
            print(f"\n[Error] {e}")
            continue

        print(f"\nAnswer:\n{result['answer']}")
        if result["citations"]:
            print(f"\nSources: {format_citations(result['citations'])}")


if __name__ == "__main__":
    main()

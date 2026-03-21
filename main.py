# main.py
# Runs the full RAG pipeline:
# Load → Embed → Chat

import os
from src.load_documents import load_news_documents
from src.embed_and_store import create_vector_store, load_vector_store
from src.query import ask


def main():
    print("\n" + "="*55)
    print("  RAG News Chat Pipeline")
    print("="*55 + "\n")

    # Step 1 — Load or create vector store
    if os.path.exists("chroma_db") and os.listdir("chroma_db"):
        print("[1/2] Loading existing vector store...")
        vector_store = load_vector_store()
    else:
        print("[1/2] Building vector store from news articles...")
        documents = load_news_documents()
        vector_store = create_vector_store(documents)

    # Step 2 — Interactive chat loop
    print("\n[2/2] Vector store ready! You can now ask questions.")
    print("Type 'quit' to exit.\n")

    # Sample questions to try
    print("Example questions to try:")
    print("  - What were the most negative news stories?")
    print("  - Summarize the key AI topics covered")
    print("  - Which stories had high confidence sentiment?")
    print("  - What positive developments were reported?\n")

    while True:
        question = input("You: ").strip()

        if not question:
            continue
        if question.lower() in ["quit", "exit", "q"]:
            print("Goodbye!")
            break

        result = ask(question, vector_store)

        print(f"\nAnswer: {result['answer']}")
        print(f"\nSources used:")
        for i, source in enumerate(result['sources'], 1):
            print(f"  {i}. {source}")
        print()


if __name__ == "__main__":
    main()
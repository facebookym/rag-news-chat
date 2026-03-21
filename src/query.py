# src/query.py
# The RAG engine — retrieves relevant articles then
# asks Groq LLM to answer based on those articles only

import sys
sys.path.append("..")
from groq import Groq
from config import GROQ_API_KEY

client = Groq(api_key=GROQ_API_KEY)


def ask(question, vector_store, top_k=4):
    """
    Full RAG query:
    1. Searches vector store for most relevant articles
    2. Builds a context from those articles
    3. Asks Groq LLM to answer using only that context
    """
    # Step 1 — Retrieve most relevant documents
    retriever = vector_store.as_retriever(search_kwargs={"k": top_k})
    relevant_docs = retriever.invoke(question)

    if not relevant_docs:
        return "No relevant articles found for your question."

    # Step 2 — Build context from retrieved articles
    context = "\n\n---\n\n".join([doc.page_content for doc in relevant_docs])

    # Step 3 — Ask LLM to answer using only the context
    prompt = f"""You are a helpful news analyst assistant.
Answer the user's question using ONLY the news articles provided below.
If the answer is not in the articles, say "I don't have enough information in the loaded articles to answer that."

NEWS ARTICLES:
{context}

QUESTION: {question}

ANSWER:"""

    response = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}],
        temperature=0.2
    )

    answer = response.choices[0].message.content.strip()

    # Show which articles were used as sources
    sources = [doc.metadata.get("title", "Unknown")[:60] for doc in relevant_docs]

    return {
        "answer": answer,
        "sources": sources
    }
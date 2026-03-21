# src/embed_and_store.py
# Converts documents into vector embeddings and
# stores them in a local ChromaDB vector database

from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import HuggingFaceEmbeddings


def get_embeddings():
    """
    Uses a free local embedding model from HuggingFace.
    Downloads once (~90MB), then runs fully offline.
    """
    print("Loading embedding model (first run downloads ~90MB)...")
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )
    return embeddings


def create_vector_store(documents, persist_dir="chroma_db"):
    """
    Embeds all documents and saves them to ChromaDB.
    ChromaDB is a free local vector database — no cloud needed.
    """
    embeddings = get_embeddings()

    print(f"Embedding {len(documents)} documents into ChromaDB...")
    vector_store = Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        persist_directory=persist_dir
    )

    print(f"Vector store saved to {persist_dir}/")
    return vector_store


def load_vector_store(persist_dir="chroma_db"):
    """
    Loads an existing ChromaDB vector store from disk.
    Use this on subsequent runs to skip re-embedding.
    """
    embeddings = get_embeddings()
    vector_store = Chroma(
        persist_directory=persist_dir,
        embedding_function=embeddings
    )
    print(f"Loaded existing vector store from {persist_dir}/")
    return vector_store
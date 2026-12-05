"""
Utilities for retrieving relevant chunks from ChromaDB.

Provides access to the persistent research-paper collection and
returns retrieved chunks with their source metadata.
"""


from langchain_chroma import Chroma
from app.services import embeddings as embedding_service

def get_vectorstore() -> Chroma:
    """Open the existing persistent ChromaDB collection"""

    return Chroma(
        collection_name=embedding_service.COLLECTION_NAME,
        embedding_function=embedding_service.get_embeddings(),
        persist_directory=embedding_service.DB_NAME,
    )

def retrieve_chunks(query: str, k: int = 4) -> list[dict]:
    """
    Retrieve the k most relevant chunks for a user query.

    Returns the chunk text and its source metadata.
    """

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Query must be a non-empty string.")

    if k < 1:
        raise ValueError("k must be at least 1.")

    vectorstore = get_vectorstore()

    results = vectorstore.similarity_search(
        query=query,
        k=k,
    )

    retrieved_chunks = []

    for document in results:
        retrieved_chunks.append({
            "chunk_text": document.page_content,
            "source": document.metadata.get("source"),
            "type": document.metadata.get("type"),
            "page_number": document.metadata.get("page_number"),
        })

    return retrieved_chunks
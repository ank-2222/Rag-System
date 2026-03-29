from typing import List, Dict

from app.llm.embeddings import GeminiEmbeddingFunction

_query_ef = None


def _get_query_ef():
    global _query_ef
    if _query_ef is None:
        _query_ef = GeminiEmbeddingFunction(task_type="RETRIEVAL_QUERY")
    return _query_ef


def retrieve_chunks(collection, query: str, top_k: int = 2) -> List[Dict]:
    """Query ChromaDB collection with proper query embeddings and return top-k chunks."""
    query_embedding = _get_query_ef()([query])
    results = collection.query(query_embeddings=query_embedding, n_results=top_k)

    chunks = []
    if results and results["documents"] and results["documents"][0]:
        for i, doc in enumerate(results["documents"][0]):
            metadata = results["metadatas"][0][i] if results["metadatas"] else {}
            distance = results["distances"][0][i] if results["distances"] else None
            chunk_id = results["ids"][0][i] if results["ids"] else None
            chunks.append({
                "text": doc,
                "metadata": metadata,
                "distance": distance,
                "id": chunk_id,
            })

    return chunks

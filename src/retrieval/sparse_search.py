from qdrant_client import models
from src.indexing.index_chunks import get_client, embed, EmbeddingTaskType

def sparse_search(query: str, collection_name: str, top_k: int):
    client = get_client()

    if not query:
        raise ValueError("Query cannot be empty")

    if top_k <= 0:
        raise ValueError("Top-k must be greater than zero")

    response = client.query_points(
        collection_name=collection_name,
        query=models.Document(
            text=query,
            model="Qdrant/bm25"
        ),
        using="sparse",
        limit=top_k
    )

    return response.points
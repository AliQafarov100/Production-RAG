from qdrant_client import models
from src.indexing.index_chunks import get_client, embed, EmbeddingTaskType

def hybrid_search(query: str, collection_name: str, task_type: EmbeddingTaskType, top_k: int) -> list[models.ScoredPoint]:
    client = get_client()

    if not query:
        raise ValueError("Query cannot be empty!")

    if top_k <= 0:
        raise ValueError("Top-k must be greater than zero!")

    query_vector = embed(
        texts=[query],
        task_type=task_type,
        batch_size=1
    )[0]

    response = client.query_points(
        collection_name=collection_name,
        prefetch=[
            models.Prefetch(
                query=query_vector,
                using="dense",
                limit=top_k
            ),
            models.Prefetch(
                query=models.Document(
                    text=query,
                    model="Qdrant/bm25"
                ),
                using="sparse",
                limit=top_k
            )
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=top_k
    )

    return response.points
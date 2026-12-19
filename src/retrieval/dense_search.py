from qdrant_client import models
from src.indexing.index_chunks import get_client, embed, EmbeddingTaskType



def dense_search(query: str, collection_name: str, top_k: int) -> list[models.ScoredPoint]:
    client = get_client()

    if not query:
        raise ValueError("Query cannot be empty!")

    if top_k <= 0:
        raise ValueError("Top-k must be greater than zero!")
    
    # Convert query to vector
    query_vector = embed(
        texts=[query.strip()], 
        task_type=EmbeddingTaskType.RETRIEVAL_QUERIES, 
        batch_size=1,
    )[0]

    response = client.query_points(
        collection_name=collection_name,
        query=query_vector,
        using="dense",
        limit=top_k,
        with_payload=True
    )

    return response.points

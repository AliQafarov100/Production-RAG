from qdrant_client import QdrantClient, models
from src.config import settings
from src.indexing.embeddings import embed, EmbeddingTaskType
from functools import lru_cache
import uuid


@lru_cache(maxsize=1)
def get_client() -> QdrantClient:
    """Create QdrantClient at once and reuse it"""
    return QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key)

def create_collection(collection_name: str) -> QdrantClient:
    client = get_client()
    if not client.collection_exists(collection_name=settings.database_name):
        collection = client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=settings.embedding_dimension,
                    distance=models.Distance.COSINE,
                    hnsw_config=models.HnswConfigDiff(
                        m=16,
                        ef_construct=200,
                        full_scan_threshold=10000
                    )
                ),
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(
                    modifier=models.Modifier.IDF
                )
            }
        )
        return collection
    
    return {f"Such collection exists already"}


def index_chunks(chunks: list[str], task_type: EmbeddingTaskType, batch_size: int):
    client = get_client()
    vectors = embed([c["text"] for c in chunks], task_type, batch_size)
    client.upsert(
        collection_name=settings.database_name,
        points=[
            models.PointStruct(
                id=uuid.uuid5(
                    uuid.NAMESPACE_URL,
                    f"{c["metadata"]['document_id']}:{c["metadata"]['chunk_index']}"
                ),
                vector={
                    "dense": vector,
                    "sparse": models.Document(
                        text=c,
                        model="Qdrant/bm25"
                    )
                },
                payload={"text": c["text"], "metadata": c["metadata"]},
            )
            for c, vector in zip(chunks, vectors)
        ]
    )
        


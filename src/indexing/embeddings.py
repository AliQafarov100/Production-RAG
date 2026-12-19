from enum import StrEnum
from google import genai
from google.genai import types
from functools import lru_cache


from src.config import settings
import os

class EmbeddingTaskType(StrEnum):
    RETRIEVAL_DOCUMENTS = "RETRIEVAL_DOCUMENT"
    RETRIEVAL_QUERIES = "RETRIEVAL_QUERY"

@lru_cache(maxsize=1)
def get_client() -> genai.Client:
    """Once create the client and reuse it"""
    return genai.Client(api_key=settings.chat_model_api_key)



def embed_batch(batch: list[str], task_type: EmbeddingTaskType) -> list[list[float]]:
    client = get_client()
    response = client.models.embed_content(
        model=settings.embedding_model,
        contents=batch,
        config=types.EmbedContentConfig(
            task_type=task_type.value,
            output_dimensionality=settings.embedding_dimension
        )
    )
        
    return [embedding.values for embedding in response.embeddings]


def embed(texts: list[str], task_type: EmbeddingTaskType, batch_size: int) -> list[list[float]]:
    if not texts:
        return []
    
    vectors: list[list[float]] = []
    for start in range(0, len(texts), batch_size):
        v = embed_batch(texts[start:start + batch_size], task_type=task_type)
        vectors.extend(v)

    return [v for v in vectors]

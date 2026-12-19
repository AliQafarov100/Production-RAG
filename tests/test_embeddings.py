
from src.ingestion.chunker import chunks_all
from src.indexing.embeddings import embed, EmbeddingTaskType
from src.config import PATH_ROOT, settings

chunks = chunks_all(PATH_ROOT)

texts = [chunk["text"] for chunk in chunks[:10]]

vectors = embed(
    texts=texts,
    task_type=EmbeddingTaskType.RETRIEVAL_DOCUMENTS,
    batch_size=5,
)

print("Number of texts:", len(texts))
print("Number of embeddings:", len(vectors))
print("Embedding dimensions:", len(vectors[0]))

assert len(texts) == len(vectors)
assert all(
    len(vector) == settings.embedding_dimension
    for vector in vectors
)

print("Embedding validation successful!")

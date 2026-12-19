import uuid

from qdrant_client import QdrantClient, models

from src.config import settings


def test_qdrant_connection_and_indexing():
    client = QdrantClient(
        url=settings.qdrant_url,
        api_key=settings.qdrant_api_key,
    )

    collection_name = f"test_rag_{uuid.uuid4().hex[:8]}"

    try:
        # 1. Create a temporary collection
        client.create_collection(
            collection_name=collection_name,
            vectors_config={
                "dense": models.VectorParams(
                    size=settings.embedding_dimension,
                    distance=models.Distance.COSINE,
                )
            },
            sparse_vectors_config={
                "sparse": models.SparseVectorParams(
                    modifier=models.Modifier.IDF
                )
            },
        )

        # 2. Verify collection exists
        assert client.collection_exists(collection_name)

        # 3. Insert a test point
        point_id = str(uuid.uuid4())

        client.upsert(
            collection_name=collection_name,
            points=[
                models.PointStruct(
                    id=point_id,
                    vector={
                        "dense": [0.1] * settings.embedding_dimension,
                        "sparse": models.SparseVector(
                            indices=[1, 3, 5],
                            values=[0.5, 0.8, 0.3],
                        ),
                    },
                    payload={
                        "text": "Qdrant integration test",
                        "source": "test",
                    },
                )
            ],
            wait=True,
        )

        # 4. Verify point count
        count = client.count(
            collection_name=collection_name,
            exact=True,
        )
        assert count.count == 1

        # 5. Retrieve inserted point
        points, next_offset = client.scroll(
            collection_name=collection_name,
            limit=10,
            with_payload=True,
            with_vectors=True,
        )

        assert len(points) == 1
        assert points[0].id == point_id
        assert points[0].payload["text"] == "Qdrant integration test"

        # 6. Verify named vectors
        assert "dense" in points[0].vector
        assert "sparse" in points[0].vector
        assert len(points[0].vector["dense"]) == settings.embedding_dimension

    finally:
        # 7. Clean up temporary collection
        if client.collection_exists(collection_name):
            client.delete_collection(collection_name)

        client.close()
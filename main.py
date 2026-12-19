from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_text_splitters import (
    Language,
    RecursiveCharacterTextSplitter,
    MarkdownHeaderTextSplitter
)
from src.ingestion.chunker import chunks_all
from src.evaluation.evaluate_retrieval import run_evaluation
from src.indexing.index_chunks import create_collection, index_chunks
from src.indexing.embeddings import EmbeddingTaskType as em
from src.config import settings
from src.evaluation.dataset import load_dataset

# from qdrant_client import QdrantClient, models
from enum import StrEnum
from google import genai
from google.genai import types

from dotenv import load_dotenv
from pathlib import Path
import os


load_dotenv()

EMBEDDING_MODEL = "gemini-embedding-001"
DIMENSIONS = 1536
CHAT_MODEL = "gemini-3.8-flash"

GEMINI_API_KEY = os.environ.get("GEMINI_API_KEY")
QDRANT_URL = os.getenv("QDRANT_URL")
QDRANT_API_KEY = os.getenv("QDRANT_API_KEY")


BASE_URL = "https://fastapi.tiangolo.com"

DB_NAME = "production_vector_store"


class EmbeddingTaskType(StrEnum):
    RETRIEVAL_DOCUMENTS = "RETRIEVAL_DOCUMENTS"
    RETRIEVAL_QUERIES = "RETRIEVAL_QUERIES"




# def embed(texts: list[str], task_type: EmbeddingTaskType):
#     with genai.Client(api_key=os.environ["GEMINI_API_KEY"]) as client:
#         response = client.models.embed_content(
#             model=EMBEDDING_MODEL,
#             contents=texts,
#             config=types.EmbedContentConfig(
#                 task_type=task_type,
#                 output_dimensionality=DIMENSIONS
#             )
#         )
#     return [embedding.values for embedding in response.embeddings]




if __name__ == "__main__":
    dataset_path="datasets/evaluation/fastapi_retrieval_eval_v1.json"
    documents = load_dataset(dataset_path)

    chunks = chunks_all()

    collection_name = "evaluation_db"

    # create_collection(collection_name=collection_name)

    index_chunks(
        chunks=chunks, 
        task_type=em.RETRIEVAL_DOCUMENTS, 
        batch_size=32, 
    )

    report = run_evaluation(
        dataset_path=dataset_path, 
        collection_name="evaluation_db"
    )

    print("Retrieve metrics:")
    print(report["metrics"])
    print(f"Average latency: {report['average_latency']:.2f} ms")


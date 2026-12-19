from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent.parent
PATH_ROOT = BASE_DIR / "data" / "docs" / "tutorial"

class Settings(BaseSettings):
    chat_model_api_key: str
    qdrant_api_key: str
    qdrant_url: str
    embedding_dimension: int = 1536
    embedding_model: str = "gemini-embedding-001"
    batch_size: int = 128
    database_name: str = "production_rag_db"
    base_url: str = "https://fastapi.tiangolo.com"

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        case_sensitive=False,
        extra="ignore"
    )


settings = Settings()



from functools import lru_cache
from pathlib import Path

from pydantic import AliasChoices, Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "FastAPI RAG Mini-App"
    environment: str = "local"
    debug: bool = False
    data_dir: Path = Path("data")
    chroma_dir: Path = Path("data/chroma")
    chroma_collection: str = "gemini_document_chunks"
    gemini_api_key: str | None = Field(
        default=None,
        validation_alias=AliasChoices("GEMINI_API_KEY", "RAG_APP_GEMINI_API_KEY"),
    )
    embedding_model: str = "gemini-embedding-001"
    chat_model: str = "gemini-2.5-flash-lite"

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="RAG_APP_",
        extra="ignore",
    )


@lru_cache
def get_settings() -> Settings:
    return Settings()

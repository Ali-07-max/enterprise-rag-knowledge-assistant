"""Centralized application configuration."""

from pathlib import Path
from typing import Literal

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Environment-driven configuration for Enterprise RAG."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    app_name: str = "Enterprise RAG Knowledge Assistant"

    sqlite_path: Path = Path("./data/metadata.sqlite3")
    # Document metadata database selection.
    registry_backend: Literal["sqlite", "postgres"] = "sqlite"
    postgres_dsn: SecretStr = SecretStr("")
    postgres_connect_timeout: int = 10
    upload_directory: Path = Path("./data/uploads")
    max_file_bytes: int = 20 * 1024 * 1024

    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: SecretStr = SecretStr("")
    qdrant_collection: str = "enterprise_knowledge"
    qdrant_timeout: float = 10.0
    # Frontend CORS configuration.
    cors_allowed_origins: list[str] = ["http://localhost:5173"]
    embedding_model: str = "BAAI/bge-small-en-v1.5"
    embedding_dimensions: int = 384

    reranker_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"
    reranker_threads: int = 2
    min_rerank_score: float | None = None
    enable_reranker: bool = True

    # LLM provider selection.
    llm_provider: Literal["ollama", "gemini", "openai"] = "ollama"
    llm_timeout_seconds: float = 300.0

    # Existing Ollama configuration.
    llm_base_url: str = "http://localhost:11434/v1"
    llm_api_key: str = "ollama"
    llm_model: str = "qwen3.5:4b"

    # Google Gemini configuration.
    gemini_api_key: SecretStr = SecretStr("")
    gemini_base_url: str = "https://generativelanguage.googleapis.com/v1beta/openai/"
    gemini_model: str = "gemini-3.5-flash-lite"
    gemini_reasoning_effort: Literal["minimal", "low", "medium", "high"] = "minimal"

    # OpenAI configuration.
    openai_api_key: SecretStr = SecretStr("")
    openai_base_url: str = "https://api.openai.com/v1"
    openai_model: str = "gpt-6-luna"

    dense_retrieval_limit: int = 20
    sparse_retrieval_limit: int = 20
    candidate_limit: int = 20
    final_context_limit: int = 5

    chunk_size: int = 1000
    chunk_overlap: int = 150

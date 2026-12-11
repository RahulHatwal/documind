"""Central configuration. Every tunable knob lives here so evals can sweep them."""

from functools import lru_cache
from typing import Literal

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")

    # --- LLM provider -------------------------------------------------------
    llm_provider: Literal["azure", "openai", "fake"] = "azure"
    # Azure OpenAI
    azure_openai_endpoint: str = ""
    azure_openai_api_key: str = ""
    azure_openai_api_version: str = "2024-10-21"
    azure_chat_deployment: str = "gpt-4o-mini"
    azure_embedding_deployment: str = "text-embedding-3-small"
    # OpenAI
    openai_api_key: str = ""
    openai_chat_model: str = "gpt-4o-mini"
    openai_embedding_model: str = "text-embedding-3-small"
    embedding_dim: int = 1536
    temperature: float = 0.0

    # --- Vector store -------------------------------------------------------
    qdrant_url: str = ""  # empty -> embedded local mode (qdrant_path)
    qdrant_path: str = "./data/qdrant"
    qdrant_api_key: str = ""
    collection_name: str = "documind_chunks"

    # --- Ingestion ----------------------------------------------------------
    chunking_strategy: Literal["semantic", "recursive"] = "semantic"
    chunk_size: int = 1000  # chars, hard upper bound for both strategies
    chunk_overlap: int = 150  # recursive only
    semantic_breakpoint_percentile: float = 90.0
    min_chunk_chars: int = 200
    upload_dir: str = "./data/uploads"
    max_upload_mb: int = 25

    # --- Retrieval ----------------------------------------------------------
    retrieval_mode: Literal["hybrid", "dense", "sparse"] = "hybrid"
    prefetch_k: int = 30  # candidates per retriever before fusion
    fused_k: int = 20  # after RRF fusion, before rerank
    top_k: int = 6  # final chunks handed to the agent
    reranker: Literal["cross_encoder", "llm", "none"] = "cross_encoder"
    cross_encoder_model: str = "Xenova/ms-marco-MiniLM-L-6-v2"

    # --- Agent --------------------------------------------------------------
    max_retrieval_attempts: int = 2
    min_relevant_chunks: int = 2
    enable_web_search: bool = True
    tavily_api_key: str = ""
    enable_self_check: bool = True

    # --- Guardrails ---------------------------------------------------------
    enable_guardrails: bool = True
    max_question_chars: int = 2000

    # --- Auth ---------------------------------------------------------------
    jwt_secret: str = "change-me-in-production"
    jwt_algorithm: str = "HS256"
    jwt_expire_minutes: int = 60 * 12
    users_db_path: str = "./data/users.db"
    checkpoint_db_path: str = "./data/checkpoints.db"

    cors_origins: str = "http://localhost:5173"


@lru_cache
def get_settings() -> Settings:
    return Settings()

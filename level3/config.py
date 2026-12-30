"""Application configuration loaded from environment variables and .env."""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

BASE_DIR = Path(__file__).resolve().parent

_INSECURE_SECRET_PLACEHOLDERS = frozenset(
    {
        "dev-insecure-secret-change-me",
        "change-me-to-a-long-random-secret-in-production",
    }
)
_MIN_PROD_SECRET_LENGTH = 32


class Settings(BaseSettings):
    """Typed application settings for Level 3 (Production RAG)."""

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Gemini API
    gemini_api_key: str = Field(default="", repr=False)
    gemini_model_fast: str = "gemini-3.8-flash"
    gemini_model_strong: str = "gemini-4-helium"
    # Ordered comma-separated fallback chain of 5 full-power (non-lite) models
    gemini_fallback_models: str = (
        "gemini-4-helium,gemini-3-flash-preview,gemini-3.8-flash,gemini-4-hydrogen,gemini-3.6-flash"
    )
    # Embeddings (Level 2/3 RAG)
    gemini_embed_model: str = "gemini-embedding-001"
    gemini_embed_dim: int = 768
    embed_batch_size: int = 64

    # App & Security
    app_env: str = "development"
    secret_key: str = Field(default="dev-insecure-secret-change-me", repr=False)
    access_token_expire_minutes: int = 60
    database_url: str = f"sqlite:///{(BASE_DIR / 'study_companion.db').as_posix()}"
    cors_origins: str = (
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:8080,http://127.0.0.1:8080"
    )

    # Cost, Upload & RAG Limits (Level 3)
    max_source_chars: int = 500_000
    max_upload_mb: int = 10
    max_pdf_pages: int = 150
    max_docx_uncompressed_mb: int = 50
    max_chunks_per_source: int = 500
    short_source_max_tokens: int = 4_000
    digest_section_max_tokens: int = 2_500
    chunk_size_tokens: int = 450
    chunk_overlap_tokens: int = 80
    rag_top_k: int = 6
    rag_min_score: float = 0.25
    rag_context_max_tokens: int = 3_500
    # Level 3 Phase 1: FAISS + Hybrid Search (BM25 + RRF)
    vector_store_backend: str = "faiss"  # "faiss" or "sqlite-numpy"
    retrieval_mode: str = "hybrid"  # "hybrid", "vector", or "bm25"
    rrf_k: int = 60
    hybrid_vector_weight: float = 1.0
    hybrid_bm25_weight: float = 1.0
    hybrid_candidate_multiplier: int = 3
    # Level 3 Phase 2: Query Rewriting & Reranking
    query_rewrite_enabled: bool = True
    query_rewrite_max_history_messages: int = 6
    reranker_mode: str = "lexical"  # "lexical", "llm", or "none"
    rerank_candidate_multiplier: int = 3
    # Level 3 Phase 3: Groundedness Checking
    groundedness_mode: str = "heuristic"  # "heuristic", "llm", or "none"
    groundedness_threshold: float = 0.65
    # Level 3 Phase 4: LangGraph Workflow
    rag_max_rewrite_retries: int = 1
    rag_max_regen_retries: int = 1
    # Level 3 Phase 7: Voice Assistant (Gemini STT)
    voice_enabled: bool = True
    max_audio_mb: int = 10
    chat_history_turns: int = 10
    rate_limit_auth_per_min: int = 10
    rate_limit_ai_per_min: int = 20

    @model_validator(mode="after")
    def validate_production_secret(self) -> "Settings":
        """Refuse to start in production with a missing, short, or placeholder SECRET_KEY."""
        if self.app_env.strip().lower() == "production":
            cleaned = self.secret_key.strip()
            if (
                len(cleaned) < _MIN_PROD_SECRET_LENGTH
                or cleaned in _INSECURE_SECRET_PLACEHOLDERS
                or cleaned.lower().startswith("change-me")
            ):
                raise ValueError(
                    "SECRET_KEY must be a random value of at least 32 characters in production."
                )
        return self

    @property
    def gemini_fallback_model_list(self) -> list[str]:
        """Return configured fallback Gemini models as a stripped, deduplicated list."""
        seen: dict[str, None] = {}
        for model in self.gemini_fallback_models.split(","):
            cleaned = model.strip()
            if cleaned:
                seen.setdefault(cleaned, None)
        return list(seen.keys())

    @property
    def cors_origin_list(self) -> list[str]:
        """Return configured CORS origins as a stripped list."""
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    """Return cached settings instance."""
    return Settings()

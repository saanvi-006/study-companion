"""FastAPI application entrypoint for Study Companion Level 3 (Production RAG)."""

from __future__ import annotations

import logging
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Annotated

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from sqlalchemy import text
from sqlalchemy.orm import Session

from auth import SlidingWindowRateLimiter, TokenRevocationStore
from auth import router as auth_router
from config import Settings, get_settings
from export import router as export_router
from llm import GeminiClient, LLMClient
from models import create_db_engine, create_session_factory, get_db, init_db
from rag.faiss_store import FAISS_AVAILABLE, FAISS_UNAVAILABLE_REASON, FAISSVectorStore
from rag.vector_store import SQLiteNumpyVectorStore, VectorStore
from services.chat import router as chat_router
from services.settings import router as settings_router
from services.sources import router as sources_router
from services.study_tools import router as study_tools_router
from services.voice import router as voice_router

logger = logging.getLogger(__name__)


class HealthResponse(BaseModel):
    """Health check response schema."""

    status: str
    level: int
    database: str
    vector_store: str
    retrieval_mode: str
    reranker_mode: str
    query_rewrite_enabled: bool
    groundedness_mode: str
    langgraph_enabled: bool
    voice_enabled: bool
    embedding_model: str
    embedding_dim: int


def _build_default_vector_store(settings: Settings) -> tuple[VectorStore, str]:
    backend = settings.vector_store_backend.strip().lower()
    if backend == "sqlite-numpy":
        return SQLiteNumpyVectorStore(), "sqlite-numpy"
    if FAISS_AVAILABLE:
        return FAISSVectorStore(), "faiss"
    logger.warning(
        "FAISS unavailable on this host (%s); falling back to exact SQLiteNumpyVectorStore. "
        "Linux/Docker deployments will use FAISS IndexFlatIP automatically.",
        FAISS_UNAVAILABLE_REASON,
    )
    return SQLiteNumpyVectorStore(), "sqlite-numpy"


def create_app(
    custom_settings: Settings | None = None,
    llm_client: LLMClient | None = None,
    vector_store: VectorStore | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = custom_settings or get_settings()
    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)
    resolved_store, resolved_backend = (
        (vector_store, type(vector_store).__name__.lower())
        if vector_store is not None
        else _build_default_vector_store(settings)
    )

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        init_db(application.state.engine)
        yield
        application.state.engine.dispose()

    application = FastAPI(
        title="Study Companion API (Level 3 — Production RAG)",
        version="0.3.0",
        lifespan=lifespan,
    )
    application.state.settings = settings
    application.state.engine = engine
    application.state.session_factory = session_factory
    application.state.rate_limiter = SlidingWindowRateLimiter()
    application.state.token_revocations = TokenRevocationStore()
    application.state.llm_client = llm_client or GeminiClient(settings)
    application.state.vector_store = resolved_store
    application.state.vector_store_backend = resolved_backend

    application.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_origin_list,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.middleware("http")
    async def add_security_headers(request: Request, call_next):
        response = await call_next(request)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        return response

    application.include_router(auth_router)
    application.include_router(sources_router)
    application.include_router(chat_router)
    application.include_router(study_tools_router)
    application.include_router(export_router)
    application.include_router(settings_router)
    application.include_router(voice_router)

    @application.get("/api/health", response_model=HealthResponse, tags=["health"])
    def health_check(db: Annotated[Session, Depends(get_db)]) -> HealthResponse:
        """Verify API liveness, database connectivity, and Production RAG config."""
        db.execute(text("SELECT 1"))
        return HealthResponse(
            status="ok",
            level=3,
            database="connected",
            vector_store=resolved_backend,
            retrieval_mode=settings.retrieval_mode,
            reranker_mode=settings.reranker_mode,
            query_rewrite_enabled=settings.query_rewrite_enabled,
            groundedness_mode=settings.groundedness_mode,
            langgraph_enabled=True,
            voice_enabled=settings.voice_enabled,
            embedding_model=settings.gemini_embed_model,
            embedding_dim=settings.gemini_embed_dim,
        )

    return application


app = create_app()

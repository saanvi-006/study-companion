"""FastAPI application entrypoint for Study Companion Level 2 (Document RAG)."""

from __future__ import annotations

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
from rag.vector_store import SQLiteNumpyVectorStore, VectorStore
from services.chat import router as chat_router
from services.settings import router as settings_router
from services.sources import router as sources_router
from services.study_tools import router as study_tools_router


class HealthResponse(BaseModel):
    """Health check response schema."""

    status: str
    level: int
    database: str
    vector_store: str
    embedding_model: str
    embedding_dim: int


def create_app(
    custom_settings: Settings | None = None,
    llm_client: LLMClient | None = None,
    vector_store: VectorStore | None = None,
) -> FastAPI:
    """Create and configure the FastAPI application."""
    settings = custom_settings or get_settings()
    engine = create_db_engine(settings.database_url)
    session_factory = create_session_factory(engine)

    @asynccontextmanager
    async def lifespan(application: FastAPI) -> AsyncIterator[None]:
        init_db(application.state.engine)
        yield
        application.state.engine.dispose()

    application = FastAPI(
        title="Study Companion API (Level 2 — Document RAG)",
        version="0.2.0",
        lifespan=lifespan,
    )
    application.state.settings = settings
    application.state.engine = engine
    application.state.session_factory = session_factory
    application.state.rate_limiter = SlidingWindowRateLimiter()
    application.state.token_revocations = TokenRevocationStore()
    application.state.llm_client = llm_client or GeminiClient(settings)
    application.state.vector_store = vector_store or SQLiteNumpyVectorStore()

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

    @application.get("/api/health", response_model=HealthResponse, tags=["health"])
    def health_check(db: Annotated[Session, Depends(get_db)]) -> HealthResponse:
        """Verify API liveness, database connectivity, and RAG configuration."""
        db.execute(text("SELECT 1"))
        return HealthResponse(
            status="ok",
            level=2,
            database="connected",
            vector_store="sqlite-numpy",
            embedding_model=settings.gemini_embed_model,
            embedding_dim=settings.gemini_embed_dim,
        )

    return application


app = create_app()

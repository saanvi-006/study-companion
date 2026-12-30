"""Level 3 smoke tests for config, database tables, FAISS + hybrid config, and health."""

from fastapi.testclient import TestClient
from sqlalchemy import inspect

from rag.faiss_store import FAISS_AVAILABLE


def test_health_endpoint_returns_ok(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["level"] == 3
    assert body["database"] == "connected"
    assert body["vector_store"] == ("faiss" if FAISS_AVAILABLE else "sqlite-numpy")
    assert body["retrieval_mode"] == "hybrid"
    assert body["reranker_mode"] == "lexical"
    assert body["query_rewrite_enabled"] is True
    assert body["groundedness_mode"] == "heuristic"
    assert body["langgraph_enabled"] is True
    assert body["voice_enabled"] is True
    assert body["embedding_model"] == "gemini-embedding-001"
    assert body["embedding_dim"] == 768


def test_database_tables_created(client: TestClient) -> None:
    inspector = inspect(client.app.state.engine)
    tables = set(inspector.get_table_names())
    expected = {
        "users",
        "user_settings",
        "sources",
        "document_chunks",
        "conversations",
        "conversation_sources",
        "messages",
        "artifacts",
    }
    assert expected.issubset(tables)

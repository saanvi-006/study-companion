"""Milestone 1 smoke tests for config, database tables, and health endpoint."""

from fastapi.testclient import TestClient
from sqlalchemy import inspect


def test_health_endpoint_returns_ok(client: TestClient) -> None:
    response = client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "level": 1,
        "database": "connected",
    }


def test_database_tables_created(client: TestClient) -> None:
    inspector = inspect(client.app.state.engine)
    tables = set(inspector.get_table_names())
    expected = {
        "users",
        "user_settings",
        "sources",
        "conversations",
        "messages",
        "artifacts",
    }
    assert expected.issubset(tables)

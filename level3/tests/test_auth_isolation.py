"""Milestone 2 tests for authentication, token expiry/revocation, rate limiting, and isolation."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path

import jwt
from fastapi import HTTPException
from fastapi.testclient import TestClient
from pytest import raises
from sqlalchemy import select

from auth import create_access_token, require_owner
from config import Settings
from main import create_app
from models import Artifact, Conversation, Source, User, UserSettings


def _signup(client: TestClient, email: str, password: str = "StrongPass123!", name: str = "User"):
    return client.post(
        "/api/auth/signup",
        json={"email": email, "password": password, "display_name": name},
    )


def test_signup_hashes_password_and_creates_default_settings(client: TestClient) -> None:
    res = _signup(client, "Alice@Example.com", "SecretPass123!", "Alice")
    assert res.status_code == 201
    body = res.json()
    assert body["token_type"] == "bearer"
    assert body["user"]["email"] == "alice@example.com"
    assert "password_hash" not in body["user"]

    with client.app.state.session_factory() as db:
        user = db.scalar(select(User).where(User.email == "alice@example.com"))
        assert user is not None
        assert user.password_hash != "SecretPass123!"
        assert user.password_hash.startswith("$argon2")
        settings_row = db.get(UserSettings, user.id)
        assert settings_row is not None
        assert settings_row.theme == "light"


def test_duplicate_signup_rejected(client: TestClient) -> None:
    first = _signup(client, "bob@example.com")
    assert first.status_code == 201
    second = _signup(client, "bob@example.com")
    assert second.status_code == 409


def test_login_generic_errors_on_wrong_email_or_password(client: TestClient) -> None:
    _signup(client, "carol@example.com", "CorrectPass123!", "Carol")

    bad_pw = client.post(
        "/api/auth/login",
        json={"email": "carol@example.com", "password": "WrongPassword!"},
    )
    bad_email = client.post(
        "/api/auth/login",
        json={"email": "nobody@example.com", "password": "WrongPassword!"},
    )
    assert bad_pw.status_code == 401
    assert bad_email.status_code == 401
    assert bad_pw.json()["detail"] == bad_email.json()["detail"] == "Invalid email or password."


def test_protected_routes_require_valid_non_expired_token(
    client: TestClient,
    test_settings: Settings,
) -> None:
    assert client.get("/api/auth/me").status_code == 401
    assert client.post("/api/auth/logout").status_code == 401

    bad_headers = {"Authorization": "Bearer not-a-real-token"}
    assert client.get("/api/auth/me", headers=bad_headers).status_code == 401

    signup_res = _signup(client, "dave@example.com", "Pass12345!", "Dave")
    user_id = signup_res.json()["user"]["id"]

    expired_payload = {
        "sub": user_id,
        "jti": "expired-jti",
        "iat": int((datetime.now(UTC) - timedelta(hours=2)).timestamp()),
        "exp": int((datetime.now(UTC) - timedelta(minutes=5)).timestamp()),
    }
    expired_token = jwt.encode(expired_payload, test_settings.secret_key, algorithm="HS256")
    res = client.get("/api/auth/me", headers={"Authorization": f"Bearer {expired_token}"})
    assert res.status_code == 401
    assert "expired" in res.json()["detail"].lower()


def test_logout_revokes_only_logged_out_token(client: TestClient) -> None:
    token_a = _signup(client, "usera@example.com", "Pass12345!", "User A").json()["access_token"]
    token_b = _signup(client, "userb@example.com", "Pass12345!", "User B").json()["access_token"]

    logout_res = client.post("/api/auth/logout", headers={"Authorization": f"Bearer {token_a}"})
    assert logout_res.status_code == 200

    me_a = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token_a}"})
    assert me_a.status_code == 401
    me_b = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token_b}"})
    assert me_b.status_code == 200
    assert me_b.json()["email"] == "userb@example.com"


def test_auth_rate_limiting_returns_429(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        secret_key="rate-limit-test-secret",
        database_url=f"sqlite:///{(tmp_path / 'rl.db').as_posix()}",
        rate_limit_auth_per_min=3,
    )
    app = create_app(settings)
    with TestClient(app) as rl_client:
        for idx in range(3):
            res = rl_client.post(
                "/api/auth/login",
                json={"email": f"u{idx}@example.com", "password": "pw"},
            )
            assert res.status_code == 401

        blocked = rl_client.post(
            "/api/auth/login",
            json={"email": "u4@example.com", "password": "pw"},
        )
        assert blocked.status_code == 429


def test_ai_rate_limiting_is_per_user(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        secret_key="ai-rl-secret",
        database_url=f"sqlite:///{(tmp_path / 'ai_rl.db').as_posix()}",
        rate_limit_ai_per_min=2,
    )
    app = create_app(settings)
    limiter = app.state.rate_limiter
    limiter.check("ai:user-a", settings.rate_limit_ai_per_min)
    limiter.check("ai:user-a", settings.rate_limit_ai_per_min)
    with raises(HTTPException) as exc_info:
        limiter.check("ai:user-a", settings.rate_limit_ai_per_min)
    assert exc_info.value.status_code == 429

    # User B has an independent quota
    limiter.check("ai:user-b", settings.rate_limit_ai_per_min)


def test_per_user_data_isolation_across_models(client: TestClient) -> None:
    res_a = _signup(client, "alice.iso@example.com", "Pass12345!", "Alice")
    res_b = _signup(client, "bob.iso@example.com", "Pass12345!", "Bob")
    user_a_id = res_a.json()["user"]["id"]
    user_b_id = res_b.json()["user"]["id"]
    token_a = res_a.json()["access_token"]
    token_b = res_b.json()["access_token"]

    # Token scoping on /api/auth/me
    me_a = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token_a}"})
    me_b = client.get("/api/auth/me", headers={"Authorization": f"Bearer {token_b}"})
    assert me_a.json()["id"] == user_a_id
    assert me_b.json()["id"] == user_b_id

    # Seed User B's source, conversation, and artifact and ensure User A cannot access them
    with client.app.state.session_factory() as db:
        src = Source(
            user_id=user_b_id,
            title="Bob Notes",
            raw_text="Private study text",
            content_hash="abc123",
            char_count=18,
            estimated_tokens=4,
        )
        db.add(src)
        db.flush()
        conv = Conversation(user_id=user_b_id, source_id=src.id, title="Bob Chat")
        db.add(conv)
        db.flush()
        art = Artifact(
            user_id=user_b_id,
            source_id=src.id,
            conversation_id=conv.id,
            artifact_type="quiz",
            title="Bob Quiz",
            input_hash="hash1",
            payload_json={"questions": []},
        )
        db.add(art)
        db.commit()

        # User B can read all three
        assert require_owner(db, Source, src.id, user_b_id).id == src.id
        assert require_owner(db, Conversation, conv.id, user_b_id).id == conv.id
        assert require_owner(db, Artifact, art.id, user_b_id).id == art.id

        # User A gets 404 on every resource owned by User B
        for model_cls, rec_id in [(Source, src.id), (Conversation, conv.id), (Artifact, art.id)]:
            with raises(HTTPException) as exc_info:
                require_owner(db, model_cls, rec_id, user_a_id)
            assert exc_info.value.status_code == 404


def test_create_access_token_claims(test_settings: Settings) -> None:
    token, expires_in = create_access_token("user-123", test_settings)
    assert expires_in == test_settings.access_token_expire_minutes * 60
    decoded = jwt.decode(token, test_settings.secret_key, algorithms=["HS256"])
    assert decoded["sub"] == "user-123"
    assert "jti" in decoded
    assert decoded["exp"] > decoded["iat"]

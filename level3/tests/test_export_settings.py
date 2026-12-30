"""Milestone 7 tests for MD/PDF/DOCX export, settings, password change, and cascade deletion."""

from __future__ import annotations

import io
import json

import docx
from fastapi.testclient import TestClient
from sqlalchemy import select

from models import Artifact, Conversation, DocumentChunk, Message, Source, User, UserSettings


def _signup_headers(
    client: TestClient, email: str = "export.user@example.com", password: str = "StrongPass123!"
) -> tuple[dict[str, str], str]:
    res = client.post(
        "/api/auth/signup",
        json={"email": email, "password": password, "display_name": "ExportUser"},
    )
    assert res.status_code == 201
    body = res.json()
    return {"Authorization": f"Bearer {body['access_token']}"}, body["user"]["id"]


def _seed_study_data(
    client: TestClient, headers: dict[str, str]
) -> tuple[str, str, str, list[str]]:
    notes = (
        "Thermodynamics governs heat, work, and entropy in physical systems. "
        "The first law states that energy is conserved."
    )
    src_id = client.post(
        "/api/sources", headers=headers, json={"title": "Thermo", "raw_text": notes}
    ).json()["id"]
    conv_id = client.post(
        "/api/conversations", headers=headers, json={"source_id": src_id, "mode": "tutor"}
    ).json()["id"]
    turn = client.post(
        f"/api/conversations/{conv_id}/messages",
        headers=headers,
        json={"content": "Explain the first law — include an example with ‘work’."},
    ).json()
    msg_ids = [turn["user_message"]["id"], turn["assistant_message"]["id"]]
    art_id = client.post(f"/api/sources/{src_id}/quiz", headers=headers, json={"count": 3}).json()[
        "id"
    ]
    return src_id, conv_id, art_id, msg_ids


def test_export_conversation_messages_and_artifact_in_all_formats(client: TestClient) -> None:
    headers, _ = _signup_headers(client)
    _src_id, conv_id, art_id, msg_ids = _seed_study_data(client, headers)

    targets = [
        {"target_type": "conversation", "conversation_id": conv_id},
        {"target_type": "messages", "message_ids": [msg_ids[0]]},
        {"target_type": "artifact", "artifact_id": art_id},
    ]

    for target in targets:
        md_res = client.post("/api/export", headers=headers, json={"format": "md", **target})
        assert md_res.status_code == 200
        assert "text/markdown" in md_res.headers["content-type"]
        assert len(md_res.content) > 20

        pdf_res = client.post("/api/export", headers=headers, json={"format": "pdf", **target})
        assert pdf_res.status_code == 200
        assert pdf_res.headers["content-type"] == "application/pdf"
        assert pdf_res.content.startswith(b"%PDF-")

        docx_res = client.post("/api/export", headers=headers, json={"format": "docx", **target})
        assert docx_res.status_code == 200
        parsed_doc = docx.Document(io.BytesIO(docx_res.content))
        assert len(parsed_doc.paragraphs) >= 2


def test_export_enforces_user_isolation(client: TestClient) -> None:
    headers_a, _ = _signup_headers(client, "alice.exp@example.com")
    headers_b, _ = _signup_headers(client, "bob.exp@example.com")
    _src_b, conv_b, art_b, msg_ids_b = _seed_study_data(client, headers_b)

    for payload in [
        {"format": "md", "target_type": "conversation", "conversation_id": conv_b},
        {"format": "pdf", "target_type": "messages", "message_ids": msg_ids_b},
        {"format": "docx", "target_type": "artifact", "artifact_id": art_b},
    ]:
        res = client.post("/api/export", headers=headers_a, json=payload)
        assert res.status_code == 404


def test_settings_update_and_change_password(client: TestClient) -> None:
    headers, _ = _signup_headers(client, "prefs@example.com", "OldPass123!")

    initial = client.get("/api/settings", headers=headers)
    assert initial.status_code == 200
    assert initial.json()["theme"] == "light"

    updated = client.put(
        "/api/settings",
        headers=headers,
        json={
            "display_name": "Updated Student",
            "theme": "dark",
            "font_family": "atkinson",
            "font_size": "lg",
            "line_spacing": "loose",
            "reduce_motion": True,
        },
    )
    assert updated.status_code == 200
    body = updated.json()
    assert body["display_name"] == "Updated Student"
    assert body["theme"] == "dark"
    assert body["font_family"] == "atkinson"
    assert body["reduce_motion"] is True

    bad_pw = client.post(
        "/api/settings/change-password",
        headers=headers,
        json={"current_password": "WrongPassword!", "new_password": "NewStrongPass123!"},
    )
    assert bad_pw.status_code == 401

    ok_pw = client.post(
        "/api/settings/change-password",
        headers=headers,
        json={"current_password": "OldPass123!", "new_password": "NewStrongPass123!"},
    )
    assert ok_pw.status_code == 200

    assert (
        client.post(
            "/api/auth/login",
            json={"email": "prefs@example.com", "password": "OldPass123!"},
        ).status_code
        == 401
    )
    assert (
        client.post(
            "/api/auth/login",
            json={"email": "prefs@example.com", "password": "NewStrongPass123!"},
        ).status_code
        == 200
    )


def test_export_my_data_and_delete_account_cascades(client: TestClient) -> None:
    headers_a, user_a_id = _signup_headers(client, "delete.me@example.com", "DeletePass123!")
    headers_b, user_b_id = _signup_headers(client, "keep.me@example.com", "KeepPass123!")

    _seed_study_data(client, headers_a)
    _seed_study_data(client, headers_b)

    bundle_res = client.get("/api/settings/export-data", headers=headers_a)
    assert bundle_res.status_code == 200
    bundle = json.loads(bundle_res.content.decode("utf-8"))
    assert bundle["user"]["email"] == "delete.me@example.com"
    assert "password_hash" not in bundle["user"]
    assert len(bundle["sources"]) == 1
    assert len(bundle["conversations"]) == 1
    assert len(bundle["conversations"][0]["messages"]) == 2
    assert len(bundle["artifacts"]) == 1

    # Wrong password cannot delete account
    bad_del = client.request(
        "DELETE",
        "/api/settings/account",
        headers=headers_a,
        json={"current_password": "WrongPassword!"},
    )
    assert bad_del.status_code == 401

    # Confirm password deletes User A and cascades all rows while keeping User B intact
    ok_del = client.request(
        "DELETE",
        "/api/settings/account",
        headers=headers_a,
        json={"current_password": "DeletePass123!"},
    )
    assert ok_del.status_code == 200
    assert client.get("/api/auth/me", headers=headers_a).status_code == 401

    with client.app.state.session_factory() as db:
        assert db.get(User, user_a_id) is None
        assert db.get(UserSettings, user_a_id) is None
        for model_cls in (Source, DocumentChunk, Conversation, Message, Artifact):
            assert db.scalars(select(model_cls).where(model_cls.user_id == user_a_id)).all() == []
            assert (
                len(db.scalars(select(model_cls).where(model_cls.user_id == user_b_id)).all()) >= 1
            )

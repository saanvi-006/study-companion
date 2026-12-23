"""Manual live end-to-end smoke test against the real FastAPI app and Gemini API.

Not collected by default `pytest` (filename does not start with `test_`).
Uses a temporary SQLite database so it never modifies `study_companion.db`, while
exercising the exact live routes, prompts, schemas, token limits, model routing,
fallback chain, and error responses.

Run manually after setting GEMINI_API_KEY in `level1/.env`:

    cd level1
    .venv\\Scripts\\python.exe tests\\smoke_live.py
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path

from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import get_settings
from main import create_app


def _print_quiz(payload: dict) -> None:
    print(f"Quiz title: {payload.get('title')!r}")
    for idx, q in enumerate(payload.get("questions", []), 1):
        print(f"\n  Q{idx} [{q.get('question_type')}]: {q.get('question')}")
        for opt in q.get("options", []):
            print(f"    - {opt}")
        print(f"    Answer: {q.get('correct_answer')}")
        print(f"    Explanation: {q.get('explanation')}")


def _print_flashcards(payload: dict) -> None:
    print(f"Flashcard deck: {payload.get('title')!r}")
    for idx, card in enumerate(payload.get("cards", []), 1):
        print(f"\n  Card {idx}:")
        print(f"    Front: {card.get('front')}")
        print(f"    Back: {card.get('back')}")
        if card.get("hint"):
            print(f"    Hint: {card.get('hint')}")


def main() -> int:
    settings = get_settings()
    if not settings.gemini_api_key.strip():
        print("SKIP: GEMINI_API_KEY is empty in .env; cannot run live Gemini smoke test.")
        return 1

    print(f"Fast model: {settings.gemini_model_fast}")
    print(f"Strong model: {settings.gemini_model_strong}")
    print(f"Fallback chain: {', '.join(settings.gemini_fallback_model_list)}")

    sample_notes = (
        "Mitochondria are membrane-bound organelles that generate most of a eukaryotic cell's "
        "chemical energy in the form of adenosine triphosphate (ATP) via oxidative "
        "phosphorylation. They have a double membrane, with the inner membrane folded into "
        "cristae that house the electron transport chain. The mitochondrial matrix contains "
        "enzymes for the citric acid cycle as well as mitochondrial DNA and ribosomes."
    )

    failed = False
    with tempfile.TemporaryDirectory() as tmp_dir:
        db_path = (Path(tmp_dir) / "smoke_live.db").as_posix()
        run_settings = settings.model_copy(update={"database_url": f"sqlite:///{db_path}"})
        app = create_app(run_settings)

        with TestClient(app) as client:
            llm_client = client.app.state.llm_client

            # 1. Signup & Source creation
            print("\n=== 1. POST /api/auth/signup ===")
            signup = client.post(
                "/api/auth/signup",
                json={
                    "email": "smoke.live@example.com",
                    "password": "SmokePassword123!",
                    "display_name": "Smoke Tester",
                },
            )
            if signup.status_code != 201:
                print(f"FAIL ({signup.status_code}): {signup.text}")
                return 1
            headers = {"Authorization": f"Bearer {signup.json()['access_token']}"}
            print("OK: Signed up temporary user.")

            print("\n=== 2. POST /api/sources ===")
            source = client.post(
                "/api/sources",
                headers=headers,
                json={"title": "Mitochondria Notes", "raw_text": sample_notes},
            )
            if source.status_code != 201:
                print(f"FAIL ({source.status_code}): {source.text}")
                return 1
            source_id = source.json()["id"]
            print(f"OK: strategy={source.json()['strategy']}, id={source_id}")

            # 2. Tutor chat turn (uses GEMINI_MODEL_FAST + fallback chain)
            print("\n=== 3. Tutor Chat (POST /api/conversations/{id}/messages) ===")
            conv = client.post(
                "/api/conversations",
                headers=headers,
                json={"source_id": source_id, "mode": "tutor"},
            )
            if conv.status_code != 201:
                print(f"FAIL ({conv.status_code}): {conv.text}")
                return 1
            conv_id = conv.json()["id"]

            tutor = client.post(
                f"/api/conversations/{conv_id}/messages",
                headers=headers,
                json={"content": "What molecule do mitochondria produce and how is it made?"},
            )
            if tutor.status_code != 200:
                print(f"FAIL ({tutor.status_code}): {tutor.text}")
                failed = True
            else:
                body = tutor.json()
                model_used = getattr(llm_client, "last_model_used", None)
                print(f"Status: 200 | fallback_used={body['fallback_used']} | model={model_used}")
                print(body["assistant_message"]["content"])
                if body["fallback_used"]:
                    failed = True

            # 3. Quiz generation (5 questions)
            print("\n=== 4. Quiz (POST /api/sources/{id}/quiz, count=5) ===")
            quiz_res = client.post(
                f"/api/sources/{source_id}/quiz",
                headers=headers,
                json={"count": 5},
            )
            if quiz_res.status_code != 200:
                print(f"FAIL ({quiz_res.status_code}): {quiz_res.json().get('detail')}")
                failed = True
            else:
                quiz_body = quiz_res.json()
                payload = quiz_body["payload_json"]
                model_used = getattr(llm_client, "last_model_used", None)
                print(f"Status: 200 | cached={quiz_body['cached']} | model={model_used}")
                _print_quiz(payload)
                count = len(payload.get("questions", []))
                if count != 5:
                    print(f"FAIL: Expected 5 questions, got {count}.")
                    failed = True

            # 4. Flashcards generation (5 cards)
            print("\n=== 5. Flashcards (POST /api/sources/{id}/flashcards, count=5) ===")
            fc_res = client.post(
                f"/api/sources/{source_id}/flashcards",
                headers=headers,
                json={"count": 5},
            )
            if fc_res.status_code != 200:
                print(f"FAIL ({fc_res.status_code}): {fc_res.json().get('detail')}")
                failed = True
            else:
                fc_body = fc_res.json()
                payload = fc_body["payload_json"]
                model_used = getattr(llm_client, "last_model_used", None)
                print(f"Status: 200 | cached={fc_body['cached']} | model={model_used}")
                _print_flashcards(payload)
                count = len(payload.get("cards", []))
                if count != 5:
                    print(f"FAIL: Expected 5 cards, got {count}.")
                    failed = True

            # 5. Switch to Feynman mode (uses GEMINI_MODEL_STRONG + fallback chain)
            print("\n=== 6. Feynman Coach (PATCH mode=feynman + POST message) ===")
            switched = client.patch(
                f"/api/conversations/{conv_id}",
                headers=headers,
                json={"mode": "feynman"},
            )
            if switched.status_code != 200:
                print(f"FAIL ({switched.status_code}): {switched.text}")
                failed = True
            else:
                feynman = client.post(
                    f"/api/conversations/{conv_id}/messages",
                    headers=headers,
                    json={
                        "content": (
                            "Mitochondria are basically power plants that turn food into ATP "
                            "inside their matrix using a double membrane."
                        )
                    },
                )
                if feynman.status_code != 200:
                    print(f"FAIL ({feynman.status_code}): {feynman.text}")
                    failed = True
                else:
                    body = feynman.json()
                    model_used = getattr(llm_client, "last_model_used", None)
                    print(
                        f"Status: 200 | fallback_used={body['fallback_used']} | model={model_used}"
                    )
                    print(body["assistant_message"]["content"])
                    if body["fallback_used"]:
                        failed = True

    print("\n=== RESULT ===")
    if failed:
        print("FAIL: One or more live endpoints failed or used fallback.")
        return 1
    print("PASS: All live endpoints succeeded.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

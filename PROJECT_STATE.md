# Study Companion — Project State

- **Workspace**: `C:\Users\saanv\OneDrive\Desktop\study-companion`
- **Current Level**: Level 3 (Production RAG) — **All 7 Phases Implemented & Verified Locally (Frontend Integration Pending)**
- **Last Completed Milestone**: Level 3 Phases 1–7 complete (`level1/` and `level2/` untouched on GitHub `main`)
- **Next Milestone**: Push `level3/` to GitHub + connect external Lovable/Vite frontend + deploy on free-tier stack (Render/HF Spaces + Neon Postgres)

## Decisions Made
- `level1/` and `level2/` remain completely untouched as clean baseline snapshots pushed to `https://github.com/saanvi-006/study-companion`.
- **Level 3 Phase 1**: DB-backed `FAISSVectorStore` (`faiss.IndexFlatIP`, ephemeral-disk safe) with automatic fallback to exact `SQLiteNumpyVectorStore` when Windows App Control blocks `_swigfaiss.pyd`; `BM25Okapi` + Reciprocal Rank Fusion (`k=60`) supporting `hybrid`/`vector`/`bm25`.
- **Level 3 Phase 2**: Rule-gated `query_rewriter.py` (skips first turns & standalone queries; preserves original `<student_message>`) + `Reranker` ABC (`LexicalCoverageReranker` default, optional `LLMReranker`, `NoneReranker`).
- **Level 3 Phase 3**: `groundedness.py` (`heuristic` default catching hallucinated numbers & low overlap with zero extra API calls; optional `llm` judge with heuristic fallback).
- **Level 3 Phase 4**: Bounded `LangGraph` `StateGraph` (`rag/graph.py`) orchestrating intent classification, distress bypass, query rewrite retry (max 1), hybrid retrieve + rerank, generation, groundedness check, regeneration retry (max 1), and citation verification, returning `graph_trace`.
- **Level 3 Phase 5**: SSE streaming (`POST /api/conversations/{id}/messages/stream`) emitting `status` → `token` → `done` (or `error`) with verified citations, groundedness, and persistence.
- **Level 3 Phase 6**: Multi-stage `Dockerfile` (Linux enables native `faiss-cpu`), `.dockerignore`, and `docker-compose.yml` (FastAPI + Postgres 16 via `psycopg[binary]`).
- **Level 3 Phase 7**: Gemini multimodal voice STT (`POST /api/voice/transcribe` & `POST /api/conversations/{id}/voice`, `10 MB` cap, 5-model failover); TTS runs free in browser via `window.speechSynthesis`.

## File Map
- `README.md`, `.gitignore`, `PROJECT_STATE.md` — Root docs, ignores, and project memory.
- `level1/` — Preserved Level 1 baseline (49 offline tests, pushed).
- `level2/` — Preserved Level 2 Document RAG baseline (62 offline tests, pushed).
- `level3/` — Production RAG backend: `config.py`, `models.py`, `schemas.py`, `main.py`, `llm.py`, `auth.py`, `export.py`, `Dockerfile`, `.dockerignore`, `docker-compose.yml`, `README.md`.
- `level3/rag/` — `extractors.py`, `chunker.py`, `vector_store.py`, `faiss_store.py`, `hybrid.py`, `query_rewriter.py`, `reranker.py`, `groundedness.py`, `retriever.py`, `graph.py`.
- `level3/services/` — `sources.py`, `chat.py` (incl. `/messages/stream`), `study_tools.py`, `settings.py`, `voice.py`.
- `level3/prompts/*.md` — 11 versioned prompts (`tutor`, `feynman_coach`, `quiz`, `flashcards`, `digest_section`, `input_quality`, `conversation_summary`, `query_rewrite`, `rerank`, `groundedness`, `audio_transcribe`).
- `level3/tests/` — 17 `test_*.py` suites + `eval_retrieval.py` + `smoke_live.py`.

## Known Issues / Notes
- Windows App Control blocks `faiss-cpu`'s unsigned `_swigfaiss.pyd` DLL locally; Linux/Docker runs native FAISS `IndexFlatIP` automatically.
- Run `uvicorn` without `--reload` inside OneDrive to avoid `WatchFiles` reloading on `.venv\` syncs.
- Free-tier Gemini models (`gemini-3.8-flash`, `gemini-4-helium`) intermittently return `503`/`504`; the 5-model failover chain recovers automatically.
- `level3/` is verified locally and not yet pushed to GitHub.

## Next Step
- Push `level3/` to GitHub when ready, connect the frontend, or deploy with `docker compose` / Render + Neon Postgres.

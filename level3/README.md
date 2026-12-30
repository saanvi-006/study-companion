# Study Companion — Level 3 Backend (Production RAG)

Self-contained FastAPI backend extending Levels 1 & 2 (`level1/` and `level2/` stay untouched) with **all 7 Production RAG capabilities**:

1. **FAISS + Hybrid Search (BM25 + RRF)** — DB-backed `FAISSVectorStore` (`faiss.IndexFlatIP`, automatic fallback to exact `SQLiteNumpyVectorStore` when Windows App Control blocks `_swigfaiss.pyd`) + `BM25Okapi` fused via Reciprocal Rank Fusion (`k=60`).
2. **Query Rewriting & Reranking** — Smart follow-up detection + query rewriting (`QUERY_REWRITE_ENABLED`) + pluggable `Reranker` ABC (`LexicalCoverageReranker`, optional `LLMReranker`, or `NoneReranker`).
3. **Groundedness & Hallucination Checking** — Deterministic numeric/claim-overlap verifier (`heuristic` default, zero extra API calls) plus optional `LLM`-as-a-Judge (`GROUNDEDNESS_MODE=llm`).
4. **LangGraph Orchestration** — Explicit bounded `StateGraph` (`classify_intent` → `distress_response` / `rewrite_query` → `retrieve_and_rerank` → `generate_answer` → `check_groundedness` → `regen_retry` → `verify_citations`) returning full `graph_trace` per turn.
5. **SSE Streaming** — `POST /api/conversations/{conv_id}/messages/stream` emitting structured `status` → `token` → `done` (or `error`) Server-Sent Events with verified citations, groundedness, and persistence.
6. **Docker & Postgres Packaging** — Multi-stage `Dockerfile` (Linux enables native `faiss-cpu`), `.dockerignore`, and `docker-compose.yml` (FastAPI + Postgres 16 via `psycopg`).
7. **Voice Assistant (STT)** — `POST /api/voice/transcribe` and `POST /api/conversations/{conv_id}/voice` using Gemini multimodal audio input (`10 MB` cap, 5-model failover) feeding directly into the LangGraph RAG pipeline. *(Text-to-speech runs free in the browser via `window.speechSynthesis`.)*

## Quickstart (Local)

```bash
cd level3
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```
*(Skip `--reload` when stored inside OneDrive so `WatchFiles` doesn't loop on `.venv\` syncs.)*

- API docs: `http://127.0.0.1:8000/docs`
- Health check: `http://127.0.0.1:8000/api/health`

## Quickstart (Docker + Postgres)

```bash
cd level3
# Export GEMINI_API_KEY, SECRET_KEY (32+ random chars), and optional POSTGRES_PASSWORD
docker compose up --build
```
Inside Linux/Docker, `faiss-cpu` runs natively with `IndexFlatIP` and Postgres stores canonical vectors so container restarts never lose data.

## Key API Additions (Backwards-Compatible with L1/L2)

- `POST /api/conversations/{id}/messages` — Now returns `groundedness`, `graph_trace`, `rewritten_query`, `reranker_mode`, and `citations`.
- `POST /api/conversations/{id}/messages/stream` — SSE stream (`event: status`, `event: token`, `event: done`).
- `POST /api/voice/transcribe` — Transcribe `.wav`/`.mp3`/`.m4a`/`.aac`/`.ogg`/`.opus`/`.webm`/`.flac`.
- `POST /api/conversations/{id}/voice` — Transcribe audio + execute full LangGraph RAG turn.
- `GET /api/health` — Reports `level: 3`, active `vector_store`, `retrieval_mode`, `reranker_mode`, `query_rewrite_enabled`, `groundedness_mode`, `langgraph_enabled`, and `voice_enabled`.

## Verification

```bash
cd level3
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe tests\eval_retrieval.py           # add --live for real Gemini embeddings
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
.\.venv\Scripts\python.exe tests\smoke_live.py               # live multi-doc + rewrite + SSE test
```

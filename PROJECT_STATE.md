# Study Companion — Project State

- **Workspace**: `C:\Users\saanv\OneDrive\Desktop\study-companion`
- **Current Level**: Level 2 (Document RAG) — **Backend Complete & Verified (Frontend Pending)**
- **Last Completed Milestone**: Level 2 Milestones 1–5 complete (`level1/` untouched as baseline snapshot)
- **Next Milestone**: Connect Lovable/Vite frontend to Level 2 (`http://127.0.0.1:8000`) or begin Level 3 Phase 0 (Plan) — *after user sign-off*

## Decisions Made
- `level1/` remains completely untouched as a clean Level 1 baseline snapshot.
- Level 2 uses **Gemini embeddings (`gemini-embedding-001`, 768-d, L2-normalized)** behind `LLMClient.embed()` with strict single-vector-space consistency checks (HTTP `409` + `POST /api/sources/{id}/reindex` on model/dim changes) and `sentence-transformers` noted as a future swappable fallback if rate limits ever become a blocker.
- Swappable `VectorStore` ABC with **SQLite + NumPy** (`document_chunks.embedding_blob`) as Level 2 default (zero C++ wheels on Windows/Python 3.13, atomic deletes/cascades, easy upgrade to FAISS in Level 3).
- Safe in-memory document extraction: `.pdf` (`pypdf`, encrypted/corrupt/scanned/page-cap checks), `.docx` (`python-docx`, headings + tables + zip-bomb guard), `.md` (heading tracking ignoring fenced code blocks), `.txt` (strict UTF-8).
- Upload limits: `10 MB` max file, `150` PDF pages, `500,000` extracted chars, `500` max chunks per source.
- Structure-aware chunking (`450` token target, `80` overlap) preserving exact PDF page numbers and DOCX/MD section headings.
- Multi-doc RAG conversations via `conversation_sources` join table (`source_ids[]`, backwards-compatible with `source_id`), server-side `[C#]` & `[C1, C2]` citation verifier stripping hallucinated IDs, and citation appendices in MD/PDF/DOCX exports.
- Carries forward Level 1's 5-model non-lite Gemini failover chain (`gemini-4-helium,gemini-3-flash-preview,gemini-3.8-flash,gemini-4-hydrogen,gemini-3.6-flash`), `LLMOverloadedError` (`"All models are overloaded..."`), `4096` output token budget, `EXACTLY {count}` prompts, and production `SECRET_KEY` startup guardrail.

## File Map
- `README.md`, `.gitignore`, `PROJECT_STATE.md` — Root docs, ignores, and project memory.
- `level1/` — Preserved Level 1 baseline (49 offline tests, live smoke PASS).
- `level2/config.py`, `models.py`, `schemas.py`, `main.py`, `llm.py`, `auth.py`, `export.py` — Core app + `DocumentChunk` + `ConversationSource` + `GeminiClient.embed()` + citations.
- `level2/rag/` — `extractors.py`, `chunker.py`, `vector_store.py`, `retriever.py`.
- `level2/services/` — `sources.py` (paste + `/upload` + `/chunks` + `/reindex` + dedupe), `chat.py`, `study_tools.py`, `settings.py`.
- `level2/prompts/*.md` — Version `2.0` citation-aware prompts with untrusted-data guards.
- `level2/tests/` — 11 `test_*.py` suites (**62 offline tests**), `eval_retrieval.py`, live E2E `smoke_live.py`.
- `level2/README.md` — Setup, architecture, testing, and reindexing guide.

## Verification Status (2026-12-23)
- `level2` `pytest -v`: **62 passed** (re-running after grouped citation regex fix).
- `level2` `eval_retrieval.py`: **Hit@1: 6/6 (100.00%) | Hit@3: 6/6 (100.00%) | MRR: 1.000**.
- `level2` `ruff check .` & `ruff format --check .`: **All checks passed; 39 files formatted**.
- `level2` live `tests/smoke_live.py` (temp SQLite DB, real PDF + DOCX uploads + `gemini-embedding-001`): **PASS** across Signup, PDF/DOCX upload, chunk inspection, multi-doc Tutor chat (`gemini-3-flash-preview`, 3 verified citations across both files), 5-question Quiz (`gemini-3-flash-preview`), 5 Flashcards (`gemini-4-helium`), and Feynman Coach (`gemini-4-helium`, 3 verified citations).

## Known Issues / Notes
- On the free-tier Gemini API key, `gemini-3.8-flash` and `gemini-4-helium` intermittently return `503`/`504`; the 5-model failover chain automatically recovers on available models.
- `level2/.env` has your copied `GEMINI_API_KEY` + a fresh separate 64-char `SECRET_KEY`.
- `TestClient` emits a benign Starlette `httpx2` deprecation warning.

## Next Step
- Connect your Lovable/Vite frontend to `level2` (`http://127.0.0.1:8000/docs`), or sign off on **Level 2 Gate** to begin **Level 3 Phase 0**.

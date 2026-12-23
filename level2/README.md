# Study Companion — Level 2 Backend (Document RAG & Citations)

Self-contained FastAPI backend extending Level 1 (`level1/` stays untouched) with **multi-format document upload (PDF, DOCX, MD, TXT)**, **structure-aware chunking**, **Gemini embeddings (`gemini-embedding-001`, 768-d)**, a **swappable `VectorStore` interface (SQLite + NumPy)**, **multi-document RAG chat**, and **server-verified citations**.

## Quickstart

```bash
cd level2
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
# Edit .env to set GEMINI_API_KEY and a fresh random SECRET_KEY
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

- API base URL: `http://127.0.0.1:8000`
- OpenAPI docs: `http://127.0.0.1:8000/docs`
- Health check: `GET /api/health` (reports `level: 2`, `vector_store: "sqlite-numpy"`, `embedding_model`, `embedding_dim`)

---

## Architecture & Module Map

- `config.py` — Typed `Settings` (5-model non-lite failover chain, production `SECRET_KEY` guardrail, embedding/upload/chunking/RAG limits).
- `models.py` — Level 1 tables + `DocumentChunk` (float32 L2-normalized `embedding_blob` + page/heading metadata), `ConversationSource` (multi-doc join table), and `Message.citations_json`.
- `llm.py` — `GeminiClient` with 5-model failover (`LLMOverloadedError`: `"All models are overloaded..."`) + batched `embed()` (`RETRIEVAL_DOCUMENT` / `RETRIEVAL_QUERY`, single consistent vector space) + bag-of-words `FakeLLMClient.embed()` for offline retrieval tests.
- `rag/`
  - `extractors.py` — Safe in-memory extraction for `.pdf` (`pypdf`, encrypted/corrupt/scanned/page-cap checks), `.docx` (`python-docx`, headings + tables, zip-bomb check), `.md` (heading tracking ignoring fenced code blocks), and `.txt` (strict UTF-8).
  - `chunker.py` — Recursive paragraph/sentence/word chunker preserving exact PDF page numbers, Markdown/DOCX section headings, overlap, and `MAX_CHUNKS_PER_SOURCE`.
  - `vector_store.py` — `VectorStore` ABC + `SQLiteNumpyVectorStore` (user/source-filtered NumPy dot-product cosine search + `VectorSpaceMismatchError` protection).
  - `retriever.py` — Query embedding, token budgeting, full-doc even sampling for quizzes/flashcards, `<study_chunk id="C#">` escaping, and server-side `[C#]` citation verification.
- `services/`
  - `sources.py` — `POST /api/sources` (pasted text), `POST /api/sources/upload` (multipart file upload), `GET /api/sources/{id}/chunks` (paginated chunk inspector), `POST /api/sources/{id}/reindex`, content-hash embedding dedupe, and cascading deletes.
  - `chat.py` — Single- or multi-source (`source_ids[]`) Tutor/Feynman RAG chat with verified `citations[]`, rolling summaries, `/quiz` & `/flashcards` commands, and `All models are overloaded` fallback handling.
  - `study_tools.py` — Quiz & flashcard generation grounded in topic-retrieved or evenly sampled chunks, returning source `citations[]`.
  - `settings.py` — Profile/theme/accessibility settings, password change, JSON data export (incl. citations & RAG metadata), and cascading account delete.
- `export.py` — MD/PDF/DOCX export including verified citation appendices.
- `prompts/*.md` — Version `2.0` citation-aware prompts with strict untrusted-data guards.

---

## Testing & Verification

Offline suite (`pytest`, retrieval benchmark, and lint/format):

```bash
cd level2
.\.venv\Scripts\python.exe -m pytest -v
.\.venv\Scripts\python.exe tests\eval_retrieval.py
.\.venv\Scripts\python.exe -m ruff check .
.\.venv\Scripts\python.exe -m ruff format --check .
```

Live end-to-end RAG smoke test (creates in-memory PDF + DOCX, uploads to temp SQLite DB, tests real Gemini embeddings, multi-doc Tutor citations, 5-question Quiz, 5 Flashcards, and Feynman Coach):

```bash
cd level2
.\.venv\Scripts\python.exe tests\smoke_live.py
```

---

## Switching Embedding Models

Never mix vectors from different embedding models in the same index. If you change `GEMINI_EMBED_MODEL` or `GEMINI_EMBED_DIM` in `.env`, chat/tools return HTTP `409 Conflict` for stale sources until you call `POST /api/sources/{id}/reindex`.

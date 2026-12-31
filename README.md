# PrepNest (Study Companion Backend)

A structured AI student utility app progressing across three self-contained levels:

## Repositories & Live Deployments

| Tier | Level | Live App | Frontend Repo | Backend Folder |
| --- | --- | --- | --- | --- |
| **Beginner** | Level 1 (Text only) | https://study-companion-level1.vercel.app/ | [pixel-perfect-build](https://github.com/saanvi-006/pixel-perfect-build) | [`level1/`](level1/README.md) |
| **Intermediate** | Level 2 (Documents & RAG) | https://study-companion-level2.vercel.app/ | [companion-frontend-level2](https://github.com/saanvi-006/companion-frontend-level2) | [`level2/`](level2/README.md) |
| **Advanced** | Level 3 (Production RAG & Voice) | https://study-companion-level3.vercel.app/ | [companion-frontend-level3](https://github.com/saanvi-006/companion-frontend-level3) | [`level3/`](level3/README.md) |

## Levels

- **Level 1 (`level1/`) — Beginner · Complete**: FastAPI backend with Argon2/JWT auth, production `SECRET_KEY` validation, 5-model Gemini failover chain, source validation & cached study digests, Tutor Chat with rolling summaries, structured Quiz & Flashcard endpoints (`/quiz`, `/flashcards`), Feynman Coach mode, MD/PDF/DOCX export, user settings, and cascading account deletion. See [`level1/README.md`](level1/README.md).
- **Level 2 (`level2/`) — Intermediate · Complete**: Document RAG backend extending Level 1 with PDF/DOCX/MD/TXT uploads, structure-aware chunking, Gemini embeddings (`gemini-embedding-001`, 768-d), swappable `VectorStore` (`SQLite + NumPy`), multi-document chat, and server-verified `[C#]` citations. See [`level2/README.md`](level2/README.md).
- **Level 3 (`level3/`) — Advanced · Complete**: Production RAG backend with DB-backed FAISS (automatic NumPy fallback under Windows App Control) + BM25/RRF hybrid search, query rewriting & reranking, groundedness checking, LangGraph `StateGraph` orchestration, SSE streaming (`/messages/stream`), Docker + Postgres packaging, and Gemini STT voice endpoints. See [`level3/README.md`](level3/README.md).

See [`PROJECT_STATE.md`](PROJECT_STATE.md) for current status.

# Study Companion

A structured AI student utility app progressing across three self-contained levels:

- **Level 1 (`level1/`) — Backend Complete & Verified (Frontend Pending)**: FastAPI backend with Argon2/JWT auth, production `SECRET_KEY` validation, 5-model Gemini failover chain, source validation & cached study digests, Tutor Chat with rolling summaries, structured Quiz & Flashcard endpoints (`/quiz`, `/flashcards`), Feynman Coach mode, MD/PDF/DOCX export, user settings, and cascading account deletion (designed to connect to a Lovable/Vite frontend). See [`level1/README.md`](level1/README.md).
- **Level 2 (`level2/`) — Backend Complete & Verified (Frontend Pending)**: Document RAG backend extending Level 1 with PDF/DOCX/MD/TXT uploads, structure-aware chunking, Gemini embeddings (`gemini-embedding-001`, 768-d), swappable `VectorStore` (`SQLite + NumPy`), multi-document chat, and server-verified `[C#]` citations. See [`level2/README.md`](level2/README.md).
- **Level 3 (`level3/`) — Backend Complete & Verified (Frontend Pending)**: Production RAG backend with DB-backed FAISS (automatic NumPy fallback under Windows App Control) + BM25/RRF hybrid search, query rewriting & reranking, groundedness checking, LangGraph `StateGraph` orchestration, SSE streaming (`/messages/stream`), Docker + Postgres packaging, and Gemini STT voice endpoints. See [`level3/README.md`](level3/README.md).

See [`PROJECT_STATE.md`](PROJECT_STATE.md) for current status.

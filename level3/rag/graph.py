"""LangGraph StateGraph orchestrating Level 3 Production RAG chat turns.

Graph topology:
    classify_intent
      ├─► distress_response ──► END
      └─► rewrite_query ──► retrieve_and_rerank
                              ├─► (mismatch_error) ──► END
                              ├─► (empty hits & retry left) ──► rewrite_query
                              └─► generate_answer
                                    ├─► (fallback_used) ──► END
                                    └─► check_groundedness
                                          ├─► (unsupported & retry left) ──► generate_answer
                                          └─► verify_citations ──► END
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any, Literal, TypedDict

from langgraph.graph import END, START, StateGraph
from sqlalchemy.orm import Session

from config import Settings
from llm import (
    ALL_MODELS_OVERLOADED_MESSAGE,
    LLMClient,
    LLMError,
    LLMOverloadedError,
    load_prompt,
    wrap_untrusted_text,
)
from models import Message
from rag.groundedness import check_groundedness
from rag.query_rewriter import rewrite_query
from rag.reranker import Reranker, build_reranker
from rag.retriever import (
    CitedChunk,
    extract_verified_citations,
    format_chunks_for_prompt,
    retrieve_cited_chunks,
)
from rag.vector_store import VectorSpaceMismatchError, VectorStore

_FALLBACK_REPLY = (
    "I couldn't reach the AI study tutor right now (the request timed out or the service is busy). "
    "Your message has been saved—please try again in a moment."
)


def format_overloaded_reply(exc: LLMOverloadedError) -> str:
    """Format a user-friendly + debuggable reply when all LLM models are overloaded."""
    detail = str(exc).strip() or ALL_MODELS_OVERLOADED_MESSAGE
    if not detail.endswith("."):
        detail += "."
    return f"{detail} Your message has been saved—please try again in a moment."


class RAGState(TypedDict, total=False):
    """Typed shared state passed between LangGraph nodes for one chat turn."""

    # Inputs
    user_id: str
    source_ids: list[str]
    question: str
    mode: str
    recent_messages: list[Message]
    rolling_summary: str
    distress_reply: str | None
    db: Session
    settings: Settings
    llm_client: LLMClient
    vector_store: VectorStore
    reranker: Reranker
    status_callback: Callable[[str], None] | None

    # Working state & outputs
    search_query: str
    rewritten_query: str | None
    rewrite_attempts: int
    cited_chunks: list[CitedChunk]
    source_block: str
    draft_answer: str
    regen_attempts: int
    groundedness: dict | None
    verified_citations: list[dict]
    fallback_used: bool
    mismatch_error: str | None
    trace: list[str]


def _record(state: RAGState, node_name: str) -> list[str]:
    cb = state.get("status_callback")
    if cb is not None:
        cb(node_name)
    return [*state.get("trace", []), node_name]


def _format_recent_history(messages: list[Message]) -> str:
    if not messages:
        return "No prior messages."
    return "\n".join(f"{msg.role.upper()} ({msg.mode}): {msg.content}" for msg in messages)


def _classify_intent(state: RAGState) -> dict[str, Any]:
    return {
        "trace": _record(state, "classify_intent"),
        "search_query": state["question"],
        "rewrite_attempts": 0,
        "regen_attempts": 0,
        "fallback_used": False,
        "mismatch_error": None,
        "verified_citations": [],
        "cited_chunks": [],
    }


def _route_after_intent(state: RAGState) -> Literal["distress_response", "rewrite_query"]:
    if state.get("distress_reply"):
        return "distress_response"
    return "rewrite_query"


def _distress_response(state: RAGState) -> dict[str, Any]:
    return {
        "trace": _record(state, "distress_response"),
        "draft_answer": state["distress_reply"] or "",
        "groundedness": None,
        "verified_citations": [],
    }


def _rewrite_query_node(state: RAGState) -> dict[str, Any]:
    attempts = state.get("rewrite_attempts", 0)
    res = rewrite_query(
        query=state["question"],
        recent_messages=state["recent_messages"],
        settings=state["settings"],
        llm_client=state["llm_client"],
    )
    return {
        "trace": _record(state, "rewrite_query"),
        "search_query": res.search_query,
        "rewritten_query": res.search_query if res.rewritten else state.get("rewritten_query"),
        "rewrite_attempts": attempts + 1,
    }


def _retrieve_and_rerank_node(state: RAGState) -> dict[str, Any]:
    trace = _record(state, "retrieve_and_rerank")
    try:
        cited_chunks = retrieve_cited_chunks(
            db=state["db"],
            user_id=state["user_id"],
            source_ids=state["source_ids"],
            query=state.get("search_query", state["question"]),
            settings=state["settings"],
            llm_client=state["llm_client"],
            vector_store=state["vector_store"],
            reranker=state["reranker"],
        )
    except VectorSpaceMismatchError as exc:
        return {
            "trace": trace,
            "mismatch_error": str(exc),
        }
    except LLMOverloadedError as exc:
        return {
            "trace": trace,
            "draft_answer": format_overloaded_reply(exc),
            "fallback_used": True,
        }
    except LLMError:
        return {
            "trace": trace,
            "draft_answer": _FALLBACK_REPLY,
            "fallback_used": True,
        }

    return {
        "trace": trace,
        "cited_chunks": cited_chunks,
        "source_block": format_chunks_for_prompt(cited_chunks),
    }


def _route_after_retrieval(
    state: RAGState,
) -> Literal["end_early", "rewrite_query", "generate_answer"]:
    if state.get("mismatch_error") or state.get("fallback_used"):
        return "end_early"
    settings = state["settings"]
    has_hits = bool(state.get("cited_chunks"))
    attempts = state.get("rewrite_attempts", 0)
    max_attempts = 1 + max(0, settings.rag_max_rewrite_retries)
    if (
        not has_hits
        and settings.query_rewrite_enabled
        and bool(state.get("recent_messages"))
        and attempts < max_attempts
        and state.get("rewritten_query") is None
    ):
        return "rewrite_query"
    return "generate_answer"


def _generate_answer_node(state: RAGState) -> dict[str, Any]:
    trace = _record(state, "generate_answer")
    settings = state["settings"]
    mode = state["mode"]
    prompt_file = "feynman_coach.md" if mode == "feynman" else "tutor.md"
    model_name = settings.gemini_model_strong if mode == "feynman" else settings.gemini_model_fast

    prompt_parts = [
        f"<study_material>\n{state.get('source_block', 'NO MATCHING CHUNKS FOUND.')}\n"
        "</study_material>",
        wrap_untrusted_text(
            "conversation_summary",
            state.get("rolling_summary") or "None yet.",
        ),
        wrap_untrusted_text(
            "recent_history",
            _format_recent_history(state.get("recent_messages", [])),
        ),
        wrap_untrusted_text("student_message", state["question"]),
    ]

    prior_report = state.get("groundedness")
    if state.get("regen_attempts", 0) > 0 and prior_report:
        issues = "; ".join(prior_report.get("unsupported_claims", [])[:5])
        prompt_parts.append(
            "CORRECTION REQUIRED: Your previous draft contained unsupported claims "
            f"({issues}). Regenerate using ONLY facts and numbers directly present in the "
            "<study_chunk> blocks with accurate [C#] citations, or state clearly what the "
            "notes do not cover."
        )

    try:
        reply = state["llm_client"].generate(
            system_prompt=load_prompt(prompt_file),
            user_prompt="\n\n".join(prompt_parts),
            model=model_name,
            max_output_tokens=4096,
            temperature=0.4 if state.get("regen_attempts", 0) == 0 else 0.2,
        )
        return {
            "trace": trace,
            "draft_answer": reply,
            "fallback_used": False,
        }
    except LLMOverloadedError as exc:
        return {
            "trace": trace,
            "draft_answer": format_overloaded_reply(exc),
            "fallback_used": True,
        }
    except LLMError:
        return {
            "trace": trace,
            "draft_answer": _FALLBACK_REPLY,
            "fallback_used": True,
        }


def _route_after_generate(state: RAGState) -> Literal["end_fallback", "check_groundedness"]:
    if state.get("fallback_used"):
        return "end_fallback"
    return "check_groundedness"


def _check_groundedness_node(state: RAGState) -> dict[str, Any]:
    trace = _record(state, "check_groundedness")
    report = check_groundedness(
        answer=state.get("draft_answer", ""),
        cited_chunks=state.get("cited_chunks", []),
        settings=state["settings"],
        llm_client=state["llm_client"],
        source_block=state.get("source_block"),
    )
    return {
        "trace": trace,
        "groundedness": report.to_dict(),
    }


def _route_after_groundedness(state: RAGState) -> Literal["regenerate", "verify_citations"]:
    report = state.get("groundedness") or {}
    if report.get("supported", True):
        return "verify_citations"
    regen_attempts = state.get("regen_attempts", 0)
    if regen_attempts < max(0, state["settings"].rag_max_regen_retries):
        return "regenerate"
    return "verify_citations"


def _bump_regen_node(state: RAGState) -> dict[str, Any]:
    return {
        "trace": _record(state, "regen_retry"),
        "regen_attempts": state.get("regen_attempts", 0) + 1,
    }


def _verify_citations_node(state: RAGState) -> dict[str, Any]:
    trace = _record(state, "verify_citations")
    verified = extract_verified_citations(
        state.get("draft_answer", ""),
        state.get("cited_chunks", []),
    )
    return {
        "trace": trace,
        "verified_citations": verified,
    }


def build_rag_graph():
    """Compile and return the bounded Level 3 RAG StateGraph."""
    builder = StateGraph(RAGState)
    builder.add_node("classify_intent", _classify_intent)
    builder.add_node("distress_response", _distress_response)
    builder.add_node("rewrite_query", _rewrite_query_node)
    builder.add_node("retrieve_and_rerank", _retrieve_and_rerank_node)
    builder.add_node("generate_answer", _generate_answer_node)
    builder.add_node("check_groundedness", _check_groundedness_node)
    builder.add_node("regen_retry", _bump_regen_node)
    builder.add_node("verify_citations", _verify_citations_node)

    builder.add_edge(START, "classify_intent")
    builder.add_conditional_edges(
        "classify_intent",
        _route_after_intent,
        {
            "distress_response": "distress_response",
            "rewrite_query": "rewrite_query",
        },
    )
    builder.add_edge("distress_response", END)
    builder.add_edge("rewrite_query", "retrieve_and_rerank")
    builder.add_conditional_edges(
        "retrieve_and_rerank",
        _route_after_retrieval,
        {
            "end_early": END,
            "rewrite_query": "rewrite_query",
            "generate_answer": "generate_answer",
        },
    )
    builder.add_conditional_edges(
        "generate_answer",
        _route_after_generate,
        {
            "end_fallback": END,
            "check_groundedness": "check_groundedness",
        },
    )
    builder.add_conditional_edges(
        "check_groundedness",
        _route_after_groundedness,
        {
            "regenerate": "regen_retry",
            "verify_citations": "verify_citations",
        },
    )
    builder.add_edge("regen_retry", "generate_answer")
    builder.add_edge("verify_citations", END)
    return builder.compile()


COMPILED_RAG_GRAPH = build_rag_graph()


def run_rag_turn(
    *,
    db: Session,
    user_id: str,
    source_ids: list[str],
    question: str,
    mode: str,
    recent_messages: list[Message],
    rolling_summary: str,
    distress_reply: str | None,
    settings: Settings,
    llm_client: LLMClient,
    vector_store: VectorStore,
    status_callback: Callable[[str], None] | None = None,
) -> RAGState:
    """Execute one chat turn through the compiled LangGraph workflow."""
    initial_state: RAGState = {
        "user_id": user_id,
        "source_ids": source_ids,
        "question": question,
        "mode": mode,
        "recent_messages": recent_messages,
        "rolling_summary": rolling_summary,
        "distress_reply": distress_reply,
        "db": db,
        "settings": settings,
        "llm_client": llm_client,
        "vector_store": vector_store,
        "reranker": build_reranker(settings, llm_client),
        "status_callback": status_callback,
        "trace": [],
    }
    result: RAGState = COMPILED_RAG_GRAPH.invoke(initial_state)
    return result

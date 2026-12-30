"""LLMClient abstraction, Gemini SDK adapter, prompt loader, and deterministic test fake."""

from __future__ import annotations

import hashlib
import logging
import math
import re
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from functools import lru_cache
from pathlib import Path
from typing import Any, TypeVar

import httpx
from google import genai
from google.genai import errors as genai_errors
from google.genai import types
from pydantic import BaseModel, ValidationError

from config import Settings

SchemaT = TypeVar("SchemaT", bound=BaseModel)

PROMPTS_DIR = Path(__file__).resolve().parent / "prompts"
ALL_MODELS_OVERLOADED_MESSAGE = "All models are overloaded"

logger = logging.getLogger(__name__)


class LLMError(Exception):
    """Base error for LLM client failures."""


class LLMUnavailableError(LLMError):
    """Raised when the LLM provider is unconfigured, timed out, or unreachable."""


class LLMOverloadedError(LLMUnavailableError):
    """Raised when every configured model is overloaded or temporarily unavailable."""

    def __init__(self, message: str = ALL_MODELS_OVERLOADED_MESSAGE) -> None:
        super().__init__(message)


class LLMStructuredOutputError(LLMError):
    """Raised when structured output validation fails after retry."""


class _EmptyResponseError(Exception):
    """Internal signal to fail over when a model returns an empty completion."""


@lru_cache
def load_prompt(filename: str) -> str:
    """Load a versioned prompt markdown file and strip optional YAML frontmatter."""
    path = PROMPTS_DIR / filename
    raw = path.read_text(encoding="utf-8")
    if raw.startswith("---"):
        parts = raw.split("---", 2)
        if len(parts) == 3:
            return parts[2].strip()
    return raw.strip()


def wrap_untrusted_text(tag: str, text: str) -> str:
    """Wrap user or document text in delimiters and neutralize closing tags."""
    safe_text = text.replace(f"</{tag}>", f"&lt;/{tag}&gt;")
    return f"<{tag}>\n{safe_text}\n</{tag}>"


class LLMClient(ABC):
    """Provider-agnostic interface for text, structured, streaming, and embedding calls."""

    @abstractmethod
    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model: str | None = None,
        max_output_tokens: int = 1024,
        temperature: float = 0.4,
    ) -> str:
        """Generate a plain text completion."""

    @abstractmethod
    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: type[SchemaT],
        model: str | None = None,
        max_output_tokens: int = 1024,
        temperature: float = 0.2,
    ) -> SchemaT:
        """Generate and validate structured output against a Pydantic schema."""

    @abstractmethod
    def stream(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model: str | None = None,
        max_output_tokens: int = 1024,
        temperature: float = 0.4,
    ) -> Iterator[str]:
        """Yield text chunks incrementally."""

    @abstractmethod
    def embed(
        self,
        texts: list[str],
        model: str | None = None,
        *,
        task_type: str = "RETRIEVAL_DOCUMENT",
        output_dimensionality: int | None = None,
    ) -> list[list[float]]:
        """Embed texts into L2-normalized vectors."""


class GeminiClient(LLMClient):
    """Google Gemini implementation using the official google-genai SDK."""

    _RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

    def __init__(
        self,
        settings: Settings,
        *,
        timeout_ms: int = 30_000,
        max_retries: int = 2,
        backoff_base_seconds: float = 1.0,
        default_thinking_level: str = "low",
    ) -> None:
        self.settings = settings
        self.timeout_ms = timeout_ms
        self.max_retries = max_retries
        self.backoff_base_seconds = backoff_base_seconds
        self.default_thinking_level = default_thinking_level
        self.last_model_used: str | None = None
        self._client: genai.Client | None = None

    def _build_thinking_config(self) -> types.ThinkingConfig | None:
        if not self.default_thinking_level:
            return None
        return types.ThinkingConfig(thinking_level=self.default_thinking_level)

    def _get_client(self) -> genai.Client:
        if not self.settings.gemini_api_key.strip():
            raise LLMUnavailableError("Gemini API key is not configured.")
        if self._client is None:
            self._client = genai.Client(
                api_key=self.settings.gemini_api_key,
                http_options=types.HttpOptions(
                    timeout=self.timeout_ms,
                    # Disable SDK-level retries so failover across models happens immediately.
                    retry_options=types.HttpRetryOptions(attempts=1),
                ),
            )
        return self._client

    def _candidate_models(self, model: str | None) -> list[str]:
        primary = (model or self.settings.gemini_model_fast).strip()
        seen: dict[str, None] = {}
        if primary:
            seen[primary] = None
        for fallback in self.settings.gemini_fallback_model_list:
            seen.setdefault(fallback, None)
        return list(seen.keys())

    def _call_with_fallback(
        self,
        candidates: list[str],
        fn: Callable[[str], Any],
    ) -> tuple[Any, str]:
        if not candidates:
            raise LLMUnavailableError("No Gemini model is configured.")

        if len(candidates) == 1:
            target_model = candidates[0]
            last_exc: Exception | None = None
            last_reason = "unknown"
            saw_overload = False
            saw_empty = False
            for attempt in range(self.max_retries + 1):
                try:
                    result = fn(target_model)
                    self.last_model_used = target_model
                    return result, target_model
                except genai_errors.APIError as exc:
                    last_exc = exc
                    last_reason = str(exc.code)
                    if exc.code == 404:
                        raise LLMUnavailableError(
                            f"Configured AI model '{target_model}' was not found."
                        ) from exc
                    if exc.code not in self._RETRYABLE_STATUS_CODES:
                        raise LLMUnavailableError(
                            f"AI request failed ({exc.code}). Please check configuration."
                        ) from exc
                    saw_overload = True
                except (TimeoutError, OSError, httpx.TransportError) as exc:
                    last_exc = exc
                    last_reason = type(exc).__name__
                    saw_overload = True
                except _EmptyResponseError as exc:
                    last_exc = exc
                    last_reason = "empty"
                    saw_empty = True
                if attempt < self.max_retries:
                    time.sleep(self.backoff_base_seconds * (2**attempt))

            if saw_overload:
                raise LLMOverloadedError(
                    f"{ALL_MODELS_OVERLOADED_MESSAGE}. Tried: {target_model}={last_reason}."
                ) from last_exc
            if saw_empty:
                raise LLMUnavailableError(
                    f"AI returned an empty response. Tried: {target_model}={last_reason}."
                ) from last_exc
            raise LLMUnavailableError("AI service is temporarily unavailable.") from last_exc

        failures: list[str] = []
        last_exc = None
        saw_overload = False
        saw_empty = False

        for target_model in candidates:
            try:
                result = fn(target_model)
                self.last_model_used = target_model
                return result, target_model
            except genai_errors.APIError as exc:
                last_exc = exc
                if exc.code in self._RETRYABLE_STATUS_CODES:
                    saw_overload = True
                    failures.append(f"{target_model}={exc.code}")
                    logger.warning(
                        "Gemini model %s returned %s; failing over to next model.",
                        target_model,
                        exc.code,
                    )
                    continue
                if exc.code == 404:
                    failures.append(f"{target_model}=404")
                    logger.warning(
                        "Gemini model %s returned 404; failing over to next model.",
                        target_model,
                    )
                    continue
                raise LLMUnavailableError(
                    f"AI request failed ({exc.code}). Please check configuration."
                ) from exc
            except (TimeoutError, OSError, httpx.TransportError) as exc:
                last_exc = exc
                saw_overload = True
                reason = type(exc).__name__
                failures.append(f"{target_model}={reason}")
                logger.warning(
                    "Gemini model %s failed (%s); failing over to next model.",
                    target_model,
                    reason,
                )
                continue
            except _EmptyResponseError as exc:
                last_exc = exc
                saw_empty = True
                failures.append(f"{target_model}=empty")
                logger.warning(
                    "Gemini model %s returned empty output; failing over to next model.",
                    target_model,
                )
                continue

        summary = ", ".join(failures)
        if saw_overload:
            raise LLMOverloadedError(
                f"{ALL_MODELS_OVERLOADED_MESSAGE}. Tried: {summary}."
            ) from last_exc
        if saw_empty:
            raise LLMUnavailableError(
                f"AI returned empty responses. Tried: {summary}."
            ) from last_exc
        raise LLMUnavailableError(
            f"No configured AI models are available. Tried: {summary}."
        ) from last_exc

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model: str | None = None,
        max_output_tokens: int = 1024,
        temperature: float = 0.4,
    ) -> str:
        client = self._get_client()
        candidates = self._candidate_models(model)
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            thinking_config=self._build_thinking_config(),
        )

        def _invoke(target_model: str) -> str:
            response = client.models.generate_content(
                model=target_model,
                contents=user_prompt,
                config=config,
            )
            text = (response.text or "").strip()
            if not text:
                raise _EmptyResponseError(f"Empty response from {target_model}")
            return text

        text, _used_model = self._call_with_fallback(candidates, _invoke)
        return text

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: type[SchemaT],
        model: str | None = None,
        max_output_tokens: int = 1024,
        temperature: float = 0.2,
    ) -> SchemaT:
        client = self._get_client()
        candidates = self._candidate_models(model)
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            response_mime_type="application/json",
            response_schema=schema,
            thinking_config=self._build_thinking_config(),
        )

        def _invoke(target_model: str) -> str:
            response = client.models.generate_content(
                model=target_model,
                contents=user_prompt,
                config=config,
            )
            raw_text = (response.text or "").strip()
            if not raw_text:
                raise _EmptyResponseError(f"Empty response from {target_model}")
            return raw_text

        last_err: Exception | None = None
        retry_candidates = candidates
        for _ in range(2):  # Validate, retry once on malformed structured output
            raw_text, used_model = self._call_with_fallback(retry_candidates, _invoke)
            try:
                return schema.model_validate_json(raw_text)
            except (ValidationError, ValueError) as exc:
                last_err = exc
                retry_candidates = [used_model, *[m for m in candidates if m != used_model]]
        raise LLMStructuredOutputError(
            "AI returned an unexpected format. Please try again."
        ) from last_err

    def stream(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model: str | None = None,
        max_output_tokens: int = 1024,
        temperature: float = 0.4,
    ) -> Iterator[str]:
        client = self._get_client()
        candidates = self._candidate_models(model)
        config = types.GenerateContentConfig(
            system_instruction=system_prompt,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
            thinking_config=self._build_thinking_config(),
        )
        stream_iter, _used_model = self._call_with_fallback(
            candidates,
            lambda target_model: client.models.generate_content_stream(
                model=target_model,
                contents=user_prompt,
                config=config,
            ),
        )
        for chunk in stream_iter:
            if chunk.text:
                yield chunk.text

    def embed(
        self,
        texts: list[str],
        model: str | None = None,
        *,
        task_type: str = "RETRIEVAL_DOCUMENT",
        output_dimensionality: int | None = None,
    ) -> list[list[float]]:
        """Embed texts in batches using a single consistent embedding model."""
        if not texts:
            return []

        client = self._get_client()
        target_model = (model or self.settings.gemini_embed_model).strip()
        dim = output_dimensionality or self.settings.gemini_embed_dim
        batch_size = max(1, self.settings.embed_batch_size)
        config = types.EmbedContentConfig(
            task_type=task_type,
            output_dimensionality=dim,
        )

        all_vectors: list[list[float]] = []
        for start in range(0, len(texts), batch_size):
            batch = texts[start : start + batch_size]
            response, _used = self._call_with_fallback(
                [target_model],
                lambda active_model, contents=batch: client.models.embed_content(
                    model=active_model,
                    contents=contents,
                    config=config,
                ),
            )
            embeddings = response.embeddings or []
            if len(embeddings) != len(batch):
                raise LLMUnavailableError(
                    f"Embedding model '{target_model}' returned {len(embeddings)} vectors "
                    f"for {len(batch)} inputs."
                )
            for emb in embeddings:
                values = list(emb.values or [])
                if not values:
                    raise LLMUnavailableError(
                        f"Embedding model '{target_model}' returned an empty vector."
                    )
                all_vectors.append(_l2_normalize(values))
        return all_vectors

    def transcribe_audio(
        self,
        audio_bytes: bytes,
        *,
        mime_type: str,
        prompt: str,
        model: str | None = None,
    ) -> str:
        """Transcribe uploaded audio bytes via Gemini multimodal input with failover."""
        client = self._get_client()
        candidates = self._candidate_models(model)
        part = types.Part.from_bytes(data=audio_bytes, mime_type=mime_type)
        config = types.GenerateContentConfig(
            max_output_tokens=2048,
            temperature=0.0,
            thinking_config=self._build_thinking_config(),
        )

        def _invoke(target_model: str) -> str:
            response = client.models.generate_content(
                model=target_model,
                contents=[prompt, part],
                config=config,
            )
            text = (response.text or "").strip()
            if not text:
                raise _EmptyResponseError(f"Empty transcript from {target_model}")
            return text

        text, _used = self._call_with_fallback(candidates, _invoke)
        return text


class FakeLLMClient(LLMClient):
    """Deterministic fake LLM client for offline unit and integration tests."""

    def __init__(
        self,
        *,
        text_response: str = "Here is a helpful study explanation based on your notes.",
        structured_factory: Any = None,
        fail_with: Exception | None = None,
    ) -> None:
        self.text_response = text_response
        self.structured_factory = structured_factory
        self.fail_with = fail_with
        self.calls: list[dict[str, Any]] = []

    def generate(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model: str | None = None,
        max_output_tokens: int = 1024,
        temperature: float = 0.4,
    ) -> str:
        self.calls.append(
            {
                "method": "generate",
                "model": model,
                "max_output_tokens": max_output_tokens,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
        )
        if self.fail_with is not None:
            raise self.fail_with
        return self.text_response

    def generate_structured(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        schema: type[SchemaT],
        model: str | None = None,
        max_output_tokens: int = 1024,
        temperature: float = 0.2,
    ) -> SchemaT:
        self.calls.append(
            {
                "method": "generate_structured",
                "schema": schema.__name__,
                "model": model,
                "max_output_tokens": max_output_tokens,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
        )
        if self.fail_with is not None:
            raise self.fail_with

        if self.structured_factory is not None:
            result = self.structured_factory(schema, system_prompt, user_prompt)
            if isinstance(result, str):
                return schema.model_validate_json(result)
            return schema.model_validate(result)

        # Sensible deterministic defaults per schema name
        if schema.__name__ == "InputQualityResult":
            return schema.model_validate(
                {"is_valid_study_material": True, "reason": "Looks like valid study text."}
            )
        if schema.__name__ == "SectionDigest":
            return schema.model_validate(
                {
                    "index": 0,
                    "title": "Section Summary",
                    "summary": "Key concepts extracted from this study section.",
                    "key_terms": ["concept", "definition"],
                }
            )
        if schema.__name__ == "QuizPayload":
            return schema.model_validate(
                {
                    "title": "Practice Quiz",
                    "questions": [
                        {
                            "question": "Which option best reflects the core idea in your notes?",
                            "question_type": "mcq",
                            "options": [
                                "It describes the primary mechanism in the study material",
                                "It contradicts the study material",
                                "It is unrelated to the topic",
                                "None of the above",
                            ],
                            "correct_answer": (
                                "It describes the primary mechanism in the study material"
                            ),
                            "explanation": "This option matches the summary in your notes.",
                        },
                        {
                            "question": "Summarize the main takeaway in one sentence.",
                            "question_type": "short_answer",
                            "options": [],
                            "correct_answer": "State the key concept explained in the notes.",
                            "explanation": "Active recall checks your grasp of the main concept.",
                        },
                    ],
                }
            )
        if schema.__name__ == "FlashcardDeckPayload":
            return schema.model_validate(
                {
                    "title": "Study Flashcards",
                    "cards": [
                        {
                            "front": "Core Concept",
                            "back": "Main definition and role described in your notes.",
                            "hint": "Think about the key mechanism.",
                        },
                        {
                            "front": "Key Supporting Detail",
                            "back": "Important step or condition highlighted in the text.",
                            "hint": "Recall the sequence.",
                        },
                    ],
                }
            )
        raise LLMStructuredOutputError(f"No default fake factory for schema {schema.__name__}.")

    def stream(
        self,
        *,
        system_prompt: str,
        user_prompt: str,
        model: str | None = None,
        max_output_tokens: int = 1024,
        temperature: float = 0.4,
    ) -> Iterator[str]:
        yield self.generate(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            model=model,
            max_output_tokens=max_output_tokens,
            temperature=temperature,
        )

    def embed(
        self,
        texts: list[str],
        model: str | None = None,
        *,
        task_type: str = "RETRIEVAL_DOCUMENT",
        output_dimensionality: int | None = None,
    ) -> list[list[float]]:
        """Return deterministic L2-normalized bag-of-words hashed vectors for offline tests."""
        dim = output_dimensionality or 128
        self.calls.append(
            {
                "method": "embed",
                "model": model,
                "task_type": task_type,
                "count": len(texts),
                "output_dimensionality": dim,
            }
        )
        if self.fail_with is not None:
            raise self.fail_with
        return [_fake_embed_text(text, dim) for text in texts]

    def transcribe_audio(
        self,
        audio_bytes: bytes,
        *,
        mime_type: str,
        prompt: str,
        model: str | None = None,
    ) -> str:
        """Return deterministic fake transcript for offline voice tests."""
        self.calls.append(
            {
                "method": "transcribe_audio",
                "model": model,
                "mime_type": mime_type,
                "bytes": len(audio_bytes),
            }
        )
        if self.fail_with is not None:
            raise self.fail_with
        return "Explain how mitochondria produce ATP."


_FAKE_TOKEN_RE = re.compile(r"[a-z0-9]{2,}")
_FAKE_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "that",
        "this",
        "with",
        "from",
        "are",
        "was",
        "were",
        "what",
        "which",
        "where",
        "when",
        "how",
        "why",
        "do",
        "does",
        "is",
        "in",
        "of",
        "on",
        "to",
        "by",
        "into",
        "about",
        "your",
    }
)


def _l2_normalize(values: list[float]) -> list[float]:
    norm = math.sqrt(sum(v * v for v in values))
    if norm == 0.0:
        return [0.0 for _ in values]
    return [v / norm for v in values]


def _fake_embed_text(text: str, dim: int) -> list[float]:
    vec = [0.0] * dim
    tokens = [tok for tok in _FAKE_TOKEN_RE.findall(text.lower()) if tok not in _FAKE_STOPWORDS]
    if not tokens:
        return vec
    for tok in tokens:
        # Hash full word and light 5-char stem so simple inflections still overlap.
        for key in (tok, tok[:5]):
            digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
            idx = int.from_bytes(digest[:4], "little") % dim
            sign = 1.0 if (digest[4] & 1) == 0 else -1.0
            weight = 1.0 if key == tok else 0.5
            vec[idx] += sign * weight
    return _l2_normalize(vec)

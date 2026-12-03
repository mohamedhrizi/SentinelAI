"""LLM provider wrapper. Everything else depends only on `.with_structured_output(schema)`, so
switching provider means changing this file (or GROQ_MODEL / GROQ_FALLBACK_MODEL in .env)."""
from __future__ import annotations

import os
from pathlib import Path

import truststore

truststore.inject_into_ssl()  # AVG TLS inspection: verify against the OS store

from dotenv import load_dotenv  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
load_dotenv(ROOT / ".env")

DEFAULT_MODEL = "openai/gpt-oss-120b"
DEFAULT_FALLBACK = "openai/gpt-oss-20b"  # separate free-tier quota; smaller but same family


class LLMUnavailable(RuntimeError):
    pass


def model_name() -> str:
    return os.environ.get("GROQ_MODEL", DEFAULT_MODEL)


def fallback_model_name() -> str | None:
    return os.environ.get("GROQ_FALLBACK_MODEL", DEFAULT_FALLBACK) or None


def _is_rate_limit(e: Exception) -> bool:
    return getattr(e, "status_code", None) == 429 or "rate limit" in str(e).lower()


class StructuredWithFallback:
    """Runnable-like: tries each model in order, moving on only on rate-limit (HTTP 429) errors.

    Other errors (e.g. invalid JSON) propagate so the workflow's validate/retry edge handles them.
    `last_model` records which model produced the last answer (shown in the report trace).
    """

    def __init__(self, chain: list[tuple[str, object]]):
        self.chain = chain
        self.last_model: str | None = None

    def invoke(self, messages):
        last_err: Exception | None = None
        for name, runnable in self.chain:
            try:
                out = runnable.invoke(messages)
                self.last_model = name
                return out
            except Exception as e:  # noqa: BLE001
                if not _is_rate_limit(e):
                    raise
                last_err = e
        raise last_err  # every model rate-limited


class GroqLLM:
    """Primary model with automatic fallback when its quota is exhausted."""

    def __init__(self, primary: str, fallback: str | None):
        from langchain_groq import ChatGroq
        # temperature 0: investigations should be reproducible, not creative.
        # max_retries 2 covers per-minute limits; daily-limit 429s then fall through to the fallback.
        self.models = [(m, ChatGroq(model=m, temperature=0, max_retries=2, timeout=90))
                       for m in [primary, fallback] if m]

    def with_structured_output(self, schema, **_):
        # json_schema = the provider constrains generation to the schema (stronger than asking in
        # the prompt). Pydantic still validates the result.
        return StructuredWithFallback(
            [(name, llm.with_structured_output(schema, method="json_schema")) for name, llm in self.models])


def get_chat_model() -> GroqLLM:
    if not os.environ.get("GROQ_API_KEY"):
        raise LLMUnavailable("GROQ_API_KEY is not set (add it to .env)")
    fb = fallback_model_name()
    return GroqLLM(model_name(), fb if fb != model_name() else None)


def structured(llm, schema):
    return llm.with_structured_output(schema, method="json_schema")

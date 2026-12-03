"""Shared embedding model config (index build and query time MUST use the same model)."""
from __future__ import annotations

import os
from functools import lru_cache

import truststore

truststore.inject_into_ssl()  # AVG re-signs HTTPS; trust the OS store instead of disabling checks

from langchain_huggingface import HuggingFaceEmbeddings  # noqa: E402

MODEL_NAME = os.environ.get("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")
# BGE models are trained with an instruction prefix on the *query* side only (asymmetric retrieval).
QUERY_PROMPT = "Represent this sentence for searching relevant passages: "


@lru_cache(maxsize=1)
def get_embeddings() -> HuggingFaceEmbeddings:
    return HuggingFaceEmbeddings(
        model_name=MODEL_NAME,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
        query_encode_kwargs={"normalize_embeddings": True, "prompt": QUERY_PROMPT},
    )

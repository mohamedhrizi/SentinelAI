"""Lazily-built singleton investigator (the embedding model + index take a few seconds to load)."""
from __future__ import annotations

import threading

from rag.retriever import AttackRetriever
from workflow.graph import build_graph, run_investigation
from workflow.llm import get_chat_model, model_name


class Investigator:
    def __init__(self, llm=None, retriever: AttackRetriever | None = None, model: str | None = None):
        self._llm, self._retriever, self._model = llm, retriever, model
        self._graph = None
        self._lock = threading.Lock()

    def _ensure(self):
        with self._lock:
            if self._graph is None:
                llm = self._llm or get_chat_model()
                retriever = self._retriever or AttackRetriever.load()
                self._model = self._model or model_name()
                self._graph = build_graph(llm, retriever)
        return self._graph

    def investigate(self, alert: dict) -> dict:
        return run_investigation(self._ensure(), alert, self._model)

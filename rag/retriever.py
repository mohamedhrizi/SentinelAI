"""Query the ATT&CK index. Chunks are deduplicated so each technique appears once.

    r = AttackRetriever.load()
    r.search("many SYN packets with no reply to one host", k=5)
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.retrievers import BaseRetriever
from langchain_core.vectorstores import InMemoryVectorStore

from rag.embeddings import get_embeddings
from rag.index import CATALOG_PATH, INDEX_PATH


@dataclass
class Hit:
    technique_id: str
    name: str
    score: float  # cosine similarity of the best-matching chunk (vectors are normalized)
    matched_query: str
    snippet: str


class AttackRetriever:
    def __init__(self, store: InMemoryVectorStore, catalog: dict[str, dict]):
        self.store, self.catalog = store, catalog

    @classmethod
    def load(cls) -> "AttackRetriever":
        store = InMemoryVectorStore.load(str(INDEX_PATH), get_embeddings())
        return cls(store, json.loads(CATALOG_PATH.read_text()))

    def search(self, query: str, k: int = 5, fetch_k: int = 25) -> list[Hit]:
        best: dict[str, Hit] = {}
        for doc, score in self.store.similarity_search_with_score(query, k=fetch_k):
            tid = doc.metadata["technique_id"]
            if tid not in best or score > best[tid].score:
                best[tid] = Hit(tid, doc.metadata["name"], float(score), query, doc.page_content)
        return sorted(best.values(), key=lambda h: h.score, reverse=True)[:k]

    def multi_search(self, queries: list[str], k: int = 8, per_query: int = 5) -> list[Hit]:
        """Union of per-query results; a technique keeps its best score across queries."""
        best: dict[str, Hit] = {}
        for q in queries:
            for h in self.search(q, k=per_query):
                if h.technique_id not in best or h.score > best[h.technique_id].score:
                    best[h.technique_id] = h
        return sorted(best.values(), key=lambda h: h.score, reverse=True)[:k]


class LangChainAttackRetriever(BaseRetriever):
    """Same retriever behind LangChain's standard Retriever interface (usable in any LCEL chain)."""

    retriever: AttackRetriever
    k: int = 5

    model_config = {"arbitrary_types_allowed": True}

    def _get_relevant_documents(self, query: str, *, run_manager: CallbackManagerForRetrieverRun) -> list[Document]:
        return [Document(page_content=h.snippet,
                         metadata={"technique_id": h.technique_id, "name": h.name, "score": h.score})
                for h in self.retriever.search(query, k=self.k)]

"""Retrieval from first principles (study aid): what the vector store does, in ~20 lines of numpy.

    python -m rag.manual_retrieval "many connection attempts to different ports on one host"

1. Embed every chunk once (offline)          -> matrix D, shape (n_chunks, 384), rows L2-normalized
2. Embed the query (with BGE's query prefix) -> vector q, shape (384,), L2-normalized
3. Cosine similarity = dot product of unit vectors -> scores = D @ q
4. Take the top-k chunks, collapse chunks to techniques (keep best chunk per technique)
Then checks that the LangChain InMemoryVectorStore returns the same ranking.
"""
from __future__ import annotations

import json
import sys

import numpy as np

from rag.embeddings import get_embeddings
from rag.index import INDEX_PATH
from rag.retriever import AttackRetriever


def main(query: str, k: int = 5) -> None:
    raw = json.loads(INDEX_PATH.read_text())  # InMemoryVectorStore.dump format: {id: {vector, text, metadata}}
    items = [v.get("kwargs", v) for v in raw.values()]  # tolerate serialization wrappers
    D = np.array([it["vector"] for it in items], dtype=np.float32)
    tids = [it["metadata"]["technique_id"] for it in items]
    print(f"index: {D.shape[0]} chunks x {D.shape[1]} dims; row norms ~{np.linalg.norm(D, axis=1).mean():.3f}")

    q = np.array(get_embeddings().embed_query(query), dtype=np.float32)
    scores = D @ q  # cosine similarity, because both sides are unit vectors

    best: dict[str, float] = {}
    for i in np.argsort(-scores):
        best.setdefault(tids[i], float(scores[i]))
        if len(best) == k:
            break
    print(f"\nnumpy top-{k} for: {query!r}")
    for tid, s in best.items():
        print(f"  {s:.4f}  {tid}")

    lc = AttackRetriever.load().search(query, k=k)
    print("\nLangChain InMemoryVectorStore top-k:")
    for h in lc:
        print(f"  {h.score:.4f}  {h.technique_id}  {h.name}")
    same = [h.technique_id for h in lc] == list(best)
    print(f"\nsame ranking: {same}")


if __name__ == "__main__":
    main(" ".join(sys.argv[1:]) or "many connection attempts to different ports on one host")

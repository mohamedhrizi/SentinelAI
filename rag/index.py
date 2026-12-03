"""Build the ATT&CK vector index.

    python -m rag.index

technique records -> one Document per technique -> chunks (header repeated in every chunk)
-> BGE embeddings -> InMemoryVectorStore -> artifacts/attack_index.json
Also writes artifacts/attack_techniques.json (ID -> record) for lookups and validation.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from langchain_core.documents import Document
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag.attack_kb import load_techniques
from rag.embeddings import MODEL_NAME, get_embeddings

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"
INDEX_PATH = ARTIFACTS / "attack_index.json"
CATALOG_PATH = ARTIFACTS / "attack_techniques.json"

# ~250 tokens: under BGE's 512-token limit even with the header, small enough to stay on-topic.
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)


def header(t: dict) -> str:
    return (f"{t['id']} {t['full_name']}\n"
            f"Tactics: {', '.join(t['tactics']) or 'n/a'}. Platforms: {', '.join(t['platforms']) or 'n/a'}.")


def to_documents(techniques: list[dict]) -> list[Document]:
    docs = []
    for t in techniques:
        body = t["description"]
        if t["detection_strategies"]:
            body += "\n\nDetection strategies: " + "; ".join(t["detection_strategies"])
        for i, chunk in enumerate(splitter.split_text(body)):
            # Repeat the header so every chunk is self-describing for the embedding model.
            docs.append(Document(page_content=f"{header(t)}\n{chunk}",
                                 metadata={"technique_id": t["id"], "name": t["full_name"], "chunk": i}))
    return docs


def main() -> None:
    techniques = load_techniques()
    docs = to_documents(techniques)
    print(f"{len(techniques)} techniques -> {len(docs)} chunks; embedding with {MODEL_NAME} ...")
    t0 = time.time()
    store = InMemoryVectorStore.from_documents(docs, get_embeddings())
    print(f"embedded in {time.time() - t0:.0f}s")
    ARTIFACTS.mkdir(exist_ok=True)
    store.dump(str(INDEX_PATH))
    CATALOG_PATH.write_text(json.dumps({t["id"]: t for t in techniques}, indent=1))
    print(f"wrote {INDEX_PATH.name} ({INDEX_PATH.stat().st_size / 1e6:.1f} MB) and {CATALOG_PATH.name}")


if __name__ == "__main__":
    main()

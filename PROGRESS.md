# SentinelAI — Progress

**Current position:** All 3 days complete. Working end to end locally and in Docker; 21 tests passing;
60-alert investigation evaluation done. See [README](README.md) and the [learning guide](docs/LEARNING_GUIDE.md).

## Day 0 — done
- [x] Environment, conda env, pinned deps, repo layout, data downloaded and validated, Groq key

## Day 1 — detector + API — done
- [x] Preprocessing — `detector/features.py` (76 encoded features)
- [x] Autoencoder + training loop — `detector/model.py`, `detector/train.py`
- [x] Threshold + metrics — `detector/evaluate.py`
- [x] FastAPI + SQLite — `api/main.py`, `api/db.py`

## Day 2 — RAG + workflow — done
- [x] Manual retrieval (numpy, from first principles) — `rag/manual_retrieval.py` (identical ranking to LangChain)
- [x] ATT&CK knowledge base + LangChain index + retriever — `rag/`
- [x] LangGraph workflow with retry edge and grounding — `workflow/graph.py`
- [x] `/alerts/{id}/investigate`, `/simulate`, `/model` endpoints

## Day 3 — UI, packaging, evaluation — done
- [x] Streamlit dashboard — `ui/app.py`
- [x] Docker Compose — verified: healthy API, detection and full investigation inside the container, UI renders
- [x] Investigation review — 60 real alerts (planned: 10) — `docs/investigation_review.md`
- [x] README + learning guide + CV bullets

## Commands
```
python -m detector.train && python -m detector.evaluate && python -m rag.index   # build artifacts
uvicorn api.main:app            # http://127.0.0.1:8000/docs
streamlit run ui/app.py         # http://localhost:8501
python -m pytest -q             # 21 tests, offline
python scripts/evaluate_investigations.py [--resume]
docker compose up --build       # same URLs (API_PORT / UI_PORT to change host ports)
```

## Results
**Detector (KDDTest+):** ROC-AUC 0.959 · PR-AUC 0.965 · precision 0.934 · recall 0.720 · F1 0.813 · FPR 0.067.
Unseen attack types recall 0.737. FPR above target due to distribution shift (`service=private`).

**Investigations (60 alerts; 46 by gpt-oss-120b, 14 by gpt-oss-20b after the daily quota):**
retrieval recall@8 24% (seed query) → 56% (LLM-planned queries); mapping any-correct 46%, top-1 32%;
Probe 100%, DoS 35%, R2L 15%, U2R 46%; 0 failures; median 27 s; benign false positives judged benign: 0/6.

## Decisions log
- CPU-only PyTorch; preprocessor + autoencoder fit on benign flows only (novelty detection).
- Threshold = 1% FPR on benign validation (label-free); never tuned on test.
- Alert explanation = per-feature share of reconstruction error; evidence = comparison to benign percentiles.
- Vector store: LangChain `InMemoryVectorStore` (1,290 chunks; brute force is instant; avoids sunsetting `langchain-community`). `faiss-cpu` stays in requirements but is unused.
- Embeddings: BGE-small with query-side instruction prefix; chunks 1000/150 with the technique header repeated.
- LLM: Groq `openai/gpt-oss-120b`, temperature 0, JSON-schema structured output; fallback to `gpt-oss-20b` only on HTTP 429.
- LLM never sees the ground-truth label; technique IDs restricted to retrieved candidates, validated, grounded from the catalog.
- Docker: one image / two services, non-root, artifacts mounted read-only, optional extra CA in `docker/certs/` for TLS inspection.

## Environment notes
- Smart App Control: pinned pandas 2.3.3, pyarrow 21.0.0, scikit-learn 1.7.2 (newer wheels blocked). Never disable SAC.
- AVG TLS inspection: `truststore` on the host; AVG root cert added to the Docker image (`docker/certs/*.crt`, git-ignored).
- Groq free tier: 200k tokens/day for gpt-oss-120b (~45 investigations/day).
- Docker Desktop VM uses ~2.7 GB RAM; stop it with `docker desktop stop` when not needed.

## Possible next steps
Hybrid retrieval (BM25 + dense) and re-ranking · base-rate-aware benign check in the workflow · time-window
features for R2L/U2R · supervised baseline · modern dataset (CIC-IDS2017, UNSW-NB15).

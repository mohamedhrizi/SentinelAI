# SentinelAI

**AI-assisted Security Operations Center (SOC) platform.** A PyTorch autoencoder trained only on benign
traffic flags anomalous network connections; a LangGraph agent investigates each alert by retrieving
relevant MITRE ATT&CK techniques (RAG) and producing a structured, validated report with an LLM.

```
Streamlit dashboard ──HTTP──► FastAPI ──► PyTorch autoencoder ──► alert (SQLite)
                                 │
                                 └─► LangGraph: evidence → LLM query plan → ATT&CK retrieval
                                                 → LLM report → validation (retry) → grounded report
```

> **Dataset note:** NSL-KDD (derived from KDD'99, 1998-99) does not represent modern traffic. It is used as
> a well-understood benchmark with held-out attack types, not as a claim about production performance.

## Results

**Detector** on held-out KDDTest+ (22,544 flows, 17 attack types never seen in training; threshold set
on benign validation data for a 1% false-positive target, never tuned on test):

| ROC-AUC | PR-AUC | Precision | Recall | F1 | False-positive rate |
|---|---|---|---|---|---|
| 0.959 | 0.965 | 0.934 | 0.720 | 0.813 | 0.067 |

- Recall on **unseen** attack types: 73.7% (seen: 71.4%), so it generalizes to new attacks.
- Strong on DoS (87%) and Probe (88%); weak on R2L (21%) and U2R (40%), which look normal one connection at a time.
- Test FPR (6.7%) exceeds the 1% target because of distribution shift (`service=private` traffic), analysed in the [learning guide](docs/LEARNING_GUIDE.md#5-threshold-and-metrics-detectortrainpy-detectorevaluatepy).

**Investigations** (full pipeline, real LLM, scored against a reference mapping): see
[docs/investigation_review.md](docs/investigation_review.md).

| 60 real alerts (54 attacks, 6 benign false positives) | Result |
|---|---|
| Retrieval recall@8: raw-evidence query → **LLM-planned queries** | 24% → **56%** |
| Correct ATT&CK technique among those mapped (top-1) | 46% (32%) |
| Probe attacks (scans) mapped correctly | 100% |
| Failed investigations · median latency | 0 · 27 s |
| Benign false positives judged "benign" by the LLM | 0 of 6 (5 suspicious, 1 malicious) |

Honest reading: LLM query planning more than doubles retrieval quality, and scans are handled well. DoS flows
are often mapped to scanning (their single-flow features look alike), R2L is weak, and the LLM does not yet
filter the detector's false positives. Details and every investigation are in the review.

## Features

- **Unsupervised detection** with per-alert explanations (which features caused the reconstruction error).
- **Evidence builder** that compares each value to benign-traffic percentiles, so the LLM reads context instead of raw numbers.
- **RAG over MITRE ATT&CK v20.1**: 706 techniques with mitigations and detection strategies, BGE embeddings, LangChain vector store.
- **LangGraph workflow** with LLM query planning, structured JSON-schema outputs, code validation, a retry edge with error feedback, and grounding against the official ATT&CK catalog.
- **FastAPI** backend with SQLite alert store, and a **Streamlit** SOC dashboard (alert queue, score charts, investigation view with workflow trace, model metrics).
- **Docker Compose** deployment, **pytest** suite (offline LLM fakes), automated investigation evaluation.

## Quick start (local)

```powershell
conda create -n sentinelai python=3.11 -y
conda activate sentinelai
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
copy .env.example .env            # add GROQ_API_KEY (free at console.groq.com)

python scripts/download_data.py   # NSL-KDD + ATT&CK
python -m detector.train          # ~2.5 min on CPU
python -m detector.evaluate       # test metrics -> artifacts/metrics.json
python -m rag.index               # ATT&CK vector index (~2 min, downloads embedding model)

uvicorn api.main:app              # API  http://127.0.0.1:8000/docs
streamlit run ui/app.py           # UI   http://localhost:8501
```
In the dashboard, click **Replay traffic** (demo: replays held-out test flows), select an alert, then **Run AI investigation**.

## Docker

After the training/index steps above (artifacts are mounted, not baked into the image):
```powershell
docker compose up --build         # UI http://localhost:8501 · API http://localhost:8000/docs
```
Behind a TLS-inspecting antivirus or proxy, put its root certificate (`*.crt`, PEM) in `docker/certs/`; verification stays on.

## API

| Method | Path | Purpose |
|---|---|---|
| POST | `/detect` | Score flows (41 NSL-KDD features each); anomalies become alerts |
| POST | `/simulate?n=200` | Demo: replay random held-out test flows through `/detect` |
| GET | `/alerts`, `/alerts/{id}` | Alert queue / one alert with flow, explanation and report |
| POST | `/alerts/{id}/investigate` | Run the LangGraph investigation and store the report |
| GET | `/model` | Threshold, training history, test metrics |
| GET | `/health` | Liveness |

## Tests and evaluation

```powershell
python -m pytest -q                                   # offline (LLM and retriever faked)
python scripts/evaluate_investigations.py             # real LLM, writes docs/investigation_review.md
python -m rag.manual_retrieval "port scan"            # retrieval from first principles (numpy)
```

## Project layout

```
detector/   preprocessing, autoencoder, training, evaluation, inference + explanations, benign baseline
rag/        ATT&CK parsing, chunking + embeddings + vector index, retriever, reference mapping
workflow/   evidence builder, LLM wrapper, output schemas, LangGraph graph, service
api/        FastAPI app, SQLite store
ui/         Streamlit dashboard
scripts/    data download/check, traffic replay, investigation evaluation
tests/      pytest suite + offline fakes
docs/       learning guide, investigation review
```

## Stack

PyTorch · scikit-learn · pandas · LangChain · LangGraph · sentence-transformers (BGE) · Groq (`openai/gpt-oss-120b`) ·
FastAPI · Pydantic · SQLite · Streamlit · Altair · Docker Compose · pytest

## Limitations

- Per-connection features: attacks that look normal per flow (password guessing, mailbombs) are mostly missed.
- Investigation quality is bounded by single-flow evidence (no IPs, payloads or timelines) and is measured against an author-defined mapping.
- Demo-grade deployment: no authentication, synchronous investigations, SQLite.

See [docs/LEARNING_GUIDE.md](docs/LEARNING_GUIDE.md) for the design decisions, concepts and interview notes.

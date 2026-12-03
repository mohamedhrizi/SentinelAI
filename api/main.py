"""SentinelAI API.

    uvicorn api.main:app --reload          (docs at http://127.0.0.1:8000/docs)
"""
from __future__ import annotations

import json
import threading
from contextlib import asynccontextmanager
from typing import Any

import pandas as pd
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, ConfigDict, Field, create_model

from api import db
from detector.detector import ARTIFACTS, Detector
from detector.features import CATEGORICAL, FEATURES, load
from workflow.llm import LLMUnavailable, _is_rate_limit
from workflow.service import Investigator

# One field per NSL-KDD feature: the 3 categoricals are strings, everything else numeric.
Flow = create_model(
    "Flow",
    __config__=ConfigDict(extra="forbid"),
    **{f: (str if f in CATEGORICAL else float, ...) for f in FEATURES},
)


class DetectRequest(BaseModel):
    flows: list[Flow] = Field(min_length=1, max_length=10_000)  # type: ignore[valid-type]
    # Optional ground-truth labels aligned with `flows` (demo replay only; never used for scoring).
    labels: list[str] | None = None


class FlowResult(BaseModel):
    score: float
    is_anomaly: bool
    top_features: dict[str, float]
    alert_id: int | None = None


class DetectResponse(BaseModel):
    threshold: float
    n_flows: int
    n_alerts: int
    results: list[FlowResult]


state: dict[str, Any] = {}


@asynccontextmanager
async def lifespan(app: FastAPI):
    state["detector"] = Detector.load()
    state["db"] = db.connect()
    state["db_lock"] = threading.Lock()  # sqlite connection shared across request threads
    # Built lazily on first investigation (loads embedding model + index); tests can replace it.
    state.setdefault("investigator", Investigator())
    yield
    state["db"].close()


app = FastAPI(title="SentinelAI", version="0.1.0", lifespan=lifespan)


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "threshold": state["detector"].threshold}


@app.post("/detect", response_model=DetectResponse)
def detect(req: DetectRequest) -> DetectResponse:
    if req.labels is not None and len(req.labels) != len(req.flows):
        raise HTTPException(422, "labels must align with flows")
    det: Detector = state["detector"]
    rows = [f.model_dump() for f in req.flows]
    scores = det.score(pd.DataFrame(rows))
    results = []
    with state["db_lock"]:
        for i, (row, s) in enumerate(zip(rows, scores)):
            alert_id = None
            if s.is_anomaly:
                label = req.labels[i] if req.labels else None
                alert_id = db.insert_alert(state["db"], s.score, det.threshold, row, s.top_features, label)
            results.append(FlowResult(score=s.score, is_anomaly=s.is_anomaly,
                                      top_features=s.top_features, alert_id=alert_id))
    return DetectResponse(threshold=det.threshold, n_flows=len(rows),
                          n_alerts=sum(r.is_anomaly for r in results), results=results)


@app.post("/simulate", response_model=DetectResponse)
def simulate(n: int = Query(100, ge=1, le=2000), seed: int | None = None) -> DetectResponse:
    """DEMO TRAFFIC: replay n random KDDTest+ flows (held-out data) through /detect.
    Ground-truth labels are stored for evaluation only and never shown to the LLM."""
    if "test_df" not in state:
        try:
            state["test_df"] = load("KDDTest+.txt")
        except FileNotFoundError:
            raise HTTPException(503, "NSL-KDD test data not found; run scripts/download_data.py")
    df = state["test_df"].sample(n, random_state=seed)
    return detect(DetectRequest(flows=df[FEATURES].to_dict(orient="records"), labels=df["label"].tolist()))


@app.get("/model")
def model_info() -> dict:
    det: Detector = state["detector"]
    metrics_path = ARTIFACTS / "metrics.json"
    return {
        "threshold": det.threshold,
        "target_fpr": det.meta["target_fpr"],
        "n_features": det.meta["n_features"],
        "epochs_trained": len(det.meta["history"]),
        "history": det.meta["history"],
        "test_metrics": json.loads(metrics_path.read_text()) if metrics_path.exists() else None,
    }


@app.post("/alerts/{alert_id}/investigate")
def investigate(alert_id: int) -> dict:
    """Run the LangGraph investigation (RAG over ATT&CK + LLM) and store the report."""
    with state["db_lock"]:
        a = db.get_alert(state["db"], alert_id)
        if a is None:
            raise HTTPException(404, "alert not found")
        db.update_alert(state["db"], alert_id, "investigating")
    # Only detector evidence goes to the workflow; true_label is deliberately excluded.
    evidence = {k: a[k] for k in ("flow", "score", "threshold", "top_features")}
    try:
        report = state["investigator"].investigate(evidence)
    except LLMUnavailable as e:
        with state["db_lock"]:
            db.update_alert(state["db"], alert_id, "new")
        raise HTTPException(503, str(e))
    except Exception as e:
        if _is_rate_limit(e):  # quota, not a bug: leave the alert re-runnable
            with state["db_lock"]:
                db.update_alert(state["db"], alert_id, "new")
            raise HTTPException(503, "LLM quota exhausted on all configured models (Groq free tier); "
                                     "try again later or set GROQ_MODEL / GROQ_FALLBACK_MODEL")
        with state["db_lock"]:
            db.update_alert(state["db"], alert_id, "failed", {"error": str(e)[:500]})
        raise HTTPException(502, f"investigation failed: {e}"[:500])
    with state["db_lock"]:
        db.update_alert(state["db"], alert_id, "investigated", report)
        return db.get_alert(state["db"], alert_id)


@app.get("/alerts")
def alerts(status: str | None = None, limit: int = Query(50, ge=1, le=1000)) -> list[dict]:
    with state["db_lock"]:
        return db.list_alerts(state["db"], status, limit)


@app.get("/alerts/{alert_id}")
def alert(alert_id: int) -> dict:
    with state["db_lock"]:
        a = db.get_alert(state["db"], alert_id)
    if a is None:
        raise HTTPException(404, "alert not found")
    return a

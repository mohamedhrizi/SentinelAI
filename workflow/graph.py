"""LangGraph investigation workflow.

    build_context -> plan_queries -> retrieve -> analyze -> validate --ok--> finalize
                                                   ^           |
                                                   +--retry----+   (invalid output, max 2 attempts)

State flows through every node; each node returns only the keys it changes.
"""
from __future__ import annotations

import operator
import time
from typing import Annotated, Any, Callable, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from rag.retriever import AttackRetriever
from workflow.context import build_context, seed_query
from workflow.llm import _is_rate_limit, structured
from workflow.schemas import InvestigationReport, QueryPlan

MAX_ATTEMPTS = 2
N_CANDIDATES = 8

PLAN_SYSTEM = """You are a senior SOC analyst triaging an alert from a network anomaly detector.
The detector scores single network connections (NSL-KDD features: protocol, service, flags,
byte counts, login indicators, and traffic statistics over the last 2 seconds / 100 connections).
There are no IP addresses, payloads or timestamps.

From the evidence, write 1-3 hypotheses about what activity could explain it, then 2-3 search
queries for a MITRE ATT&CK knowledge base. Phrase queries as adversary behavior in ATT&CK
vocabulary (e.g. "network service scanning of many ports", "brute force password guessing"),
not as raw feature names."""

ANALYZE_SYSTEM = """You are a senior SOC analyst writing an investigation report for an alert from
a network anomaly detector (single-connection NSL-KDD features; no IPs, payloads or timestamps).

Rules:
- Base every claim on the evidence given. Quote concrete feature values in key_evidence.
- Map to at most 3 techniques, and ONLY use technique IDs from the candidate list. If none fit,
  return an empty techniques list. Copy IDs exactly.
- An anomaly is not automatically an attack: choose "benign" or "suspicious" when the evidence
  is weak or has a plausible benign explanation, and lower your confidence accordingly.
- Recommended actions must be concrete and feasible for a SOC analyst (what to check, query,
  block or escalate)."""


def _merge(a: dict, b: dict) -> dict:
    return {**a, **b}


class InvestigationState(TypedDict, total=False):
    alert: dict
    context: str
    hypotheses: list[str]
    queries: list[str]
    candidates: list[dict]
    report: dict | None
    errors: list[str]
    attempts: int
    timings: Annotated[dict, _merge]          # node -> seconds (merged across nodes)
    warnings: Annotated[list[str], operator.add]  # appended across nodes
    models: Annotated[list[str], operator.add]    # which model answered each LLM call


def _used(runnable) -> list[str]:
    m = getattr(runnable, "last_model", None)
    return [m] if m else []


def _timed(name: str, fn: Callable[[InvestigationState], dict]) -> Callable[[InvestigationState], dict]:
    def node(state: InvestigationState) -> dict:
        t0 = time.perf_counter()
        update = fn(state)
        prev = state.get("timings", {}).get(name, 0.0)  # analyze can run twice: accumulate
        return {**update, "timings": {name: round(prev + time.perf_counter() - t0, 3)}}
    return node


def _candidates_block(candidates: list[dict]) -> str:
    out = []
    for c in candidates:
        out.append(f"[{c['technique_id']}] {c['name']} (tactics: {', '.join(c['tactics'])})\n"
                   f"  {c['description']}")
    return "\n".join(out)


def build_graph(llm, retriever: AttackRetriever):
    """`llm`: anything with .with_structured_output(schema) -> runnable (GroqLLM, a LangChain chat
    model, or a test fake). Note: last_model tracking assumes one investigation at a time per graph."""
    planner = structured(llm, QueryPlan)
    analyst = structured(llm, InvestigationReport)
    catalog = retriever.catalog

    def context_node(state: InvestigationState) -> dict:
        return {"context": build_context(state["alert"]), "attempts": 0, "errors": [], "report": None}

    def plan_node(state: InvestigationState) -> dict:
        try:
            plan: QueryPlan = planner.invoke([
                SystemMessage(PLAN_SYSTEM),
                HumanMessage(f"Evidence:\n{state['context']}"),
            ])
        except Exception as e:  # graceful degradation: retrieval still runs on the deterministic seed query
            if _is_rate_limit(e):
                raise
            return {"hypotheses": [], "queries": [], "models": [],
                    "warnings": [f"query planning failed ({type(e).__name__}); used seed query only"]}
        return {"hypotheses": plan.hypotheses[:3], "queries": [q for q in plan.queries if q.strip()][:3],
                "models": _used(planner)}

    def retrieve_node(state: InvestigationState) -> dict:
        # LLM queries + one deterministic query, so retrieval never depends on the LLM alone.
        queries = state["queries"] + [seed_query(state["alert"])]
        hits = retriever.multi_search(queries, k=N_CANDIDATES)
        cands = []
        for h in hits:
            t = catalog[h.technique_id]
            cands.append({"technique_id": h.technique_id, "name": t["full_name"], "score": round(h.score, 4),
                          "matched_query": h.matched_query, "tactics": t["tactics"],
                          "description": t["description"][:700]})
        return {"candidates": cands}

    def analyze_node(state: InvestigationState) -> dict:
        msg = (f"Evidence:\n{state['context']}\n\n"
               f"Hypotheses from triage:\n" + "\n".join(f"- {h}" for h in state["hypotheses"]) +
               f"\n\nCandidate ATT&CK techniques (retrieved):\n{_candidates_block(state['candidates'])}")
        if state.get("errors"):
            msg += ("\n\nYour previous report was rejected for these reasons; fix them:\n"
                    + "\n".join(f"- {e}" for e in state["errors"]))
        attempts = state.get("attempts", 0) + 1
        try:
            report: InvestigationReport = analyst.invoke([SystemMessage(ANALYZE_SYSTEM), HumanMessage(msg)])
            return {"report": report.model_dump(), "attempts": attempts, "models": _used(analyst)}
        except Exception as e:
            if _is_rate_limit(e):  # quota exhausted on every model: retrying can't help
                raise
            # malformed / schema-violating output -> let validate() decide on retry
            return {"report": None, "attempts": attempts, "errors": [f"output was not valid JSON for the schema: {e}"[:400]]}

    def validate_node(state: InvestigationState) -> dict:
        report = state.get("report")
        if report is None:
            return {"errors": state.get("errors") or ["no report produced"]}
        allowed = {c["technique_id"] for c in state["candidates"]}
        errors = [f"technique {t['technique_id']} is not in the candidate list"
                  for t in report["techniques"] if t["technique_id"] not in allowed]
        if len(report["techniques"]) > 3:
            errors.append("more than 3 techniques")
        if not report["key_evidence"]:
            errors.append("key_evidence is empty")
        if not report["recommended_actions"]:
            errors.append("recommended_actions is empty")
        return {"errors": errors}

    def route(state: InvestigationState) -> str:
        if not state["errors"]:
            return "finalize"
        return "analyze" if state["attempts"] < MAX_ATTEMPTS else "finalize"

    def finalize_node(state: InvestigationState) -> dict:
        report, warnings = state.get("report"), []
        if report is None:
            raise RuntimeError(f"investigation failed after {state['attempts']} attempts: {state['errors']}")
        if state["errors"]:  # out of retries: keep the report, drop what's invalid, say so
            allowed = {c["technique_id"] for c in state["candidates"]}
            report = {**report, "techniques": [t for t in report["techniques"] if t["technique_id"] in allowed][:3]}
            warnings = [f"accepted after {state['attempts']} attempts; fixed: {e}" for e in state["errors"]]
        # Ground the techniques: official names, tactics, URL and ATT&CK mitigations from the catalog.
        for t in report["techniques"]:
            c = catalog[t["technique_id"]]
            t.update(name=c["full_name"], tactics=c["tactics"], url=c["url"], attack_mitigations=c["mitigations"][:6])
        return {"report": report, "warnings": warnings}

    g = StateGraph(InvestigationState)
    for name, fn in [("build_context", context_node), ("plan_queries", plan_node), ("retrieve", retrieve_node),
                     ("analyze", analyze_node), ("validate", validate_node), ("finalize", finalize_node)]:
        g.add_node(name, _timed(name, fn))
    g.add_edge(START, "build_context")
    g.add_edge("build_context", "plan_queries")
    g.add_edge("plan_queries", "retrieve")
    g.add_edge("retrieve", "analyze")
    g.add_edge("analyze", "validate")
    g.add_conditional_edges("validate", route, {"analyze": "analyze", "finalize": "finalize"})
    g.add_edge("finalize", END)
    return g.compile()


def run_investigation(graph, alert: dict, model: str = "") -> dict[str, Any]:
    """Run the graph and package everything the API/UI needs."""
    t0 = time.perf_counter()
    s = graph.invoke({"alert": alert, "timings": {}, "warnings": [], "models": []})
    used = sorted(set(s.get("models", [])))
    return {
        **s["report"],
        "meta": {
            "model": ", ".join(used) or model,
            "hypotheses": s["hypotheses"],
            "queries": s["queries"] + [seed_query(alert)],
            "candidates": [{k: c[k] for k in ("technique_id", "name", "score", "matched_query")} for c in s["candidates"]],
            "attempts": s["attempts"],
            "warnings": s["warnings"],
            "timings": s["timings"],
            "total_seconds": round(time.perf_counter() - t0, 2),
        },
    }

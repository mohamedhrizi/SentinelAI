"""Offline test doubles: a scripted chat model and a tiny in-memory retriever (no network, no model download)."""
from __future__ import annotations

from langchain_core.runnables import RunnableLambda

from rag.retriever import Hit
from workflow.schemas import InvestigationReport, QueryPlan

CATALOG = {
    "T1046": {"id": "T1046", "full_name": "Network Service Discovery", "tactics": ["discovery"],
              "description": "Adversaries may scan for services.", "mitigations": ["Network Segmentation"],
              "url": "https://attack.mitre.org/techniques/T1046"},
    "T1498": {"id": "T1498", "full_name": "Network Denial of Service", "tactics": ["impact"],
              "description": "Adversaries may flood the network.", "mitigations": ["Filter Network Traffic"],
              "url": "https://attack.mitre.org/techniques/T1498"},
}


def report(technique_ids=("T1046",), **overrides) -> InvestigationReport:
    data = dict(
        verdict="suspicious", confidence="medium", summary="Looks like a scan.",
        attack_hypothesis="port scan", key_evidence=["flag=REJ"],
        techniques=[{"technique_id": t, "name": "x", "confidence": "medium", "rationale": "r"} for t in technique_ids],
        recommended_actions=["check firewall logs"], false_positive_considerations=["health checks"])
    data.update(overrides)
    return InvestigationReport(**data)


class FakeLLM:
    """Implements just what the workflow uses: .with_structured_output(schema) -> runnable.

    `reports` are returned in order for successive analyze calls (to exercise the retry edge);
    an Exception instance in the list is raised instead.
    """

    def __init__(self, reports, plan_error: Exception | None = None):
        self.reports = list(reports)
        self.plan_error = plan_error
        self.analyze_calls = 0
        self.last_analyze_prompt = ""

    def with_structured_output(self, schema, **_):
        if schema is QueryPlan:
            def plan(_msgs):
                if self.plan_error:
                    raise self.plan_error
                return QueryPlan(hypotheses=["scan"], queries=["network service scanning"])
            return RunnableLambda(plan)

        def analyze(msgs):
            self.last_analyze_prompt = msgs[-1].content
            r = self.reports[min(self.analyze_calls, len(self.reports) - 1)]
            self.analyze_calls += 1
            if isinstance(r, Exception):
                raise r
            return r
        return RunnableLambda(analyze)


class FakeRetriever:
    catalog = CATALOG

    def multi_search(self, queries, k=8, per_query=5):
        return [Hit("T1046", "Network Service Discovery", 0.8, queries[0], "..."),
                Hit("T1498", "Network Denial of Service", 0.7, queries[0], "...")]

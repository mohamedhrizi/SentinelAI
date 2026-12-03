import pytest

from tests.conftest import needs_artifacts
from tests.fakes import FakeLLM, FakeRetriever, report

pytestmark = needs_artifacts  # uses artifacts/baseline.json for the evidence text


@pytest.fixture(scope="module")
def alert(test_df):
    from detector.detector import Detector
    from detector.features import FEATURES
    det = Detector.load()
    row = test_df[test_df.label == "portsweep"].head(1)
    s = det.score(row)[0]
    return {"flow": row.iloc[0][FEATURES].to_dict(), "score": s.score,
            "threshold": det.threshold, "top_features": s.top_features}


def run(llm, alert):
    from workflow.graph import build_graph, run_investigation
    return run_investigation(build_graph(llm, FakeRetriever()), alert, "fake")


def test_context_contains_evidence_not_label(alert):
    from workflow.context import build_context
    ctx = build_context(alert)
    assert "flag" in ctx and "percentile" in ctx
    assert "portsweep" not in ctx  # ground truth never reaches the LLM


def test_happy_path_grounds_techniques(alert):
    llm = FakeLLM([report(["T1046"])])
    out = run(llm, alert)
    assert out["verdict"] == "suspicious"
    t = out["techniques"][0]
    assert t["name"] == "Network Service Discovery"  # official name from catalog, not the LLM's "x"
    assert t["attack_mitigations"] == ["Network Segmentation"]
    assert out["meta"]["attempts"] == 1 and not out["meta"]["warnings"]
    assert {"build_context", "plan_queries", "retrieve", "analyze", "validate", "finalize"} <= set(out["meta"]["timings"])


def test_hallucinated_technique_triggers_retry_with_feedback(alert):
    llm = FakeLLM([report(["T9999"]), report(["T1498"])])
    out = run(llm, alert)
    assert llm.analyze_calls == 2
    assert "T9999 is not in the candidate list" in llm.last_analyze_prompt
    assert [t["technique_id"] for t in out["techniques"]] == ["T1498"]
    assert out["meta"]["attempts"] == 2


def test_out_of_retries_drops_invalid_and_warns(alert):
    llm = FakeLLM([report(["T9999", "T1046"])])  # always the same bad answer
    out = run(llm, alert)
    assert [t["technique_id"] for t in out["techniques"]] == ["T1046"]
    assert out["meta"]["warnings"]


def test_malformed_output_then_success(alert):
    llm = FakeLLM([ValueError("bad json"), report(["T1046"])])
    out = run(llm, alert)
    assert out["meta"]["attempts"] == 2 and out["techniques"][0]["technique_id"] == "T1046"


def test_planning_failure_degrades_to_seed_query(alert):
    out = run(FakeLLM([report(["T1046"])], plan_error=ValueError("bad plan json")), alert)
    assert out["techniques"][0]["technique_id"] == "T1046"
    assert len(out["meta"]["queries"]) == 1  # seed query only
    assert any("query planning failed" in w for w in out["meta"]["warnings"])


class _RateLimited(Exception):
    status_code = 429


def test_fallback_model_used_on_rate_limit():
    from langchain_core.runnables import RunnableLambda
    from workflow.llm import StructuredWithFallback

    def limited(_):
        raise _RateLimited("Rate limit reached: tokens per day")
    s = StructuredWithFallback([("big", RunnableLambda(limited)), ("small", RunnableLambda(lambda _: "ok"))])
    assert s.invoke([]) == "ok" and s.last_model == "small"


def test_non_rate_limit_errors_do_not_fall_back():
    from langchain_core.runnables import RunnableLambda
    from workflow.llm import StructuredWithFallback

    def broken(_):
        raise ValueError("bad json")
    s = StructuredWithFallback([("big", RunnableLambda(broken)), ("small", RunnableLambda(lambda _: "ok"))])
    with pytest.raises(ValueError):
        s.invoke([])


def test_rate_limit_on_every_model_fails_fast(alert):
    llm = FakeLLM([_RateLimited("Rate limit reached")])
    with pytest.raises(_RateLimited):
        run(llm, alert)
    assert llm.analyze_calls == 1  # no pointless retry


def test_always_malformed_raises(alert):
    with pytest.raises(RuntimeError, match="investigation failed"):
        run(FakeLLM([ValueError("bad json")]), alert)

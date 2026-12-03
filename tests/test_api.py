import pytest
from fastapi.testclient import TestClient

from tests.conftest import needs_artifacts

pytestmark = needs_artifacts


@pytest.fixture()
def client(tmp_path, monkeypatch):
    monkeypatch.setenv("SENTINEL_DB", str(tmp_path / "test.db"))
    from api.main import app, state
    from tests.fakes import FakeLLM, FakeRetriever, report
    from workflow.service import Investigator
    state["investigator"] = Investigator(FakeLLM([report(["T1046"])]), FakeRetriever(), "fake")
    with TestClient(app) as c:
        yield c
    state.pop("investigator", None)


def test_simulate_and_investigate(client):
    sim = client.post("/simulate", params={"n": 200, "seed": 3}).json()
    alert_id = next(r["alert_id"] for r in sim["results"] if r["alert_id"])
    a = client.post(f"/alerts/{alert_id}/investigate").json()
    assert a["status"] == "investigated"
    assert a["report"]["techniques"][0]["technique_id"] == "T1046"
    assert client.get(f"/alerts/{alert_id}").json()["report"]["verdict"] == "suspicious"
    assert client.post("/alerts/999999/investigate").status_code == 404


def test_model_info(client):
    info = client.get("/model").json()
    assert info["threshold"] > 0 and info["test_metrics"]["roc_auc"] > 0.9


def _payload(df):
    from detector.features import FEATURES
    return {"flows": df[FEATURES].to_dict(orient="records"), "labels": df["label"].tolist()}


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_detect_stores_only_anomalies(client, test_df):
    df = test_df.sample(300, random_state=1)
    body = client.post("/detect", json=_payload(df)).json()
    assert body["n_flows"] == 300
    flagged = [r for r in body["results"] if r["is_anomaly"]]
    assert body["n_alerts"] == len(flagged) > 0
    assert all(r["alert_id"] is not None for r in flagged)

    alerts = client.get("/alerts", params={"limit": 1000}).json()
    assert len(alerts) == len(flagged)
    a = client.get(f"/alerts/{flagged[0]['alert_id']}").json()
    assert a["status"] == "new" and a["flow"]["service"] and a["true_label"]


def test_missing_feature_is_rejected(client, test_df):
    payload = _payload(test_df.head(1))
    del payload["flows"][0]["src_bytes"]
    assert client.post("/detect", json=payload).status_code == 422


def test_unknown_alert_404(client):
    assert client.get("/alerts/999999").status_code == 404

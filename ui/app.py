"""SentinelAI SOC dashboard (talks to the FastAPI backend only).

    streamlit run ui/app.py        -> http://localhost:8501
"""
from __future__ import annotations

import os

import altair as alt
import pandas as pd
import requests
import streamlit as st

API = os.environ.get("SENTINEL_API", "http://127.0.0.1:8000")

st.set_page_config(page_title="SentinelAI · SOC", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 1.6rem; padding-bottom: 2rem;}
div[data-testid="stMetric"] {background:#161B26; border:1px solid #232A3A; border-radius:10px; padding:12px 16px;}
div[data-testid="stMetricLabel"] p {color:#8B93A7; font-size:0.8rem; text-transform:uppercase; letter-spacing:.04em;}
.pill {display:inline-block; padding:2px 10px; border-radius:999px; font-size:0.8rem; font-weight:600;}
.v-malicious {background:#3B1219; color:#FF6B81; border:1px solid #6B1F2C;}
.v-suspicious {background:#3A2A0C; color:#FFB547; border:1px solid #6B4B12;}
.v-benign {background:#0F2E22; color:#4ADE80; border:1px solid #1B5A3E;}
.card {background:#161B26; border:1px solid #232A3A; border-radius:10px; padding:14px 18px; margin-bottom:10px;}
.muted {color:#8B93A7; font-size:0.85rem;}
.demo {background:#1B2333; border:1px dashed #3A4763; border-radius:8px; padding:6px 12px; color:#9FB3D9; font-size:0.82rem;}
</style>
""", unsafe_allow_html=True)


# ---------- API helpers ----------
def api(method: str, path: str, timeout: float = 30, **kw):
    r = requests.request(method, f"{API}{path}", timeout=timeout, **kw)
    if not r.ok:
        try:
            detail = r.json().get("detail", r.text)
        except ValueError:
            detail = r.text
        raise RuntimeError(f"{r.status_code}: {detail}")
    return r.json()


@st.cache_data(ttl=60, show_spinner=False)
def model_info():
    return api("GET", "/model")


def load_alerts() -> pd.DataFrame:
    rows = api("GET", "/alerts", params={"limit": 1000})
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows)
    df["x_threshold"] = df["score"] / df["threshold"]
    df["service"] = df["flow"].map(lambda f: f["service"])
    df["protocol"] = df["flow"].map(lambda f: f["protocol_type"])
    df["flag"] = df["flow"].map(lambda f: f["flag"])
    df["top_feature"] = df["top_features"].map(lambda t: next(iter(t), ""))
    df["verdict"] = df["report"].map(lambda r: r.get("verdict") if isinstance(r, dict) else None)
    df["technique"] = df["report"].map(
        lambda r: ", ".join(t["technique_id"] for t in r.get("techniques", [])) if isinstance(r, dict) else None)
    return df


def pill(verdict: str) -> str:
    return f'<span class="pill v-{verdict}">{verdict.upper()}</span>'


# ---------- Sidebar ----------
with st.sidebar:
    st.markdown("## SentinelAI")
    st.caption("AI-assisted SOC: autoencoder anomaly detection + LLM investigation grounded in MITRE ATT&CK")
    try:
        health = api("GET", "/health", timeout=5)
        st.success(f"API online · threshold {health['threshold']:.4f}")
    except Exception as e:  # noqa: BLE001
        st.error(f"API offline at {API}\n\nStart it with:\n`uvicorn api.main:app`\n\n{e}")
        st.stop()

    st.markdown("### Traffic simulator")
    st.markdown('<div class="demo">DEMO DATA: replays real held-out NSL-KDD test flows through the detector. '
                'Dataset labels are kept for evaluation only.</div>', unsafe_allow_html=True)
    n = st.slider("Flows to replay", 50, 1000, 200, step=50)
    if st.button("Replay traffic", width="stretch", type="primary"):
        with st.spinner("Scoring flows..."):
            res = api("POST", "/simulate", params={"n": n}, timeout=120)
        st.toast(f"{res['n_flows']} flows scored → {res['n_alerts']} alerts")
    st.button("Refresh", width="stretch")
    st.caption(f"Backend: `{API}`")

alerts = load_alerts()

# ---------- Header + KPIs ----------
st.markdown("# Security Operations Overview")
st.markdown('<span class="muted">Network flows scored by a PyTorch autoencoder trained only on benign traffic. '
            'Alerts are investigated by a LangGraph workflow: ATT&CK retrieval (RAG) + LLM report.</span>',
            unsafe_allow_html=True)
st.write("")

k = st.columns(5)
if alerts.empty:
    for c, label in zip(k, ["Alerts", "Awaiting triage", "Investigated", "Malicious verdicts", "Median severity"]):
        c.metric(label, "—")
else:
    k[0].metric("Alerts", len(alerts))
    k[1].metric("Awaiting triage", int((alerts.status == "new").sum()))
    k[2].metric("Investigated", int((alerts.status == "investigated").sum()))
    k[3].metric("Malicious verdicts", int((alerts.verdict == "malicious").sum()))
    k[4].metric("Median severity", f"{alerts.x_threshold.median():.1f}× thr")

tab_queue, tab_inv, tab_model = st.tabs(["Alert queue", "Investigation", "Detector model"])

# ---------- Alert queue ----------
with tab_queue:
    if alerts.empty:
        st.info("No alerts yet. Use **Replay traffic** in the sidebar to stream demo flows through the detector.")
    else:
        left, right = st.columns([3, 2], gap="large")
        with left:
            st.markdown("#### Alert queue")
            show = alerts[["id", "created_at", "x_threshold", "protocol", "service", "flag",
                           "top_feature", "status", "verdict", "technique"]].rename(columns={
                "id": "ID", "created_at": "Time (UTC)", "x_threshold": "Severity", "protocol": "Proto",
                "service": "Service", "flag": "Flag", "top_feature": "Top driver", "status": "Status",
                "verdict": "AI verdict", "technique": "ATT&CK"})
            event = st.dataframe(
                show, hide_index=True, width="stretch", height=460,
                on_select="rerun", selection_mode="single-row",
                column_config={"Severity": st.column_config.ProgressColumn(
                    "Severity (× threshold)", format="%.1f×", min_value=0,
                    max_value=float(max(10, show["Severity"].max())))},
            )
            if event.selection.rows:
                st.session_state["selected_alert"] = int(show.iloc[event.selection.rows[0]]["ID"])
                st.caption(f"Selected alert #{st.session_state['selected_alert']} → open the **Investigation** tab")
        with right:
            st.markdown("#### Anomaly score distribution")
            thr = float(alerts.threshold.iloc[0])
            hist = alt.Chart(alerts).mark_bar(color="#4F8CFF", opacity=0.85).encode(
                x=alt.X("score:Q", bin=alt.Bin(maxbins=40), title="reconstruction error"),
                y=alt.Y("count():Q", title="alerts"))
            rule = alt.Chart(pd.DataFrame({"t": [thr]})).mark_rule(color="#FF6B81", strokeDash=[4, 4]).encode(x="t:Q")
            st.altair_chart((hist + rule).properties(height=210), width="stretch")

            st.markdown("#### Top anomaly drivers")
            drivers = alerts["top_feature"].value_counts().head(8).rename_axis("feature").reset_index(name="alerts")
            st.altair_chart(alt.Chart(drivers).mark_bar(color="#7C5CFF").encode(
                x=alt.X("alerts:Q"), y=alt.Y("feature:N", sort="-x", title=None)).properties(height=210),
                width="stretch")

# ---------- Investigation ----------
with tab_inv:
    if alerts.empty:
        st.info("No alerts to investigate yet.")
    else:
        ids = alerts["id"].tolist()
        default = st.session_state.get("selected_alert", ids[0])
        alert_id = st.selectbox(
            "Alert", ids, index=ids.index(default) if default in ids else 0,
            format_func=lambda i: (lambda r: f"#{i} · {r.protocol}/{r.service} · flag {r.flag} · "
                                             f"{r.x_threshold:.1f}× threshold · {r.status}")(
                alerts.set_index("id").loc[i]))
        a = api("GET", f"/alerts/{alert_id}")
        c1, c2 = st.columns([2, 3], gap="large")

        with c1:
            st.markdown("#### Detector evidence")
            m = st.columns(2)
            m[0].metric("Anomaly score", f"{a['score']:.4f}")
            m[1].metric("Severity", f"{a['score'] / a['threshold']:.1f}× thr")
            tf = pd.DataFrame({"feature": list(a["top_features"]), "share": list(a["top_features"].values())})
            st.altair_chart(alt.Chart(tf).mark_bar(color="#FFB547").encode(
                x=alt.X("share:Q", axis=alt.Axis(format="%"), title="share of reconstruction error"),
                y=alt.Y("feature:N", sort="-x", title=None),
                tooltip=["feature", alt.Tooltip("share:Q", format=".1%")]).properties(height=180),
                width="stretch")
            f = a["flow"]
            st.markdown(f"""<div class="card"><b>Connection</b><br>
                <span class="muted">protocol</span> {f['protocol_type']} · <span class="muted">service</span> {f['service']}
                · <span class="muted">flag</span> {f['flag']}<br>
                <span class="muted">duration</span> {f['duration']:g}s · <span class="muted">bytes out/in</span>
                {f['src_bytes']:g} / {f['dst_bytes']:g}<br>
                <span class="muted">conns to host (2s)</span> {f['count']:g} · <span class="muted">SYN err</span>
                {f['serror_rate']:.0%} · <span class="muted">REJ err</span> {f['rerror_rate']:.0%}</div>""",
                        unsafe_allow_html=True)
            with st.expander("All 41 flow features"):
                st.dataframe(pd.DataFrame(f.items(), columns=["feature", "value"]).astype(str),
                             hide_index=True, width="stretch")
            if a.get("true_label"):
                st.markdown(f'<div class="demo">Dataset label (evaluation only, hidden from the AI): '
                            f'<b>{a["true_label"]}</b></div>', unsafe_allow_html=True)

        with c2:
            st.markdown("#### AI investigation")
            rep = a.get("report") if a["status"] == "investigated" else None
            label = "Re-run investigation" if rep else "Run AI investigation"
            if st.button(label, type="primary"):
                with st.spinner("Planning queries → retrieving ATT&CK techniques → LLM analysis → validation ..."):
                    try:
                        a = api("POST", f"/alerts/{alert_id}/investigate", timeout=300)
                        rep = a["report"]
                    except Exception as e:  # noqa: BLE001
                        st.error(f"Investigation failed: {e}")
            if a["status"] == "failed" and not rep:
                st.warning(f"Last investigation failed: {(a.get('report') or {}).get('error', 'unknown error')}")
            if not rep:
                st.info("Not investigated yet. The workflow plans ATT&CK search queries, retrieves candidate "
                        "techniques, and asks the LLM for a structured, validated report (~10-20 s).")
            else:
                st.markdown(f"{pill(rep['verdict'])} &nbsp; <span class='muted'>confidence</span> "
                            f"<b>{rep['confidence']}</b>", unsafe_allow_html=True)
                st.markdown(f"**{rep['attack_hypothesis']}**")
                st.write(rep["summary"])
                if rep["techniques"]:
                    st.markdown("##### MITRE ATT&CK mapping")
                    for t in rep["techniques"]:
                        st.markdown(
                            f"""<div class="card"><b><a href="{t['url']}" target="_blank">{t['technique_id']}</a>
                            · {t['name']}</b> <span class="muted">({', '.join(t['tactics'])} · {t['confidence']} confidence)</span><br>
                            {t['rationale']}<br><span class="muted">ATT&CK mitigations:</span>
                            {', '.join(t.get('attack_mitigations', [])) or '—'}</div>""", unsafe_allow_html=True)
                e1, e2 = st.columns(2)
                with e1:
                    st.markdown("##### Key evidence")
                    st.markdown("\n".join(f"- {x}" for x in rep["key_evidence"]))
                    st.markdown("##### Benign explanations to rule out")
                    st.markdown("\n".join(f"- {x}" for x in rep["false_positive_considerations"]))
                with e2:
                    st.markdown("##### Recommended actions")
                    st.markdown("\n".join(f"{i}. {x}" for i, x in enumerate(rep["recommended_actions"], 1)))
                meta = rep.get("meta", {})
                with st.expander("Workflow trace (queries, retrieved candidates, timings)"):
                    st.markdown(f"**Model:** `{meta.get('model')}` · **attempts:** {meta.get('attempts')} · "
                                f"**total:** {meta.get('total_seconds')} s")
                    st.markdown("**Hypotheses**\n" + "\n".join(f"- {h}" for h in meta.get("hypotheses", [])))
                    st.markdown("**Retrieval queries**\n" + "\n".join(f"- {q}" for q in meta.get("queries", [])))
                    if meta.get("candidates"):
                        st.dataframe(pd.DataFrame(meta["candidates"]), hide_index=True, width="stretch")
                    if meta.get("timings"):
                        st.json(meta["timings"], expanded=False)
                    for w in meta.get("warnings", []):
                        st.warning(w)

# ---------- Model ----------
with tab_model:
    info = model_info()
    tm = info.get("test_metrics")
    st.markdown("#### Detector performance on held-out KDDTest+")
    st.caption("22,544 flows, including 17 attack types never seen in training. Threshold chosen on validation "
               f"benign traffic for a {info['target_fpr']:.0%} false-positive target; never tuned on the test set.")
    if tm:
        c = st.columns(6)
        for col, (key, label) in zip(c, [("roc_auc", "ROC-AUC"), ("pr_auc", "PR-AUC"), ("precision", "Precision"),
                                         ("recall", "Recall"), ("f1", "F1"), ("fpr", "False-pos. rate")]):
            col.metric(label, f"{tm[key]:.3f}")
        l, r = st.columns(2, gap="large")
        with l:
            st.markdown("##### Recall by attack category")
            cat = pd.DataFrame(tm["recall_by_category"].items(), columns=["category", "recall"])
            st.altair_chart(alt.Chart(cat).mark_bar(color="#4F8CFF").encode(
                x=alt.X("recall:Q", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
                y=alt.Y("category:N", sort="-x", title=None)).properties(height=200), width="stretch")
            st.caption(f"Seen attack types: {tm['recall_seen_types']:.1%} · unseen types: {tm['recall_unseen_types']:.1%}. "
                       "R2L/U2R look normal per-connection, a known limit of per-flow anomaly detection.")
        with r:
            st.markdown("##### Training curve (benign reconstruction loss)")
            h = pd.DataFrame(info["history"]).melt("epoch", var_name="split", value_name="loss")
            st.altair_chart(alt.Chart(h).mark_line().encode(
                x="epoch:Q", y=alt.Y("loss:Q", scale=alt.Scale(type="log")), color="split:N").properties(height=200),
                width="stretch")
            cm = tm["confusion"]
            st.caption(f"Confusion: TP {cm['tp']:,} · FP {cm['fp']:,} · TN {cm['tn']:,} · FN {cm['fn']:,} · "
                       f"threshold {info['threshold']:.4f} · {info['n_features']} features · "
                       f"{info['epochs_trained']} epochs")
    else:
        st.info("Run `python -m detector.evaluate` to generate test metrics.")

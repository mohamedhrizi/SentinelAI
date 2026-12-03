"""Benign baseline: what "normal" looks like for each raw feature.

Used to turn raw alert values into analyst-readable evidence ("src_bytes=0 is below the 5th
percentile of benign traffic"). Built from KDDTrain+ benign flows.

    python -m detector.baseline
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from detector.features import CATEGORICAL, DROPPED, FEATURES, load

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"
QUANTILES = np.linspace(0, 1, 101)

# Plain-English meaning of each NSL-KDD feature (from the KDD'99 task description).
DESCRIPTIONS = {
    "duration": "connection length in seconds",
    "protocol_type": "transport protocol (tcp/udp/icmp)",
    "service": "destination network service (http, ftp, private, ...)",
    "flag": "connection status flag (SF=normal close, S0=SYN with no reply, REJ=rejected, RSTO/RSTR=reset by originator/responder, SH=SYN then FIN)",
    "src_bytes": "bytes sent from source to destination",
    "dst_bytes": "bytes sent from destination to source",
    "land": "1 if source and destination host/port are identical",
    "wrong_fragment": "number of wrong IP fragments",
    "urgent": "number of urgent TCP packets",
    "hot": "number of 'hot' indicators in content (e.g. system directory access, program execution)",
    "num_failed_logins": "failed login attempts in the connection",
    "logged_in": "1 if a login succeeded",
    "num_compromised": "number of 'compromised' conditions in content",
    "root_shell": "1 if a root shell was obtained",
    "su_attempted": "1 if 'su root' was attempted",
    "num_root": "number of root accesses",
    "num_file_creations": "file creation operations",
    "num_shells": "shell prompts opened",
    "num_access_files": "operations on access-control files",
    "num_outbound_cmds": "outbound commands in an ftp session",
    "is_host_login": "1 if login belongs to the host list",
    "is_guest_login": "1 if the login is a guest login",
    "count": "connections to the same destination host in the past 2 seconds",
    "srv_count": "connections to the same service in the past 2 seconds",
    "serror_rate": "fraction of same-host connections (last 2s) with SYN errors",
    "srv_serror_rate": "fraction of same-service connections (last 2s) with SYN errors",
    "rerror_rate": "fraction of same-host connections (last 2s) with REJ errors",
    "srv_rerror_rate": "fraction of same-service connections (last 2s) with REJ errors",
    "same_srv_rate": "fraction of same-host connections (last 2s) to the same service",
    "diff_srv_rate": "fraction of same-host connections (last 2s) to different services",
    "srv_diff_host_rate": "fraction of same-service connections (last 2s) to different hosts",
    "dst_host_count": "connections to the same destination host among the last 100 connections",
    "dst_host_srv_count": "connections to the same service among the last 100 connections",
    "dst_host_same_srv_rate": "fraction of the last-100 same-host connections to the same service",
    "dst_host_diff_srv_rate": "fraction of the last-100 same-host connections to different services",
    "dst_host_same_src_port_rate": "fraction of the last-100 same-host connections from the same source port",
    "dst_host_srv_diff_host_rate": "fraction of the last-100 same-service connections to different hosts",
    "dst_host_serror_rate": "fraction of the last-100 same-host connections with SYN errors",
    "dst_host_srv_serror_rate": "fraction of the last-100 same-service connections with SYN errors",
    "dst_host_rerror_rate": "fraction of the last-100 same-host connections with REJ errors",
    "dst_host_srv_rerror_rate": "fraction of the last-100 same-service connections with REJ errors",
}


def build(benign: pd.DataFrame) -> dict:
    numeric = [f for f in FEATURES if f not in CATEGORICAL + DROPPED]
    return {
        "n_flows": len(benign),
        "numeric_quantiles": {f: np.quantile(benign[f].to_numpy(float), QUANTILES).tolist() for f in numeric},
        "categorical_freq": {c: benign[c].value_counts(normalize=True).round(6).to_dict() for c in CATEGORICAL},
    }


def describe_value(baseline: dict, feature: str, value) -> str:
    """One-line comparison of a value against benign traffic."""
    if feature in baseline["categorical_freq"]:
        freq = baseline["categorical_freq"][feature].get(str(value), 0.0)
        if freq == 0:
            return "never seen in benign traffic"
        return f"{freq:.1%} of benign flows"
    q = np.asarray(baseline["numeric_quantiles"][feature])
    v = float(value)
    if q[0] == q[-1]:
        return "benign value is always %g" % q[0] if v == q[0] else f"benign value is always {q[0]:g} (this differs)"
    lo = int(np.searchsorted(q, v, side="left"))
    hi = int(np.searchsorted(q, v, side="right"))
    pct = (lo + hi) / 2  # midpoint handles ties (many benign values are exactly 0)
    median = q[50]
    if v > q[-1]:
        return f"above every benign flow (benign max {q[-1]:g}, median {median:g})"
    if v < q[0]:
        return f"below every benign flow (benign min {q[0]:g})"
    return f"~{_ordinal(round(pct))} percentile of benign (median {median:g}, p99 {q[99]:g})"


def _ordinal(n: int) -> str:
    suffix = "th" if 10 <= n % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(n % 10, "th")
    return f"{n}{suffix}"


def main() -> None:
    df = load("KDDTrain+.txt")
    base = build(df[df.is_attack == 0])
    ARTIFACTS.mkdir(exist_ok=True)
    (ARTIFACTS / "baseline.json").write_text(json.dumps(base))
    print(f"wrote baseline.json from {base['n_flows']} benign flows")
    for f, v in [("src_bytes", 0), ("count", 300), ("flag", "S0"), ("service", "telnet")]:
        print(f"  {f}={v}: {describe_value(base, f, v)}")


if __name__ == "__main__":
    main()

"""Turn a stored alert into analyst-readable evidence text (deterministic, no LLM).

The LLM never sees raw feature vectors or the ground-truth label: only this evidence.
"""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

from detector.baseline import DESCRIPTIONS, describe_value
from detector.features import CATEGORICAL, DROPPED, FEATURES

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"


@lru_cache(maxsize=1)
def baseline() -> dict:
    return json.loads((ARTIFACTS / "baseline.json").read_text())


def _is_unusual(feature: str, value) -> bool:
    b = baseline()
    if feature in CATEGORICAL:
        return b["categorical_freq"][feature].get(str(value), 0.0) < 0.01
    q = b["numeric_quantiles"][feature]
    return float(value) < q[1] or float(value) > q[99]


def _fmt(v) -> str:
    return f"{v:g}" if isinstance(v, (int, float)) else str(v)


def build_context(alert: dict, max_extra: int = 6) -> str:
    flow, top = alert["flow"], alert["top_features"]
    ratio = alert["score"] / alert["threshold"]
    lines = [
        f"Anomaly score {alert['score']:.4f} vs threshold {alert['threshold']:.4f} ({ratio:.1f}x).",
        f"Connection: protocol={flow['protocol_type']} service={flow['service']} flag={flow['flag']} "
        f"duration={_fmt(flow['duration'])}s src_bytes={_fmt(flow['src_bytes'])} dst_bytes={_fmt(flow['dst_bytes'])}.",
        "",
        "Features that drove the anomaly score (share of reconstruction error):",
    ]
    for f, share in top.items():
        lines.append(f"- {f} = {_fmt(flow[f])} [{share:.0%}] ({DESCRIPTIONS[f]}); "
                     f"{describe_value(baseline(), f, flow[f])}")
    extra = [f for f in FEATURES if f not in top and f not in DROPPED and _is_unusual(f, flow[f])]
    if extra:
        lines += ["", "Other values outside the normal benign range (below p1 / above p99, or <1% frequency):"]
        for f in extra[:max_extra]:
            lines.append(f"- {f} = {_fmt(flow[f])} ({DESCRIPTIONS[f]}); {describe_value(baseline(), f, flow[f])}")
    return "\n".join(lines)


def seed_query(alert: dict) -> str:
    """Deterministic retrieval query from the alert, used alongside the LLM-written queries."""
    flow = alert["flow"]
    parts = [f"{flow['protocol_type']} {flow['service']} network traffic"]
    for f in list(alert["top_features"])[:3]:
        v = flow[f]
        if f in CATEGORICAL:
            parts.append(f"{DESCRIPTIONS[f].split(' (')[0]} {v}")
        else:
            q = baseline()["numeric_quantiles"][f]
            direction = "high" if float(v) > q[50] else "low"
            parts.append(f"unusually {direction} {DESCRIPTIONS[f]}")
    return "; ".join(parts)

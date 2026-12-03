"""Replay random KDDTest+ flows into the running API (simulates a traffic sensor).

    python scripts/replay.py --n 200 --url http://127.0.0.1:8000
"""
import argparse
import sys
from collections import Counter
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from detector.features import FEATURES, load  # noqa: E402


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=200)
    p.add_argument("--url", default="http://127.0.0.1:8000")
    p.add_argument("--seed", type=int, default=None)
    a = p.parse_args()

    df = load("KDDTest+.txt").sample(a.n, random_state=a.seed)
    r = requests.post(f"{a.url}/detect", timeout=60, json={
        "flows": df[FEATURES].to_dict(orient="records"), "labels": df["label"].tolist()})
    r.raise_for_status()
    body = r.json()
    flagged = [res["is_anomaly"] for res in body["results"]]
    outcome = Counter(
        ("attack" if lab != "normal" else "benign") + ("->ALERT" if f else "->quiet")
        for lab, f in zip(df["label"], flagged))
    print(f"sent {body['n_flows']} flows, {body['n_alerts']} alerts created")
    print(dict(outcome))


if __name__ == "__main__":
    main()

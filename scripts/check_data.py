"""Sanity-check the downloaded data. Run from anywhere:  python scripts/check_data.py"""
import csv
import json
from collections import Counter
from pathlib import Path

DATA = Path(__file__).resolve().parent.parent / "data"

for name in ("KDDTrain+.txt", "KDDTest+.txt"):
    with open(DATA / "nsl-kdd" / name, newline="") as f:
        rows = list(csv.reader(f))

    widths = Counter(len(r) for r in rows)
    # 41 features + label + difficulty = 43 columns; label is second to last
    labels = Counter(r[-2] for r in rows)
    benign = labels["normal"]

    print(f"{name}: rows={len(rows)} column_counts={dict(widths)} "
          f"benign={benign} attack={len(rows) - benign} attack_types={len(labels) - 1}")

    if name == "KDDTrain+.txt":
        print("Top 5 labels:", labels.most_common(5))

with open(DATA / "attack" / "enterprise-attack.json", encoding="utf-8") as f:
    bundle = json.load(f)
techniques = [
    o for o in bundle["objects"]
    if o["type"] == "attack-pattern" and not o.get("revoked") and not o.get("x_mitre_deprecated")
]
subs = sum(1 for t in techniques if t.get("x_mitre_is_subtechnique"))
version = next((o.get("x_mitre_version") for o in bundle["objects"] if o["type"] == "x-mitre-collection"), "?")
print(f"ATT&CK Enterprise v{version}: active techniques={len(techniques)} "
      f"(parent={len(techniques) - subs}, sub={subs})")

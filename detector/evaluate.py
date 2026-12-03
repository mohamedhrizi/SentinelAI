"""Evaluate the trained detector on KDDTest+ (held out, includes 17 attack types unseen in training).

    python -m detector.evaluate

Writes artifacts/metrics.json and artifacts/score_hist.png.
"""
from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")  # file output only; the Tk backend is blocked on this machine anyway
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import average_precision_score, confusion_matrix, roc_auc_score

from detector.detector import ARTIFACTS, Detector
from detector.features import load


def main() -> None:
    det = Detector.load()
    train_labels = set(load("KDDTrain+.txt")["label"])
    test = load("KDDTest+.txt")
    y = test["is_attack"].to_numpy()
    s = det.errors(test).mean(1)
    pred = (s > det.threshold).astype(int)

    tn, fp, fn, tp = confusion_matrix(y, pred).ravel()
    precision, recall = tp / (tp + fp), tp / (tp + fn)
    m = {
        "threshold": det.threshold,
        "roc_auc": roc_auc_score(y, s),
        "pr_auc": average_precision_score(y, s),
        "precision": precision,
        "recall": recall,
        "f1": 2 * precision * recall / (precision + recall),
        "fpr": fp / (fp + tn),
        "confusion": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }
    att = test[y == 1].assign(pred=pred[y == 1])
    m["recall_by_category"] = att.groupby("category")["pred"].mean().round(3).to_dict()
    seen = att["label"].isin(train_labels)
    m["recall_seen_types"] = float(att.loc[seen, "pred"].mean())
    m["recall_unseen_types"] = float(att.loc[~seen, "pred"].mean())
    m["recall_by_label"] = (att.groupby("label")["pred"].agg(["mean", "size"])
                            .sort_values("size", ascending=False).round(3)
                            .to_dict(orient="index"))

    (ARTIFACTS / "metrics.json").write_text(json.dumps(m, indent=2, default=float))
    for k in ("roc_auc", "pr_auc", "precision", "recall", "f1", "fpr"):
        print(f"{k:>10}: {m[k]:.3f}")
    print(f" confusion: {m['confusion']}")
    print(f"  by category: {m['recall_by_category']}")
    print(f"  seen types recall={m['recall_seen_types']:.3f}  unseen types recall={m['recall_unseen_types']:.3f}")

    bins = np.logspace(np.log10(max(s.min(), 1e-6)), np.log10(s.max()), 80)
    plt.figure(figsize=(8, 4))
    plt.hist(s[y == 0], bins=bins, alpha=0.6, label="benign")
    plt.hist(s[y == 1], bins=bins, alpha=0.6, label="attack")
    plt.axvline(det.threshold, color="k", ls="--", label="threshold")
    plt.xscale("log"); plt.xlabel("reconstruction error (log)"); plt.ylabel("flows")
    plt.title("KDDTest+ anomaly scores"); plt.legend(); plt.tight_layout()
    plt.savefig(ARTIFACTS / "score_hist.png", dpi=120)
    print(f"saved {ARTIFACTS / 'metrics.json'} and score_hist.png")


if __name__ == "__main__":
    main()

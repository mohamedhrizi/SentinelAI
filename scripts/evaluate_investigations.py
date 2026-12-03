"""Evaluate the full investigation pipeline on real detector alerts (calls the LLM).

    python scripts/evaluate_investigations.py --per-label 2 --benign 6

Sample: KDDTest+ flows that the detector actually flags, `per-label` for each attack type that has a
reference mapping (rag/reference.py), plus `benign` false-positive alerts.
Measures, per alert:
  - retrieval recall: is a reference technique among the 8 candidates?
      seed query only (no LLM)  vs  LLM-planned queries + seed (the real pipeline)
  - mapping accuracy: does the LLM's top / any mapped technique match the reference?
  - verdict on attacks (malicious/suspicious) and on false positives (benign = useful triage)
Writes artifacts/investigation_eval.json and docs/investigation_review.md.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from detector.detector import Detector  # noqa: E402
from detector.features import FEATURES, load  # noqa: E402
from rag.reference import REFERENCE, matches  # noqa: E402
from rag.retriever import AttackRetriever  # noqa: E402
from workflow.context import seed_query  # noqa: E402
from workflow.graph import build_graph, run_investigation  # noqa: E402
from workflow.llm import get_chat_model, model_name  # noqa: E402


def sample_alerts(det, per_label: int, n_benign: int, seed: int):
    te = load("KDDTest+.txt")
    te = te.assign(score=det.errors(te).mean(1))
    flagged = te[te.score > det.threshold]
    parts = []
    for label, g in flagged[flagged.label.isin(REFERENCE)].groupby("label"):
        parts.append(g.sample(min(per_label, len(g)), random_state=seed))
    parts.append(flagged[flagged.label == "normal"].sample(n_benign, random_state=seed))
    rows = __import__("pandas").concat(parts)
    scored = det.score(rows)
    return [({"flow": r[FEATURES].to_dict(), "score": s.score, "threshold": det.threshold,
              "top_features": s.top_features}, r["label"], r["category"])
            for (_, r), s in zip(rows.iterrows(), scored)]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--per-label", type=int, default=2)
    p.add_argument("--benign", type=int, default=6)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--pause", type=float, default=2.0, help="seconds between investigations (rate limits)")
    p.add_argument("--resume", action="store_true", help="re-run only alerts that errored in the previous run")
    a = p.parse_args()

    det, retriever = Detector.load(), AttackRetriever.load()
    graph = build_graph(get_chat_model(), retriever)
    alerts = sample_alerts(det, a.per_label, a.benign, a.seed)
    print(f"{len(alerts)} alerts to investigate with {model_name()}")

    out_path = ROOT / "artifacts" / "investigation_eval.json"
    previous = json.loads(out_path.read_text())["results"] if a.resume and out_path.exists() else None
    if previous is not None and len(previous) != len(alerts):
        raise SystemExit("previous run used a different sample; run without --resume")
    results = []
    for i, (alert, label, category) in enumerate(alerts, 1):
        if previous is not None and not previous[i - 1]["error"]:
            results.append(previous[i - 1])
            continue
        seed_cands = [h.technique_id for h in retriever.multi_search([seed_query(alert)], k=8)]
        try:
            rep = run_investigation(graph, alert, model_name())
            err = None
        except Exception as e:  # keep going; failures are part of the result
            rep, err = None, str(e)[:300]
        row = {"label": label, "category": category, "score_x_threshold": round(alert["score"] / alert["threshold"], 2),
               "seed_candidates": seed_cands, "error": err}
        if rep:
            mapped = [t["technique_id"] for t in rep["techniques"]]
            cands = [c["technique_id"] for c in rep["meta"]["candidates"]]
            row.update(model=rep["meta"]["model"], verdict=rep["verdict"], confidence=rep["confidence"], mapped=mapped,
                       candidates=cands, hypothesis=rep["attack_hypothesis"], attempts=rep["meta"]["attempts"],
                       seconds=rep["meta"]["total_seconds"])
            if label in REFERENCE:
                row.update(
                    seed_recall=any(matches(t, label) for t in seed_cands),
                    pipeline_recall=any(matches(t, label) for t in cands),
                    top1_correct=bool(mapped) and matches(mapped[0], label),
                    any_correct=any(matches(t, label) for t in mapped))
        results.append(row)
        print(f"[{i:2d}/{len(alerts)}] {label:<14} -> {row.get('verdict', 'ERROR'):<10} "
              f"{row.get('mapped', err)}  seed_hit={row.get('seed_recall', '-')} pipe_hit={row.get('pipeline_recall', '-')}")
        time.sleep(a.pause)

    ok = [r for r in results if not r["error"]]
    att = [r for r in ok if r["label"] != "normal"]
    ben = [r for r in ok if r["label"] == "normal"]
    rate = lambda rows, key: round(sum(bool(r.get(key)) for r in rows) / max(len(rows), 1), 3)  # noqa: E731
    summary = {
        "n_alerts": len(results), "n_failed": len(results) - len(ok),
        "attacks": len(att), "benign_false_positives": len(ben),
        "retrieval_recall_at_8_seed_only": rate(att, "seed_recall"),
        "retrieval_recall_at_8_pipeline": rate(att, "pipeline_recall"),
        "mapping_top1_accuracy": rate(att, "top1_correct"),
        "mapping_any_accuracy": rate(att, "any_correct"),
        "attack_verdicts": dict(Counter(r["verdict"] for r in att)),
        "false_positive_verdicts": dict(Counter(r["verdict"] for r in ben)),
        "retry_rate": round(sum(r["attempts"] > 1 for r in ok) / max(len(ok), 1), 3),
        "models": dict(Counter(r.get("model", "?") for r in ok)),
        "median_seconds": sorted(r["seconds"] for r in ok)[len(ok) // 2] if ok else None,
    }
    by_cat = {}
    for cat in sorted({r["category"] for r in att}):
        rows = [r for r in att if r["category"] == cat]
        by_cat[cat] = {"n": len(rows), "pipeline_recall": rate(rows, "pipeline_recall"),
                       "any_correct": rate(rows, "any_correct"), "top1_correct": rate(rows, "top1_correct")}
    summary["by_category"] = by_cat

    out_path.write_text(json.dumps({"summary": summary, "results": results}, indent=1))
    write_markdown(summary, results)
    print(json.dumps(summary, indent=1))


def write_markdown(s: dict, results: list[dict]) -> None:
    lines = [
        "# Investigation review", "",
        f"Automated evaluation of the full pipeline (detector alert -> LangGraph -> ATT&CK RAG -> LLM) on "
        f"{s['n_alerts']} real alerts from held-out KDDTest+: {s['attacks']} attacks and "
        f"{s['benign_false_positives']} benign false positives. Generated by `scripts/evaluate_investigations.py`.", "",
        "Reference techniques come from `rag/reference.py`, an author-defined mapping (not an official MITRE mapping). "
        "A sub-technique counts as a match for its parent.", "",
        "## Summary", "",
        "| Metric | Value |", "|---|---|",
        f"| Retrieval recall@8, seed query only (no LLM) | {s['retrieval_recall_at_8_seed_only']:.0%} |",
        f"| Retrieval recall@8, LLM-planned queries + seed | {s['retrieval_recall_at_8_pipeline']:.0%} |",
        f"| Mapping accuracy, top-1 technique | {s['mapping_top1_accuracy']:.0%} |",
        f"| Mapping accuracy, any mapped technique | {s['mapping_any_accuracy']:.0%} |",
        f"| Verdicts on attacks | {s['attack_verdicts']} |",
        f"| Verdicts on false positives | {s['false_positive_verdicts']} |",
        f"| Retry-edge usage | {s['retry_rate']:.0%} |",
        f"| Failed investigations | {s['n_failed']} |",
        f"| Median latency | {s['median_seconds']} s |",
        f"| Models that answered | {s['models']} |", "",
        "## By attack category", "", "| Category | n | Retrieval recall@8 | Any-correct | Top-1 correct |", "|---|---|---|---|---|",
    ]
    for cat, v in s["by_category"].items():
        lines.append(f"| {cat} | {v['n']} | {v['pipeline_recall']:.0%} | {v['any_correct']:.0%} | {v['top1_correct']:.0%} |")
    lines += ["", "## All investigations", "",
              "| Dataset label | Severity | Model | Verdict | Mapped techniques | Correct? | LLM hypothesis |", "|---|---|---|---|---|---|---|"]
    for r in results:
        if r["error"]:
            lines.append(f"| {r['label']} | {r['score_x_threshold']}x | | ERROR | | | {r['error'][:80]} |")
            continue
        correct = "n/a (benign)" if r["label"] == "normal" else ("yes" if r.get("any_correct") else "no")
        lines.append(f"| {r['label']} | {r['score_x_threshold']}x | {r.get('model', '?').split('/')[-1]} | {r['verdict']} ({r['confidence']}) | "
                     f"{', '.join(r['mapped']) or '-'} | {correct} | {r['hypothesis'][:90]} |")
    (ROOT / "docs").mkdir(exist_ok=True)
    (ROOT / "docs" / "investigation_review.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()

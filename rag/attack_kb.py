"""Parse the MITRE ATT&CK Enterprise STIX bundle into flat technique records.

Each record joins the technique with things linked to it by STIX relationships:
mitigations (course-of-action --mitigates--> technique) and detection strategies
(x-mitre-detection-strategy --detects--> technique).
"""
from __future__ import annotations

import json
import re
from collections import defaultdict
from pathlib import Path

ATTACK_JSON = Path(__file__).resolve().parent.parent / "data" / "attack" / "enterprise-attack.json"

_CITATION = re.compile(r"\(Citation:[^)]*\)")
_MD_LINK = re.compile(r"\[([^\]]+)\]\([^)]*\)")  # [text](url) -> text
_CODE = re.compile(r"<code>(.*?)</code>")


def clean(text: str) -> str:
    text = _CITATION.sub("", text or "")
    text = _MD_LINK.sub(r"\1", text)
    text = _CODE.sub(r"\1", text)
    return re.sub(r"[ \t]+", " ", re.sub(r"\n{3,}", "\n\n", text)).strip()


def _active(o: dict) -> bool:
    return not o.get("revoked") and not o.get("x_mitre_deprecated")


def _attack_id(o: dict) -> str | None:
    for r in o.get("external_references", []):
        if r.get("source_name") == "mitre-attack":
            return r.get("external_id")
    return None


def load_techniques(path: Path = ATTACK_JSON) -> list[dict]:
    bundle = json.loads(path.read_text(encoding="utf-8"))
    objs = {o["id"]: o for o in bundle["objects"]}
    version = next((o.get("x_mitre_version") for o in bundle["objects"]
                    if o["type"] == "x-mitre-collection"), "?")

    mitigations, detections, parent_of = defaultdict(list), defaultdict(list), {}
    for r in bundle["objects"]:
        if r["type"] != "relationship" or not _active(r):
            continue
        src, tgt = objs.get(r["source_ref"]), objs.get(r["target_ref"])
        if not src or not tgt or not _active(src):
            continue
        kind = r["relationship_type"]
        if kind == "mitigates" and src["type"] == "course-of-action":
            mitigations[tgt["id"]].append(src["name"])
        elif kind == "detects" and src["type"] == "x-mitre-detection-strategy":
            detections[tgt["id"]].append(src["name"])
        elif kind == "subtechnique-of":
            parent_of[src["id"]] = tgt

    techniques = []
    for o in bundle["objects"]:
        if o["type"] != "attack-pattern" or not _active(o):
            continue
        tid = _attack_id(o)
        if not tid:
            continue
        parent = parent_of.get(o["id"])
        techniques.append({
            "id": tid,
            "name": o["name"],
            "full_name": f"{parent['name']}: {o['name']}" if parent else o["name"],
            "parent_id": _attack_id(parent) if parent else None,
            "is_subtechnique": bool(o.get("x_mitre_is_subtechnique")),
            "tactics": sorted({p["phase_name"] for p in o.get("kill_chain_phases", [])
                               if p.get("kill_chain_name") == "mitre-attack"}),
            "platforms": o.get("x_mitre_platforms", []),
            "description": clean(o.get("description", "")),
            "mitigations": sorted(set(mitigations[o["id"]])),
            "detection_strategies": sorted(set(detections[o["id"]])),
            "url": f"https://attack.mitre.org/techniques/{tid.replace('.', '/')}",
            "attack_version": version,
        })
    return sorted(techniques, key=lambda t: t["id"])

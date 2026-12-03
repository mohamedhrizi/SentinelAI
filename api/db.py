"""SQLite alert store (stdlib sqlite3, one file, no ORM)."""
from __future__ import annotations

import json
import os
import sqlite3
from datetime import datetime, timezone
from pathlib import Path

DEFAULT_DB = Path(__file__).resolve().parent.parent / "artifacts" / "sentinel.db"

SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    created_at   TEXT    NOT NULL,
    score        REAL    NOT NULL,
    threshold    REAL    NOT NULL,
    flow         TEXT    NOT NULL,   -- JSON: the 41 input features
    top_features TEXT    NOT NULL,   -- JSON: feature -> share of reconstruction error
    status       TEXT    NOT NULL DEFAULT 'new',  -- new | investigating | investigated | failed
    true_label   TEXT,               -- optional ground truth (demo/evaluation only)
    report       TEXT                -- JSON investigation report (Day 2)
);
CREATE INDEX IF NOT EXISTS idx_alerts_status ON alerts(status);
"""


def db_path() -> Path:
    return Path(os.environ.get("SENTINEL_DB", DEFAULT_DB))


def connect(path: Path | None = None) -> sqlite3.Connection:
    path = path or db_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.executescript(SCHEMA)
    return conn


def insert_alert(conn: sqlite3.Connection, score: float, threshold: float, flow: dict,
                 top_features: dict, true_label: str | None = None) -> int:
    cur = conn.execute(
        "INSERT INTO alerts (created_at, score, threshold, flow, top_features, true_label) "
        "VALUES (?, ?, ?, ?, ?, ?)",
        (datetime.now(timezone.utc).isoformat(timespec="seconds"), score, threshold,
         json.dumps(flow), json.dumps(top_features), true_label),
    )
    conn.commit()
    return cur.lastrowid


def _row(r: sqlite3.Row) -> dict:
    d = dict(r)
    for k in ("flow", "top_features", "report"):
        if d.get(k) is not None:
            d[k] = json.loads(d[k])
    return d


def get_alert(conn: sqlite3.Connection, alert_id: int) -> dict | None:
    r = conn.execute("SELECT * FROM alerts WHERE id = ?", (alert_id,)).fetchone()
    return _row(r) if r else None


def list_alerts(conn: sqlite3.Connection, status: str | None = None, limit: int = 50) -> list[dict]:
    q, args = "SELECT * FROM alerts", []
    if status:
        q, args = q + " WHERE status = ?", [status]
    q += " ORDER BY id DESC LIMIT ?"
    return [_row(r) for r in conn.execute(q, [*args, limit])]


def update_alert(conn: sqlite3.Connection, alert_id: int, status: str, report: dict | None = None) -> None:
    conn.execute("UPDATE alerts SET status = ?, report = COALESCE(?, report) WHERE id = ?",
                 (status, json.dumps(report) if report is not None else None, alert_id))
    conn.commit()

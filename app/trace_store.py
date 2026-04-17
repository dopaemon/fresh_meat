from __future__ import annotations

import sqlite3
from pathlib import Path

DB_PATH = Path("storage/traceability.db")


def get_conn() -> sqlite3.Connection:
    DB_PATH.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def init_db() -> None:
    conn = get_conn()
    try:
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS scan_trace (
                trace_id TEXT PRIMARY KEY,
                created_at TEXT NOT NULL,
                product_id TEXT,
                batch_id TEXT,
                image_sha256 TEXT NOT NULL,
                predicted_label TEXT NOT NULL,
                confidence REAL NOT NULL,
                freshness_score INTEGER NOT NULL,
                stage_hours TEXT NOT NULL,
                description TEXT NOT NULL
            )
            """
        )
        conn.commit()
    finally:
        conn.close()


def insert_trace(payload: dict) -> None:
    conn = get_conn()
    try:
        conn.execute(
            """
            INSERT INTO scan_trace (
                trace_id, created_at, product_id, batch_id, image_sha256,
                predicted_label, confidence, freshness_score, stage_hours, description
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                payload["trace_id"],
                payload["created_at"],
                payload.get("product_id"),
                payload.get("batch_id"),
                payload["image_sha256"],
                payload["predicted_label"],
                payload["confidence"],
                payload["freshness_score"],
                payload["stage_hours"],
                payload["description"],
            ),
        )
        conn.commit()
    finally:
        conn.close()


def get_trace(trace_id: str) -> dict | None:
    conn = get_conn()
    try:
        row = conn.execute("SELECT * FROM scan_trace WHERE trace_id = ?", (trace_id,)).fetchone()
        return dict(row) if row else None
    finally:
        conn.close()

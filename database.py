"""SQLite persistence for RoadTrace inspection audits."""

from __future__ import annotations

import json
import sqlite3
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

DB_PATH = Path(__file__).resolve().with_name("audit.db")


def _connect() -> sqlite3.Connection:
    connection = sqlite3.connect(DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_db() -> None:
    with _connect() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS audits (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                road_name TEXT NOT NULL,
                latitude REAL,
                longitude REAL,
                engine TEXT NOT NULL,
                pothole_count INTEGER NOT NULL,
                severity_score REAL NOT NULL,
                detections_json TEXT NOT NULL
            )
            """
        )
        connection.commit()


def save_audit(
    road_name: str,
    latitude: float | None,
    longitude: float | None,
    engine: str,
    pothole_count: int,
    severity_score: float,
    detections: list[dict[str, Any]],
) -> int:
    init_db()
    created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    lat = None if latitude in (None, 0.0) else float(latitude)
    lon = None if longitude in (None, 0.0) else float(longitude)

    with _connect() as connection:
        cursor = connection.execute(
            """
            INSERT INTO audits (
                created_at, road_name, latitude, longitude,
                engine, pothole_count, severity_score, detections_json
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                created_at,
                road_name.strip() or "Unnamed road",
                lat,
                lon,
                engine,
                int(pothole_count),
                float(severity_score),
                json.dumps(detections, ensure_ascii=False),
            ),
        )
        connection.commit()
        return int(cursor.lastrowid)


def recent_audits(limit: int = 10) -> list[dict[str, Any]]:
    init_db()
    safe_limit = max(1, min(int(limit), 100))
    with _connect() as connection:
        rows = connection.execute(
            """
            SELECT
                id, created_at, road_name, latitude, longitude,
                engine, pothole_count, severity_score
            FROM audits
            ORDER BY id DESC
            LIMIT ?
            """,
            (safe_limit,),
        ).fetchall()

    return [dict(row) for row in rows]


def audit_count() -> int:
    init_db()
    with _connect() as connection:
        row = connection.execute("SELECT COUNT(*) AS total FROM audits").fetchone()
    return int(row["total"])

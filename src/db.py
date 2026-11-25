"""SQLite persistence for PPE violation events."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass
from pathlib import Path

_SCHEMA = """
CREATE TABLE IF NOT EXISTS violations (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    track_id INTEGER NOT NULL,
    violation_type TEXT NOT NULL,
    timestamp_sec REAL NOT NULL,
    frame_idx INTEGER NOT NULL,
    snapshot_path TEXT NOT NULL DEFAULT ''
);
"""


@dataclass
class ViolationRecord:
    event_id: int
    track_id: int
    violation_type: str
    timestamp_sec: float
    frame_idx: int
    snapshot_path: str


class ViolationDB:
    """Thin SQLite wrapper storing one row per violation event."""

    def __init__(self, path: str | Path = "results/violations.db") -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path))
        self._conn.execute(_SCHEMA)
        self._conn.commit()

    def log(
        self,
        track_id: int,
        violation_type: str,
        timestamp_sec: float,
        frame_idx: int,
        snapshot_path: str = "",
    ) -> int:
        """Insert one event and return its auto-incremented ``event_id``."""
        cur = self._conn.execute(
            "INSERT INTO violations "
            "(track_id, violation_type, timestamp_sec, frame_idx, snapshot_path) "
            "VALUES (?, ?, ?, ?, ?)",
            (
                int(track_id),
                str(violation_type),
                float(timestamp_sec),
                int(frame_idx),
                str(snapshot_path),
            ),
        )
        self._conn.commit()
        return int(cur.lastrowid)

    def fetch_all(self) -> list[ViolationRecord]:
        rows = self._conn.execute(
            "SELECT event_id, track_id, violation_type, timestamp_sec, frame_idx, "
            "snapshot_path FROM violations ORDER BY event_id"
        ).fetchall()
        return [ViolationRecord(*row) for row in rows]

    def count(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM violations").fetchone()[0])

    def close(self) -> None:
        self._conn.close()

    def __enter__(self) -> ViolationDB:
        return self

    def __exit__(self, *exc_info: object) -> None:
        self.close()
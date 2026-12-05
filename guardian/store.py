"""SQLite storage for alerts, doses, object sightings and the activity log."""
from __future__ import annotations

import sqlite3
import threading
from datetime import datetime
from pathlib import Path

SCHEMA = """
CREATE TABLE IF NOT EXISTS alerts (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL, kind TEXT NOT NULL, severity TEXT NOT NULL,
    title TEXT NOT NULL, message TEXT NOT NULL, camera TEXT,
    snapshot TEXT, acknowledged INTEGER NOT NULL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS doses (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL, compartment TEXT, camera TEXT, snapshot TEXT,
    source TEXT, details TEXT
);
CREATE TABLE IF NOT EXISTS last_seen (
    item TEXT PRIMARY KEY, ts TEXT NOT NULL, camera TEXT, place TEXT,
    snapshot TEXT, conf REAL
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts TEXT NOT NULL, kind TEXT NOT NULL, camera TEXT, message TEXT NOT NULL
);
"""


class Store:
    def __init__(self, path: str | Path):
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path), check_same_thread=False)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.Lock()
        with self.lock:
            self.db.executescript(SCHEMA)

    def _exec(self, sql: str, args: tuple = ()) -> int:
        with self.lock:
            cur = self.db.execute(sql, args)
            self.db.commit()
            return cur.lastrowid

    def _all(self, sql: str, args: tuple = ()) -> list[dict]:
        with self.lock:
            return [dict(r) for r in self.db.execute(sql, args).fetchall()]

    def clear_history(self) -> None:
        """Demo reset: doses, alerts and the activity log. Item sightings are kept."""
        with self.lock:
            self.db.executescript("DELETE FROM doses; DELETE FROM alerts; DELETE FROM events;")
            self.db.commit()

    # alerts
    def add_alert(self, ts: datetime, kind, severity, title, message, camera, snapshot) -> int:
        return self._exec(
            "INSERT INTO alerts (ts, kind, severity, title, message, camera, snapshot) VALUES (?,?,?,?,?,?,?)",
            (ts.isoformat(timespec="seconds"), kind, severity, title, message, camera, snapshot),
        )

    def list_alerts(self, limit: int = 50) -> list[dict]:
        return self._all("SELECT * FROM alerts ORDER BY id DESC LIMIT ?", (limit,))

    def ack_alert(self, alert_id: int) -> None:
        self._exec("UPDATE alerts SET acknowledged = 1 WHERE id = ?", (alert_id,))

    # doses
    def add_dose(self, ts: datetime, compartment, camera, snapshot, source, details) -> int:
        return self._exec(
            "INSERT INTO doses (ts, compartment, camera, snapshot, source, details) VALUES (?,?,?,?,?,?)",
            (ts.isoformat(timespec="seconds"), compartment, camera, snapshot, source, details),
        )

    def doses_between(self, start: datetime, end: datetime) -> list[dict]:
        return self._all(
            "SELECT * FROM doses WHERE ts >= ? AND ts <= ? ORDER BY ts",
            (start.isoformat(timespec="seconds"), end.isoformat(timespec="seconds")),
        )

    def last_dose_before(self, ts: datetime) -> dict | None:
        """The latest dose at or before `ts`. Rows dated later (a rehearsal with --fake-time, or a
        clock that was corrected) are ignored."""
        rows = self._all("SELECT * FROM doses WHERE ts <= ? ORDER BY ts DESC LIMIT 1",
                         (ts.isoformat(timespec="seconds"),))
        return rows[0] if rows else None

    # object sightings
    def upsert_last_seen(self, item, ts: datetime, camera, place, snapshot, conf) -> None:
        self._exec(
            "INSERT INTO last_seen (item, ts, camera, place, snapshot, conf) VALUES (?,?,?,?,?,?) "
            "ON CONFLICT(item) DO UPDATE SET ts=excluded.ts, camera=excluded.camera, place=excluded.place, "
            "snapshot=COALESCE(excluded.snapshot, last_seen.snapshot), conf=excluded.conf",
            (item, ts.isoformat(timespec="seconds"), camera, place, snapshot, conf),
        )

    def last_seen(self, item: str | None = None) -> list[dict]:
        if item:
            return self._all("SELECT * FROM last_seen WHERE item = ?", (item,))
        return self._all("SELECT * FROM last_seen ORDER BY ts DESC")

    # activity log
    def add_event(self, ts: datetime, kind, camera, message) -> None:
        self._exec(
            "INSERT INTO events (ts, kind, camera, message) VALUES (?,?,?,?)",
            (ts.isoformat(timespec="seconds"), kind, camera, message),
        )

    def list_events(self, limit: int = 50) -> list[dict]:
        return self._all("SELECT * FROM events ORDER BY id DESC LIMIT ?", (limit,))

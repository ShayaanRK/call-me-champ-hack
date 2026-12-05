"""Local SQLite storage. Nothing leaves the device."""
from __future__ import annotations

import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS object_state (
    label         TEXT PRIMARY KEY,
    zone          TEXT,
    last_seen     REAL NOT NULL,
    zone_since    REAL,
    confidence    REAL,
    bbox          TEXT,
    snapshot      TEXT
);

CREATE TABLE IF NOT EXISTS object_events (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    ts          REAL NOT NULL,
    label       TEXT NOT NULL,
    event       TEXT NOT NULL,          -- appeared | moved | lost_from_view
    from_zone   TEXT,
    to_zone     TEXT,
    confidence  REAL,
    snapshot    TEXT
);
CREATE INDEX IF NOT EXISTS idx_object_events_label ON object_events(label, ts);

CREATE TABLE IF NOT EXISTS pillbox_events (
    id           INTEGER PRIMARY KEY AUTOINCREMENT,
    ts           REAL NOT NULL,
    compartment  TEXT NOT NULL,
    event        TEXT NOT NULL,         -- opened | closed
    score        REAL,
    snapshot     TEXT
);
CREATE INDEX IF NOT EXISTS idx_pillbox_events_ts ON pillbox_events(ts);

CREATE TABLE IF NOT EXISTS reminders (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    created     REAL NOT NULL,
    dose_id     TEXT NOT NULL,
    dose_date   TEXT NOT NULL,          -- YYYY-MM-DD
    message     TEXT NOT NULL,
    acknowledged REAL,
    UNIQUE(dose_id, dose_date)
);

CREATE TABLE IF NOT EXISTS acknowledgements (
    id         INTEGER PRIMARY KEY AUTOINCREMENT,
    ts         REAL NOT NULL,
    dose_id    TEXT NOT NULL,
    dose_date  TEXT NOT NULL,
    by_whom    TEXT,
    UNIQUE(dose_id, dose_date)
);
"""


class Database:
    def __init__(self, path: Path | str):
        path = Path(path)
        if str(path) != ":memory:":
            path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(path), check_same_thread=False)
        self._conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._conn.executescript(SCHEMA)
            self._conn.commit()

    # -- generic helpers ---------------------------------------------------
    def execute(self, sql: str, params: tuple = ()) -> int:
        with self._lock:
            cur = self._conn.execute(sql, params)
            self._conn.commit()
            return cur.lastrowid

    def query(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._conn.execute(sql, params).fetchall()]

    def query_one(self, sql: str, params: tuple = ()) -> dict[str, Any] | None:
        rows = self.query(sql, params)
        return rows[0] if rows else None

    # -- objects -----------------------------------------------------------
    def upsert_object_state(self, label: str, zone: str | None, last_seen: float,
                            zone_since: float | None, confidence: float,
                            bbox: str, snapshot: str | None = None) -> None:
        self.execute(
            """INSERT INTO object_state(label, zone, last_seen, zone_since, confidence, bbox, snapshot)
               VALUES (?,?,?,?,?,?,?)
               ON CONFLICT(label) DO UPDATE SET
                 zone=excluded.zone, last_seen=excluded.last_seen,
                 zone_since=excluded.zone_since, confidence=excluded.confidence,
                 bbox=excluded.bbox,
                 snapshot=COALESCE(excluded.snapshot, object_state.snapshot)""",
            (label, zone, last_seen, zone_since, confidence, bbox, snapshot),
        )

    def add_object_event(self, label: str, event: str, from_zone: str | None,
                         to_zone: str | None, confidence: float | None = None,
                         snapshot: str | None = None, ts: float | None = None) -> int:
        return self.execute(
            "INSERT INTO object_events(ts,label,event,from_zone,to_zone,confidence,snapshot) VALUES (?,?,?,?,?,?,?)",
            (ts or time.time(), label, event, from_zone, to_zone, confidence, snapshot),
        )

    def get_object_state(self, label: str) -> dict | None:
        return self.query_one("SELECT * FROM object_state WHERE label=?", (label,))

    def all_object_states(self) -> list[dict]:
        return self.query("SELECT * FROM object_state ORDER BY last_seen DESC")

    def object_history(self, label: str | None = None, limit: int = 50) -> list[dict]:
        if label:
            return self.query("SELECT * FROM object_events WHERE label=? ORDER BY ts DESC LIMIT ?", (label, limit))
        return self.query("SELECT * FROM object_events ORDER BY ts DESC LIMIT ?", (limit,))

    # -- pillbox -----------------------------------------------------------
    def add_pillbox_event(self, compartment: str, event: str, score: float,
                          snapshot: str | None = None, ts: float | None = None) -> int:
        return self.execute(
            "INSERT INTO pillbox_events(ts,compartment,event,score,snapshot) VALUES (?,?,?,?,?)",
            (ts or time.time(), compartment, event, score, snapshot),
        )

    def pillbox_events_between(self, start: float, end: float) -> list[dict]:
        return self.query("SELECT * FROM pillbox_events WHERE ts BETWEEN ? AND ? ORDER BY ts", (start, end))

    def recent_pillbox_events(self, limit: int = 50) -> list[dict]:
        return self.query("SELECT * FROM pillbox_events ORDER BY ts DESC LIMIT ?", (limit,))

    # -- reminders / acknowledgements -------------------------------------
    def add_reminder(self, dose_id: str, dose_date: str, message: str) -> bool:
        """Returns True if a new reminder was created (one per dose per day)."""
        with self._lock:
            cur = self._conn.execute(
                "INSERT OR IGNORE INTO reminders(created,dose_id,dose_date,message) VALUES (?,?,?,?)",
                (time.time(), dose_id, dose_date, message),
            )
            self._conn.commit()
            return cur.rowcount > 0

    def open_reminders(self) -> list[dict]:
        return self.query("SELECT * FROM reminders WHERE acknowledged IS NULL ORDER BY created DESC")

    def acknowledge(self, dose_id: str, dose_date: str, by_whom: str = "user") -> None:
        now = time.time()
        self.execute(
            "INSERT OR REPLACE INTO acknowledgements(ts,dose_id,dose_date,by_whom) VALUES (?,?,?,?)",
            (now, dose_id, dose_date, by_whom),
        )
        self.execute(
            "UPDATE reminders SET acknowledged=? WHERE dose_id=? AND dose_date=? AND acknowledged IS NULL",
            (now, dose_id, dose_date),
        )

    def get_acknowledgement(self, dose_id: str, dose_date: str) -> dict | None:
        return self.query_one("SELECT * FROM acknowledgements WHERE dose_id=? AND dose_date=?", (dose_id, dose_date))

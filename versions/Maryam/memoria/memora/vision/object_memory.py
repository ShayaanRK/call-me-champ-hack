"""Module A – Lost object detection and memory.

Turns per-frame detections into a durable memory of *where each object was last observed*.

* Zone changes are debounced: an object must be seen in a new zone for N consecutive
  observations before a "moved" event is recorded (avoids flicker at zone borders).
* An object not seen for `lost_timeout_s` gets a "lost_from_view" event. Its stored zone is
  kept, but it is from then on reported as *last observed*, never as its current location.
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from ..db import Database
from .detector import Detection
from .zones import ZoneMap

SnapshotFn = Callable[[np.ndarray, str, tuple[float, float, float, float]], str | None]


@dataclass
class _Track:
    committed_zone: str | None = None
    zone_since: float | None = None
    candidate_zone: str | None = None
    candidate_count: int = 0
    last_seen: float = 0.0
    visible: bool = False
    last_write: float = 0.0
    confidence: float = 0.0
    bbox: tuple = field(default_factory=tuple)


class ObjectMemory:
    def __init__(self, db: Database, zones: ZoneMap, cfg: dict,
                 snapshot_fn: SnapshotFn | None = None):
        self.db = db
        self.zones = zones
        self.confirm = int(cfg.get("zone_confirm_frames", 4))
        self.visible_timeout = float(cfg.get("visible_timeout_s", 3.0))
        self.lost_timeout = float(cfg.get("lost_timeout_s", 20.0))
        self.write_interval = float(cfg.get("state_write_interval_s", 2.0))
        self.snapshot_fn = snapshot_fn
        self.tracks: dict[str, _Track] = {}
        # Resume from the database so moves across restarts are still detected.
        for s in db.all_object_states():
            self.tracks[s["label"]] = _Track(committed_zone=s["zone"], zone_since=s["zone_since"],
                                             last_seen=s["last_seen"], visible=False)

    def update(self, detections: list[Detection], frame_w: int, frame_h: int,
               frame: np.ndarray | None = None, now: float | None = None) -> list[dict]:
        """Process one frame. Returns the list of events recorded during this call."""
        now = now if now is not None else time.time()
        events: list[dict] = []

        # One detection per label (we assume one pair of glasses, one set of keys...).
        best: dict[str, Detection] = {}
        for d in detections:
            if d.label not in best or d.confidence > best[d.label].confidence:
                best[d.label] = d

        for label, det in best.items():
            zone = self.zones.zone_for_bbox(det.bbox, frame_w, frame_h)
            t = self.tracks.setdefault(label, _Track())
            t.confidence, t.bbox = det.confidence, det.bbox

            if zone == t.committed_zone and t.visible:
                t.candidate_zone, t.candidate_count = None, 0
                t.last_seen = now
            else:
                if zone == t.candidate_zone:
                    t.candidate_count += 1
                else:
                    t.candidate_zone, t.candidate_count = zone, 1
                if t.candidate_count >= self.confirm:
                    events.append(self._commit(label, t, zone, now, frame))
                elif t.visible:
                    t.last_seen = now  # still seen (in old zone until confirmed)

            if t.visible and now - t.last_write >= self.write_interval:
                self._write_state(label, t)

        # Objects that disappeared from view.
        for label, t in self.tracks.items():
            if label in best:
                continue
            t.candidate_zone, t.candidate_count = None, 0
            if t.visible and now - t.last_seen > self.lost_timeout:
                t.visible = False
                self.db.add_object_event(label, "lost_from_view", t.committed_zone, None, ts=now)
                self._write_state(label, t)
                events.append({"label": label, "event": "lost_from_view", "zone": t.committed_zone})
        return events

    def _commit(self, label: str, t: _Track, zone: str, now: float, frame) -> dict:
        prev = t.committed_zone
        if prev is None:
            event = "appeared"
        elif prev == zone:
            event = "reappeared"
        else:
            event = "moved"
        if prev != zone:
            t.zone_since = now
        t.committed_zone = zone
        t.candidate_zone, t.candidate_count = None, 0
        t.last_seen = now
        t.visible = True
        snap = None
        if self.snapshot_fn is not None and frame is not None:
            snap = self.snapshot_fn(frame, label, t.bbox)
        self.db.add_object_event(label, event, prev, zone, t.confidence, snap, ts=now)
        self._write_state(label, t, snap)
        return {"label": label, "event": event, "from": prev, "zone": zone}

    def _write_state(self, label: str, t: _Track, snapshot: str | None = None) -> None:
        self.db.upsert_object_state(label, t.committed_zone, t.last_seen, t.zone_since,
                                    t.confidence, json.dumps([round(v, 1) for v in t.bbox]),
                                    snapshot)
        t.last_write = time.time()

    def is_visible(self, label: str, now: float | None = None) -> bool:
        t = self.tracks.get(label)
        now = now or time.time()
        return bool(t and t.visible and now - t.last_seen <= self.visible_timeout)

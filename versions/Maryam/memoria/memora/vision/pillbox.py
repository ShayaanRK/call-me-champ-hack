"""Module B – Medication organizer monitoring.

Each compartment is compared against a reference image captured while all compartments were
closed/full. A compartment whose appearance differs from its reference for several consecutive
frames is considered "opened"; when it returns to the reference it is "closed".

Robustness:
  * crops are blurred and mean-normalized -> tolerant to global lighting changes;
  * temporal confirmation (N frames) -> a passing hand does not create events;
  * if most compartments change at once, we treat it as occlusion (hand / body over the box)
    and freeze state updates for that frame;
  * if a compartment stays changed but stable for `settle_s` seconds (e.g. emptied with a
    transparent lid, or left open), we record "settled" and adopt the new look as reference.

IMPORTANT: an opened/emptied compartment is NOT proof that medication was swallowed.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Callable

import cv2
import numpy as np

from ..db import Database
from .zones import Rect

CLOSED, OPEN = "closed", "open"


def _prep(crop: np.ndarray) -> np.ndarray:
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY) if crop.ndim == 3 else crop
    g = cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA)
    g = cv2.GaussianBlur(g, (5, 5), 0).astype(np.float32)
    return g - g.mean()


def change_score(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute difference between two prepared crops (0 = identical)."""
    return float(np.mean(np.abs(a - b)))


@dataclass
class _Comp:
    rect: Rect
    reference: np.ndarray | None = None
    state: str = CLOSED
    above: int = 0
    below: int = 0
    score: float = 0.0
    prev: np.ndarray | None = None
    stable_since: float | None = None
    history: list = field(default_factory=list)


class PillboxMonitor:
    def __init__(self, db: Database, compartments: list[Rect], cfg: dict,
                 snapshot_fn: Callable[[np.ndarray, str], str | None] | None = None):
        self.db = db
        self.threshold = float(cfg.get("change_threshold", 22.0))
        self.open_n = int(cfg.get("open_confirm_frames", 4))
        self.close_n = int(cfg.get("close_confirm_frames", 6))
        self.occlusion_ratio = float(cfg.get("occlusion_ratio", 0.6))
        self.settle_s = float(cfg.get("settle_s", 300.0))
        self.snapshot_fn = snapshot_fn
        self.comps = {r.name: _Comp(r) for r in compartments}
        self.occluded = False

    @property
    def ready(self) -> bool:
        return bool(self.comps) and all(c.reference is not None for c in self.comps.values())

    def _crop(self, frame: np.ndarray, r: Rect) -> np.ndarray:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = r.to_pixels(w, h)
        return frame[max(0, y1):max(y1 + 1, y2), max(0, x1):max(x1 + 1, x2)]

    def set_reference(self, frame: np.ndarray) -> None:
        for c in self.comps.values():
            c.reference = _prep(self._crop(frame, c.rect))
            c.state, c.above, c.below, c.stable_since = CLOSED, 0, 0, None

    def update(self, frame: np.ndarray, now: float | None = None) -> list[dict]:
        if not self.ready:
            return []
        now = now if now is not None else time.time()
        crops = {name: _prep(self._crop(frame, c.rect)) for name, c in self.comps.items()}
        for name, c in self.comps.items():
            c.score = change_score(crops[name], c.reference)

        changed = sum(c.score > self.threshold for c in self.comps.values())
        self.occluded = len(self.comps) >= 3 and changed / len(self.comps) >= self.occlusion_ratio
        events: list[dict] = []
        if self.occluded:
            for name, c in self.comps.items():
                c.prev = crops[name]
                c.stable_since = None
            return events

        for name, c in self.comps.items():
            if c.score > self.threshold:
                c.above, c.below = c.above + 1, 0
            else:
                c.below, c.above = c.below + 1, 0

            if c.state == CLOSED and c.above >= self.open_n:
                c.state = OPEN
                events.append(self._event(name, "opened", c.score, frame, now))
            elif c.state == OPEN and c.below >= self.close_n:
                c.state = CLOSED
                c.stable_since = None
                events.append(self._event(name, "closed", c.score, frame, now))
            elif c.state == OPEN:
                # Changed and visually stable for a long time -> adopt as new baseline.
                still = c.prev is not None and change_score(crops[name], c.prev) < self.threshold / 3
                if still:
                    c.stable_since = c.stable_since or now
                    if now - c.stable_since >= self.settle_s:
                        c.reference = crops[name]
                        c.state, c.above, c.below, c.stable_since = CLOSED, 0, 0, None
                        events.append(self._event(name, "settled", c.score, frame, now))
                else:
                    c.stable_since = None
            c.prev = crops[name]
        return events

    def _event(self, name: str, event: str, score: float, frame, now: float) -> dict:
        snap = self.snapshot_fn(frame, f"pillbox_{name}_{event}") if self.snapshot_fn else None
        self.db.add_pillbox_event(name, event, round(score, 2), snap, ts=now)
        return {"compartment": name, "event": event, "score": round(score, 2)}

    def states(self) -> list[dict]:
        return [{"name": n, "state": c.state, "score": round(c.score, 1)} for n, c in self.comps.items()]

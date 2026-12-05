"""Problem 1 - pills: detect the pill box being used, work out which compartment was emptied,
log the dose, and alarm on a missed dose, a double dose or the wrong day's compartment.

Pipeline:  motion in the pillbox zone -> wait until it settles -> compare BEFORE vs AFTER
per compartment (fast pixel diff) -> confirm with the vision model which compartment was
actually emptied -> log the dose and apply the rules.
"""
from __future__ import annotations

from datetime import datetime, timedelta

import cv2
import numpy as np

from ..clock import parse_hhmm
from ..geometry import crop, rect_px
from .base import Monitor, draw_zone, put_label

WEEKDAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]


def _norm_gray(img: np.ndarray) -> np.ndarray:
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
    return g - g.mean()  # remove global brightness so a lamp switching on is not "a change"


def cell_changes(before: np.ndarray, after: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Mean absolute change per compartment, shape (rows, cols)."""
    if before.shape != after.shape:
        after = cv2.resize(after, (before.shape[1], before.shape[0]))
    diff = np.abs(_norm_gray(before) - _norm_gray(after))
    h, w = diff.shape
    out = np.zeros((rows, cols), np.float32)
    for r in range(rows):
        for c in range(cols):
            cell = diff[r * h // rows:(r + 1) * h // rows, c * w // cols:(c + 1) * w // cols]
            # ignore a 10% border of each cell so dividers / lid edges matter less
            ch, cw = cell.shape
            inner = cell[ch // 10: ch - ch // 10, cw // 10: cw - cw // 10]
            out[r, c] = float(inner.mean()) if inner.size else 0.0
    return out


class PillMonitor(Monitor):
    kind = "pills"

    def __init__(self, unit, app):
        super().__init__(unit, app)
        self.zone("pillbox")
        r = self.rules
        self.rows, self.cols = int(r["rows"]), int(r["cols"])
        row_labels = list(r.get("row_labels") or [""]) + [""] * self.rows
        col_labels = list(r.get("col_labels") or []) + [f"#{i + 1}" for i in range(self.cols)]
        self.labels = [
            f"{col_labels[c]} {row_labels[rr]}".strip() for rr in range(self.rows) for c in range(self.cols)
        ]
        self.schedule = [parse_hhmm(t) for t in r["schedule"]]
        self.window = timedelta(minutes=float(r["window_minutes"]))
        self.min_gap = timedelta(hours=float(r["min_hours_between_doses"]))

        self.prev: np.ndarray | None = None
        self.reference: np.ndarray | None = None
        self.reference_at: datetime | None = None
        self.before: np.ndarray | None = None
        self.state = "idle"
        self.last_active: datetime | None = None
        self.motion = 0.0
        self.pending: list = []
        self.started: datetime | None = None
        self.checked: set = set()
        self.last_changes: np.ndarray | None = None

    @property
    def layout(self) -> str:
        return f"{self.rows} row(s) x {self.cols} column(s) of compartments"

    def process(self, frame, persons, objects, now):
        self._poll_ai(now)
        roi = crop(frame, self.zone("pillbox"))
        if roi.size == 0:
            return
        g = cv2.GaussianBlur(cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY), (5, 5), 0)
        if self.prev is None or self.prev.shape != g.shape:
            self.prev, self.reference, self.reference_at = g, roi.copy(), now
            return
        self.motion = float(cv2.absdiff(g, self.prev).mean())
        self.prev = g
        active = self.motion >= float(self.rules["motion_threshold"])

        if self.state == "idle":
            if active:
                self.state = "touched"
                self.before = self.reference
                self.last_active = now
            elif (now - self.reference_at).total_seconds() > 20:
                self.reference, self.reference_at = roi.copy(), now  # follow slow light changes
        else:
            if active:
                self.last_active = now
            elif (now - self.last_active).total_seconds() >= float(self.rules["settle_seconds"]):
                self.state = "idle"
                self._evaluate(self.before, roi.copy(), frame, now)
                self.reference, self.reference_at = roi.copy(), now
        self.status_text = f"{self.state} (motion {self.motion:.1f})"

    def _evaluate(self, before, after, frame, now) -> None:
        changes = cell_changes(before, after, self.rows, self.cols)
        self.last_changes = changes
        thr = float(self.rules["cell_change_threshold"])
        changed = changes >= thr
        flat = changes.flatten()
        local_guess = self.labels[int(flat.argmax())]
        n = int(changed.sum())
        if n == 0:
            self.app.store.add_event(now, "pillbox_touched", self.cam, "Pill box touched, no compartment changed")
            return
        snap = frame.copy()
        h, w = frame.shape[:2]
        draw_zone(snap, rect_px(self.zone("pillbox"), w, h), "PILLBOX", (0, 255, 0), 3)
        if self.app.vlm.available:
            fut = self.app.vlm.submit(self.app.vlm.pillbox_change, before, after, self.layout, self.labels)
            self.pending.append((fut, local_guess, snap, now))
        elif n > max(2, len(flat) * 0.6):
            self.app.store.add_event(now, "pillbox_light", self.cam, "Large change across the whole pill box (lighting?) - ignored")
        else:
            comps = [self.labels[i] for i in np.flatnonzero(changed.flatten())] if n <= 2 else [local_guess]
            self._register_dose(comps, now, snap, "pixel-diff", f"Change seen in {', '.join(comps)}")

    def _poll_ai(self, now) -> None:
        still = []
        for fut, guess, snap, ts in self.pending:
            if not fut.done():
                still.append((fut, guess, snap, ts))
                continue
            res = fut.result()
            if res is None:
                self._register_dose([guess], ts, snap, "pixel-diff", f"AI check unavailable; biggest change in {guess}")
            elif res["dose_taken"]:
                comps = res["emptied_compartments"] or [guess]
                self._register_dose(comps, ts, snap, "ai", res["explanation"])
                if res["lid_left_open"]:
                    self.app.alerts.notify("pill_lid", "Pill box lid left open", res["explanation"], self.cam, snap)
            else:
                self.app.store.add_event(ts, "pillbox_no_dose", self.cam, f"Pill box opened, no pills taken (AI): {res['explanation']}")
        self.pending = still

    def _register_dose(self, comps: list[str], ts: datetime, snap, source: str, details: str) -> None:
        prev = self.app.store.last_dose_before(ts)
        snapshot = self.app.alerts.save_snapshot(snap, "dose")
        comp = ", ".join(comps)
        self.app.store.add_dose(ts, comp, self.cam, snapshot, source, details)

        if prev and ts - datetime.fromisoformat(prev["ts"]) < self.min_gap:
            gap = (ts - datetime.fromisoformat(prev["ts"])).total_seconds() / 3600
            self.app.alerts.raise_alert(
                "double_dose", "critical", f"Possible DOUBLE DOSE: {self.who}",
                f"Pills taken at {ts:%H:%M} from {comp}, only {gap:.1f} h after the previous dose "
                f"({prev['compartment']} at {prev['ts'][11:16]}).",
                self.cam, snap, key=f"double_dose:{ts:%Y%m%d%H%M}",
            )
            return
        if len(comps) > 1:
            self.app.alerts.raise_alert(
                "multi_compartment", "high", f"{self.who} emptied {len(comps)} compartments",
                f"Compartments {comp} were emptied at {ts:%H:%M} - more than one dose may have been taken.",
                self.cam, snap, key=f"multi:{ts:%Y%m%d%H%M}",
            )
            return
        today = WEEKDAYS[ts.weekday()]
        days_in_label = [d for d in WEEKDAYS if d in comp.lower()]
        if self.rules.get("check_weekday") and days_in_label and today not in days_in_label:
            self.app.alerts.raise_alert(
                "wrong_day", "high", "Pills taken from the wrong day",
                f"{self.who} took the {comp} pills, but today is {ts:%A}.",
                self.cam, snap, key=f"wrong_day:{ts:%Y%m%d%H}",
            )
            return
        if self.rules.get("notify_on_dose"):
            self.app.alerts.notify("dose_taken", f"{self.who} took their pills",
                                   f"{comp} at {ts:%H:%M}. {details}", self.cam, snap, severity="ok")

    def tick(self, now):
        self.started = self.started or now
        for t in self.schedule:
            due = datetime.combine(now.date(), t)
            deadline = due + self.window
            key = (now.date(), t)
            if key in self.checked or now < deadline:
                continue
            self.checked.add(key)
            if deadline < self.started:
                continue  # the app was not running then
            taken = self.app.store.doses_between(due - self.window, deadline)
            if not taken:
                self.app.alerts.raise_alert(
                    "missed_dose", "high", f"Missed dose: {self.who}",
                    f"The {t:%H:%M} pills were not taken (checked until {deadline:%H:%M}). Please call to remind them.",
                    self.cam, None, key=f"missed:{key}",
                )

    def next_dose(self, now: datetime) -> str:
        upcoming = sorted(datetime.combine(now.date(), t) for t in self.schedule if datetime.combine(now.date(), t) > now)
        return upcoming[0].strftime("%H:%M") if upcoming else (self.schedule[0].strftime("%H:%M") + " tomorrow" if self.schedule else "-")

    def draw(self, frame):
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = rect_px(self.zone("pillbox"), w, h)
        color = (0, 165, 255) if self.state == "touched" else (0, 200, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        for r in range(1, self.rows):
            y = y1 + (y2 - y1) * r // self.rows
            cv2.line(frame, (x1, y), (x2, y), color, 1)
        for c in range(1, self.cols):
            x = x1 + (x2 - x1) * c // self.cols
            cv2.line(frame, (x, y1), (x, y2), color, 1)
        put_label(frame, f"pills: {self.status_text}", (x1, max(16, y1 - 6)), color)

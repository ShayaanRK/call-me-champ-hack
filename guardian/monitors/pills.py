"""Pills: detect the pill box being used, work out which compartment was emptied,
log the dose, and alarm on a missed dose, a double dose or the wrong day's compartment.

Pipeline:  motion in the pillbox zone -> wait until it settles -> compare BEFORE vs AFTER
per compartment on this computer (pillreader.py) -> log the dose and apply the rules.
Optionally a cloud AI checks the same two pictures.

Whenever the reading is not certain, the family is asked to look at the pill box. Guardian
never says "not taken" about a period in which it could not see the box.
"""
from __future__ import annotations

import logging
from datetime import datetime, timedelta

import cv2
import numpy as np

from ..clock import parse_hhmm
from ..geometry import crop, rect_px
from ..pillreader import ADDED, NO_CHANGE, REMOVED, UNSURE, read_pillbox
from .base import Monitor, draw_zone, put_label

log = logging.getLogger("guardian.pills")

WEEKDAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
UNVERIFIED = "unverified"  # dose source when the reading is not certain
SIMULATED = "simulated"    # dose entered with a demo button: the rules run, the reading did not
DEMO_NOTE = " [Demo: this reading was entered with a button, not read by the camera.]"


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
        self.seen_minutes: set[datetime] = set()   # minutes in which the pill box was watched
        self.unclear: list[datetime] = []          # large changes nobody could read

    @property
    def layout(self) -> str:
        return f"{self.rows} row(s) x {self.cols} column(s) of compartments"

    def process(self, frame, objects, now):
        self._poll_ai(now)
        roi = crop(frame, self.zone("pillbox"))
        if roi.size == 0:
            return
        self.seen_minutes.add(now.replace(second=0, microsecond=0))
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
        if not self.app.demo["live_pill_reading"]:
            self.app.store.add_event(now, "pillbox_touched", self.cam, "Pill box used (live reading paused for the demo)")
            return
        reading = read_pillbox(before, after, self.rows, self.cols, self.labels,
                               change_threshold=float(self.rules["cell_change_threshold"]),
                               fill_delta=float(self.rules["fill_delta"]),
                               edge_threshold=float(self.rules["edge_threshold"]))
        if reading["verdict"] == NO_CHANGE:
            self.app.store.add_event(now, "pillbox_touched", self.cam, "Pill box touched, no compartment changed")
            return
        snap = frame.copy()
        h, w = frame.shape[:2]
        draw_zone(snap, rect_px(self.zone("pillbox"), w, h), "PILLBOX", (0, 255, 0), 3)
        vlm = self.app.vlm
        if vlm.available:
            fut = vlm.submit(vlm.pillbox_change, before, after, self.layout, self.labels)
            self.pending.append((fut, reading, snap, now))
        elif vlm.configured:  # asked for but not working: do not fall back to a confident answer
            self._apply_doubtful(reading, now, snap, "the AI check is switched on but not working")
        else:
            self._apply(reading, now, snap)

    def _apply(self, reading: dict, ts: datetime, snap) -> None:
        """Acts on the reading made on this computer."""
        cells = reading["cells"]
        if reading["verdict"] == REMOVED:
            self._register_dose(cells, ts, snap, "local", f"Pills removed from {', '.join(cells)}.")
        elif reading["verdict"] == ADDED:
            self.app.alerts.notify("pill_added", "Pills were added to the box",
                                   f"More in {', '.join(cells)} at {ts:%H:%M}. Not counted as a dose.", self.cam, snap)
        else:
            self._apply_doubtful(reading, ts, snap, "the camera could not read it clearly")

    def _apply_doubtful(self, reading: dict, ts: datetime, snap, why: str) -> None:
        cells = reading["cells"]
        if reading["verdict"] == ADDED:
            self.app.store.add_event(ts, "pillbox_added", self.cam, f"Pills seemed to be added to {', '.join(cells)}, but {why}")
        elif reading["large"]:
            # too much changed to say what happened (lamp, hand, box moved, or many pills taken)
            self.unclear.append(ts)
            self.app.alerts.raise_alert(
                "pill_unverified", "high", f"Please check {self.who}'s pill box",
                f"Much of the pill box changed at {ts:%H:%M} and {why}. Look in the box before reminding them.",
                self.cam, snap, key=f"pill_unclear:{ts:%Y%m%d%H%M}",
            )
        else:
            self._register_dose(cells, ts, snap, UNVERIFIED, f"Change seen in {', '.join(cells)}, but {why}.")

    def _poll_ai(self, now) -> None:
        # oldest first, so every dose is compared with the one before it
        while self.pending and self.pending[0][0].done():
            fut, reading, snap, ts = self.pending.pop(0)
            try:
                res = fut.result()
            except Exception:
                log.exception("Pill AI check failed")
                res = None
            if not res or res.get("confidence") not in ("medium", "high"):
                self._apply_doubtful(reading, ts, snap, "the AI was not sure" if res else "the AI check did not answer")
            elif res["dose_taken"]:
                comps = res["emptied_compartments"] or reading["cells"]
                self._register_dose(comps, ts, snap, "ai", res["explanation"])
                if res["lid_left_open"]:
                    self.app.alerts.notify("pill_lid", "Pill box lid left open", res["explanation"], self.cam, snap)
            elif reading["verdict"] == REMOVED:  # the two checks disagree
                self._apply_doubtful(reading, ts, snap, "the AI saw no pills taken while the camera check did")
            else:
                self.app.store.add_event(ts, "pillbox_no_dose", self.cam, f"Pill box opened, no pills taken (AI): {res['explanation']}")

    def _register_dose(self, comps: list[str], ts: datetime, snap, source: str, details: str) -> None:
        prev = self.app.store.last_dose_before(ts)
        snapshot = self.app.alerts.save_snapshot(snap, "dose")
        comp = ", ".join(comps)
        self.app.store.add_dose(ts, comp, self.cam, snapshot, source, details)

        sure = source != UNVERIFIED
        tag = "" if sure else " (unverified)"
        doubt = "" if sure else f" {details} Please check the pill box."
        note = DEMO_NOTE if source == SIMULATED else ""

        if prev and ts - datetime.fromisoformat(prev["ts"]) < self.min_gap:
            gap = (ts - datetime.fromisoformat(prev["ts"])).total_seconds() / 3600
            both = sure and prev["source"] != UNVERIFIED
            message = (f"Pills taken at {ts:%H:%M} from {comp}, only {gap:.1f} h after the previous dose "
                       f"({prev['compartment']} at {prev['ts'][11:16]}).")
            if not both:
                message += " At least one of these two could not be confirmed. Please check the pill box."
            message += note
            self.app.alerts.raise_alert(
                "double_dose", "critical" if both else "high",
                f"Possible DOUBLE DOSE{'' if both else ' (unverified)'}: {self.who}", message,
                self.cam, snap, key=f"double_dose:{ts:%Y%m%d%H%M}",
            )
            return
        if len(comps) > 1:
            self.app.alerts.raise_alert(
                "multi_compartment", "high", f"{self.who} emptied {len(comps)} compartments{tag}",
                f"Compartments {comp} were emptied at {ts:%H:%M} - more than one dose may have been taken.{doubt}{note}",
                self.cam, snap, key=f"multi:{ts:%Y%m%d%H%M}",
            )
            return
        today = WEEKDAYS[ts.weekday()]
        days_in_label = [d for d in WEEKDAYS if d in comp.lower()]
        if self.rules.get("check_weekday") and days_in_label and today not in days_in_label:
            self.app.alerts.raise_alert(
                "wrong_day", "high", f"Pills taken from the wrong day{tag}",
                f"{self.who} took the {comp} pills, but today is {ts:%A}.{doubt}{note}",
                self.cam, snap, key=f"wrong_day:{ts:%Y%m%d%H}",
            )
            return
        if not sure:
            self.app.alerts.raise_alert(
                "pill_unverified", "high", f"Please check {self.who}'s pill box",
                f"{details} (at {ts:%H:%M}). Look in the box before reminding them, to avoid a double dose.",
                self.cam, snap, key=f"pill_unverified:{ts:%Y%m%d%H%M}",
            )
        elif self.rules.get("notify_on_dose"):
            self.app.alerts.notify("dose_taken", f"{self.who}'s pills: {comp} removed",
                                   f"{details} At {ts:%H:%M}.{note}", self.cam, snap, severity="ok")

    def simulate_dose(self, comp: str, now: datetime, frame) -> None:
        """Demo button: the rules, alerts and photo are real; the reading of the box is not."""
        if comp not in self.labels:
            raise ValueError(f"Unknown compartment {comp!r}")
        snap = frame.copy()
        h, w = frame.shape[:2]
        draw_zone(snap, rect_px(self.zone("pillbox"), w, h), "PILLBOX", (0, 255, 0), 3)
        self.app.store.add_event(now, "demo", self.cam, f"Demo button: {comp} emptied (simulated reading)")
        self._register_dose([comp], now, snap, SIMULATED, f"Pills removed from {comp}.")

    def watched_share(self, start: datetime, end: datetime) -> float:
        """Share of the minutes between start and end in which the pill box was on camera."""
        total = max(1, int((end - start).total_seconds() // 60))
        seen = sum(1 for m in self.seen_minutes if start <= m < end)
        return min(1.0, seen / total)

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
            start = due - self.window
            taken = self.app.store.doses_between(start, deadline)
            unclear = any(start <= u <= deadline for u in self.unclear)
            share = self.watched_share(start, deadline)
            if taken and not all(d["source"] == UNVERIFIED for d in taken):
                pass
            elif taken or unclear:
                at = taken[-1]["ts"][11:16] if taken else f"{max(u for u in self.unclear if start <= u <= deadline):%H:%M}"
                self.app.alerts.raise_alert(
                    "dose_unconfirmed", "high", f"Dose not confirmed: {self.who}",
                    f"The pill box was used at {at}, but Guardian could not confirm that the "
                    f"{t:%H:%M} pills were taken. Check the box before reminding them.",
                    self.cam, None, key=f"unconfirmed:{key}",
                )
            elif share < float(self.rules["min_watched_share"]):
                self.app.alerts.raise_alert(
                    "pills_not_watched", "high", f"Could not check {self.who}'s {t:%H:%M} pills",
                    f"Guardian only saw the pill box for {share:.0%} of the time from {start:%H:%M} to {deadline:%H:%M}, "
                    "so it cannot say whether they were taken. Check the box before reminding them.",
                    self.cam, None, key=f"unwatched:{key}",
                )
            else:
                self.app.alerts.raise_alert(
                    "missed_dose", "high", f"No pills seen taken: {self.who}",
                    f"Nothing was removed for the {t:%H:%M} dose (watched until {deadline:%H:%M}). "
                    "Check the box, then call to remind them.",
                    self.cam, None, key=f"missed:{key}",
                )
        if len(self.seen_minutes) > 3 * 24 * 60:
            self.seen_minutes = {m for m in self.seen_minutes if now - m < timedelta(days=2)}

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
        # name every compartment, so a turned or mirrored box is seen at setup
        for i, label in enumerate(self.labels):
            org = (x1 + (x2 - x1) * (i % self.cols) // self.cols + 3, y1 + (y2 - y1) * (i // self.cols) // self.rows + 13)
            cv2.putText(frame, label, org, cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
        put_label(frame, f"pills: {self.status_text}", (x1, max(16, y1 - 6)), color)

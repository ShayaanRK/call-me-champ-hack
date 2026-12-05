"""Problem 3 - stove left on: burner on while nobody has been in the kitchen for X minutes."""
from __future__ import annotations

from datetime import datetime, timedelta

import cv2
import numpy as np

from ..clock import human_duration
from ..geometry import contains, crop
from .base import Monitor, draw_zone


def hot_pixel_ratio(roi: np.ndarray) -> float:
    """Share of pixels that look like flame or a glowing element (red/orange glow or blue gas flame)."""
    if roi.size == 0:
        return 0.0
    hsv = cv2.cvtColor(roi, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    glow = ((h <= 18) | (h >= 170)) & (s >= 120) & (v >= 170)
    blue_flame = (h >= 95) & (h <= 130) & (s >= 110) & (v >= 170)
    return float(np.count_nonzero(glow | blue_flame)) / float(h.size)


class StoveMonitor(Monitor):
    kind = "stove"

    def __init__(self, unit, app):
        super().__init__(unit, app)
        self.zone("stove")
        self.method = self.rules.get("method", "color")
        self.ema = 0.0
        self.on = False
        self.on_since: datetime | None = None
        self.last_person: datetime | None = None
        self.alerted = False
        self.long_on_alerted = False
        self.next_check: datetime | None = None   # no new alarm / AI check before this time
        self.pending = None                # (Future, snapshot, purpose)
        self.last_vlm_poll: datetime | None = None

    def _kitchen_has_person(self, frame, persons) -> bool:
        z = self.unit.cfg["zones"].get("kitchen")
        if not z:
            return bool(persons)
        from ..geometry import rect_px

        h, w = frame.shape[:2]
        rpx = rect_px(z, w, h)
        return any(contains(rpx, *p.feet) or contains(rpx, *p.center) for p in persons)

    def _set_on(self, on: bool, now: datetime) -> None:
        if on == self.on:
            return
        self.on = on
        if on:
            self.on_since = now
            self.alerted = self.long_on_alerted = False
            self.next_check = None
            self.app.store.add_event(now, "stove_on", self.cam, "Stove turned on")
        else:
            if self.alerted:
                self.app.alerts.notify("stove_off", "Stove is off now", "The stove has been turned off.", self.cam, severity="ok")
            self.on_since = None
            self.app.store.add_event(now, "stove_off", self.cam, "Stove turned off")

    def process(self, frame, persons, objects, now):
        self._poll_ai(now)
        rpx = self.zone_px(frame, "stove")
        if self._kitchen_has_person(frame, persons):
            self.last_person = now

        if self.method == "vlm":
            interval = float(self.rules["vlm_interval_seconds"])
            if self.app.vlm.available and self.pending is None and (
                self.last_vlm_poll is None or (now - self.last_vlm_poll).total_seconds() >= interval
            ):
                self.last_vlm_poll = now
                self.pending = (self.app.vlm.submit(self.app.vlm.stove_state, self._marked(frame, rpx)), None, "poll")
        else:
            ratio = hot_pixel_ratio(crop(frame, self.zone("stove")))
            self.ema = 0.7 * self.ema + 0.3 * ratio
            thr = float(self.rules["on_ratio"])
            if not self.on and self.ema >= thr:
                self._set_on(True, now)
            elif self.on and self.ema < thr * 0.5:
                self._set_on(False, now)

        if not self.on:
            self.status_text = f"off (heat {self.ema:.3f}/{self.rules['on_ratio']})" if self.method == "color" else "off"
            return

        on_min = (now - self.on_since).total_seconds() / 60
        since = max(self.on_since, self.last_person) if self.last_person else self.on_since
        alone_min = (now - since).total_seconds() / 60
        self.status_text = f"ON {on_min:.0f} min, unattended {alone_min:.1f} min"

        if alone_min < float(self.rules["unattended_minutes"]):
            if self.alerted:  # someone came back
                self.alerted = False
                self.next_check = None
                self.app.alerts.notify("stove_attended", "Someone is back at the stove",
                                       f"A person is in the {self.cam} again.", self.cam, severity="ok")
        elif self.next_check is None or now >= self.next_check:
            snap = self._marked(frame, rpx)
            if self.rules.get("ai_confirm") and self.app.vlm.available and self.method == "color":
                if self.pending is None:
                    self.pending = (self.app.vlm.submit(self.app.vlm.stove_state, snap), snap, "confirm")
            else:
                self._alarm(alone_min, snap, None, now)

        if self.rules.get("max_on_minutes") and on_min >= float(self.rules["max_on_minutes"]) and not self.long_on_alerted:
            self.long_on_alerted = True
            self.app.alerts.raise_alert("stove_long", "high", "Stove on for a long time",
                                        f"The stove has been on for {on_min:.0f} minutes.", self.cam,
                                        self._marked(frame, rpx), key=f"stove_long:{self.unit.id}")

    def _later(self, now: datetime) -> datetime:
        return now + timedelta(minutes=float(self.rules["repeat_minutes"]))

    def _alarm(self, alone_min: float, snap, evidence: str | None, now: datetime) -> None:
        msg = f"The stove is ON and nobody has been in the {self.cam} for {human_duration(alone_min * 60)}."
        if evidence:
            msg += f" AI check: {evidence}"
        sent = self.app.alerts.raise_alert(
            "stove", "critical", "Stove left on - fire risk", msg + " Please call to remind them to turn it off.",
            self.cam, snap, key=f"stove:{self.unit.id}", cooldown_s=0,
        )
        if sent:
            self.alerted = True
            self.next_check = self._later(now)

    def _poll_ai(self, now: datetime) -> None:
        if not self.pending or not self.pending[0].done():
            return
        fut, snap, purpose = self.pending
        self.pending = None
        res = fut.result()
        if purpose == "poll":
            if res is not None:
                self._set_on(bool(res["stove_on"]), now)
            return
        # purpose == "confirm"
        if not self.on:
            return
        alone = (now - max(self.on_since, self.last_person or self.on_since)).total_seconds() / 60
        if alone < float(self.rules["unattended_minutes"]):
            return  # someone came back while the AI was looking
        if res is None:  # AI unavailable: trust the color rule
            self._alarm(alone, snap, None, now)
        elif res["stove_on"] or res["confidence"] == "low":
            self._alarm(alone, snap, res["evidence"], now)
        else:
            self.next_check = self._later(now)  # look again later in case the AI was wrong
            self.app.store.add_event(now, "stove_ai_off", self.cam, f"Heat detected but AI says the stove is off: {res['evidence']}")

    @staticmethod
    def _marked(frame, rpx):
        snap = frame.copy()
        draw_zone(snap, rpx, "STOVE", (0, 255, 0), 3)
        return snap

    def draw(self, frame):
        from ..geometry import rect_px

        h, w = frame.shape[:2]
        rpx = rect_px(self.zone("stove"), w, h)
        color = (0, 0, 255) if self.on else (0, 200, 0)
        draw_zone(frame, rpx, f"stove: {self.status_text}", color)
        kitchen = self.unit.cfg["zones"].get("kitchen")
        if kitchen:  # shows where a person counts as watching the stove
            draw_zone(frame, rect_px(kitchen, w, h), "kitchen", (170, 170, 170), 1)

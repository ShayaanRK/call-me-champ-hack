"""Problem 4 - leaving home at night: a person at the front door during night hours."""
from __future__ import annotations

from datetime import datetime

from ..clock import human_duration, in_window, parse_hhmm
from ..geometry import contains, overlap_frac
from .base import Monitor, draw_zone


class NightExitMonitor(Monitor):
    kind = "night_exit"

    def __init__(self, unit, app):
        super().__init__(unit, app)
        self.zone("door")
        self.start = parse_hhmm(self.rules["night_start"])
        self.end = parse_hhmm(self.rules["night_end"])
        self.at_door_since: datetime | None = None
        self.alert_at: datetime | None = None
        self.left_escalated = False
        self.pending = None  # Future for the AI description
        self.at_door = False

    def is_night(self, now: datetime) -> bool:
        return in_window(now.time(), self.start, self.end)

    def process(self, frame, persons, objects, now):
        self._poll_ai()
        rpx = self.zone_px(frame, "door")
        self.at_door = any(overlap_frac(p.box, rpx) >= 0.3 or contains(rpx, *p.feet) for p in persons)
        night = self.is_night(now)

        if not night:
            self.status_text = "day (rule inactive)"
            self.at_door_since = None
            return
        if not self.at_door:
            self.at_door_since = None
            self.status_text = "night: watching door"
            return

        self.at_door_since = self.at_door_since or now
        dwell = (now - self.at_door_since).total_seconds()
        self.status_text = f"night: person at door {dwell:.0f}s"
        if dwell < float(self.rules["dwell_seconds"]):
            return
        snap = frame.copy()
        draw_zone(snap, rpx, "DOOR", (0, 0, 255), 3)
        sent = self.app.alerts.raise_alert(
            "night_exit", "critical", f"{self.who} is at the front door at night",
            f"Seen at the door at {now:%H:%M}. They may be about to leave the house. Please call them now.",
            self.cam, snap, key=f"night_exit:{self.unit.id}",
            cooldown_s=float(self.rules["cooldown_minutes"]) * 60,
        )
        if sent:
            self.alert_at = now
            self.left_escalated = False
            if self.rules.get("ai_describe") and self.app.vlm.available:
                self.pending = (self.app.vlm.submit(self.app.vlm.exit_check, frame.copy()), snap)

    def _poll_ai(self) -> None:
        if not self.pending or not self.pending[0].done():
            return
        fut, snap = self.pending
        self.pending = None
        res = fut.result()
        if not res:
            return
        if res["appears_leaving"] or res["outdoor_clothing"]:
            title, sev = f"{self.who} looks ready to go outside", "critical"
        else:
            title, sev = "Door check (AI)", "info"
        self.app.alerts.raise_alert("night_exit_ai", sev, title, res["description"], self.cam, snap,
                                    key=f"night_exit_ai:{self.unit.id}", cooldown_s=60)

    def tick(self, now):
        if not self.alert_at or self.left_escalated:
            return
        if (now - self.alert_at).total_seconds() > 20 * 60:
            self.alert_at = None  # people have been around all this time
            return
        last = self.app.last_person_seen_any()
        quiet_since = max(self.alert_at, last) if last else self.alert_at
        quiet = (now - quiet_since).total_seconds()
        if quiet < float(self.rules["left_home_minutes"]) * 60:
            return
        self.left_escalated = True
        self.app.alerts.raise_alert(
            "left_home", "critical", f"{self.who} may have LEFT THE HOUSE",
            f"Seen at the door at {self.alert_at:%H:%M}, and nobody has been seen on any camera for "
            f"{human_duration(quiet)}. Check on them or call for help.",
            self.cam, None, key=f"left_home:{self.unit.id}",
        )

    def draw(self, frame):
        h, w = frame.shape[:2]
        from ..geometry import rect_px

        rpx = rect_px(self.zone("door"), w, h)
        color = (0, 0, 255) if self.at_door_since else (0, 200, 255)
        draw_zone(frame, rpx, f"door ({self.status_text})", color)

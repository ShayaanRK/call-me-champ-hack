"""Problem 5 - falls: a person lying on the floor (pose estimation) who does not get up."""
from __future__ import annotations

import math
from collections import deque
from datetime import datetime

import cv2
import numpy as np

from ..clock import human_duration
from ..geometry import contains, rect_px
from ..vision import L_HIP, L_SHO, NOSE, R_HIP, R_SHO, Person
from .base import Monitor, put_label


def torso_angle(p: Person, min_conf: float) -> float | None:
    """Angle of the shoulder->hip line from vertical, in degrees (0 = upright, 90 = horizontal)."""
    if p.kpts is None:
        return None
    k = p.kpts
    if min(k[L_SHO, 2], k[R_SHO, 2], k[L_HIP, 2], k[R_HIP, 2]) < min_conf:
        # fall back to one side of the body
        for s, h in ((L_SHO, L_HIP), (R_SHO, R_HIP)):
            if k[s, 2] >= min_conf and k[h, 2] >= min_conf:
                dx, dy = k[s, 0] - k[h, 0], k[s, 1] - k[h, 1]
                return math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6))
        return None
    sho = (k[L_SHO, :2] + k[R_SHO, :2]) / 2
    hip = (k[L_HIP, :2] + k[R_HIP, :2]) / 2
    dx, dy = sho - hip
    return math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6))


def head_below_hips(p: Person, min_conf: float) -> bool:
    if p.kpts is None:
        return False
    k = p.kpts
    hips = [k[i, 1] for i in (L_HIP, R_HIP) if k[i, 2] >= min_conf]
    return bool(hips) and k[NOSE, 2] >= min_conf and k[NOSE, 1] > max(hips)


def hips_visible(p: Person, min_conf: float) -> bool:
    return p.kpts is not None and max(p.kpts[L_HIP, 2], p.kpts[R_HIP, 2]) >= min_conf


def is_lying(p: Person, rules: dict, frame_shape: tuple | None = None) -> tuple[bool, str]:
    min_conf = float(rules["min_kpt_conf"])
    aspect = p.width / max(p.height, 1.0)
    angle = torso_angle(p, min_conf)
    if angle is not None:
        if angle >= rules["torso_angle_deg"] and aspect >= 0.8:
            return True, f"torso {angle:.0f}deg"
        if head_below_hips(p, min_conf) and aspect >= 0.8:
            return True, "head below hips"
        return False, f"torso {angle:.0f}deg"
    # No usable torso line, so only the box shape is left. A head-and-shoulders view (someone
    # sitting close to the camera) is also wider than tall, so without hips demand much more.
    needed = float(rules["aspect_ratio"])
    if not hips_visible(p, min_conf):
        if frame_shape is not None and p.box[3] >= frame_shape[0] * 0.98:
            return False, "lower body out of view"
        needed = float(rules["aspect_ratio_no_hips"])
    if aspect >= needed:
        return True, f"box {aspect:.1f}:1"
    return False, f"box {aspect:.1f}:1"


class FallMonitor(Monitor):
    kind = "fall"

    def __init__(self, unit, app):
        super().__init__(unit, app)
        self.lying_since: datetime | None = None
        self.last_lying: datetime | None = None
        self.alerted = False
        self.escalated = False
        self.heights: deque[tuple[datetime, float, float]] = deque(maxlen=40)  # (t, center_y, height)
        self.sudden_drop_at: datetime | None = None
        self.upright_since: datetime | None = None
        self.last_reason = ""
        self.boxes: list[tuple[np.ndarray, bool]] = []

    def _in_ignore_zone(self, p: Person, frame: np.ndarray) -> bool:
        h, w = frame.shape[:2]
        for name in self.rules.get("ignore_zones", []):
            z = self.unit.cfg["zones"].get(name)
            if z and contains(rect_px(z, w, h), *p.center):
                return True
        return False

    def _check_drop(self, p: Person, now: datetime) -> None:
        """Sudden fall: the body center drops by more than half a standing height within ~1.5 s."""
        self.heights.append((now, p.center[1], p.height))
        recent = [(t, cy, hh) for t, cy, hh in self.heights if (now - t).total_seconds() <= 1.5]
        if len(recent) >= 2:
            standing_h = max(hh for _, _, hh in recent)
            drop = p.center[1] - min(cy for _, cy, _ in recent)
            if standing_h > 0 and drop > 0.5 * standing_h:
                self.sudden_drop_at = now

    def _check_recovery(self, frame, now) -> None:
        unseen = (now - self.last_lying).total_seconds()
        if not self.alerted:
            if unseen <= 3:  # tolerate detection flicker
                return
        elif self.upright_since and (now - self.upright_since).total_seconds() >= 3:
            self.app.alerts.notify("fall_resolved", f"{self.who} may be up again",
                                   f"An upright person is seen in the {self.cam}. Please still check on them.",
                                   self.cam, frame, severity="ok")
            self.app.alerts.reset_cooldown(f"fall:{self.unit.id}")
        elif unseen <= 300:
            return  # nobody visible is NOT proof of recovery: keep the alarm open
        self.lying_since = None
        self.alerted = self.escalated = False

    def process(self, frame, persons, objects, now):
        self.boxes = []
        candidate = None
        for p in persons:
            lying, reason = is_lying(p, self.rules, frame.shape)
            if lying and self._in_ignore_zone(p, frame):
                lying, reason = False, "in bed/sofa"
            self.boxes.append((p.box, lying))
            if lying:
                candidate, self.last_reason = p, reason
        if persons:
            biggest = max(persons, key=lambda q: q.width * q.height)
            self._check_drop(candidate or biggest, now)

        if candidate is not None:
            self.last_lying = now
            self.lying_since = self.lying_since or now
            self.upright_since = None
        else:
            self.upright_since = (self.upright_since or now) if persons else None
            if self.lying_since:
                self._check_recovery(frame, now)

        if self.lying_since is None:
            self.status_text = "OK"
            return

        dur = (now - self.lying_since).total_seconds()
        sudden = self.sudden_drop_at is not None and (now - self.sudden_drop_at).total_seconds() < 10 + dur
        need = float(self.rules["confirm_seconds"]) * (0.5 if sudden else 1.0)
        self.status_text = f"lying {dur:.0f}s ({self.last_reason})"
        if not self.alerted and dur >= need:
            snap = frame.copy()
            self._draw_boxes(snap)
            how = "after a sudden fall" if sudden else "and not getting up"
            sent = self.app.alerts.raise_alert(
                "fall", "critical", f"Possible fall: {self.who} is on the floor",
                f"Lying on the floor in the {self.cam} {how} for {dur:.0f} seconds. Please call or check now.",
                self.cam, snap, key=f"fall:{self.unit.id}",
            )
            self.alerted = True if sent else self.alerted
        elif (self.alerted and not self.escalated and self.upright_since is None   # not while someone looks upright
              and dur >= float(self.rules["escalate_seconds"])):
            self.app.alerts.raise_alert(
                "fall_escalation", "critical", f"STILL ON THE FLOOR: {self.who}",
                f"{self.who} has been on the floor in the {self.cam} for {human_duration(dur)}. "
                "Consider calling emergency services or a neighbour.",
                self.cam, frame, key=f"fall_esc:{self.unit.id}",
            )
            self.escalated = True

    def _draw_boxes(self, frame) -> None:
        for box, lying in self.boxes:
            if lying:
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 0, 255), 3)
                put_label(frame, "LYING", (x1, max(16, y1 - 6)), (0, 0, 255))

    def draw(self, frame):
        self._draw_boxes(frame)

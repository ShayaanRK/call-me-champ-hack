from __future__ import annotations

from datetime import datetime
from typing import TYPE_CHECKING

import cv2
import numpy as np

from ..geometry import rect_px

if TYPE_CHECKING:
    from ..app import App, CameraUnit
    from ..vision import DetectedObject, Person


class Monitor:
    """One safety rule bound to one camera."""

    kind = "base"
    needs_objects = False

    def __init__(self, unit: "CameraUnit", app: "App"):
        self.unit = unit
        self.app = app
        self.rules = app.cfg["rules"].get(self.kind, {})
        self.status_text = ""

    @property
    def who(self) -> str:
        return self.app.cfg["patient_name"]

    @property
    def cam(self) -> str:
        return self.unit.name

    def zone(self, name: str, required: bool = True):
        z = self.unit.cfg["zones"].get(name)
        if z is None and required:
            raise ValueError(f"Camera '{self.unit.id}' uses the '{self.kind}' monitor but has no '{name}' zone")
        return z

    def zone_px(self, frame: np.ndarray, name: str):
        h, w = frame.shape[:2]
        return rect_px(self.zone(name), w, h)

    def process(self, frame: np.ndarray, persons: list["Person"], objects: list["DetectedObject"] | None, now: datetime) -> None:
        pass

    def tick(self, now: datetime) -> None:
        """Called every loop even without a new frame (for time-based rules)."""

    def draw(self, frame: np.ndarray) -> None:
        pass

    def status(self) -> dict:
        return {"monitor": self.kind, "text": self.status_text}


def draw_zone(frame: np.ndarray, rpx, label: str, color=(0, 200, 0), thickness: int = 2) -> None:
    x1, y1, x2, y2 = rpx
    cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)
    put_label(frame, label, (x1, max(16, y1 - 6)), color)


def put_label(frame: np.ndarray, text: str, org, color=(255, 255, 255)) -> None:
    x, y = org
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
    cv2.rectangle(frame, (x - 2, y - th - 4), (x + tw + 2, y + 4), (0, 0, 0), -1)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)

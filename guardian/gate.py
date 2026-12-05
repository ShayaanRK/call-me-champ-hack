"""Motion gate: the object detector is the expensive part, and a home is still most of the time.

The detector runs when the picture changed since it last ran, a few more times to confirm what it
saw, and otherwise only once per heartbeat. Comparing two 160x90 thumbnails costs very little.
"""
from __future__ import annotations

import cv2
import numpy as np


class MotionGate:
    def __init__(self, confirm_runs: int = 2, heartbeat_s: float = 60.0, enabled: bool = True,
                 pixel_step: int = 20, changed_share: float = 0.001):
        self.confirm_runs = max(1, confirm_runs)
        self.heartbeat_s = heartbeat_s
        self.enabled = enabled
        self.pixel_step = pixel_step
        self.changed_share = changed_share
        self.thumb: np.ndarray | None = None
        self.left = 0
        self.last_run = 0.0

    def should_run(self, frame: np.ndarray, now_s: float) -> bool:
        """Call once per detection interval. True means: run the detector on this frame."""
        if not self.enabled:
            return True
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (160, 90), interpolation=cv2.INTER_AREA)
        if self.thumb is None or float((cv2.absdiff(small, self.thumb) > self.pixel_step).mean()) > self.changed_share:
            self.left = self.confirm_runs
        if self.left <= 0 and now_s - self.last_run < self.heartbeat_s:
            return False
        self.left -= 1
        self.thumb, self.last_run = small, now_s
        return True

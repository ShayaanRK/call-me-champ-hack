"""Alarms when a camera stops delivering frames: an unplugged or frozen camera must not look
like a quiet, safe room."""
from __future__ import annotations

from .clock import human_duration


class CameraWatchdog:
    def __init__(self, alerts, offline_after_s: float, started: float):
        self.alerts = alerts
        self.offline_after = float(offline_after_s)  # 0 turns the check off
        self.started = started                       # for cameras that never delivered a frame
        self.offline: set[str] = set()

    def check(self, unit, frame_ts: float, finished: bool, now: float) -> None:
        """`frame_ts` is when the newest frame arrived (0 = never), on the same clock as `now`."""
        if self.offline_after <= 0 or finished:      # finished = a video file that was played once
            return
        silent = now - (frame_ts or self.started)
        if silent >= self.offline_after:
            if unit.id in self.offline:
                return
            self.offline.add(unit.id)
            self.alerts.raise_alert(
                "camera_offline", "high", f"Camera offline: {unit.name}",
                f"No picture from the {unit.name} camera for {human_duration(silent)}. Nothing there is "
                "being watched. Please check its power and network.",
                unit.name, None, key=f"camera_offline:{unit.id}", cooldown_s=0,
            )
        elif unit.id in self.offline:
            self.offline.discard(unit.id)
            self.alerts.notify("camera_back", f"Camera back: {unit.name}",
                               f"The {unit.name} camera is sending pictures again.", unit.name, severity="ok")

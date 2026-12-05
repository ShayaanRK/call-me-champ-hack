"""Threaded frame grabber for webcams, RTSP/HTTP IP cameras and video files."""
from __future__ import annotations

import logging
import os
import threading
import time

import cv2
import numpy as np

log = logging.getLogger("guardian.camera")


class CameraStream(threading.Thread):
    """Keeps only the newest frame, so slow processing never builds up a backlog."""

    def __init__(self, cam_id: str, source, width: int = 960, loop_files: bool = True):
        super().__init__(daemon=True, name=f"cam-{cam_id}")
        self.cam_id = cam_id
        self.source = int(source) if isinstance(source, str) and source.isdigit() else source
        self.width = width
        self.loop_files = loop_files
        self.is_file = isinstance(self.source, str) and os.path.isfile(self.source)
        self._frame: np.ndarray | None = None
        self._ts = 0.0
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self.finished = False  # a non-looping file reached its end

    def _open(self) -> cv2.VideoCapture:
        if isinstance(self.source, int) and os.name == "nt":
            cap = cv2.VideoCapture(self.source, cv2.CAP_DSHOW)
        else:
            cap = cv2.VideoCapture(self.source)
        if isinstance(self.source, int):
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
        return cap

    def run(self) -> None:
        while not self._stop.is_set():
            cap = self._open()
            if not cap.isOpened():
                log.warning("Camera %s: cannot open %r, retrying in 3s", self.cam_id, self.source)
                time.sleep(3)
                continue
            log.info("Camera %s: opened %r", self.cam_id, self.source)
            fps = cap.get(cv2.CAP_PROP_FPS) if self.is_file else 0
            frame_period = 1.0 / fps if fps and fps > 1 else 0.0
            while not self._stop.is_set():
                t0 = time.monotonic()
                ok, frame = cap.read()
                if not ok:
                    if self.is_file and self.loop_files:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                        continue
                    if self.is_file:
                        self.finished = True
                        self._stop.wait(0.5)
                        break
                    log.warning("Camera %s: frame read failed, reconnecting", self.cam_id)
                    break
                if self.width and frame.shape[1] > self.width:
                    scale = self.width / frame.shape[1]
                    frame = cv2.resize(frame, (self.width, int(frame.shape[0] * scale)))
                with self._lock:
                    self._frame = frame
                    self._ts = time.time()
                if frame_period:  # play files at real speed
                    delay = frame_period - (time.monotonic() - t0)
                    if delay > 0:
                        time.sleep(delay)
            cap.release()
            if self.finished:
                return
            time.sleep(1)

    def latest(self) -> tuple[np.ndarray | None, float]:
        with self._lock:
            return self._frame, self._ts

    def stop(self) -> None:
        self._stop.set()

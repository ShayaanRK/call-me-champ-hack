"""The MEMORA runtime: camera loop -> detection/tracking -> object memory + pillbox monitor.

Runs in a background thread and publishes the latest annotated frame for the dashboard.
"""
from __future__ import annotations

import logging
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from .assistant import Assistant
from .config import Settings, load_json
from .db import Database
from .medication import MedicationTracker
from .vision.object_memory import ObjectMemory
from .vision.pillbox import OPEN, PillboxMonitor
from .vision.zones import Rect, ZoneMap

log = logging.getLogger(__name__)

ZONE_COLOR = (200, 160, 60)
OBJ_COLOR = (60, 200, 90)


class Guardian:
    def __init__(self, settings: Settings, use_camera: bool = True, source=None,
                 backend: str | None = None):
        self.s = settings
        self.db = Database(settings.path("db"))
        self.snap_dir = settings.path("snapshots")
        self.snap_dir.mkdir(parents=True, exist_ok=True)

        self.zones = ZoneMap.from_cfg(load_json(settings.path("zones"), {}))
        self.memory = ObjectMemory(self.db, self.zones, settings["object_memory"],
                                   snapshot_fn=self._object_snapshot if settings["object_memory"].get("save_snapshots", True) else None)
        comps = [Rect.from_cfg(c) for c in load_json(settings.path("pillbox"), {}).get("compartments", [])]
        self.pillbox = PillboxMonitor(self.db, comps, settings["pillbox"], snapshot_fn=self._frame_snapshot)
        ref_path = settings.path("pillbox_reference")
        if comps and ref_path.exists():
            ref = cv2.imread(str(ref_path))
            if ref is not None:
                self.pillbox.set_reference(ref)
        self.meds = MedicationTracker(self.db, load_json(settings.path("schedule"), {}), settings["medication"])

        self.use_camera = use_camera
        self.source = source if source is not None else settings["camera"]["source"]
        det_cfg = dict(settings["detector"])
        if backend:
            det_cfg["backend"] = backend
        self.detector = None
        self._det_cfg = det_cfg

        self.assistant = Assistant(self.db, self.meds,
                                   is_visible=self.memory.is_visible if use_camera else None,
                                   supported=None,
                                   visible_timeout_s=max(5.0, settings["object_memory"]["state_write_interval_s"] + 3))

        self._lock = threading.Lock()
        self._jpeg: bytes | None = None
        self._raw: np.ndarray | None = None
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self.status = {"camera": "off", "fps": 0.0, "backend": det_cfg.get("backend"), "error": None}

    # ------------------------------------------------------------------ lifecycle
    def start(self) -> None:
        threading.Thread(target=self._reminder_loop, daemon=True).start()
        if self.use_camera:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()

    def _reminder_loop(self) -> None:
        while not self._stop.is_set():
            try:
                for r in self.meds.check_reminders():
                    log.warning("REMINDER: %s", r["message"])
            except Exception:  # noqa: BLE001
                log.exception("reminder check failed")
            self._stop.wait(30)

    def _run(self) -> None:
        try:
            self.status["camera"] = "loading model"
            from .vision.detector import ObjectDetector
            self.detector = ObjectDetector(self._det_cfg)
            self.status["backend"] = self.detector.backend
            self.assistant.supported = self.detector.supported_labels
        except Exception as e:  # noqa: BLE001
            log.exception("Could not load detector")
            self.status.update(camera="error", error=f"Detector: {e}")
            return

        src = int(self.source) if str(self.source).isdigit() else str(self.source)
        cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if isinstance(src, int) and hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(src)
        cam = self.s["camera"]
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, cam.get("width", 1280))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, cam.get("height", 720))
        if not cap.isOpened():
            self.status.update(camera="error", error=f"Cannot open video source {self.source!r}")
            return
        self.status["camera"] = "running"
        period = 1.0 / max(1, cam.get("process_fps", 8))
        is_file = isinstance(src, str)
        last = time.time()
        while not self._stop.is_set():
            t0 = time.time()
            ok, frame = cap.read()
            if not ok:
                if is_file:  # loop demo videos
                    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                self.status.update(camera="error", error="Camera read failed")
                time.sleep(1)
                continue
            try:
                self.process(frame)
            except Exception:  # noqa: BLE001
                log.exception("frame processing failed")
            now = time.time()
            self.status["fps"] = round(0.8 * self.status["fps"] + 0.2 / max(1e-3, now - last), 1)
            last = now
            time.sleep(max(0.0, period - (time.time() - t0)))
        cap.release()

    # ------------------------------------------------------------------ per frame
    def process(self, frame: np.ndarray) -> None:
        h, w = frame.shape[:2]
        detections = self.detector.track(frame) if self.detector else []
        for e in self.memory.update(detections, w, h, frame):
            log.info("object event: %s", e)
        for e in self.pillbox.update(frame):
            log.info("pillbox event: %s", e)
        annotated = self._annotate(frame.copy(), detections)
        ok, buf = cv2.imencode(".jpg", annotated, [cv2.IMWRITE_JPEG_QUALITY, 75])
        with self._lock:
            self._raw = frame
            if ok:
                self._jpeg = buf.tobytes()

    def _annotate(self, img: np.ndarray, detections) -> np.ndarray:
        h, w = img.shape[:2]
        for z in self.zones.zones:
            x1, y1, x2, y2 = z.to_pixels(w, h)
            cv2.rectangle(img, (x1, y1), (x2, y2), ZONE_COLOR, 1)
            cv2.putText(img, z.name, (x1 + 6, y1 + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.6, ZONE_COLOR, 2)
        for st in self.pillbox.states():
            c = self.pillbox.comps[st["name"]]
            x1, y1, x2, y2 = c.rect.to_pixels(w, h)
            col = (40, 140, 255) if st["state"] == OPEN else (220, 220, 220)
            cv2.rectangle(img, (x1, y1), (x2, y2), col, 2)
            cv2.putText(img, f"{st['name']} {st['score']:.0f}", (x1 + 3, y2 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1)
        for d in detections:
            x1, y1, x2, y2 = map(int, d.bbox)
            cv2.rectangle(img, (x1, y1), (x2, y2), OBJ_COLOR, 2)
            tag = f"{d.label} {d.confidence:.2f}" + (f" #{d.track_id}" if d.track_id is not None else "")
            cv2.putText(img, tag, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, OBJ_COLOR, 2)
        if self.pillbox.occluded:
            cv2.putText(img, "pillbox occluded", (10, h - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        return img

    # ------------------------------------------------------------------ snapshots
    def _save(self, img: np.ndarray, name: str) -> str:
        fname = f"{time.strftime('%Y%m%d_%H%M%S')}_{name.replace(' ', '_')}.jpg"
        small = cv2.resize(img, (640, int(640 * img.shape[0] / img.shape[1])))
        cv2.imwrite(str(self.snap_dir / fname), small, [cv2.IMWRITE_JPEG_QUALITY, 70])
        return fname

    def _object_snapshot(self, frame: np.ndarray, label: str, bbox) -> str:
        img = frame.copy()
        x1, y1, x2, y2 = map(int, bbox)
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 220, 255), 3)
        cv2.putText(img, label, (x1, max(20, y1 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 220, 255), 2)
        return self._save(img, label)

    def _frame_snapshot(self, frame: np.ndarray, name: str) -> str:
        return self._save(frame, name)

    # ------------------------------------------------------------------ accessors
    def latest_jpeg(self) -> bytes | None:
        with self._lock:
            return self._jpeg

    def recapture_pillbox_reference(self) -> bool:
        with self._lock:
            frame = None if self._raw is None else self._raw.copy()
        if frame is None or not self.pillbox.comps:
            return False
        cv2.imwrite(str(self.s.path("pillbox_reference")), frame)
        self.pillbox.set_reference(frame)
        return True

    def snapshot_path(self, name: str) -> Path | None:
        p = (self.snap_dir / name).resolve()
        if p.parent != self.snap_dir.resolve() or not p.exists():
            return None
        return p

"""YOLO detection + ByteTrack tracking, fully on-device.

Two backends:
  * yolo-world : open-vocabulary YOLO, so it can look for "glasses", "keys", "wallet",
                 "hearing aid" — objects that are not in the COCO dataset.
  * coco       : classic YOLOv8n (80 COCO classes). Smaller and faster, but only knows
                 a few of the relevant objects (cell phone, remote, cup, book...).
If YOLO-World cannot be loaded, we fall back to COCO automatically.
Model weights are downloaded once on first run, then everything runs offline.
"""
from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)
MODELS_DIR = Path(__file__).resolve().parents[2] / "models"


@dataclass
class Detection:
    track_id: int | None
    label: str          # canonical (aliased) name, e.g. "phone"
    confidence: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2 in pixels


class ObjectDetector:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.aliases: dict[str, str] = cfg.get("aliases", {})
        self.conf = float(cfg.get("confidence", 0.25))
        self.tracker = cfg.get("tracker", "bytetrack.yaml")
        self.backend = cfg.get("backend", "yolo-world")
        self.model = None
        self.allowed: set[str] | None = None
        self._load()

    def canonical(self, name: str) -> str:
        return self.aliases.get(name, name)

    @staticmethod
    def _weights(name: str) -> str:
        """Prefer weights already stored in ./models (works offline); else let Ultralytics fetch them."""
        local = MODELS_DIR / name
        return str(local) if local.exists() else name

    def _load(self) -> None:
        # Ultralytics saves auxiliary weights (e.g. the CLIP text encoder used by YOLO-World)
        # relative to the working directory, so load from inside ./models. All other MEMORA
        # paths are absolute, so this brief chdir is harmless.
        MODELS_DIR.mkdir(exist_ok=True)
        prev = os.getcwd()
        os.chdir(MODELS_DIR)
        try:
            self._load_model()
        finally:
            os.chdir(prev)

    def _load_model(self) -> None:
        from ultralytics import YOLO

        if self.backend == "yolo-world":
            try:
                from ultralytics import YOLOWorld

                model = YOLOWorld(self._weights(self.cfg.get("world_model", "yolov8s-worldv2.pt")))
                model.set_classes(list(self.cfg["objects"]))
                self.model = model
                self.allowed = None  # vocabulary already restricted
                log.info("Loaded YOLO-World with classes %s", self.cfg["objects"])
                return
            except Exception as e:  # noqa: BLE001 – any failure -> fall back
                log.warning("YOLO-World unavailable (%s); falling back to COCO YOLO.", e)
                self.backend = "coco"

        self.model = YOLO(self._weights(self.cfg.get("coco_model", "yolov8n.pt")))
        self.allowed = set(self.cfg.get("coco_fallback_objects", []))
        log.info("Loaded COCO YOLO; tracking %s", sorted(self.allowed))

    @property
    def supported_labels(self) -> list[str]:
        names = self.cfg["objects"] if self.backend == "yolo-world" else self.cfg.get("coco_fallback_objects", [])
        return sorted({self.canonical(n) for n in names})

    def track(self, frame: np.ndarray) -> list[Detection]:
        results = self.model.track(frame, persist=True, tracker=self.tracker,
                                   conf=self.conf, verbose=False)
        out: list[Detection] = []
        if not results:
            return out
        r = results[0]
        boxes = r.boxes
        if boxes is None or len(boxes) == 0:
            return out
        names = r.names
        ids = boxes.id.int().tolist() if boxes.id is not None else [None] * len(boxes)
        for xyxy, cls, conf, tid in zip(boxes.xyxy.tolist(), boxes.cls.int().tolist(),
                                        boxes.conf.tolist(), ids):
            raw = names[cls]
            if self.allowed is not None and raw not in self.allowed:
                continue
            out.append(Detection(tid, self.canonical(raw), float(conf), tuple(xyxy)))
        return out

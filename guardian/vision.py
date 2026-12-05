"""Open-vocabulary object detection (YOLO-World), used to find glasses, keys, wallet and so on."""
from __future__ import annotations

import hashlib
import logging
import os
from dataclasses import dataclass
from pathlib import Path

import numpy as np

log = logging.getLogger("guardian.vision")

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("YOLO_AUTOINSTALL", "False")  # never install packages while watching a home


@dataclass
class DetectedObject:
    name: str          # the tracked item name from config, e.g. "glasses"
    label: str         # the raw model label, e.g. "eyeglasses"
    box: np.ndarray    # x1, y1, x2, y2 in pixels
    conf: float


class Vision:
    def __init__(self, vision_cfg: dict, object_items: list[dict], need_objects: bool):
        self.cfg = vision_cfg
        self.imgsz = int(vision_cfg.get("imgsz", 640))
        self.obj_model = None
        self.class_to_item: dict[int, tuple[str, str]] = {}
        self.object_backend = "none"
        if need_objects:  # the pill monitor alone needs no model
            self._load_object_model(object_items)

    def _load_object_model(self, items: list[dict]) -> None:
        from ultralytics import YOLO

        prompts, owners = [], []
        for it in items:
            for p in it.get("prompts") or [it["name"]]:
                prompts.append(p)
                owners.append(it["name"])

        # per-item thresholds, and look-alikes the model may pick instead of a tracked item
        self.item_conf = {it["name"]: float(it["min_conf"]) for it in items if "min_conf" in it}
        decoys = list(self.cfg.get("ignore_prompts") or [])

        name = self.cfg.get("object_model") or ""
        if "world" in name.lower():
            try:
                self.obj_model = self._open_vocabulary(name, prompts + decoys)
                self.class_to_item = {i: (owners[i], prompts[i]) for i in range(len(prompts))}
                self.object_backend = "open-vocabulary"
                return
            except Exception as e:  # CLIP missing, offline on first start, etc.
                log.warning("Open-vocabulary model unavailable (%s); trying the fallback", e)

        fallback = self.cfg.get("fallback_object_model", "yolo11n.pt")
        if not Path(fallback).exists() and not (ROOT / fallback).exists():
            log.error("No object model available: lost-item tracking is OFF, the pill monitor still runs")
            return
        model = YOLO(str(ROOT / fallback if (ROOT / fallback).exists() else fallback))
        names = {v: k for k, v in model.names.items()}
        for p, owner in zip(prompts, owners):
            if p in names:
                self.class_to_item[names[p]] = (owner, p)
        missing = sorted({o for o in owners} - {o for o, _ in self.class_to_item.values()})
        if missing:
            log.warning("COCO model cannot detect: %s (install CLIP for open-vocabulary detection)", ", ".join(missing))
        self.obj_model = model
        self.object_backend = "coco"

    def _open_vocabulary(self, name: str, prompts: list[str]):
        """The item names are turned into model weights once and saved. Later starts load that file,
        so the large text model is not loaded and no internet is needed."""
        from ultralytics import YOLO

        key = hashlib.sha1("|".join([Path(name).name, *prompts]).encode()).hexdigest()[:8]
        baked = ROOT / "weights" / f"items-{key}-{Path(name).stem}.pt"
        if self.cfg.get("cache_vocabulary", True) and baked.exists():
            log.info("Loading detector %s (item names built in)", baked.name)
            return YOLO(str(baked))
        log.info("Loading open-vocabulary model %s for: %s", name, ", ".join(prompts))
        model = YOLO(str(ROOT / name) if (ROOT / name).exists() else name)
        model.set_classes(prompts)
        if self.cfg.get("cache_vocabulary", True):
            try:
                baked.parent.mkdir(exist_ok=True)
                model.save(str(baked))
            except Exception as e:
                log.warning("Could not save the prepared detector: %s", e)
        return model

    def objects(self, frame: np.ndarray, min_conf: float) -> list[DetectedObject]:
        if self.obj_model is None or not self.class_to_item:
            return []
        kwargs = {"conf": min_conf, "imgsz": self.imgsz, "verbose": False}
        if self.object_backend == "coco":
            kwargs["classes"] = list(self.class_to_item)
        res = self.obj_model.predict(frame, **kwargs)[0]
        out: list[DetectedObject] = []
        if res.boxes is None:
            return out
        for box, conf, cls in zip(res.boxes.xyxy.cpu().numpy(), res.boxes.conf.cpu().numpy(), res.boxes.cls.cpu().numpy()):
            item = self.class_to_item.get(int(cls))
            if item and float(conf) >= self.item_conf.get(item[0], min_conf):
                out.append(DetectedObject(item[0], item[1], box, float(conf)))
        return out

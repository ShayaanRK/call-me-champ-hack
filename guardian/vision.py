"""Open-vocabulary object detection (YOLO-World), used to find glasses, keys, wallet and so on."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import numpy as np

log = logging.getLogger("guardian.vision")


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

        name = self.cfg.get("object_model") or ""
        if "world" in name.lower():
            try:
                log.info("Loading open-vocabulary model %s for: %s", name, ", ".join(prompts))
                model = YOLO(name)
                model.set_classes(prompts)
                self.obj_model = model
                self.class_to_item = {i: (owners[i], prompts[i]) for i in range(len(prompts))}
                self.object_backend = "open-vocabulary"
                return
            except Exception as e:  # CLIP missing, offline, etc.
                log.warning("Open-vocabulary model unavailable (%s); falling back to COCO classes", e)

        fallback = self.cfg.get("fallback_object_model", "yolo11n.pt")
        model = YOLO(fallback)
        names = {v: k for k, v in model.names.items()}
        for p, owner in zip(prompts, owners):
            if p in names:
                self.class_to_item[names[p]] = (owner, p)
        missing = sorted({o for o in owners} - {o for o, _ in self.class_to_item.values()})
        if missing:
            log.warning("COCO model cannot detect: %s (install CLIP for open-vocabulary detection)", ", ".join(missing))
        self.obj_model = model
        self.object_backend = "coco"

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
            if item:
                out.append(DetectedObject(item[0], item[1], box, float(conf)))
        return out

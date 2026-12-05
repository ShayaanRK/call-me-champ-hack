"""Shared computer-vision models: person pose (YOLO-pose) and open-vocabulary object detection."""
from __future__ import annotations

import logging
from dataclasses import dataclass

import cv2
import numpy as np

log = logging.getLogger("guardian.vision")

# COCO keypoint indices used by the rules
NOSE, L_SHO, R_SHO, L_HIP, R_HIP, L_ANK, R_ANK = 0, 5, 6, 11, 12, 15, 16
L_WRIST, R_WRIST = 9, 10
SKELETON = [
    (5, 6), (5, 7), (7, 9), (6, 8), (8, 10), (5, 11), (6, 12), (11, 12),
    (11, 13), (13, 15), (12, 14), (14, 16), (0, 5), (0, 6),
]


@dataclass
class Person:
    box: np.ndarray            # x1, y1, x2, y2 in pixels
    conf: float
    kpts: np.ndarray | None    # (17, 3): x, y, confidence

    @property
    def width(self) -> float:
        return float(self.box[2] - self.box[0])

    @property
    def height(self) -> float:
        return float(self.box[3] - self.box[1])

    @property
    def center(self) -> tuple[float, float]:
        return float((self.box[0] + self.box[2]) / 2), float((self.box[1] + self.box[3]) / 2)

    @property
    def feet(self) -> tuple[float, float]:
        return float((self.box[0] + self.box[2]) / 2), float(self.box[3])


@dataclass
class DetectedObject:
    name: str          # the tracked item name from config, e.g. "glasses"
    label: str         # the raw model label, e.g. "eyeglasses"
    box: np.ndarray
    conf: float


def unrotate(p: Person, code: int, w: int, h: int) -> Person:
    """Map a detection made on a rotated frame back to the original (w x h) frame."""
    def back(x, y):
        if code == cv2.ROTATE_90_CLOCKWISE:
            return y, h - x
        return w - y, x

    ax, ay = back(p.box[0], p.box[1])
    bx, by = back(p.box[2], p.box[3])
    box = np.array([min(ax, bx), min(ay, by), max(ax, bx), max(ay, by)], np.float32)
    kpts = None
    if p.kpts is not None:
        kpts = p.kpts.copy()
        kpts[:, 0], kpts[:, 1] = back(p.kpts[:, 0], p.kpts[:, 1])
    return Person(box, p.conf, kpts)


def _same_body(a: np.ndarray, b: np.ndarray) -> bool:
    iw = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    ih = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = iw * ih
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter > 0.5 * (area_a + area_b - inter) or inter > 0.8 * min(area_a, area_b)


def dedupe(persons: list[Person]) -> list[Person]:
    """Keep the most confident detection of each body."""
    kept: list[Person] = []
    for p in sorted(persons, key=lambda q: -q.conf):
        if not any(_same_body(p.box, k.box) for k in kept):
            kept.append(p)
    return kept


class Vision:
    def __init__(self, vision_cfg: dict, object_items: list[dict], need_objects: bool):
        from ultralytics import YOLO

        self.cfg = vision_cfg
        self.imgsz = int(vision_cfg.get("imgsz", 640))
        self.person_conf = float(vision_cfg.get("person_conf", 0.45))
        log.info("Loading pose model %s", vision_cfg["pose_model"])
        self.pose = YOLO(vision_cfg["pose_model"])

        self.obj_model = None
        self.class_to_item: dict[int, tuple[str, str]] = {}
        self.object_backend = "none"
        if need_objects:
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

    def persons(self, frame: np.ndarray, check_rotations: bool = False) -> list[Person]:
        """People in the frame. With check_rotations, the frame is also analysed turned by
        +/-90 degrees: pose models are weak on horizontal bodies, and a fallen person looks
        upright in a turned frame."""
        found = self._pose(frame)
        if not check_rotations:
            return found
        h, w = frame.shape[:2]
        for code in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
            found += [unrotate(p, code, w, h) for p in self._pose(cv2.rotate(frame, code))]
        return dedupe(found)

    def _pose(self, frame: np.ndarray) -> list[Person]:
        res = self.pose.predict(frame, conf=self.person_conf, imgsz=self.imgsz, verbose=False)[0]
        out: list[Person] = []
        if res.boxes is None or len(res.boxes) == 0:
            return out
        boxes = res.boxes.xyxy.cpu().numpy()
        confs = res.boxes.conf.cpu().numpy()
        kpts = res.keypoints.data.cpu().numpy() if res.keypoints is not None else None
        for i in range(len(boxes)):
            out.append(Person(boxes[i], float(confs[i]), kpts[i] if kpts is not None else None))
        return out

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

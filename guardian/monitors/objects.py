"""Problem 2 - lost objects: remember where each item (glasses, keys, ...) was last seen."""
from __future__ import annotations

import time

import cv2

from ..geometry import contains, describe_position, rect_px
from .base import Monitor, put_label


class ObjectMonitor(Monitor):
    kind = "objects"
    needs_objects = True

    def __init__(self, unit, app):
        super().__init__(unit, app)
        self.last_saved: dict[str, tuple[float, str]] = {}  # item -> (monotonic time, place)
        self.visible: list = []
        self.dir = app.data_dir / "last_seen"
        self.dir.mkdir(parents=True, exist_ok=True)

    def place_of(self, box, frame) -> str:
        h, w = frame.shape[:2]
        cx, cy = (box[0] + box[2]) / 2, (box[1] + box[3]) / 2
        for name, rect in self.unit.cfg["places"].items():
            if contains(rect_px(rect, w, h), cx, cy):
                return name
        return describe_position(box, w, h)

    def process(self, frame, persons, objects, now):
        if objects is None:
            return
        self.visible = objects
        best: dict[str, object] = {}
        for o in objects:
            if o.name not in best or o.conf > best[o.name].conf:
                best[o.name] = o
        for name, o in best.items():
            place = self.place_of(o.box, frame)
            prev = self.last_saved.get(name)
            snapshot = None
            # save a new photo when the item moved, or every 60 s
            if prev is None or prev[1] != place or time.monotonic() - prev[0] > 60:
                snapshot = self._save_crop(name, frame, o.box)
                self.last_saved[name] = (time.monotonic(), place)
                if prev is None or prev[1] != place:
                    self.app.store.add_event(now, "object_seen", self.cam, f"{name} seen: {place}")
            self.app.store.upsert_last_seen(name, now, self.cam, place, snapshot, o.conf)
        self.status_text = ", ".join(sorted(best)) or "-"

    def _save_crop(self, name: str, frame, box) -> str:
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = box
        bw, bh = x2 - x1, y2 - y1
        # include plenty of context so a person recognises the spot
        pad_x, pad_y = max(bw * 2.5, w * 0.15), max(bh * 2.5, h * 0.15)
        cx1, cy1 = int(max(0, x1 - pad_x)), int(max(0, y1 - pad_y))
        cx2, cy2 = int(min(w, x2 + pad_x)), int(min(h, y2 + pad_y))
        img = frame.copy()
        cv2.rectangle(img, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 255), 2)
        img = img[cy1:cy2, cx1:cx2]
        fname = f"{name.replace(' ', '_')}.jpg"
        cv2.imwrite(str(self.dir / fname), img, [cv2.IMWRITE_JPEG_QUALITY, 88])
        return f"last_seen/{fname}"

    def draw(self, frame):
        for o in self.visible:
            x1, y1, x2, y2 = map(int, o.box)
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 255), 2)
            put_label(frame, f"{o.name} {o.conf:.2f}", (x1, max(16, y1 - 6)), (0, 255, 255))

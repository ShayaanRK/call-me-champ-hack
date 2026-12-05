"""Zone helpers. Zones in config are normalized rectangles [x1, y1, x2, y2] in 0..1."""
from __future__ import annotations

import numpy as np


def rect_px(rect, w: int, h: int) -> tuple[int, int, int, int]:
    x1, y1, x2, y2 = rect
    x1, x2 = sorted((x1, x2))
    y1, y2 = sorted((y1, y2))
    return (
        max(0, int(round(x1 * w))),
        max(0, int(round(y1 * h))),
        min(w, int(round(x2 * w))),
        min(h, int(round(y2 * h))),
    )


def crop(frame: np.ndarray, rect) -> np.ndarray:
    h, w = frame.shape[:2]
    x1, y1, x2, y2 = rect_px(rect, w, h)
    return frame[y1:y2, x1:x2]


def contains(rpx, x: float, y: float) -> bool:
    x1, y1, x2, y2 = rpx
    return x1 <= x <= x2 and y1 <= y <= y2


def describe_position(box, w: int, h: int) -> str:
    cx = (box[0] + box[2]) / 2 / w
    cy = (box[1] + box[3]) / 2 / h
    horiz = "left" if cx < 0.33 else "right" if cx > 0.66 else "middle"
    vert = "top" if cy < 0.33 else "bottom" if cy > 0.66 else "center"
    return f"{vert}-{horiz} of the view"

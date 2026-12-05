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


def overlap_frac(box, rpx) -> float:
    """Fraction of `box` (x1,y1,x2,y2 px) that lies inside rectangle `rpx`."""
    bx1, by1, bx2, by2 = box
    ix1, iy1 = max(bx1, rpx[0]), max(by1, rpx[1])
    ix2, iy2 = min(bx2, rpx[2]), min(by2, rpx[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = max(1e-6, (bx2 - bx1) * (by2 - by1))
    return inter / area


def describe_position(box, w: int, h: int) -> str:
    cx = (box[0] + box[2]) / 2 / w
    cy = (box[1] + box[3]) / 2 / h
    horiz = "left" if cx < 0.33 else "right" if cx > 0.66 else "middle"
    vert = "top" if cy < 0.33 else "bottom" if cy > 0.66 else "center"
    return f"{vert}-{horiz} of the view"

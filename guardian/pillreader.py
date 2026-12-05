"""Reads one pill box change from two pictures, on the CPU, without a model.

For every compartment it asks two questions: did it change at all, and does it now hold more or
less "stuff" than before? Stuff is measured as the share of edge pixels: pills have outlines and
shadows, an empty compartment is smooth. When the two answers do not agree, the reading is
"unsure" and a person is asked to look. The result is a plain dict, so it can be stored as JSON.
"""
from __future__ import annotations

import cv2
import numpy as np

REMOVED, ADDED, UNSURE, NO_CHANGE = "removed", "added", "unsure", "no_change"


def _gray(img: np.ndarray) -> np.ndarray:
    return cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)


def _cells(a: np.ndarray, rows: int, cols: int):
    """The inner part of each compartment, in reading order (dividers and lid edges left out)."""
    h, w = a.shape[:2]
    for r in range(rows):
        for c in range(cols):
            cell = a[r * h // rows:(r + 1) * h // rows, c * w // cols:(c + 1) * w // cols]
            ch, cw = cell.shape[:2]
            mh, mw = int(ch * 0.12), int(cw * 0.12)
            yield cell[mh: ch - mh, mw: cw - mw]


def cell_changes(before: np.ndarray, after: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Mean absolute change per compartment, shape (rows, cols).

    Each compartment's own average brightness is removed first, so a lamp switching on is not "a
    change", and emptying many compartments does not make the untouched ones look changed.
    """
    if before.shape != after.shape:
        after = cv2.resize(after, (before.shape[1], before.shape[0]))
    out = []
    for b, a in zip(_cells(_gray(before), rows, cols), _cells(_gray(after), rows, cols)):
        out.append(float(np.abs((b - b.mean()) - (a - a.mean())).mean()) if b.size else 0.0)
    return np.array(out, np.float32).reshape(rows, cols)


def cell_fill(img: np.ndarray, rows: int, cols: int, edge_threshold: float = 0.3) -> np.ndarray:
    """Share of edge pixels per compartment. Edges are relative to brightness, so dimming has little effect."""
    g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (3, 3), 0).astype(np.float32)
    mag = np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1)) / (float(g.mean()) + 1.0)
    edges = (mag > edge_threshold).astype(np.float32)
    return np.array([float(c.mean()) if c.size else 0.0 for c in _cells(edges, rows, cols)], np.float32).reshape(rows, cols)


def read_pillbox(before: np.ndarray, after: np.ndarray, rows: int, cols: int, labels: list[str],
                 change_threshold: float = 14.0, fill_delta: float = 0.02, edge_threshold: float = 0.3) -> dict:
    """Returns {"verdict": removed|added|unsure|no_change, "cells": [labels], "large": bool}."""
    if before.shape != after.shape:
        after = cv2.resize(after, (before.shape[1], before.shape[0]))
    change = cell_changes(before, after, rows, cols).flatten()
    delta = (cell_fill(after, rows, cols, edge_threshold) - cell_fill(before, rows, cols, edge_threshold)).flatten()
    # a small pill may barely move the average brightness but still changes the edge share a lot
    changed = [i for i in range(len(labels)) if change[i] >= change_threshold or abs(delta[i]) >= 2 * fill_delta]
    if not changed:
        return {"verdict": NO_CHANGE, "cells": [], "large": False}
    large = len(changed) > max(2, len(labels) * 0.6)
    removed = [i for i in changed if delta[i] <= -fill_delta]
    added = [i for i in changed if delta[i] >= fill_delta]
    if len(removed) == len(changed):
        verdict, cells = REMOVED, removed
    elif len(added) == len(changed):
        verdict, cells = ADDED, added
    else:
        verdict, cells = UNSURE, removed or changed
    return {"verdict": verdict, "cells": [labels[i] for i in cells], "large": large}

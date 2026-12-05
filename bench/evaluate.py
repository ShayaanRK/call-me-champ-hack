"""Scores Guardian on the real examples captured with tools/collect_eval.py.

    python bench/evaluate.py

Pills: before/after pairs. Thresholds are chosen on eval_data/tune only and reported on eval_data/test.
Items: single photos, scored at several detector input sizes.
Writes bench/results/accuracy.json (counts only, no pictures).
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from datetime import date
from itertools import product
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from guardian.config import load_config  # noqa: E402
from guardian.geometry import crop  # noqa: E402
from guardian.pillreader import ADDED, NO_CHANGE, REMOVED, UNSURE, read_pillbox  # noqa: E402

DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
SCORED_ITEMS = ["glasses", "keys", "wallet", "phone"]
OUTCOMES = ["correct", "asked", "wrong", "missed"]


def previous_method(before, after, threshold: float = 14.0) -> dict:
    """The baseline: what the earlier version did (one brightness average for the whole box,
    every change counted as a removal, very large changes ignored as lighting)."""
    def norm(img):
        g = cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (5, 5), 0).astype(np.float32)
        return g - g.mean()

    diff = np.abs(norm(before) - norm(after))
    h, w = diff.shape
    changes = []
    for c in range(7):
        cell = diff[:, c * w // 7:(c + 1) * w // 7]
        ch, cw = cell.shape
        changes.append(float(cell[ch // 10: ch - ch // 10, cw // 10: cw - cw // 10].mean()))
    changed = [i for i, v in enumerate(changes) if v >= threshold]
    if not changed or len(changed) > 4:
        return {"verdict": NO_CHANGE, "cells": []}
    cells = changed if len(changed) <= 2 else [int(np.argmax(changes))]
    return {"verdict": REMOVED, "cells": [DAYS[i] for i in cells]}


def outcome(truth: dict, reading: dict) -> str:
    """correct: right answer. asked: the family is asked to look. wrong: a confident wrong answer.
    missed: pills moved and nothing was noticed."""
    kind = REMOVED if truth["removed"] else ADDED if truth["added"] else NO_CHANGE
    if reading["verdict"] == UNSURE:
        return "asked"
    if reading["verdict"] == kind and sorted(reading["cells"]) == sorted(truth["removed"] or truth["added"]):
        return "correct"
    if reading["verdict"] == NO_CHANGE:
        return "missed"
    return "wrong"


def load_pairs(folder: Path) -> list[tuple]:
    manifest = folder / "manifest.json"
    if not manifest.exists():
        return []
    data = json.loads(manifest.read_text())
    pairs = []
    for n, truth in sorted(data["pills"].items(), key=lambda kv: int(kv[0])):
        before = cv2.imread(str(folder / f"pill{int(n):02d}_before.png"))
        after = cv2.imread(str(folder / f"pill{int(n):02d}_after.png"))
        pairs.append((truth, crop(before, data["zone"]), crop(after, data["zone"])))
    return pairs


def count(pairs, reader) -> dict:
    out = {k: 0 for k in OUTCOMES}
    for truth, before, after in pairs:
        out[outcome(truth, reader(before, after))] += 1
    out["total"] = len(pairs)
    return out


def local_reader(change_threshold, fill_delta, edge_threshold):
    return lambda b, a: read_pillbox(b, a, 1, 7, DAYS, change_threshold, fill_delta, edge_threshold)


def evaluate_pills(data_dir: Path, rules: dict) -> dict:
    tune, test = load_pairs(data_dir / "tune"), load_pairs(data_dir / "test")
    current = (rules["cell_change_threshold"], rules["fill_delta"], rules["edge_threshold"])
    result = {"current_thresholds": current, "chosen_thresholds": current, "tune_pairs": len(tune), "test_pairs": len(test)}
    if tune:
        grid = product([8.0, 10.0, 14.0, 18.0, 24.0], [0.01, 0.02, 0.03, 0.05], [0.2, 0.3, 0.45])

        def cost(params):
            c = count(tune, local_reader(*params))
            distance = sum(abs(a - b) / b for a, b in zip(params, current))  # stay near the defaults on ties
            return (c["wrong"] + c["missed"], -c["correct"], distance)

        result["chosen_thresholds"] = min(grid, key=cost)
        result["tune_chosen"] = count(tune, local_reader(*result["chosen_thresholds"]))
    if test:
        reader = local_reader(*result["chosen_thresholds"])
        result["test_new"] = count(test, reader)
        result["test_previous"] = count(test, previous_method)
        result["test_detail"] = [
            {"step": truth["what"], "outcome": outcome(truth, reader(b, a)), "reading": reader(b, a),
             "previous_outcome": outcome(truth, previous_method(b, a))}
            for truth, b, a in test
        ]
        times = []
        for _, b, a in test * 10:
            t = time.perf_counter()
            reader(b, a)
            times.append((time.perf_counter() - t) * 1000)
        result["reading_ms_median"] = round(statistics.median(times), 2)
    return result


def evaluate_items(data_dir: Path, cfg: dict, sizes=(640, 480, 320)) -> dict:
    photos = []
    for split in ("tune", "test"):
        manifest = data_dir / split / "manifest.json"
        if manifest.exists():
            for n, truth in json.loads(manifest.read_text())["items"].items():
                photos.append((set(truth["present"]), cv2.imread(str(data_dir / split / f"item{int(n):02d}.png"))))
    if not photos:
        return {}
    from guardian.vision import Vision

    out = {"photos": len(photos), "min_conf": cfg["rules"]["objects"]["min_conf"], "sizes": {}}
    for size in sizes:
        vision = Vision({**cfg["vision"], "imgsz": size}, cfg["rules"]["objects"]["items"], True)
        vision.objects(photos[0][1], 0.25)  # warm-up
        per_item = {i: {"found": 0, "present": 0, "false_alarms": 0} for i in SCORED_ITEMS}
        for present, img in photos:
            seen = {o.name for o in vision.objects(img, out["min_conf"])}
            for item in SCORED_ITEMS:
                per_item[item]["present"] += item in present
                per_item[item]["found"] += item in present and item in seen
                per_item[item]["false_alarms"] += item not in present and item in seen
        out["sizes"][size] = {
            "found": sum(v["found"] for v in per_item.values()),
            "present": sum(v["present"] for v in per_item.values()),
            "false_alarms": sum(v["false_alarms"] for v in per_item.values()),
            "per_item": per_item,
        }
    return out


def main() -> int:
    cfg = load_config(ROOT / "config.demo.yaml")
    data_dir = ROOT / "eval_data"
    result = {"date": date.today().isoformat(), "pills": evaluate_pills(data_dir, cfg["rules"]["pills"]),
              "items": evaluate_items(data_dir, load_config(ROOT / "config.yaml"))}
    if not result["pills"]["tune_pairs"] and not result["pills"]["test_pairs"] and not result["items"]:
        print("No examples yet. Capture them with: python tools/collect_eval.py --set tune")
        return 1
    out = ROOT / "bench" / "results"
    out.mkdir(exist_ok=True)
    (out / "accuracy.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())

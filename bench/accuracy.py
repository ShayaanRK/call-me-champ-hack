"""Evaluate Guardian accuracy (hits, misses, false alarms) on labelled clips in bench/labels.csv."""
from __future__ import annotations

import csv
import importlib.util
import json
import sys
import tempfile
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path

import cv2

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
GUARDIAN_ROOT = REPO_ROOT if (REPO_ROOT / "guardian").is_dir() else REPO_ROOT / "versions" / "Hamid"
if str(GUARDIAN_ROOT) not in sys.path:
    sys.path.insert(0, str(GUARDIAN_ROOT))
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from guardian.alerts import AlertManager  # noqa: E402
from guardian.app import CameraUnit  # noqa: E402
from guardian.config import load_config  # noqa: E402
from guardian.monitors import REGISTRY  # noqa: E402
from guardian.store import Store  # noqa: E402

HAS_ULTRALYTICS = importlib.util.find_spec("ultralytics") is not None


class _DummyStream:
    def latest(self):
        return None, 0.0


class _FakeClock:
    def __init__(self, t: datetime):
        self.t = t
        self.shifted = True

    def now(self) -> datetime:
        return self.t


class _RecordingAlerts(AlertManager):
    def __init__(self, cfg, store, clock, data_dir, t0: datetime):
        super().__init__(cfg, store, clock, data_dir)
        self.t0 = t0
        self.fired: list[dict] = []

    def raise_alert(self, kind, severity, title, message, camera=None, frame=None, key=None, cooldown_s=None):
        t_s = (self.clock.now() - self.t0).total_seconds()
        self.fired.append({"kind": kind, "severity": severity, "title": title, "t_s": round(t_s, 2)})
        return True

    def notify(self, kind, title, message, camera=None, frame=None, severity="info"):
        t_s = (self.clock.now() - self.t0).total_seconds()
        self.fired.append({"kind": kind, "severity": severity, "title": title, "t_s": round(t_s, 2)})


def _canonical_event(kind: str) -> str:
    k = kind.lower()
    if k.startswith("fall"):
        return "fall"
    if k.startswith("stove"):
        return "stove"
    if "pill" in k or "dose" in k or "wrong_day" in k or "compartment" in k:
        return "pills"
    if "night" in k or "door" in k or "left_home" in k:
        return "night_exit"
    return k


def _run_clip(clip_path: Path, expected_event: str, cfg: dict, vision) -> list[dict]:
    cap = cv2.VideoCapture(str(clip_path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 10.0
    # Use 02:55 AM for night_exit clips so the night window is active
    base_dt = datetime(2026, 12, 5, 2, 55, 0) if expected_event == "night_exit" else datetime(2026, 12, 5, 14, 0, 0)
    clock = _FakeClock(base_dt)

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        store = Store(tmp_path / "acc.db")
        alerts = _RecordingAlerts(cfg, store, clock, tmp_path, base_dt)
        cam_cfg = dict(cfg["cameras"][0])
        unit = CameraUnit(cam_cfg, _DummyStream())
        app_stub = type("AppStub", (), {
            "cfg": cfg, "clock": clock, "store": store, "alerts": alerts,
            "vlm": type("V", (), {"available": False})(), "data_dir": tmp_path,
            "last_person_seen_any": lambda self: unit.last_person_seen,
        })()
        monitors = [REGISTRY[name](unit, app_stub) for name in cam_cfg["monitors"] if name != "objects"]

        idx = 0
        try:
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                clock.t = base_dt + timedelta(seconds=idx / fps)
                persons = vision.persons(frame, check_rotations=False) if vision else []
                if persons:
                    unit.last_person_seen = clock.t
                for m in monitors:
                    m.process(frame, persons, None, clock.t)
                idx += 1
        finally:
            cap.release()
    return alerts.fired


def main():
    labels_path = BENCH_DIR / "labels.csv"
    clips_dir = BENCH_DIR / "clips"
    raw_dir = BENCH_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    cfg = load_config(GUARDIAN_ROOT / "config.demo.yaml")
    # Shorten demo confirm timers? No, evaluate default config.demo.yaml honestly.
    vision = None
    if HAS_ULTRALYTICS:
        from guardian.vision import Vision
        vision = Vision(cfg["vision"], cfg["rules"]["objects"]["items"], False)

    rows = list(csv.DictReader(open(labels_path, encoding="utf-8")))
    per_type = defaultdict(lambda: {"clips": 0, "hits": 0, "misses": 0, "false_alarms": 0})
    clip_results = []

    for row in rows:
        cid = row["clip_id"]
        exp = row["expected_event"].strip()
        clip_path = clips_dir / f"{cid}.mp4"
        if not clip_path.exists():
            continue
        fired = _run_clip(clip_path, exp, cfg, vision)
        per_type[exp]["clips"] += 1

        if exp == "none":
            fa = len(fired)
            per_type[exp]["false_alarms"] += fa
            clip_results.append({"clip_id": cid, "expected": exp, "hits": 0, "misses": 0, "false_alarms": fa, "fired": fired})
            continue

        start_s = float(row["event_start_s"]) - 3.0
        end_s = float(row["event_end_s"]) + 3.0
        matched = [a for a in fired if _canonical_event(a["kind"]) == exp and start_s <= a["t_s"] <= end_s]
        unmatched = [a for a in fired if a not in matched]

        hit = 1 if matched else 0
        miss = 0 if matched else 1
        fa = len(unmatched)
        per_type[exp]["hits"] += hit
        per_type[exp]["misses"] += miss
        per_type[exp]["false_alarms"] += fa
        clip_results.append({"clip_id": cid, "expected": exp, "hits": hit, "misses": miss, "false_alarms": fa, "fired": fired})

    tot_hits = sum(v["hits"] for v in per_type.values())
    tot_misses = sum(v["misses"] for v in per_type.values())
    tot_fa = sum(v["false_alarms"] for v in per_type.values())
    prec = tot_hits / (tot_hits + tot_fa) if (tot_hits + tot_fa) > 0 else 0.0
    rec = tot_hits / (tot_hits + tot_misses) if (tot_hits + tot_misses) > 0 else 0.0

    summary = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "vision_backend": "yolo11n-pose" if vision is not None else "no_yolo (ultralytics not installed; pixel monitors only)",
        "real_clips": 0,
        "synthetic_clips": len(clip_results),
        "per_type": dict(per_type),
        "overall": {
            "clips": len(clip_results),
            "hits": tot_hits,
            "misses": tot_misses,
            "false_alarms": tot_fa,
            "precision": round(prec, 3),
            "recall": round(rec, 3),
        },
        "clips": clip_results,
    }
    out_path = raw_dir / "accuracy.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    print(json.dumps({"overall": summary["overall"], "per_type": summary["per_type"]}, indent=2))


if __name__ == "__main__":
    main()

"""Generate synthetic non-person test clips for Guardian benchmarking and accuracy evaluation."""
from __future__ import annotations

import csv
from pathlib import Path

import cv2
import numpy as np

W, H = 640, 360
FPS = 10


def _write_clip(path: Path, n_frames: int, draw_fn) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, float(FPS), (W, H))
    try:
        for i in range(n_frames):
            frame = np.full((H, W, 3), 35, dtype=np.uint8)
            draw_fn(frame, i, i / float(FPS))
            writer.write(frame)
    finally:
        writer.release()


def _draw_bg_grid(frame: np.ndarray) -> None:
    cv2.rectangle(frame, (20, 20), (W - 20, H - 20), (50, 55, 65), 2)


def make_bench_fixed(out_dir: Path) -> Path:
    """Fixed non-person synthetic clip for 1-stream vs 4-stream benchmarking."""
    path = out_dir / "bench_fixed.mp4"

    def draw(frame, i, t):
        _draw_bg_grid(frame)
        x = int(80 + (i * 12) % (W - 180))
        cv2.rectangle(frame, (x, 120), (x + 80, 220), (140, 170, 210), -1)
        cv2.putText(frame, f"t={t:.1f}s", (24, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 2)

    _write_clip(path, 60, draw)  # 6 seconds @ 10 fps
    return path


def make_rotation_clip(out_dir: Path) -> tuple[Path, list[tuple[float, float]]]:
    """Synthetic clip with known cv2.rotate segments, including a <1s pulse."""
    path = out_dir / "bench_rotation.mp4"
    # Ground truth rotation windows (start_s, end_s):
    # segment 1: 1.0 - 2.4s (1.4s), segment 2: 3.3 - 3.8s (0.5s pulse < 1s!), segment 3: 5.0 - 6.6s (1.6s)
    segments = [(1.0, 2.4), (3.3, 3.8), (5.0, 6.6)]

    def draw(frame, i, t):
        _draw_bg_grid(frame)
        # Draw non-person upright orientation bar near top-left so rotation changes pixel distribution
        cv2.rectangle(frame, (280, 40), (360, 260), (60, 190, 120), -1)
        cv2.circle(frame, (320, 40), 22, (80, 220, 250), -1)
        in_rot = any(s <= t < e for s, e in segments)
        if in_rot:
            rot = cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
            frame[:] = cv2.resize(rot, (W, H))

    _write_clip(path, 80, draw)  # 8 seconds @ 10 fps
    return path, segments


def make_accuracy_suite(out_dir: Path, labels_path: Path) -> list[dict]:
    """Generate 24 synthetic non-person clips across 5 categories (incl. 6 negative controls) + labels.csv."""
    rows: list[dict] = []

    # 1. Negative controls (6 clips -> none)
    for idx in range(1, 7):
        cid = f"neg_control_{idx:02d}"
        p = out_dir / f"{cid}.mp4"

        def draw_neg(frame, i, t, variant=idx):
            _draw_bg_grid(frame)
            if variant % 2 == 0:
                # Benign moving geometric shape (upright)
                x = 120 + (i * 4) % 300
                cv2.rectangle(frame, (x, 90), (x + 50, 260), (90, 130, 180), -1)

        _write_clip(p, 50, draw_neg)
        rows.append({"clip_id": cid, "expected_event": "none", "event_start_s": "", "event_end_s": ""})

    # 2. Fall scenarios (6 clips -> fall)
    for idx in range(1, 7):
        cid = f"synth_fall_{idx:02d}"
        p = out_dir / f"{cid}.mp4"

        def draw_fall(frame, i, t):
            _draw_bg_grid(frame)
            if t < 1.5:
                # Upright marker before 1.5s
                cv2.rectangle(frame, (295, 60), (345, 290), (200, 180, 90), -1)
            else:
                # Horizontal marker from 1.5s..8.0s
                cv2.rectangle(frame, (170, 250), (450, 310), (200, 180, 90), -1)

        _write_clip(p, 90, draw_fall)  # 9s @ 10fps
        rows.append({"clip_id": cid, "expected_event": "fall", "event_start_s": "1.5", "event_end_s": "8.5"})

    # 3. Stove left on (4 clips -> stove)
    # Stove zone in config.demo.yaml is bottom-right: [0.66, 0.55, 0.98, 0.98] -> x:422..627, y:198..352
    for idx in range(1, 5):
        cid = f"synth_stove_{idx:02d}"
        p = out_dir / f"{cid}.mp4"

        def draw_stove(frame, i, t):
            _draw_bg_grid(frame)
            if t >= 1.0:
                # Bright orange/red BGR=(20, 90, 255) patch inside stove zone
                cv2.rectangle(frame, (460, 230), (590, 320), (15, 85, 255), -1)

        _write_clip(p, 220, draw_stove)  # 22s @ 10fps (config.demo.yaml stove unattended ~18s)
        rows.append({"clip_id": cid, "expected_event": "stove", "event_start_s": "1.0", "event_end_s": "21.5"})

    # 4. Pills taken (4 clips -> pills)
    # Pillbox zone in config.demo.yaml is [0.35, 0.62, 0.65, 0.96] -> x:224..416, y:223..345
    for idx in range(1, 5):
        cid = f"synth_pills_{idx:02d}"
        p = out_dir / f"{cid}.mp4"

        def draw_pills(frame, i, t):
            _draw_bg_grid(frame)
            cv2.rectangle(frame, (235, 240), (405, 325), (170, 170, 175), -1)
            if 1.0 <= t < 2.2:
                # Simulated hand motion over pillbox
                cv2.rectangle(frame, (260, 250), (320, 310), (40, 200, 230), -1)
            elif t >= 2.2:
                # Emptied compartment patch (darkened permanently)
                cv2.rectangle(frame, (240, 245), (262, 320), (20, 20, 25), -1)

        _write_clip(p, 70, draw_pills)
        rows.append({"clip_id": cid, "expected_event": "pills", "event_start_s": "1.0", "event_end_s": "6.5"})

    # 5. Night exit (4 clips -> night_exit)
    # Door zone in config.demo.yaml is [0.0, 0.10, 0.34, 0.95] -> x:0..217, y:36..342
    for idx in range(1, 5):
        cid = f"synth_night_exit_{idx:02d}"
        p = out_dir / f"{cid}.mp4"

        def draw_door(frame, i, t):
            _draw_bg_grid(frame)
            if t >= 1.0:
                cv2.rectangle(frame, (60, 80), (140, 310), (190, 200, 210), -1)

        _write_clip(p, 70, draw_door)
        rows.append({"clip_id": cid, "expected_event": "night_exit", "event_start_s": "1.0", "event_end_s": "6.5"})

    labels_path.parent.mkdir(parents=True, exist_ok=True)
    with open(labels_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["clip_id", "expected_event", "event_start_s", "event_end_s"])
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main():
    bench_dir = Path(__file__).resolve().parent
    clips_dir = bench_dir / "clips"
    make_bench_fixed(clips_dir)
    make_rotation_clip(clips_dir)
    rows = make_accuracy_suite(clips_dir, bench_dir / "labels.csv")
    print(f"Generated bench_fixed.mp4, bench_rotation.mp4, and {len(rows)} synthetic accuracy clips in {clips_dir}")


if __name__ == "__main__":
    main()

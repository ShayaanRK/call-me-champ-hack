"""Speed and memory of Guardian on this computer, CPU only, previous settings against new ones.

    python bench/speed.py            # about 12 minutes; close other programs first

Each measurement runs in a fresh process. The workload is the real app (cameras, rules, detector,
alerts; no dashboard) reading three looped video files in which something moves 20% of the time.
The video is generated, so detection quality is NOT measured here (see evaluate.py).
Writes bench/results/speed.json.
"""
from __future__ import annotations

import argparse
import json
import platform
import statistics
import subprocess
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

T0 = time.perf_counter()
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

# "previous": detector input 640, run every 2 s on every camera, item names prepared at each start
CONFIGS = {
    "previous (640, no gate)": {"imgsz": 640, "gate": False, "cache": False},
    "640 + motion gate": {"imgsz": 640, "gate": True, "cache": True},
    "480 + motion gate": {"imgsz": 480, "gate": True, "cache": True},
    "320 + motion gate": {"imgsz": 320, "gate": True, "cache": True},
}


def cpu_name() -> str:
    try:
        import winreg

        key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
        return winreg.QueryValueEx(key, "ProcessorNameString")[0].strip()
    except (ImportError, OSError):
        return platform.processor()


def peak_mb() -> float:
    import psutil

    info = psutil.Process().memory_info()
    return round(getattr(info, "peak_wset", info.rss) / 1024 ** 2)


def build_config(spec: dict, video: str, data_dir: str, cameras: int) -> dict:
    from guardian.config import load_config

    cfg = load_config(ROOT / "config.demo.yaml")
    cfg["data_dir"] = data_dir
    cfg["vision"].update(imgsz=spec["imgsz"], cache_vocabulary=spec["cache"])
    cfg["rules"]["objects"]["motion_gate"] = spec["gate"]
    base = cfg["cameras"][0]
    cfg["cameras"] = [{**base, "id": f"cam{i}", "name": f"Camera {i}", "source": video,
                       "monitors": ["pills", "objects"] if i == 0 else ["objects"]} for i in range(cameras)]
    return cfg


def worker(args) -> None:
    spec = CONFIGS[args.worker]
    from guardian.app import App
    from guardian.clock import Clock

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as data_dir:
        app = App(build_config(spec, args.video, data_dir, args.cameras), Clock())
        startup = time.perf_counter() - T0
        import cv2

        frame = cv2.VideoCapture(args.video).read()[1]
        times = []
        for _ in range(31):
            t = time.perf_counter()
            app.vision.objects(frame, 0.25)
            times.append((time.perf_counter() - t) * 1000)
        times = sorted(times[1:])  # the first call warms the model up

        runs = 0
        detect = app.vision.objects

        def counted(*a, **k):
            nonlocal runs
            runs += 1
            return detect(*a, **k)

        app.vision.objects = counted
        app.start()
        time.sleep(5)
        runs = 0
        cpu0, wall0 = time.process_time(), time.perf_counter()
        time.sleep(args.seconds)
        cpu, wall = time.process_time() - cpu0, time.perf_counter() - wall0
        app.stop()
        import torch

        print("RESULT " + json.dumps({
            "startup_s": round(startup, 1),
            "detect_ms_median": round(statistics.median(times)),
            "detect_ms_p95": round(times[int(len(times) * 0.95) - 1]),
            "detector_runs_per_min": round(runs * 60 / wall, 1),
            "cpu_cores_busy": round(cpu / wall, 2),
            "peak_ram_mb": peak_mb(),
            "torch_threads": torch.get_num_threads(),
        }))


def make_video(path: str, seconds: int = 60, fps: int = 5) -> None:
    import cv2
    import numpy as np
    import ultralytics

    scene = cv2.resize(cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg")), (960, 540))
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), fps, (960, 540))
    for i in range(seconds * fps):
        frame = scene.copy()
        t = i / fps
        if t % 30 < 6:  # 6 s of movement in every 30 s
            x = int(100 + 600 * (t % 30) / 6)
            cv2.rectangle(frame, (x, 150), (x + 90, 330), (40, 40, 40), -1)
        out.write(np.ascontiguousarray(frame))
    out.release()


def run_worker(name: str, video: str, seconds: int, cameras: int) -> dict:
    cmd = [sys.executable, str(Path(__file__)), "--worker", name, "--video", video,
           "--seconds", str(seconds), "--cameras", str(cameras)]
    proc = subprocess.run(cmd, capture_output=True, text=True, cwd=ROOT, timeout=seconds + 600)
    for line in proc.stdout.splitlines():
        if line.startswith("RESULT "):
            return json.loads(line[7:])
    raise RuntimeError(f"{name} failed:\n{proc.stdout[-2000:]}\n{proc.stderr[-4000:]}")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seconds", type=int, default=120)
    ap.add_argument("--cameras", type=int, default=3)
    ap.add_argument("--worker")
    ap.add_argument("--video")
    args = ap.parse_args()
    if args.worker:
        worker(args)
        return 0

    import psutil
    import torch
    import ultralytics

    result = {
        "date": date.today().isoformat(),
        "device": {"cpu": cpu_name(), "physical_cores": psutil.cpu_count(logical=False),
                   "ram_gb": round(psutil.virtual_memory().total / 1024 ** 3, 1), "os": platform.platform(),
                   "gpu_used": False, "python": platform.python_version(), "torch": torch.__version__,
                   "ultralytics": ultralytics.__version__},
        "workload": {"cameras": args.cameras, "seconds": args.seconds, "frame": "960x540",
                     "detect_every_s": 2, "movement_share": 0.2, "video": "generated"},
        "configs": {},
    }
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        video = str(Path(tmp) / "workload.mp4")
        make_video(video)
        run_worker("640 + motion gate", video, 5, 1)  # prepares and saves the detector once
        for name in CONFIGS:
            print("measuring:", name, flush=True)
            result["configs"][name] = run_worker(name, video, args.seconds, args.cameras)
            print("  ", result["configs"][name], flush=True)
    out = ROOT / "bench" / "results"
    out.mkdir(exist_ok=True)
    (out / "speed.json").write_text(json.dumps(result, indent=2))
    print("Saved", out / "speed.json")
    return 0


if __name__ == "__main__":
    sys.exit(main())

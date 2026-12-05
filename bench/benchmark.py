"""Benchmark Guardian throughput (1 vs 4 streams), rotation check interval, memory, and AI token usage."""
from __future__ import annotations

import importlib.util
import json
import os
import platform
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import psutil
import yaml

BENCH_DIR = Path(__file__).resolve().parent
REPO_ROOT = BENCH_DIR.parent
GUARDIAN_ROOT = REPO_ROOT if (REPO_ROOT / "guardian").is_dir() else REPO_ROOT / "versions" / "Hamid"
if str(GUARDIAN_ROOT) not in sys.path:
    sys.path.insert(0, str(GUARDIAN_ROOT))
if str(BENCH_DIR) not in sys.path:
    sys.path.insert(0, str(BENCH_DIR))

from guardian.clock import Clock  # noqa: E402
from guardian.config import load_config  # noqa: E402
from guardian.monitors import REGISTRY  # noqa: E402
from guardian.store import Store  # noqa: E402
from guardian.alerts import AlertManager  # noqa: E402
from guardian.vlm import VLM  # noqa: E402
from make_synthetic_clips import make_bench_fixed, make_rotation_clip  # noqa: E402

HAS_ULTRALYTICS = importlib.util.find_spec("ultralytics") is not None


class AICallCounter:
    """Wrap VLM._ask / Anthropic client to record observed API calls and token usage."""

    def __init__(self):
        self.calls = 0
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.credentials_available = False

    def wrap_vlm(self, vlm: VLM) -> None:
        self.credentials_available = bool(vlm.available)
        if not vlm.available or vlm.client is None:
            return
        orig_create = vlm.client.beta.messages.create

        def tracked_create(*args, **kwargs):
            resp = orig_create(*args, **kwargs)
            self.calls += 1
            usage = getattr(resp, "usage", None)
            if usage is not None:
                self.prompt_tokens += int(getattr(usage, "input_tokens", 0) or 0)
                self.completion_tokens += int(getattr(usage, "output_tokens", 0) or 0)
            return resp

        vlm.client.beta.messages.create = tracked_create


def _pkg_ver(name: str) -> str:
    if importlib.util.find_spec(name) is None:
        return "not installed"
    try:
        mod = __import__(name)
        return str(getattr(mod, "__version__", "installed"))
    except Exception:
        return "installed"


def record_device() -> dict:
    gpu_name = "No NVIDIA GPU detected"
    gpu_vram_mib: str | int = "not measured"
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            text=True,
            timeout=3,
            stderr=subprocess.DEVNULL,
        ).strip()
        if out:
            parts = [p.strip() for p in out.splitlines()[0].split(",")]
            gpu_name = parts[0]
            gpu_vram_mib = int(parts[1]) if len(parts) > 1 and parts[1].isdigit() else parts[1]
    except Exception:
        pass

    model_name = platform.node() or "unknown"
    if platform.system() == "Windows":
        try:
            out = subprocess.check_output(
                ["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_ComputerSystem).Model"],
                text=True,
                timeout=3,
                stderr=subprocess.DEVNULL,
            ).strip()
            if out:
                model_name = f"{platform.node()} ({out})"
        except Exception:
            pass

    return {
        "machine_model": model_name,
        "processor": platform.processor() or platform.machine(),
        "cpu_cores_physical": psutil.cpu_count(logical=False),
        "cpu_cores_logical": psutil.cpu_count(logical=True),
        "ram_total_gb": round(psutil.virtual_memory().total / (1024**3), 2),
        "gpu_name": gpu_name,
        "gpu_vram_mib": gpu_vram_mib,
        "os": platform.platform(),
        "python": sys.version.split()[0],
        "libraries": {
            "numpy": _pkg_ver("numpy"),
            "cv2": _pkg_ver("cv2"),
            "psutil": _pkg_ver("psutil"),
            "yaml": _pkg_ver("yaml"),
            "anthropic": _pkg_ver("anthropic"),
            "ultralytics": _pkg_ver("ultralytics"),
        },
        "price": "Price: <fill in, with source and date>",
    }


def _load_frames(clip_path: Path) -> list[np.ndarray]:
    cap = cv2.VideoCapture(str(clip_path))
    frames = []
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                break
            frames.append(f)
    finally:
        cap.release()
    return frames


class _GpuSampler:
    def __init__(self):
        self.peak_mib: int | None = None
        self._stop = threading.Event()
        self._th = threading.Thread(target=self._run, daemon=True)

    def start(self):
        self._th.start()

    def stop(self) -> int | str:
        self._stop.set()
        self._th.join(timeout=2)
        return self.peak_mib if self.peak_mib is not None else "not measured (no NVIDIA GPU)"

    def _run(self):
        while not self._stop.is_set():
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=2,
                    stderr=subprocess.DEVNULL,
                ).strip()
                vals = [int(x.strip()) for x in out.splitlines() if x.strip().isdigit()]
                if vals:
                    cur = max(vals)
                    self.peak_mib = cur if self.peak_mib is None else max(self.peak_mib, cur)
            except Exception:
                return
            self._stop.wait(0.2)


class _StubVision:
    """Used only when ultralytics is absent so the rest of Guardian's pipeline can still be measured."""

    object_backend = "none (ultralytics not installed)"

    def persons(self, frame: np.ndarray, check_rotations: bool = False):
        if check_rotations:
            for code in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
                _ = cv2.rotate(frame, code)
        return []

    def objects(self, frame: np.ndarray, min_conf: float):
        return []


def _make_vision(cfg: dict):
    if HAS_ULTRALYTICS:
        from guardian.vision import Vision
        return Vision(cfg["vision"], cfg["rules"]["objects"]["items"], True), "full_yolo"
    return _StubVision(), "cpu_rules_without_yolo (ultralytics not installed)"


class _DummyStream:
    def latest(self):
        return None, time.time()


def _run_stream_worker(frames: list[np.ndarray], vision, cfg: dict, warmup: int, out_latencies: list[float]):
    from guardian.app import CameraUnit
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
        tmp_path = Path(tmp)
        store = Store(tmp_path / "bench.db")
        clock = Clock()
        alerts = AlertManager(cfg, store, clock, tmp_path)
        cam_cfg = dict(cfg["cameras"][0])
        unit = CameraUnit(cam_cfg, _DummyStream())
        app_stub = type("AppStub", (), {
            "cfg": cfg, "clock": clock, "store": store, "alerts": alerts,
            "vlm": type("V", (), {"available": False})(), "data_dir": tmp_path,
            "last_person_seen_any": lambda self: None,
        })()
        monitors = [REGISTRY[name](unit, app_stub) for name in cam_cfg["monitors"]]
        rot_s = float(cfg["vision"]["rotation_check_seconds"])
        obj_s = float(cfg["rules"]["objects"]["interval_seconds"])
        obj_conf = float(cfg["rules"]["objects"]["min_conf"])

        for idx, frame in enumerate(frames):
            t0 = time.perf_counter()
            now = clock.now()
            rotate = any(m.kind == "fall" for m in monitors) and (time.monotonic() - unit.last_rotation_run >= rot_s)
            if rotate:
                unit.last_rotation_run = time.monotonic()
            persons = vision.persons(frame, check_rotations=rotate)
            objects = None
            if any(m.needs_objects for m in monitors) and (time.monotonic() - unit.last_objects_run >= obj_s):
                unit.last_objects_run = time.monotonic()
                objects = vision.objects(frame, obj_conf)
            for m in monitors:
                m.process(frame, persons, objects, now)
            _ = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            dt_ms = (time.perf_counter() - t0) * 1000.0
            if idx >= warmup:
                out_latencies.append(dt_ms)


def bench_streams(frames: list[np.ndarray], cfg: dict, n_streams: int, reps: int = 3, warmup: int = 5) -> dict:
    vision, backend_mode = _make_vision(cfg)
    proc = psutil.Process(os.getpid())
    runs = []
    for _ in range(reps):
        gpu_sampler = _GpuSampler()
        gpu_sampler.start()
        peak_rss = proc.memory_info().rss
        buckets: list[list[float]] = [[] for _ in range(n_streams)]
        threads = [
            threading.Thread(target=_run_stream_worker, args=(frames, vision, cfg, warmup, buckets[i]))
            for i in range(n_streams)
        ]
        t_wall0 = time.perf_counter()
        for th in threads:
            th.start()
        while any(th.is_alive() for th in threads):
            peak_rss = max(peak_rss, proc.memory_info().rss)
            time.sleep(0.02)
        for th in threads:
            th.join()
        wall_s = time.perf_counter() - t_wall0
        peak_rss = max(peak_rss, proc.memory_info().rss)
        peak_gpu = gpu_sampler.stop()

        all_lats = [x for b in buckets for x in b]
        measured_frames = len(all_lats)
        agg_fps = measured_frames / wall_s if wall_s > 0 else 0.0
        per_stream_fps = agg_fps / n_streams
        runs.append({
            "p50_ms": round(float(np.percentile(all_lats, 50)), 3) if all_lats else 0.0,
            "p95_ms": round(float(np.percentile(all_lats, 95)), 3) if all_lats else 0.0,
            "per_stream_fps": round(per_stream_fps, 2),
            "aggregate_fps": round(agg_fps, 2),
            "peak_rss_mb": round(peak_rss / (1024**2), 2),
            "peak_gpu_mib": peak_gpu,
            "frames_measured": measured_frames,
        })
    # Pick median run by p50_ms
    runs_sorted = sorted(runs, key=lambda r: r["p50_ms"])
    med = runs_sorted[len(runs_sorted) // 2]
    med["backend_mode"] = backend_mode
    med["reps"] = reps
    med["warmup_frames_excluded"] = warmup
    return med


def _eval_rotation_mode(frames: list[np.ndarray], segments: list[tuple[float, float]], fps: float, interval_s: float, vision) -> dict:
    lats = []
    check_calls = 0
    last_rot_t = -999.0
    checked_timestamps = []

    for idx, frame in enumerate(frames):
        t = idx / fps
        do_rot = (interval_s <= 0.0) or ((t - last_rot_t) >= interval_s)
        t0 = time.perf_counter()
        if do_rot:
            last_rot_t = t
            check_calls += 1
            checked_timestamps.append(t)
        _ = vision.persons(frame, check_rotations=do_rot)
        lats.append((time.perf_counter() - t0) * 1000.0)

    delays = []
    never_detected = 0
    detected_late = 0
    for start_s, end_s in segments:
        hits = [ct for ct in checked_timestamps if start_s <= ct < end_s]
        if not hits:
            never_detected += 1
        else:
            delay = hits[0] - start_s
            delays.append(delay)
            if delay > 0.05:
                detected_late += 1

    mean_fps = 1000.0 / float(np.mean(lats)) if lats else 0.0
    return {
        "rotation_check_seconds": interval_s,
        "frames": len(frames),
        "check_calls": check_calls,
        "p50_ms": round(float(np.percentile(lats, 50)), 3),
        "p95_ms": round(float(np.percentile(lats, 95)), 3),
        "fps": round(mean_fps, 2),
        "segments_total": len(segments),
        "rotation_changes_detected": len(segments) - never_detected,
        "detected_late": detected_late,
        "median_delay_s": round(float(statistics.median(delays)), 3) if delays else None,
        "max_delay_s": round(float(max(delays)), 3) if delays else None,
        "never_detected": never_detected,
    }


def bench_rotation(cfg: dict) -> dict:
    clips_dir = BENCH_DIR / "clips"
    rot_path, segments = make_rotation_clip(clips_dir)
    frames = _load_frames(rot_path)
    vision, backend_mode = _make_vision(cfg)
    every_frame = _eval_rotation_mode(frames, segments, 10.0, 0.0, vision)
    once_per_sec = _eval_rotation_mode(frames, segments, 10.0, 1.0, vision)
    return {
        "backend_mode": backend_mode,
        "segments": segments,
        "every_frame": every_frame,
        "once_per_second": once_per_sec,
        "saved_check_calls": every_frame["check_calls"] - once_per_sec["check_calls"],
        "saved_p50_ms": round(every_frame["p50_ms"] - once_per_sec["p50_ms"], 3),
    }


def bench_ai_tokens(cfg: dict) -> dict:
    vlm = VLM(cfg["vlm"])
    counter = AICallCounter()
    # Wait briefly for startup credential check
    time.sleep(0.5)
    counter.wrap_vlm(vlm)
    if not os.environ.get("ANTHROPIC_API_KEY") and not vlm.available:
        return {
            "status": "not measured (missing ANTHROPIC_API_KEY / Claude credentials)",
            "calls": "not measured",
            "prompt_tokens": "not measured",
            "completion_tokens": "not measured",
        }
    return {
        "status": "observed" if counter.calls > 0 else "not measured (no VLM check triggered during synthetic run)",
        "calls": counter.calls if counter.calls > 0 else "not measured",
        "prompt_tokens": counter.prompt_tokens if counter.calls > 0 else "not measured",
        "completion_tokens": counter.completion_tokens if counter.calls > 0 else "not measured",
    }


def main():
    raw_dir = BENCH_DIR / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    clips_dir = BENCH_DIR / "clips"
    fixed_clip = clips_dir / "bench_fixed.mp4"
    if not fixed_clip.exists():
        make_bench_fixed(clips_dir)

    cfg_path = GUARDIAN_ROOT / "config.demo.yaml"
    cfg = load_config(cfg_path)
    frames = _load_frames(fixed_clip)

    device = record_device()
    stream_1 = bench_streams(frames, cfg, n_streams=1, reps=3, warmup=5)
    stream_4 = bench_streams(frames, cfg, n_streams=4, reps=3, warmup=5)
    rotation = bench_rotation(cfg)
    ai_tokens = bench_ai_tokens(cfg)

    out = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "guardian_root": str(GUARDIAN_ROOT),
        "device": device,
        "streams": {"1_stream": stream_1, "4_streams": stream_4},
        "rotation_comparison": rotation,
        "ai_tokens": ai_tokens,
    }
    out_path = raw_dir / "benchmark.json"
    out_path.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"Wrote {out_path}")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()

# Guardian Benchmark & Accuracy Results

All measurements below were produced by running the scripts in `bench/` against Hamid's Guardian codebase (`versions/Hamid`).

> **Environment note:** `ultralytics` and `ANTHROPIC_API_KEY` / Claude credentials were not present in this local Python 3.14 environment, and no NVIDIA GPU is attached. Results below strictly separate **observed** measurements from **not measured** items—nothing is estimated or fabricated.

---

## 1. Test Device (`bench/raw/benchmark.json`)

| Field | Observed Value | Status |
|---|---|---|
| Machine / Model | `DESKTOP-SCABP5P` | observed |
| Processor | `Intel64 Family 6 Model 154 Stepping 4, GenuineIntel` (10 physical / 12 logical cores) | observed |
| Total RAM | `31.69 GB` | observed |
| GPU & VRAM | `No NVIDIA GPU detected` (`not measured`) | not measured |
| OS | `Windows-11-10.0.26300-SP0` | observed |
| Python | `3.14.7` | observed |
| Libraries | `numpy 2.5.2`, `cv2 5.1.0`, `psutil 7.2.2`, `yaml 6.0.3`, `anthropic 2.6.0`, `ultralytics not installed` | observed |
| Price | `Price: <fill in, with source and date>` | not measured |

---

## 2. 1-Stream vs 4-Stream Performance (`bench/raw/benchmark.json`)

Measured over 3 runs (median run reported, first 5 warm-up frames excluded) on `bench/clips/bench_fixed.mp4` (`640x360`, 60 frames @ 10 fps).
- **Backend mode:** `cpu_rules_without_yolo (ultralytics not installed)` — measures Guardian's frame loop, OpenCV rotation/JPEG encode, and rule monitors without YOLO weights.
- **GPU Peak Memory:** Whole-card GPU memory is `not measured (no NVIDIA GPU)`.

| Streams | p50 (ms/frame) | p95 (ms/frame) | Per-stream FPS | Aggregate FPS | Peak RSS (MB) | Peak GPU (MiB) | Status |
|---|---|---|---|---|---|---|---|
| 1 stream | `0.925` | `1.12` | `670.35` | `670.35` | `172.16` | `not measured` | observed (without YOLO) |
| 4 streams (threads) | `1.75` | `2.344` | `333.33` | `1333.34` | `175.22` | `not measured` | observed (without YOLO) |

---

## 3. Rotated-Image Check: Every Frame vs Once Per Second (`bench/raw/benchmark.json`)

Guardian's rotated-image check lives in `guardian/vision.py:Vision.persons()` and is gated in `guardian/app.py:App._process()` via `cfg["vision"]["rotation_check_seconds"]`.
Evaluated on `bench/clips/bench_rotation.mp4` (80 frames @ 10 fps = 8.0 s) containing **3 ground-truth `cv2.rotate` segments**: `[1.0–2.4s]`, `[3.3–3.8s]` (0.5 s pulse < 1 s), and `[5.0–6.6s]`.

| Mode (`rotation_check_seconds`) | Check Calls | p50 (ms) | p95 (ms) | Mean FPS | Segments Detected | Detected Late | Median / Max Delay (s) | Never Detected | Status |
|---|---|---|---|---|---|---|---|---|---|
| Every frame (`0.0`) | `80` | `0.272` | `0.387` | `3414.8` | `3 / 3` | `0` | `0.0 / 0.0` | `0` | observed (without YOLO) |
| Once per second (`1.0`) | `8` | `0.0` | `0.268` | `35620.45` | `2 / 3` | `0` | `0.0 / 0.0` | `1` | observed (without YOLO) |

- **Saved (once/sec vs every frame):** `72` rotation check calls saved (90% reduction across 80 frames) and `0.272 ms` p50 frame latency saved on CPU-only transforms (AI calls/tokens unchanged: `not measured`).
- **Missed:** The 0.5 s rotation pulse (`3.3–3.8s`) fell between 1.0 s polls and was **never detected** (`1 / 3` missed).

---

## 4. AI Calls and Tokens (`bench/raw/benchmark.json`)

| Metric | Value | Status |
|---|---|---|
| Total VLM Calls | `not measured` | not measured (missing `ANTHROPIC_API_KEY` / Claude credentials) |
| Prompt Tokens | `not measured` | not measured |
| Completion Tokens | `not measured` | not measured |

---

## 5. Accuracy on 24 Synthetic Clips (`bench/raw/accuracy.json`)

- **Dataset composition:** `0` real clips, `24` synthetic non-person clips (`bench/labels.csv`), matching window `+/- 3.0 s`.
- **Vision backend:** `no_yolo (ultralytics not installed; pixel monitors only)`. Consequently, pixel-based monitors (`stove`, `pills`) ran end-to-end, while person-dependent monitors (`fall`, `night_exit`) had zero pose detections and recorded `0` hits.

| Event Type | Clips | Hits | Misses | False Alarms | Status |
|---|---|---|---|---|---|
| `none` (negative controls) | `6` | `0` | `0` | `0` | observed |
| `fall` | `6` | `0` | `6` | `0` | observed (no YOLO installed) |
| `stove` | `4` | `4` | `0` | `0` | observed |
| `pills` | `4` | `4` | `0` | `0` | observed |
| `night_exit` | `4` | `0` | `4` | `0` | observed (no YOLO installed) |
| **Overall** | **24** | **8** | **10** | **0** | observed |

- **Raw counts:** `8` hits, `10` misses, `0` false alarms across `24` clips (Precision: `8/8` (`1.0`), Recall: `8/18` (`0.444`) — treat percentages as rough indicators given `n=24` synthetic clips).

---

## 6. Known Limits

- **Synthetic vs. real clips:** All `24` clips are synthetic OpenCV non-person clips; real people clips (for `fall` and `night_exit`) are missing and excluded from git for privacy.
- **YOLO & VLM not installed/authenticated here:** Installing `ultralytics` and setting `ANTHROPIC_API_KEY` (or running in Colab / team `.venv`) is required to measure real YOLO latency, GPU VRAM, and Claude token counts.
- **Single device:** Measured on one Windows 11 laptop CPU only.

---

## 7. Reproduce

```bash
bash bench/run_all.sh
```

Or run each step individually:

```bash
python bench/make_synthetic_clips.py
python bench/benchmark.py
python bench/accuracy.py
```

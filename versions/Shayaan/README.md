# Lanterna

**Privacy-first camera assistant for elderly people (70–80) with Alzheimer's or dementia.**
Camera frames are processed in memory and **never stored**; only a text event log (`events.jsonl`) is kept.

> **Important:** `MED_TAKEN` means the medication label was shown and verified against `med_schedule.json`, **not** that the pill was physically swallowed.

---

## Colab Run Order (`lanterna_colab.py`)

Copy-paste cells `# %% [Cell 1]` through `# %% [Cell 9]` into a **Google Colab T4 GPU (16 GB)** notebook in order:

1. **Cell 1 — Installs:** Installs `vllm>=0.11.0`, `ultralytics`, `gradio`, `openai`, `opencv-python-headless`, `gTTS` via `subprocess`.
   - *If `torch`/`torchvision` version mismatch occurs:* restart the Colab session (`Runtime → Restart session`) and skip Cell 1.
2. **Cell 2 — Config & Schedule:** Defines `CFG`, writes `med_schedule.json` (Rosa: Metformin 500 mg / Glucophage, Amlodipine 5 mg / Norvasc), and loads it.
3. **Cell 3 — Start vLLM Server:** Launches `Qwen/Qwen3-VL-4B-Instruct` (`--served-model-name lanterna-vlm`, `--dtype half`, `--max-model-len 4096`, `--gpu-memory-utilization 0.80`) and polls `/v1/models` (up to 20 min for the ~9 GB first weight download).
4. **Cell 4 — Event Log & Helpers:** `log_event()`, base64 JPEG resizing, Laplacian blur check.
5. **Cell 5 — Medication Guard:** `verify_med()` with blur gate, strict JSON VLM parsing, `difflib` matching, strength check, double-dose cooldown, and nurse alert after consecutive failures.
6. **Cell 6 — Safety Monitor & Selftest:** Pose rule engine (`FALL`, `PROLONGED_HORIZONTAL`, `HELP_GESTURE`, `UNCERTAIN`) and `selftest()` run on import.
7. **Cell 7 — Pose & Video Pipeline:** `yolov8n-pose.pt` (`imgsz=480`, `conf=0.4`) clip processor (`run_video()`) with `ffmpeg` H.264 re-encode.
8. **Cell 8 — Efficiency Benchmark:** `sweep()` resolution trade-off + `nvidia-smi` peak GPU memory sampler + `always_on_vs_event_driven()`.
9. **Cell 9 — Gradio UI:** 3-tab Blocks interface launched with `share=True`.

Optional synthetic dataset for testing the benchmark sweep without real pill photos:
```bash
python make_samples.py
```
*Note: Synthetic labels in `make_samples.py` are a stand-in; replace them with real pill-bottle photos before quoting accuracy.*

---

## Key Config Knobs (`CFG`)

| Key | Default | Purpose |
|---|---|---|
| `ATTN_BACKEND` | `None` | Set `"TRITON_ATTN"` or `"XFORMERS"` if T4 hits attention-backend errors |
| `IMG_LONG_SIDE` | `640` | Max resized image dimension before base64 encoding |
| `MAX_PIXELS` | `524288` | Server-side `--mm-processor-kwargs` image pixel cap |
| `SHARP_MIN` | `30.0` | Laplacian variance blur threshold (skips VLM call below this) |
| `CONF_MIN` | `0.60` | Minimum VLM legibility confidence |
| `NAME_MATCH_MIN` | `0.80` | `SequenceMatcher` fuzzy match ratio |
| `MAX_FAILS` | `2` | Consecutive unreadable attempts before `LABEL_UNREADABLE` nurse alert |
| `COOLDOWN_S` | `90` | Demo double-dose cooldown in seconds (`None` uses schedule `cooldown_min`) |
| `FALL_HOLD_S` | `3.0` | Seconds horizontal without drop for `PROLONGED_HORIZONTAL` |
| `DROP_FRAC` | `0.35` | Rapid hip drop fraction threshold |
| `HELP_HOLD_S` | `1.0` | Hold duration for `HELP_GESTURE` |

---

## Observed vs. Expected Results

| Check / Metric | Status | Result |
|---|---|---|
| `python -m py_compile` (`lanterna_colab.py`, `make_samples.py`) | **Observed (this session)** | Passes cleanly |
| `SafetyMonitor.selftest()` (6 synthetic pose scenarios) | **Observed (this session)** | All 6 assertions pass |
| `verify_med()` 9-case fake-VLM test suite | **Observed (this session)** | All 9 cases pass |
| Real Qwen3-VL-4B sweep (`p50`/`p95` ms, tokens, peak MiB) | **Not run (needs Colab T4 GPU)** | Run Cell 8 on Colab T4 to measure |
| `yolov8n-pose.pt` real clip FPS & `run_video()` | **Not run (needs Colab/OpenCV env)** | Run Cell 7 on Colab T4 to measure |
| 8 GB edge board deployment (e.g. Jetson Orin Nano) | **Expected (not observed)** | T4 is a proxy; a 4-bit quantized build is needed for 8 GB edge boards |

---

## Known Limits & Likely First Failures

- **Limits:** Lying in bed looks like a `FALL` / `PROLONGED_HORIZONTAL` candidate until bed/floor zone exclusion is added; `SHARP_MIN` needs calibration on real camera photos; optional `gTTS` audio ("Speak aloud", default OFF) is the only cloud call; T4 numbers are a proxy for an 8 GB edge device.
- **Likely First Failures:**
  1. `torch`/`torchvision` mismatch after `pip install`: restart the Colab runtime and skip Cell 1.
  2. T4 attention-backend error in vLLM: set `CFG["ATTN_BACKEND"] = "TRITON_ATTN"` (or `"XFORMERS"`).
  3. Slow first startup: initial `Qwen/Qwen3-VL-4B-Instruct` download is ~9 GB and can take several minutes.

---

## Why Lanterna (vs. Today's Alternatives)

- **vs. Plastic pill-box alarms:** Pill-boxes beep on a schedule but never verify which bottle you picked up or stop you from opening the wrong strength twice.
- **vs. Phone reminders:** Patients with dementia ignore or dismiss phone notifications; Lanterna gives calm, large-text verification only when a label is physically shown.
- **vs. Wearable fall pendants:** Patients often forget to wear or charge pendants; Lanterna monitors posture passively with zero wearables.
- **vs. Smartwatches:** Smartwatches require charging, tight wrist fit, and expensive subscriptions; Lanterna uses an ordinary camera with zero stored video.
- **vs. Always-on cloud cameras:** Streaming 24/7 video burns bandwidth, money, and privacy; Lanterna processes frames in memory, keeps pose local, and triggers the VLM only on button clicks.

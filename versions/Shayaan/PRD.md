# LANTERNA — Build Brief (single-prompt PRD)

You are a senior ML/CV engineer. Build the complete prototype described below in ONE pass: write all files, run every check you can run in your environment, fix what fails, and report honestly what you could not run. The builder is one person on a deadline, so favor the simplest thing that works over cleverness. Do not ask questions; where this brief is silent, choose the simplest option and note it in the README.

If a file named `lanterna_colab.py` is attached, treat it as a reference implementation: keep what works, fix what does not, and make it match this brief. If it is not attached, implement from this brief.

## 1. Product
**Lanterna** is a privacy-first camera assistant for elderly people (70-80) with Alzheimer's or dementia. Frames are processed in memory and never stored; only a text event log is kept. Three features:

1. **Medication verification and double-dose guard.** Patient holds a pill bottle or box to the webcam or uploads a photo. A vision-language model reads the label; the result is matched to `med_schedule.json`. First time: calm, large-text confirmation and a log entry `MED_TAKEN`. Second time inside the cooldown: gentle warning, no new TAKEN entry, log entry `DOUBLE_DOSE_BLOCKED`.
2. **Fall and help detection.** Pose estimation detects (a) a fall (rapid drop then horizontal torso) or prolonged horizontal posture, and (b) a help gesture (both wrists above shoulders, or a waving wrist).
3. **Caregiver alert and explainability log.** An annotated frame (pose skeleton, status banner) plus a timestamped log that states WHY each event fired, with the numeric evidence.

"TAKEN" means the label was shown and verified, not that the pill was swallowed. State this on the UI footer and in the README.

## 2. Judging rubric (design for it; total 90)
- **Efficiency (30):** prove it is lean. Measure latency (p50/p95), peak GPU memory, tokens, and cost against a baseline; explain optimizations and the quality trade-off.
- **Technical quality (20):** right model for each job, mostly on-device; one walked-through edge case showing uncertainty detection and recovery.
- **Presentation (20):** one concrete user story end to end; honest split between observed and expected results.
- **Novelty and impact (20):** direct comparison with what people use today (pill-box alarms, phone reminders, wearable fall pendants and smartwatches).

## 3. Environment and hard constraints
- Target runtime: Google Colab, T4 GPU (16 GB, no bf16). Deliver one file `lanterna_colab.py` made of copy-pasteable cells, each starting with `# %% [Cell N] <title>`. Server setup cells are separate from logic and UI cells. The file must pass `python -m py_compile`.
- No `cv2.imshow()`. All display goes through Gradio.
- Serve `Qwen/Qwen3-VL-4B-Instruct` with vLLM (needs vLLM >= 0.11.0) as a background subprocess behind an OpenAI-compatible local API: `vllm serve ... --served-model-name lanterna-vlm --dtype half --max-model-len 4096 --gpu-memory-utilization 0.80 --max-num-seqs 4 --enforce-eager --limit-mm-per-prompt '{"image":1}'` plus an optional `--mm-processor-kwargs '{"max_pixels":524288}'`. Poll `/v1/models` until ready (timeout 20 min); on early exit print the last 3000 characters of the log and raise. Expose an `ATTN_BACKEND` config value that sets env `VLLM_ATTENTION_BACKEND` (untested T4 workaround: `TRITON_ATTN` or `XFORMERS`).
- Every VLM call: `temperature=0`, `max_tokens=160`, `response_format` of type `json_schema` with `strict: true`, and `extra_body={"chat_template_kwargs": {"enable_thinking": False}}`.
- Resize the image BEFORE base64 (default long side 640, never upscale, JPEG quality 85). The long side is configurable because the benchmark sweeps it.
- Use `subprocess` for installs (not `!pip`) so the file stays valid Python. Install: `vllm>=0.11.0 ultralytics gradio openai opencv-python-headless gTTS`. If torch/torchvision mismatch after install, README says: restart the session and skip the install cell.
- Gradio UI with webcam and upload inputs, launched with `share=True`.
- Keep the stack small. Do NOT add a separate bottle detector, a second VLM, a database, or any extra model.

## 4. Architecture
| Job | Component |
| :---- | :---- |
| Label reading | Qwen3-VL-4B-Instruct, called only on an explicit "Check my medicine" click, never per frame |
| Blur gate | Laplacian variance on the resized image; below `SHARP_MIN` (default 30, must be calibratable) skip the VLM call |
| Matching | `difflib.SequenceMatcher` on normalized names and aliases; accept at ratio >= 0.80 |
| Pose | `yolov8n-pose.pt` via ultralytics, `imgsz=480`, `conf=0.4`, GPU if available. Ultralytics expects BGR numpy input, so convert RGB to BGR before predict and back after `plot()` |
| Fall/help rules | Transparent rule engine over COCO keypoints (shoulders 5,6; wrists 9,10; hips 11,12) |
| UI | Gradio Blocks, three tabs |

All tunables live in one `CFG` dict in an early cell: model name, port, `IMG_LONG_SIDE`, `JPEG_Q`, `MAX_PIXELS`, `SHARP_MIN`, `CONF_MIN=0.60`, `NAME_MATCH_MIN=0.80`, `MAX_FAILS=2`, `COOLDOWN_S` (demo default 90; `None` means use the schedule's `cooldown_min`), `FALL_HOLD_S=3.0`, `DROP_FRAC=0.35`, `HELP_HOLD_S=1.0`, `KP_CONF=0.5`.

## 5. Medication guard spec
`med_schedule.json` is written by the notebook and then loaded from disk. Fields per medicine: `id`, `name`, `aliases[]`, `strength` (for example "500 mg"), `times[]`, `cooldown_min`. Seed data: Metformin 500 mg (alias Glucophage, 240 min) and Amlodipine 5 mg (alias Norvasc, 720 min), patient "Rosa".

VLM JSON schema (all required, `additionalProperties: false`, no min/max keywords because grammar backends may reject them): `drug_name` (string), `strength` (string, empty if absent), `label_legible` (boolean), `confidence` (number, clamp to 0-1 in code), `text_read` (string). Prompt: read the label, return JSON only, copy text exactly as printed, never guess, set `label_legible=false` and `confidence<0.5` if unreadable. Keep the prompt short to save tokens.

Decision order in `verify_med(image)`:
1. No image: ask the patient to show the medicine.
2. Blur gate fails: RETRY (no VLM call).
3. VLM call fails (exception or bad JSON): treat as unreadable; never guess.
4. `label_legible` false or confidence < `CONF_MIN`: RETRY.
5. RETRY increments a consecutive-failure counter; at `MAX_FAILS` log ALERT `LABEL_UNREADABLE` and tell the patient a nurse has been asked to help. The counter resets on a successful read.
6. Name not matched (ratio < 0.80): ALERT `NOT_IN_SCHEDULE`; no TAKEN.
7. Strength present and different from the schedule (whitespace and case-insensitive): ALERT `WRONG_STRENGTH`; no TAKEN.
8. Last TAKEN for that medicine inside the cooldown: WARN `DOUBLE_DOSE_BLOCKED`, warn the patient with the earlier time.
9. Otherwise record `LAST_TAKEN`, log INFO `MED_TAKEN`, confirm in calm large text with the time.

Rule: low confidence or any failure must never produce TAKEN. A false warning is acceptable; a false "taken" is not.

Patient-facing text: at most 20 words, calm, second person, large font (2.2rem), colored panel (green ok, amber warning, red alert, blue retry). The returned image carries a status banner. Optional TTS via gTTS (checkbox, default OFF, labelled as the only cloud call; strip emojis before speaking; failure returns no audio).

## 6. Safety monitor spec
`SafetyMonitor.update(kxy, kc, box, t) -> (status, events)` where each event is `(kind, level, why, evidence_dict)`. It uses only keypoints with confidence above `KP_CONF`.

- **Uncertain:** if shoulders or hips are not visible, return `UNCERTAIN: torso not visible` and emit no events (never alert on guesses).
- **Torso angle:** angle of shoulder-mid to hip-mid vector from vertical (0 upright, 90 lying). Horizontal if angle > 55 or box width/height > 1.4.
- **Rapid drop:** hip y now minus hip y 0.3-1.2 s ago, divided by the past box height; above `DROP_FRAC` marks a drop.
- **FALL:** drop within the last 3 s AND horizontal for at least 1.0 s. **PROLONGED_HORIZONTAL:** horizontal for at least `FALL_HOLD_S` with no recovery. Per-kind alert cooldown 15 s.
- **HELP_GESTURE:** both wrists above shoulders by at least 0.15 x torso length, or one wrist above its shoulder whose x range over the last 1.5 s exceeds 0.4 x torso length with at least 2 direction reversals; held for `HELP_HOLD_S`. Cooldown 10 s.
- Use `is None` checks for timers (t can legitimately be 0.0).
- Evidence must include the numbers that triggered the event (angle, aspect, duration, drop, gesture type) and the why-string must be a readable sentence for a caregiver.

`analyse_frame` picks the most confident person, returns an annotated RGB frame with a status banner (green OK, amber UNCERTAIN/WATCHING, red ALERT). `run_video(path)` samples about 5 fps, processes at max width 640, logs events with video time, writes the annotated clip with `mp4v`, then re-encodes with `ffmpeg -c:v libx264 -pix_fmt yuv420p` so browsers can play it, and returns a summary line with median ms/frame and FPS. A live webcam stream tab is optional and secondary (`stream_every=0.5`); the clip upload is the primary, reliable path.

Include `selftest()` using synthetic keypoints and run it at import time. It must assert: a sudden drop then lying gives FALL; a slow 10 s lie-down gives PROLONGED_HORIZONTAL and no FALL; both hands raised gives HELP_GESTURE; a sinusoidal waving wrist gives HELP_GESTURE; 10 s of standing gives no events; low hip confidence gives UNCERTAIN.

## 7. Event log
`log_event(kind, level, why, **evidence)` appends to an in-memory list and to `/content/events.jsonl`. Levels: INFO, WARN, ALERT. The Gradio Dataframe columns: Time, Level, Event, Why it fired, Evidence. Include a refresh button; every UI callback also returns the latest rows.

## 8. UI
Tabs: (1) Medicine check: webcam/upload image, "Speak aloud" checkbox, big primary button, large HTML panel, annotated image, audio. (2) Safety: video upload plus "Analyse clip" button, annotated clip output, summary text, optional live webcam. (3) Caregiver log. Header text states that frames are never stored. Footer states what "TAKEN" means.

## 9. Efficiency harness (this is 30 of 90 points)
Add a benchmark cell that runs after warm-up:
- `sweep(samples, sizes=(None, 1024, 640, 448), reps=5)` where samples are `(image_path, expected_drug_name)`. `None` means native frame (still limited by the server's `max_pixels`). Print a table: long side, p50 latency, p95 latency, mean prompt tokens, name accuracy. Accuracy is the quality trade-off column.
- A peak-memory sampler thread polling `nvidia-smi` (vLLM runs in another process, so `torch.cuda` counters would miss it), reporting whole-card peak MiB during the sweep.
- `always_on_vs_event_driven(prompt_tokens, calls_per_day=6, price_in_per_m=None, price_out_per_m=None)` comparing a naive "VLM on every frame at 1 fps" baseline with Lanterna's event-driven calls. Do not hard-code any prices; print costs only if the user passes prices.
- Pose speed comes from `run_video`'s median ms/frame.

Also write `make_samples.py` (runs anywhere, OpenCV only) that generates about 12 synthetic label images for Metformin 500 mg and Amlodipine 5 mg: clean, Gaussian-blurred, glare overlay, low contrast, and rotated variants, plus a `samples.json` mapping each file to its expected drug name. This lets the builder run the sweep without a photo dataset. State in the README that synthetic labels are a stand-in and real photos should replace them before quoting accuracy.

## 10. Testing you must do before reporting
1. `python -m py_compile lanterna_colab.py` and for `make_samples.py`.
2. Execute the pure-logic cells with stubs (no GPU needed) and run `selftest()`.
3. Test `verify_med` with a fake VLM function covering: blurry image, two consecutive failures (nurse escalation), successful TAKEN, immediate duplicate (blocked), OCR typo "Metformln" (still matched), wrong drug "Metoprolol", wrong strength "Amlodipine 10 mg", low confidence, and recovery after a failure.
4. If you have a GPU, also launch the server and run one real call; if not, say so plainly.

## 11. Honesty rules for the README and your final report
- Separate "checked in this session" from "not run (needs Colab GPU)". Never present estimated numbers as measured. Benchmark output must come from the harness.
- Known limits to list: lying in bed looks like a fall candidate until a bed or floor zone is added; the blur threshold needs calibrating on real photos; TTS is the only cloud call; T4 numbers are a proxy for the edge, and a 4-bit build would be needed for an 8 GB edge board (expected, not observed).
- Likely first failures to document with fixes: torch/torchvision mismatch after install; T4 attention-backend error (use `ATTN_BACKEND`); slow first start because of the ~9 GB weight download.

## 12. Deliverables
`lanterna_colab.py` (cells as above), `make_samples.py`, `README.md` (run order, config knobs, the observed-vs-expected table, limits, and a 5-bullet pitch comparing Lanterna with pill-box alarms, phone reminders and wearable pendants), and a short final report. Keep the report under 200 words. Do not add features beyond this brief. Out of scope, roadmap slide only: lost-object tracking, stove monitoring, night wandering detection.
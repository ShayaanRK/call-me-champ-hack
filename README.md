# call-me-champ-hack
Repo for Token Mafia's submission for the hackathon.

# Guardian: pills and lost items, for a person living with Alzheimer's

Guardian watches home cameras and helps the family with two everyday problems: forgotten or doubled pills,
and lost belongings. It alerts them on their phone (Telegram or ntfy).

**Everything runs on the home computer by default.** No picture is sent to an AI service unless you switch on the
optional Claude checks (`vlm.enabled: true`). Phone alerts go through Telegram or ntfy.
The pitch, a worked example and a comparison with products you can buy are in [PITCH.md](PITCH.md).

| # | Problem | What the camera sees | How Guardian detects it | Alert |
|---|---------|----------------------|-------------------------|-------|
| 1 | Forgetting pills (missed or double dose) | The pill box being opened and which compartment was emptied | Motion in the pill box zone, then, for each compartment, whether it changed and whether it now holds more or fewer pills (outlines and shadows); runs on the computer, with an optional Claude check | Pills removed ✅, **no pills seen taken**, **double dose**, **wrong day's compartment**, several compartments emptied, pills added (not a dose), **please check the box**, **could not check** |
| 2 | Losing objects (glasses, keys, wallet, hearing aid, phone) | Where each item was last seen | Open-vocabulary detection (YOLO-World), run when something moves; an item's place is updated after two sightings in a row; a "last seen" log with a photo and a named place; optional Claude live search | `/where glasses` and `/find keys` on Telegram, "Where is…?" on the dashboard |

## How it works

```
cameras (USB / RTSP / video file)
   └─ CameraStream threads (newest frame only)
        └─ pipeline loop, a few frames per second per camera
             ├─ pill monitor     → reads each compartment before and after the box is used
             │     └─ Claude vision (optional, off by default) double-checks the reading
             ├─ motion gate      → YOLO-World only when the picture changed (at least once a minute)
             │     └─ glasses, keys, wallet… → "last seen" log
             ├─ camera watchdog  → "camera offline" after 30 s without a picture
             └─ AlertManager     → console · SQLite · local beep · Telegram (photo) · ntfy
Dashboard (Flask)  : live streams, alerts, pills today, where-is search
Telegram bot       : /status /where /find /pills /snap /alerts
```

## When something goes wrong

- **The reading is unclear** (a compartment changed but does not look clearly emptier or fuller, or most of the
  box changed at once): no "pills removed" message is sent; the family gets **"Please check Mom's pill box"**.
- **Pills were added** (a refill): reported as "pills were added", not counted as a dose.
- **The camera sent no pictures** for more than 10% of a dose window, or Guardian was stopped during it: instead of
  "no pills seen taken", the family gets **"Could not check"**. (Someone standing in front of the box is not
  detected as "out of view".)
- **The AI check is switched on but fails, takes over 20 s or is not sure:** the dose is stored as **unverified** and
  the family is asked to look in the box. Guardian does not fall back to a confident answer.
- **No internet:** detection, the pill monitor, the dashboard and saved sightings keep working. Phone alerts wait and
  are retried, marked "DELAYED". They are lost if Guardian is closed before they are sent.
- **A camera stops:** you get "Camera offline".

## Setup (Windows)

```powershell
python -m venv .venv --system-site-packages
.\.venv\Scripts\pip install -r requirements.txt
```

This installs the CPU version of PyTorch, which is what the README assumes. To use an NVIDIA GPU, first install
the CUDA build of `torch` and `torchvision` with the command from https://pytorch.org, then run the line above.

`git` must be installed (for the CLIP package). The first run must be online: it downloads the YOLO-World weights
and the CLIP model (a few hundred MB), then saves a copy of the detector with the item names built in, under
`weights/`. Later starts use that copy and work offline.

**Claude checks (optional, off by default):** set `vlm.enabled: true`, then run `ant auth login` or set
`ANTHROPIC_API_KEY`. This sends pictures to a cloud service; see [Limits and privacy](#limits-and-privacy).

**Alerts to the family's phone:**
1. Telegram: talk to `@BotFather` → `/newbot` → set the token in `TELEGRAM_BOT_TOKEN` (or
   `alerts.telegram.bot_token`; never commit it). Start Guardian, send your bot any message, and it replies with
   your chat id. Set it in `TELEGRAM_CHAT_ID` or `alerts.telegram.chat_id` and restart. Only that chat gets alerts and answers.
2. Or ntfy: install the ntfy app, subscribe to a long random topic name, and put it in `alerts.ntfy.topic`.
   This sends text only. Anyone who knows a public topic name can read it, so keep the name hard to guess.

## Run

```powershell
# Demo: one laptop webcam runs both features
.\.venv\Scripts\python main.py --config config.demo.yaml
# Same, starting just before the 08:00 dose
.\.venv\Scripts\python main.py --config config.demo.yaml --fake-time 07:55

# Real home with several cameras
.\.venv\Scripts\python main.py --config config.yaml
```

Open the dashboard at http://localhost:8000 (if that port is taken, the console prints the one used).

### Setting up zones for each camera

```powershell
.\.venv\Scripts\python tools\roi_picker.py --source 0
.\.venv\Scripts\python tools\roi_picker.py --source "rtsp://user:pass@192.168.1.21:554/stream1"
```

Draw a rectangle and name it, then paste the printed lines into `config.yaml`. `pillbox` is a tight box around the
pill organizer (set `rows`, `cols` and labels in `rules.pills`). Any other name goes under `places:` and is used in
answers like "glasses last seen on the **nightstand**".

### Demo script

Before going on stage, delete the `data_demo` folder so rehearsal doses do not count.

1. **Pills:** put a 7-day pill box in the bottom-middle zone, with every compartment full, and take all the pills out
   of today's compartment. You get "Mom's pills: Mon removed" (with today's day). Take another compartment and you
   get **double dose** and a beep.
2. **Lost glasses:** put glasses on the desk, wait a few seconds, then search "glasses" on the dashboard (or send
   `/where glasses`). You get a photo of where they were last seen and the detector's score. With AI switched on,
   **Look now with AI** searches the live pictures.

## Tuning

- `rules.pills.motion_threshold` / `cell_change_threshold`: the pill box zone shows a live `motion` value.
- `rules.pills.fill_delta` / `edge_threshold`: how much a compartment's outlines must change to count as pills
  removed or added. These have **not** been tuned on a real pill box yet; use `tools/collect_eval.py` and
  `bench/evaluate.py` to choose them.
- `vision.imgsz`: the detector's input size (default 640). Smaller is faster (see below); how much it misses at each
  size has not been measured yet.
- `rules.objects.min_conf`: raise it if items are reported that are not there.
- `process_fps`: lower it if the CPU is busy.

## Tests

```powershell
.\.venv\Scripts\python -m pytest tests -q
```

The tests use synthetic frames and fake detections. They check the rules (dose logged, double dose, wrong day,
missed dose, unverified dose, last seen), alert retries and the camera watchdog. They do not measure detection
accuracy on real pictures.

## Measuring

```powershell
.\.venv\Scripts\python tools\collect_eval.py --set tune   # guided webcam capture of a real pill box and items
.\.venv\Scripts\python tools\collect_eval.py --set test   # a second set: move the box and change the light first
.\.venv\Scripts\python bench\evaluate.py                  # accuracy  -> bench/results/accuracy.json
.\.venv\Scripts\python bench\speed.py                     # speed and memory (about 12 min) -> bench/results/speed.json
```

The captured pictures stay in `eval_data/`, which git ignores. The result files hold counts only.

## Observed or expected

"Observed" means someone ran it and wrote down the result. "Expected" means the code is built to do it, but nobody
has checked it end to end yet. Update this table as you test.

| Behaviour | Status | Evidence |
|-----------|--------|----------|
| Speed and memory on a laptop CPU, 3 cameras, generated video | Observed | `bench/results/speed.json`, see below |
| Rules pass the unit tests (`tests/test_rules.py`) | Expected | Run `pytest` and record the result here |
| Pills removed, double dose and wrong day on a real pill box with the webcam | Expected | Thresholds untested on a real box |
| Glasses or keys "last seen" with a photo | Expected | The detector has not been measured on real items |
| Works offline after the first start | Expected | |
| Phone alerts retried after the internet comes back | Expected | Covered by unit tests only |
| Accuracy on real pill box and item pictures | Not measured | Run `bench/evaluate.py` |
| Claude calls, tokens and cost | Not measured | Off by default |

Speed, measured on 2026-12-05 on an Intel i7-1165G7 laptop (4 cores, 20 GB RAM, Windows 11, CPU only, no GPU),
3 cameras at 960×540, generated video in which something moves 20% of the time, detector every 2 s:

| Detector setting | Detector time per run (median) | Detector runs per minute | CPU cores busy | Peak memory | Start-up |
|------------------|-------------------------------|--------------------------|----------------|-------------|----------|
| Before: 640, runs every time | 130 ms | 85.5 | 2.33 | 1,753 MB | 7.8 s |
| 640 + motion gate (default) | 129 ms | 28.0 | 0.90 | 595 MB | 3.7 s |
| 480 + motion gate | 77 ms | 29.5 | 0.75 | 588 MB | 2.7 s |
| 320 + motion gate | 47 ms | 28.5 | 0.81 | 555 MB | 2.4 s |

The video is generated, so these numbers say nothing about how well items are found.

## Consent and bedroom cameras

The example `config.yaml` has no bedroom camera. Add one only with consent.


- Ask the person being monitored, and explain what the cameras see and who receives the pictures, while they can
  still take part in the decision. If they no longer can, involve their legal representative and their doctor, and
  review the decision as things change.
- Tell visitors and carers that cameras are running, for example with a sign at the door.
- Bedroom and bathroom cameras are the most intrusive. Leave `objects` off such a camera where you can, and do not
  use `/snap` on it.
- Keep snapshots only as long as needed and delete the `data/` folder when monitoring stops.

## Limits and privacy

- Detection of real keys, glasses or hearing aids has not been measured. Tiny items are hard to see from far away:
  point a camera at the key bowl or nightstand.
- Pill reading has not been tested on a real pill box. It needs to see into the compartments, so a box with opaque
  lids must be left open, and it cannot tell whether the pills were swallowed.
- Speed has been measured on one laptop CPU with generated video only (see above).
- It cannot tell people apart.
- Video is analysed on this computer. These pictures leave it:
  - to **Telegram**, if set up: alert photos (including "dose taken"), and the photos you ask for;
  - to **ntfy**, if set up: alert text, no photos;
  - to **Claude**, only if you switch it on: the pill box before and after each change, and a current picture from
    every camera when you press **Look now with AI** or send `/find`.
- The dashboard listens only on localhost unless you change `dashboard.host`. If you do, set a password.
- Guardian does not replace medical care or a caregiver checking the pill box.

# call-me-champ-hack
Repo for Token Mafia's submission for the hackathon.

# Guardian: pills and lost items, for a person living with Alzheimer's

Guardian watches home cameras and helps the family with two everyday problems: forgotten or doubled pills,
and lost belongings. It alerts them on their phone (Telegram or ntfy).

The pitch, a worked example and a comparison with existing products are in [PITCH.md](PITCH.md).

| # | Problem | What the camera sees | How Guardian detects it | Alert |
|---|---------|----------------------|-------------------------|-------|
| 1 | Forgetting pills (missed or double dose) | The pill box being opened and which compartment was emptied | Motion in the pill box zone, then a per-compartment before/after pixel comparison, checked by Claude vision if set up | Dose taken ✅, **missed dose**, **double dose**, **wrong day's compartment**, several compartments emptied, **please check the box** |
| 2 | Losing objects (glasses, keys, wallet, hearing aid, phone) | Where each item was last seen | Open-vocabulary detection (YOLO-World) plus a "last seen" log with a photo and a named place; optional Claude live search | `/where glasses` and `/find keys` on Telegram, "Where is…?" on the dashboard |

## How it works

```
cameras (USB / RTSP / video file)
   └─ CameraStream threads (newest frame only)
        └─ pipeline loop, a few frames per second per camera
             ├─ pill monitor     → pixel changes in the pill box zone
             │     └─ Claude vision (optional) checks which compartment was emptied
             ├─ YOLO-World       → glasses, keys, wallet… (every 2 s) → "last seen" log
             ├─ camera watchdog  → "camera offline" after 30 s without a picture
             └─ AlertManager     → console · SQLite · local beep · Telegram (photo) · ntfy
Dashboard (Flask)  : live streams, alerts, pills today, where-is search
Telegram bot       : /status /where /find /pills /snap /alerts
```

## When something goes wrong

- **The AI check fails, takes over 20 s or is not sure:** the dose is stored as **unverified**. No "took their
  pills" message is sent; the family is asked to look in the box, to avoid a double dose.
- **No AI set up:** the pixel comparison alone decides. A hand, shadow or refill that changes a compartment can
  be counted as a dose.
- **No internet:** detection, the dashboard and saved sightings keep working. Phone alerts wait and are retried,
  marked "DELAYED". They are lost if Guardian is closed before they are sent. The AI checks do not work.
- **A camera stops:** you get "Camera offline".

## Setup (Windows)

```powershell
python -m venv .venv --system-site-packages
.\.venv\Scripts\pip install -r requirements.txt
```

This installs the CPU version of PyTorch, which is what the README assumes. To use an NVIDIA GPU, first install
the CUDA build of `torch` and `torchvision` with the command from https://pytorch.org, then run the line above.

`git` must be installed (for the CLIP package). The first run downloads the YOLO-World weights and the CLIP model
used to detect glasses, keys and so on (a few hundred MB), once.

**AI checks (optional):** run `ant auth login`, or set `ANTHROPIC_API_KEY`.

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

1. **Pills:** put a 7-day pill box in the bottom-middle zone and take the pills out of today's compartment. You get
   "Mom took their pills". Take another compartment and you get **double dose** and a beep.
2. **Lost glasses:** put glasses on the desk, wait a few seconds, then search "glasses" on the dashboard (or send
   `/where glasses`). You get a photo of where they were last seen. With AI set up, **Look now with AI** searches
   the live pictures.

## Tuning

- `rules.pills.motion_threshold` / `cell_change_threshold`: the pill box zone shows a live `motion` value.
- `rules.objects.min_conf`: raise it if items are reported that are not there.
- `process_fps`: lower it if the CPU is busy.

## Tests

```powershell
.\.venv\Scripts\python -m pytest tests -q
```

The tests use synthetic frames and fake detections. They check the rules (dose logged, double dose, wrong day,
missed dose, unverified dose, last seen), alert retries and the camera watchdog. They do not measure detection
accuracy on real pictures.

## Observed or expected

"Observed" means a team member saw it happen on the real system and wrote down when. Everything else is what
the code is designed to do but we have not yet checked end to end. Clip results go in `bench/RESULTS.md`.

| Behaviour | Status | Evidence |
|-----------|--------|----------|
| Rules pass the unit tests on synthetic frames (`tests/test_rules.py`) | Expected | Run `pytest` and record the result here |
| Pill dose logged, double dose and wrong day alerts | Expected | |
| Glasses "last seen" with a photo | Expected | The detector has not been measured on real keys, glasses or hearing aids |
| Telegram photo reaches the phone | Expected | Needs internet |
| Frames per second, memory, CPU/GPU load | Not measured | `bench/RESULTS.md` |
| Detection accuracy on real clips | Not measured | `bench/RESULTS.md` |
| Claude calls and cost per day | Not measured | `bench/RESULTS.md` |

## Consent and bedroom cameras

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
- Pill detection has not been measured on a real pill box. It needs to see into the compartments.
- Speed and memory use have not been measured.
- It cannot tell people apart.
- Video is analysed on this computer. These pictures leave it:
  - to **Telegram**, if set up: alert photos (including "dose taken"), and the photos you ask for;
  - to **Claude**, if set up: the pill box before and after each change, and a current picture from every camera
    when you press **Look now with AI** or send `/find`.
- The dashboard listens only on localhost unless you change `dashboard.host`. If you do, set a password.
- Guardian does not replace medical care or a caregiver checking the pill box.

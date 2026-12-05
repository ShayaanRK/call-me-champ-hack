# call-me-champ-hack
Repo for Token Mafia's submission for the hackathon.

# Guardian: camera safety monitor for a person living with Alzheimer's

Guardian watches the home cameras, recognises five dangerous situations with computer vision,
and alerts the family on their phone (Telegram or ntfy), with a photo of what it saw.

The detection models and alarm rules run on the home computer. An optional second opinion from Claude
(a cloud AI) is used for some checks; see [Where data goes](#where-data-goes) for exactly what leaves the house.
The pitch, a worked example and a comparison with existing products are in [PITCH.md](PITCH.md).

| # | Problem | What the camera sees | How Guardian detects it | Alert |
|---|---------|----------------------|-------------------------|-------|
| 1 | Forgetting pills (missed or double dose) | The pill box being opened and which compartment was emptied | Motion in the pill box zone, then a per-compartment before/after pixel comparison, confirmed by Claude vision | Dose taken ✅, **missed dose**, **double dose**, **wrong day's compartment**, several compartments emptied |
| 2 | Losing objects (glasses, keys, wallet, hearing aid, phone) | Where each item was last seen | Open-vocabulary detection (YOLO-World) plus a "last seen" log with a photo and a named place; Claude live search | `/where glasses` and `/find keys` on Telegram, "Where is…?" on the dashboard |
| 3 | Stove left on | Burner on with nobody in the kitchen for X min | Flame/glow colour rule in the stove zone, person detection, confirmed by Claude vision | **Stove left on: fire risk**, repeats until resolved, "stove is off now" |
| 4 | Leaving home at night | A person at the door, coat on, at 3 AM | Person in the door zone during night hours; Claude describes if dressed to go out | **At the door at night**, then **may have LEFT THE HOUSE** if nobody is seen on any camera afterwards |
| 5 | Falls | A person lying on the floor | Pose estimation (torso angle, head below hips, body box shape, sudden drop); bed/sofa zones are ignored | **Possible fall**, then **STILL ON THE FLOOR** after 60 s, then "is up again" |

## How it works

```
cameras (USB / RTSP / video file)
   └─ CameraStream threads (newest frame only)
        └─ pipeline loop, ~4 fps per camera
             ├─ YOLO11-pose        → people + 17 keypoints
             ├─ YOLO-World         → glasses, keys, wallet… (every 2 s)
             ├─ rule monitors      → fall · night_exit · stove · pills · objects
             │     └─ Claude vision (async) double-checks pills / stove / door
             └─ AlertManager       → console · SQLite · Telegram (photo) · ntfy
Dashboard (Flask)  : live annotated streams, alerts, pills today, where-is search
Telegram bot       : /status /where /find /pills /snap /alerts
```

The YOLO models and the pixel rules run locally on every analysed frame. Claude is called only in these cases:

| When | What is sent | How often |
|------|--------------|-----------|
| The pill box was touched and a compartment changed | Two crops of the pill box (before and after) | Each time the box is used |
| The stove looks on and nobody is in the kitchen (`ai_confirm: true`, the default) | One kitchen frame | Before each stove alarm |
| `rules.stove.method: vlm` | One kitchen frame | Every 60 s while running |
| Someone stands at the door at night (`ai_describe: true`, the default) | One door frame | Once per night alert |
| A `/find` on Telegram, or a search on the dashboard | The current frame of **every** camera | Each search |

With the default `method: color` stove rule, that is a handful of calls on a normal day. We have **not measured
the cost** per call yet (Shayaan's benchmark will add it to `bench/RESULTS.md`). With `method: vlm` it is about
1,440 calls a day per stove, so we do not recommend it for the demo.

If Claude is unreachable or not configured, the five alarm rules still work on their own: the pill rule falls
back to the pixel comparison, and the stove and door alarms are sent without the AI's comment. Only the live
`/find` search and the "dressed to go out" description need it. Set `vlm.enabled: false` to keep every image in the house.

## Setup (Windows)

```powershell
python -m venv .venv --system-site-packages
.\.venv\Scripts\pip install -r requirements.txt
```

This installs the CPU version of PyTorch, which is what the README assumes. To use an NVIDIA GPU, first install
the CUDA build of `torch` and `torchvision` with the command from https://pytorch.org, then run the line above.

`git` must be installed (for the CLIP package). The first run downloads the YOLO weights (~35 MB) and the
CLIP model used to detect glasses, keys and so on (~340 MB), once.

**AI checks (optional but recommended):** run `ant auth login`, or set `ANTHROPIC_API_KEY`.
Without credentials, Guardian runs with pixel rules only.

**Alerts to the son's phone:**
1. Telegram: talk to `@BotFather` → `/newbot` → copy the token into `alerts.telegram.bot_token`
   (or set `TELEGRAM_BOT_TOKEN`). Start Guardian, send your bot any message, and it replies with
   your chat id. Put that id in `alerts.telegram.chat_id` and restart. Only that chat gets alerts and answers.
2. Or ntfy: install the ntfy app, subscribe to a long random topic name, and put it in `alerts.ntfy.topic`.
   This sends text only; photos are not sent. Anyone who knows a public topic name can read it, so keep the name hard to guess.

## Run

```powershell
# Demo: one laptop webcam runs all five rules
.\.venv\Scripts\python main.py --config config.demo.yaml
# Same, but pretend it is 2:55 AM so the night-door rule is active
.\.venv\Scripts\python main.py --config config.demo.yaml --fake-time 02:55

# Real home with several cameras
.\.venv\Scripts\python main.py --config config.yaml
```

Open the dashboard at http://localhost:8000 (if that port is taken, the console prints the one used) and click **Enable sound** to get a beep on critical alarms.

### Setting up zones for each camera

```powershell
.\.venv\Scripts\python tools\roi_picker.py --source 0
.\.venv\Scripts\python tools\roi_picker.py --source "rtsp://user:pass@192.168.1.21:554/stream1"
```

Draw a rectangle and name it, then paste the printed lines into `config.yaml`. These names have a special meaning:

| zone | used by | meaning |
|------|---------|---------|
| `stove` | stove | the cooktop |
| `kitchen` | stove | where a person counts as "in the kitchen" (default: the whole view) |
| `pillbox` | pills | tight box around the pill organizer; set `rows`/`cols`/labels in `rules.pills` |
| `door` | night_exit | the front door area |
| `bed`, `sofa` | fall | lying here is normal, not a fall |

Any other name goes under `places:` and is used in answers like "glasses last seen on the **nightstand**".

### Demo script (≈3 minutes)

1. **Fall:** move the laptop so your whole body is in view (3 m or more away), then lie down. After 4 s you get a red banner, a beep and a Telegram photo. Stand up and you get "Mom is up again".
2. **Night exit:** start with `--fake-time 02:55` and walk into the left third of the view. You get "at the front door at night", followed by Claude's description ("wearing a jacket…"). Walk out of view for a minute and you get "may have LEFT THE HOUSE".
3. **Stove:** hold something bright orange or red (or a flame video on a phone) in the bottom-right zone and step away. After 18 s you get "Stove left on".
4. **Pills:** put a 7-day pill box in the bottom-middle zone and take the pills out of today's compartment. You get "Mom took their pills (Sat)". Take another compartment and you get **double dose** or **wrong day**.
5. **Lost glasses:** put glasses on the desk, then ask the Telegram bot `/where glasses` or type in the dashboard search. You get a photo of where they were last seen and a live AI search.

## Tuning

- `rules.stove.on_ratio`: the dashboard shows `heat 0.004/0.015` on the stove zone. Note the value with the stove on and with it off, and set the threshold between them. Use `method: vlm` for stoves without a visible flame, such as induction hobs.
- `rules.fall.confirm_seconds`: raise it if bending down triggers alarms.
- `rules.pills.motion_threshold` / `cell_change_threshold`: the pill box zone shows a live `motion` value.
- `process_fps`: lower it if the CPU is busy. We have not yet measured how many cameras one laptop can handle.
  Each analysed frame runs the pose model, every fall camera adds two extra pose passes once a second, and
  object cameras add YOLO-World every 2 s. Measured numbers for 1 and 4 cameras will be in `bench/RESULTS.md`.

## Tests

```powershell
.\.venv\Scripts\python -m pytest tests -q
```

The tests run every rule on synthetic frames: fall and recovery, lying in bed ignored, night door and
left home, door during the day ignored, stove unattended and off, dose logged, double dose, wrong day,
missed dose, and object last seen.

## Observed or expected

"Observed" means a team member saw it happen on the real system and wrote down when. Everything else is what
the code is designed to do but we have not yet checked end to end. Update this table as you test; Shayaan's
clip results go in `bench/RESULTS.md`.

| Behaviour | Status | Evidence |
|-----------|--------|----------|
| Rules pass the unit tests on synthetic frames (`tests/test_rules.py`) | Expected | Run `pytest` and record the result here |
| Fall alarm after lying down for 4 s (demo config) | Expected | |
| "Still on the floor" after 30 s, "is up again" after standing | Expected | |
| Night door alert with `--fake-time 02:55` | Expected | |
| "May have LEFT THE HOUSE" after 1 min with nobody on camera (demo config) | Expected | |
| Stove alarm from an orange object, 18 s unattended | Expected | With `ai_confirm: true` the AI may say "off" and hold the alarm back |
| Pill dose logged, double dose and wrong day alerts | Expected | |
| Glasses "last seen" with a photo | Expected | The detector has not been measured on real keys, glasses or hearing aids |
| Telegram photo reaches the phone | Expected | Needs internet |
| Frames per second, memory, CPU/GPU load | Not measured | `bench/RESULTS.md` |
| Detection accuracy on real clips | Not measured | `bench/RESULTS.md` |
| Claude calls and cost per day | Not measured | `bench/RESULTS.md` |

## Where data goes

- **Stays on the computer:** the video streams, the detection models, all alarm rules, the event database
  (`data/guardian.db`) and the saved snapshots.
- **Telegram:** every alert photo, and any `/where`, `/find` or `/snap` answer, goes through Telegram's servers to
  the family's phone. `/snap` sends a live picture from every camera, including the bedroom if there is one.
- **ntfy:** alert text only, no photos. On the public `ntfy.sh` server anyone who knows the topic name can read it.
- **Claude API (cloud):** the images listed in [How it works](#how-it-works), when AI checks are on. The dashboard
  search currently sends the current frame of every camera each time someone searches.
- The dashboard listens only on localhost unless you change `dashboard.host`. If you do, set a password.

For a fully local setup, set `vlm.enabled: false`. Alerts still need Telegram or ntfy to reach a phone outside the
house; without internet they only appear on the computer's console and dashboard.

## Consent and bedroom cameras

- Ask the person being monitored, and explain what the cameras see and who receives the pictures, while they can
  still take part in the decision. If they no longer can, involve their legal representative and their doctor, and
  review the decision as things change.
- Tell visitors and carers that cameras are running, for example with a sign at the door.
- Bedroom and bathroom cameras are the most intrusive. Prefer a camera that sees only the floor next to the bed,
  leave `objects` off that camera, and do not use `/snap` on it. Consider whether a bed sensor would do the job instead.
- Keep snapshots only as long as needed and delete the `data/` folder when monitoring stops.

## Limits

- Tiny objects such as keys and hearing aids are hard to detect from a ceiling camera. Point a camera at the
  "drop zones" (key bowl, nightstand), and use `/find` (Claude) when the detector has no record.
- Fall detection misses some cases, mostly people who are small in the picture or partly hidden. Walk-test
  every camera by lying down in several spots and directions before relying on it.
- The "last seen" detector has not been measured on real photos of keys, glasses or hearing aids.
- It cannot tell people apart: a caregiver or visitor counts the same as the patient.
- Camera placement matters most for falls. A high corner view of the whole floor works best.
- Night alerts reach the phone only if Telegram or ntfy is allowed to ring through Do Not Disturb.
- Guardian adds a safety layer. It does not replace medical alarms or human care.

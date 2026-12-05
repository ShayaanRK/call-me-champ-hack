# MEMORA – Local AI Home Guardian

AI-powered home assistance for people with Alzheimer's disease. Everything (vision, memory,
question answering) runs **on the device**: no cloud, works offline, nothing leaves the home.

Prototype modules:

| Module | What it does |
|---|---|
| **A · Lost objects** | YOLO-World + ByteTrack detect and track glasses, keys, wallet, phone, remote, hearing aid… The system notes which area of the home each one is in (desk, table, shelf, entrance) and remembers where and when it was **last observed**. |
| **B · Pillbox** | Watches each compartment of a pill organizer, records *opened / closed* events, compares them with the caregiver's schedule and creates reminders when nothing is observed. |

## Quick start (Windows)

```powershell
python -m venv .venv
.venv\Scripts\pip install --index-url https://download.pytorch.org/whl/cpu torch torchvision
.venv\Scripts\pip install -r requirements.txt

.venv\Scripts\python main.py            # webcam 0 -> http://127.0.0.1:8000
```

On the first run the model weights download into `models/`: YOLO-World (26 MB), the CLIP text
encoder (338 MB) and YOLOv8n (6 MB). After that MEMORA runs fully offline.

Other ways to run:

```powershell
python main.py --backend coco          # lighter COCO model (phone, remote, cup, book... but no glasses/keys)
python main.py --source demo.mp4       # recorded video instead of the webcam (loops)
python -m scripts.demo_seed --reset    # fill the DB with a sample day...
python main.py --no-camera             # ...and demo the dashboard without a camera
python -m pytest                       # unit tests (no camera/model needed)
```

## Set up for a home

1. **Zones**: point the camera at the room, then run `python -m scripts.calibrate zones`. Drag a
   rectangle around each area and type a name for it (`desk`, `table`, `shelf`, `entrance`). Press `s` to save.
2. **Pillbox**: run `python -m scripts.calibrate pillbox` and draw one rectangle per compartment
   (`AM`, `PM`, or `MON`…`SUN`). With all compartments **closed and full**, press `s`. That frame becomes
   the reference image. After refilling, click *Re-capture pillbox reference* on the dashboard.
3. **Schedule**: the caregiver edits [config/schedule.json](config/schedule.json) (time, compartment, window, optional days).
4. Thresholds (debounce frames, timeouts, change sensitivity) are in [config/settings.json](config/settings.json).

## Architecture

```
webcam ─► OpenCV ─► YOLO-World / YOLOv8 ─► ByteTrack ─► ZoneMap ─► ObjectMemory ─┐
             └──────► PillboxMonitor (diff vs reference + temporal logic) ───────┤
                                                                                  ▼
                       MedicationTracker ◄── schedule.json            SQLite (data/memora.db)
                                                                                  ▲
         Dashboard (HTML) ◄── FastAPI (127.0.0.1) ◄── Assistant (rule-based NL Q&A)
```

| File | Role |
|---|---|
| [memora/vision/detector.py](memora/vision/detector.py) | YOLO-World (open vocabulary) or COCO YOLO, with ByteTrack tracking and automatic fallback |
| [memora/vision/zones.py](memora/vision/zones.py) | Areas of the home as normalized rectangles |
| [memora/vision/object_memory.py](memora/vision/object_memory.py) | Debounced zone changes; `appeared` / `moved` / `lost_from_view` events; snapshots |
| [memora/vision/pillbox.py](memora/vision/pillbox.py) | Per-compartment change score, open/close state machine, occlusion handling, auto re-baseline |
| [memora/medication.py](memora/medication.py) | Schedule vs. observed activity, reminders, acknowledgements |
| [memora/assistant.py](memora/assistant.py) | Answers "Where are my glasses?", "When did you last see my keys?", "My medication today?" |
| [memora/guardian.py](memora/guardian.py) | Camera thread, overlay, reminder loop |
| [memora/server.py](memora/server.py) | REST API + MJPEG live view + dashboard |

### Design choices
- **Last observed vs. current location.** An object counts as "visible now" only while the camera
  is actually seeing it. Otherwise the answer is *"I last saw your keys on the table at 11:30 (2 hours
  ago). They may not be there anymore."*
- **Debouncing.** A move is recorded only after N consecutive frames in the new zone, so detections
  that flicker at a zone border don't create false moves.
- **Pillbox robustness.** Crops are blurred and mean-normalized to tolerate lighting changes. If most
  compartments change at once, the box is treated as covered by a hand and ignored. If a compartment
  stays changed but stable (emptied, or lid left open), it is re-baselined and logged as `settled`.
- **Deterministic assistant.** Questions are parsed by fixed rules rather than an LLM, so the
  assistant can never invent a location or claim that medication was taken.
- **Privacy.** The server listens on 127.0.0.1 only. The database, snapshots and reference image
  stay in `data/` (git-ignored). Spoken answers prefer an on-device browser voice.

## Safety limitations
- Opening or emptying a compartment **does not prove the medication was swallowed**. MEMORA never
  says medication was "taken". It reports compartment activity and asks the user or caregiver to
  acknowledge it.
- MEMORA **never recommends doses or changes** to medication.
- This is a hackathon prototype, not a medical device.

## Next steps
Stove/oven monitoring, door-exit alerts (wandering), fall detection with pose estimation, and offline
speech recognition (e.g. Vosk / whisper.cpp) for voice questions.

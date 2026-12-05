# GuardianAngel CV · local demo

## Run in 3 steps (Windows PowerShell)

1. In this folder: `py -m venv .venv`
2. Activate and install: `.\.venv\Scripts\Activate.ps1` then `python -m pip install -r requirements.txt`
3. Start with `python app.py`, then open **http://127.0.0.1:8000** in Chrome or Edge.

Allow webcam access. Click **Enable voice** for browser speech. Keyboard cues: **1** morning taken, **2** possible double-dose warning, **3** could not check, **4** simulated glasses location, **5** refill, **0** reset.

## Pitch promise → demo behavior

| Pitch feature | Implementation |
|---|---|
| Local webcam and on-device processing | Reduced browser frames are analyzed on localhost; no frames are persisted or sent outside the computer. |
| Motion in pill-box zone; wait still 3 seconds | Live generic OpenCV frame differencing, motion score, and moving-region boxes. No pill-box ROI or 3-second decision logic. |
| Compare compartments for fewer pill outlines/shadows or refill | [1] and [5] simulate taken/refill. No visual pill reading. |
| Taken / refill / uncertain outcomes | [1], [3], [5] simulate taken, could-not-check, refill. Wrong-day/no-pills states are absent. |
| Double-dose alert | [2] simulates Tue 08:05 → Wed 10:20; no real timer, patient identity, or schedule comparison. |
| Photo with caregiver event | Not implemented; webcam is not captured into an event photo. |
| YOLO-World, two sightings, `/where glasses`, last-seen photo/place | [4] simulates a location card. No YOLO, tracking, photo search, or slash command. |
| Calm spoken prompt | Browser Web Speech API; enable once with button. |
| Medication schedule and explainable log | In-memory demo schedule and cue explanations. |
| Telegram/ntfy alerts, offline retry/DELAYED, optional Claude Vision | Not implemented. |
| Performance and real-world accuracy evaluation | Not implemented; deck says accuracy is not yet measured. |

**Demo only, not for care decisions.** OpenCV box scores are motion heuristics, not object confidence. This prototype does not identify pills, detect ingestion, identify people/glasses, or calculate dosing risk. Schedule and glasses events are simulated. No video is persisted; refresh/restart clears session data.

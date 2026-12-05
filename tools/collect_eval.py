"""Guided capture of real test examples with the webcam. About 8 minutes per set.

    python tools/collect_eval.py --set tune      # used to choose the thresholds
    python tools/collect_eval.py --set test      # used only to report results: move the box and change the light first

Keys: SPACE = take the picture, S = skip, Q = save and quit (run again to continue).
Pictures are saved in eval_data/, which git ignores. They stay on this computer.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from pathlib import Path

import cv2

ROOT = Path(__file__).resolve().parents[1]
DAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
WINDOW = "Guardian test capture"

# (what to do, compartments removed, compartments added). The box starts with all 7 full.
PILL_STEPS = [
    ("Take ALL contents out of Mon", ["Mon"], []),
    ("Take ALL contents out of Thu", ["Thu"], []),
    ("Take ALL contents out of Sun", ["Sun"], []),
    ("Take out Tue AND Wed", ["Tue", "Wed"], []),
    ("Put pills back into Mon (a refill)", [], ["Mon"]),
    ("Touch the box, change nothing", [], []),
    ("Change the light (lamp or shade), change nothing", [], []),
    ("Take ALL contents out of Fri", ["Fri"], []),
    ("Refill Tue, Wed and Thu", [], ["Tue", "Wed", "Thu"]),
    ("Take out Mon, Tue, Wed AND Thu", ["Mon", "Tue", "Wed", "Thu"], []),
    ("Refill all empty compartments", [], ["Mon", "Tue", "Wed", "Thu", "Fri", "Sun"]),
    ("Take ALL contents out of Sat", ["Sat"], []),
]

# (what to put in view, items that are in view)
ITEM_STEPS = [
    ("Only GLASSES on the desk, close", ["glasses"]),
    ("Only GLASSES, farther away or turned", ["glasses"]),
    ("Only KEYS, close", ["keys"]),
    ("Only KEYS, farther away", ["keys"]),
    ("Only WALLET, close", ["wallet"]),
    ("Only WALLET, farther away", ["wallet"]),
    ("Only PHONE, close", ["phone"]),
    ("Only PHONE, farther away", ["phone"]),
    ("GLASSES and KEYS together", ["glasses", "keys"]),
    ("WALLET and PHONE together", ["wallet", "phone"]),
    ("NONE of the four items in view", []),
    ("NONE of them, but other small things (cup, pen)", []),
]


class Camera:
    def __init__(self, source: int):
        self.cap = cv2.VideoCapture(source, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(source)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            raise SystemExit("Cannot read the camera. Close other programs that use it (including Guardian).")
        if frame.shape[1] > 960:  # same size as Guardian sees
            frame = cv2.resize(frame, (960, int(frame.shape[0] * 960 / frame.shape[1])))
        return frame


def text(img, line: str, row: int, color=(255, 255, 255)) -> None:
    y = 28 + row * 28
    cv2.putText(img, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, line, (12, y), cv2.FONT_HERSHEY_SIMPLEX, 0.65, color, 1, cv2.LINE_AA)


def draw_box(img, zone) -> None:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = int(zone[0] * w), int(zone[1] * h), int(zone[2] * w), int(zone[3] * h)
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    for i, day in enumerate(DAYS):
        x = x1 + (x2 - x1) * i // 7
        cv2.line(img, (x, y1), (x, y2), (0, 255, 0), 1)
        cv2.putText(img, day, (x + 4, max(14, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1, cv2.LINE_AA)


def wait_key(cam: Camera, lines, zone=None) -> tuple[str, object]:
    """Shows the live picture with instructions until SPACE, S or Q. Returns the clean frame."""
    while True:
        frame = cam.read()
        view = frame.copy()
        if zone:
            draw_box(view, zone)
        for row, (line, color) in enumerate(lines):
            text(view, line, row, color)
        cv2.imshow(WINDOW, view)
        key = cv2.waitKey(30) & 0xFF
        if key == ord(" "):
            return "ok", frame
        if key in (ord("s"), ord("q")):
            return chr(key), None


def select_zone(cam: Camera) -> list[float]:
    white, yellow = (255, 255, 255), (0, 255, 255)
    action, frame = wait_key(cam, [("Place the 7-compartment box in view, all compartments open and full.", white),
                                   ("Then press SPACE.", yellow)])
    if action == "q":
        raise SystemExit(0)
    x, y, w, h = cv2.selectROI(WINDOW, frame, showCrosshair=False)
    if not w or not h:
        raise SystemExit("No box selected.")
    fh, fw = frame.shape[:2]
    return [round(x / fw, 3), round(y / fh, 3), round((x + w) / fw, 3), round((y + h) / fh, 3)]


def main() -> None:
    ap = argparse.ArgumentParser(description="Capture real test examples")
    ap.add_argument("--set", choices=["tune", "test"], required=True)
    ap.add_argument("--source", type=int, default=0)
    args = ap.parse_args()

    out = ROOT / "eval_data" / args.set
    out.mkdir(parents=True, exist_ok=True)
    manifest_path = out / "manifest.json"
    data = json.loads(manifest_path.read_text()) if manifest_path.exists() else {"pills": {}, "items": {}, "zone": None}

    def save() -> None:
        manifest_path.write_text(json.dumps(data, indent=2))

    cam = Camera(args.source)
    white, yellow, green = (255, 255, 255), (0, 255, 255), (0, 255, 0)
    if not data["zone"]:
        data["zone"] = select_zone(cam)
        save()
    zone = data["zone"]

    action, _ = wait_key(cam, [("The label 'Mon' on screen must sit on your Monday compartment.", white),
                               ("Turn the box if needed. All 7 full. Press SPACE.", yellow)], zone)
    if action == "q":
        return
    for n, (what, removed, added) in enumerate(PILL_STEPS, 1):
        key = str(n)
        if key in data["pills"]:
            continue
        title = (f"Pill step {n}/{len(PILL_STEPS)}: {what}", green)
        action, before = wait_key(cam, [title, ("1) Hands OUT of view, press SPACE (before)", yellow)], zone)
        if action == "ok":
            cv2.waitKey(400)
            action, after = wait_key(cam, [title, ("2) Do it, hands OUT of view, press SPACE (after)", yellow)], zone)
        if action == "q":
            return
        if action == "s":
            continue
        cv2.imwrite(str(out / f"pill{n:02d}_before.png"), before)
        cv2.imwrite(str(out / f"pill{n:02d}_after.png"), after)
        data["pills"][key] = {"what": what, "removed": removed, "added": added}
        save()

    for n, (what, present) in enumerate(ITEM_STEPS, 1):
        key = str(n)
        if key in data["items"]:
            continue
        action, frame = wait_key(cam, [(f"Item photo {n}/{len(ITEM_STEPS)}: {what}", green),
                                       ("Remove the other items. Press SPACE.", yellow)])
        if action == "q":
            return
        if action == "s":
            continue
        cv2.imwrite(str(out / f"item{n:02d}.png"), frame)
        data["items"][key] = {"what": what, "present": present}
        save()

    if args.set == "test" and not (out / "stillness.npz").exists():
        action, _ = wait_key(cam, [("Last: 3 minutes of normal desk use. Only tiny thumbnails are kept.", white),
                                   ("Work, move things now and then, step away once. Press SPACE.", yellow)])
        if action == "ok":
            record_thumbnails(cam, out / "stillness.npz", 180)
    print("Done. Saved in", out)


def record_thumbnails(cam: Camera, path: Path, seconds: int) -> None:
    """One 160x90 grey thumbnail every 2 s: enough to measure how often the motion gate would run."""
    import numpy as np

    thumbs, start, due = [], time.time(), 0.0
    while time.time() - start < seconds:
        frame = cam.read()
        if time.time() >= due:
            due = time.time() + 2
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            thumbs.append(cv2.resize(gray, (160, 90), interpolation=cv2.INTER_AREA))
        view = frame.copy()
        text(view, f"Normal desk use... {int(seconds - (time.time() - start))} s left (Q stops)", 0, (0, 255, 255))
        cv2.imshow(WINDOW, view)
        if cv2.waitKey(30) & 0xFF == ord("q"):
            break
    np.savez_compressed(path, thumbs=np.array(thumbs))


if __name__ == "__main__":
    main()

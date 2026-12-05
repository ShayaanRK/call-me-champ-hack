"""Draw zones on a camera frame and print them as config.yaml lines.

    python tools/roi_picker.py --source 0
    python tools/roi_picker.py --source rtsp://user:pass@192.168.1.21:554/stream1

Drag a rectangle, press ENTER/SPACE to accept it, type its name in the console
(stove, pillbox, door, kitchen, bed, sofa, or a place name like "nightstand"),
then draw the next one. Press ESC in the picker window when done.
"""
from __future__ import annotations

import argparse
import os

import cv2


def grab(source):
    src = int(source) if str(source).isdigit() else source
    cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if isinstance(src, int) and os.name == "nt" else cv2.VideoCapture(src)
    frame = None
    for _ in range(15):  # let the webcam adjust exposure
        ok, f = cap.read()
        if ok:
            frame = f
    cap.release()
    if frame is None:
        raise SystemExit(f"Could not read a frame from {source!r}")
    return frame


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True)
    ap.add_argument("--width", type=int, default=960)
    args = ap.parse_args()

    frame = grab(args.source)
    if frame.shape[1] > args.width:
        s = args.width / frame.shape[1]
        frame = cv2.resize(frame, (args.width, int(frame.shape[0] * s)))
    h, w = frame.shape[:2]
    canvas = frame.copy()
    zones = {}
    while True:
        x, y, bw, bh = cv2.selectROI("Draw a zone (ENTER to accept, ESC when finished)", canvas, showCrosshair=False)
        if bw == 0 or bh == 0:
            break
        name = input("Zone name (stove/pillbox/door/kitchen/bed/sofa or a place name): ").strip() or f"zone{len(zones) + 1}"
        zones[name] = [round(x / w, 3), round(y / h, 3), round((x + bw) / w, 3), round((y + bh) / h, 3)]
        cv2.rectangle(canvas, (x, y), (x + bw, y + bh), (0, 255, 0), 2)
        cv2.putText(canvas, name, (x + 4, y + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    cv2.destroyAllWindows()

    special = {"stove", "pillbox", "door", "kitchen", "bed", "sofa"}
    print("\n# paste under your camera in config.yaml")
    print("    zones:")
    for k, v in zones.items():
        if k in special:
            print(f"      {k}: {v}")
    places = {k: v for k, v in zones.items() if k not in special}
    if places:
        print("    places:")
        for k, v in places.items():
            print(f"      {k}: {v}")


if __name__ == "__main__":
    main()

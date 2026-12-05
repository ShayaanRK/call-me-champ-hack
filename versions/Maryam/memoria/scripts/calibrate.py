"""Interactive calibration: draw home zones or pillbox compartments on the live camera image.

    python -m scripts.calibrate zones      # desk, table, shelf, entrance...
    python -m scripts.calibrate pillbox    # AM, PM, MON, TUE... (also captures the 'closed' reference)

Mouse: drag to draw a rectangle, then type its name in the terminal.
Keys:  u = undo last   c = clear all   s = save & quit   q = quit without saving
For the pillbox: make sure all compartments are CLOSED and FULL when you press 's' —
that frame becomes the reference image.
"""
from __future__ import annotations

import argparse
import sys

import cv2

from memora.config import Settings, load_json, save_json

WIN = "MEMORA calibration"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["zones", "pillbox"])
    ap.add_argument("--source", help="camera index or video path")
    args = ap.parse_args()

    s = Settings.load()
    src = args.source if args.source is not None else s["camera"]["source"]
    src = int(src) if str(src).isdigit() else src
    cap = cv2.VideoCapture(src, cv2.CAP_DSHOW) if isinstance(src, int) and hasattr(cv2, "CAP_DSHOW") else cv2.VideoCapture(src)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, s["camera"].get("width", 1280))
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, s["camera"].get("height", 720))
    if not cap.isOpened():
        sys.exit(f"Cannot open video source {src!r}")

    cfg_key = "zones" if args.mode == "zones" else "pillbox"
    list_key = "zones" if args.mode == "zones" else "compartments"
    existing = load_json(s.path(cfg_key), {}) or {}
    rects: list[dict] = list(existing.get(list_key, []))
    drag = {"start": None, "cur": None, "done": None}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            drag["start"], drag["cur"] = (x, y), (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and drag["start"]:
            drag["cur"] = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and drag["start"]:
            drag["done"] = (drag["start"], (x, y))
            drag["start"] = drag["cur"] = None

    cv2.namedWindow(WIN)
    cv2.setMouseCallback(WIN, on_mouse)
    print(__doc__)
    frame = None
    while True:
        ok, f = cap.read()
        if ok:
            frame = f
        if frame is None:
            continue
        h, w = frame.shape[:2]
        view = frame.copy()
        for r in rects:
            x1, y1, x2, y2 = r["rect"]
            p1, p2 = (int(x1 * w), int(y1 * h)), (int(x2 * w), int(y2 * h))
            cv2.rectangle(view, p1, p2, (0, 200, 255), 2)
            cv2.putText(view, r["name"], (p1[0] + 4, p1[1] + 18), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
        if drag["start"] and drag["cur"]:
            cv2.rectangle(view, drag["start"], drag["cur"], (0, 255, 0), 1)
        cv2.putText(view, f"{args.mode}: drag=draw  u=undo  c=clear  s=save  q=quit", (10, h - 12),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.imshow(WIN, view)

        if drag["done"]:
            (ax, ay), (bx, by) = drag["done"]
            drag["done"] = None
            if abs(bx - ax) > 8 and abs(by - ay) > 8:
                name = input("Name for this area (empty = cancel): ").strip()
                if name:
                    rects.append({"name": name, "rect": [round(min(ax, bx) / w, 4), round(min(ay, by) / h, 4),
                                                         round(max(ax, bx) / w, 4), round(max(ay, by) / h, 4)]})
        key = cv2.waitKey(30) & 0xFF
        if key == ord("u") and rects:
            rects.pop()
        elif key == ord("c"):
            rects.clear()
        elif key == ord("q"):
            print("Quit without saving.")
            break
        elif key == ord("s"):
            existing[list_key] = rects
            save_json(s.path(cfg_key), existing)
            print(f"Saved {len(rects)} {list_key} to {s.path(cfg_key)}")
            if args.mode == "pillbox":
                ref = s.path("pillbox_reference")
                ref.parent.mkdir(parents=True, exist_ok=True)
                cv2.imwrite(str(ref), frame)
                print(f"Saved pillbox reference image to {ref}")
            break
    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()

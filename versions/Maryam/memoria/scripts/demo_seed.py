"""Fill the local database with a realistic day of observations, so the dashboard and the
question answering can be demoed without a camera.

    python -m scripts.demo_seed            # adds demo data
    python -m scripts.demo_seed --reset    # deletes the database first
    python main.py --no-camera             # then open http://127.0.0.1:8000
"""
from __future__ import annotations

import argparse
import time
from datetime import datetime

from memora.config import Settings
from memora.db import Database


def at(h: int, m: int) -> float:
    n = datetime.now()
    return n.replace(hour=h, minute=m, second=0, microsecond=0).timestamp()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--reset", action="store_true")
    args = ap.parse_args()
    s = Settings.load()
    path = s.path("db")
    if args.reset and path.exists():
        path.unlink()
    db = Database(path)
    now = time.time()

    def obj(label, ts, event, frm, to):
        if ts > now:
            return
        db.add_object_event(label, event, frm, to, 0.8, ts=ts)
        db.upsert_object_state(label, to or frm, ts, ts, 0.8, "[]")

    obj("glasses", at(7, 40), "appeared", None, "shelf")
    obj("glasses", at(9, 5), "moved", "shelf", "desk")
    obj("keys", at(8, 15), "appeared", None, "entrance")
    obj("keys", at(11, 30), "moved", "entrance", "table")
    obj("phone", at(10, 2), "appeared", None, "desk")
    obj("phone", at(12, 45), "moved", "desk", "table")
    obj("wallet", at(8, 50), "appeared", None, "entrance")

    for ts, comp, ev in [(at(8, 12), "AM", "opened"), (at(8, 13), "AM", "closed")]:
        if ts <= now:
            db.add_pillbox_event(comp, ev, 35.0, ts=ts)
    print(f"Demo data written to {path}")


if __name__ == "__main__":
    main()

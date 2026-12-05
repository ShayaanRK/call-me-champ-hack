"""Unit tests for the logic that does not need a camera or a YOLO model."""
from __future__ import annotations

import re
from datetime import datetime, timedelta

import cv2
import numpy as np
import pytest

from memora.assistant import Assistant
from memora.db import Database
from memora.medication import ACKNOWLEDGED, ACTIVITY, NO_ACTIVITY, UPCOMING, MedicationTracker
from memora.vision.detector import Detection
from memora.vision.object_memory import ObjectMemory
from memora.vision.pillbox import PillboxMonitor
from memora.vision.zones import Rect, ZoneMap

W, H = 1000, 1000
ZONES = ZoneMap.from_cfg({"zones": [
    {"name": "desk", "rect": [0, 0.5, 0.5, 1]},
    {"name": "table", "rect": [0.5, 0.5, 1, 1]},
]})
MEM_CFG = {"zone_confirm_frames": 3, "visible_timeout_s": 3, "lost_timeout_s": 10, "state_write_interval_s": 0}


def det(label, x, y, conf=0.9):
    return Detection(1, label, conf, (x - 10, y - 10, x + 10, y + 10))


@pytest.fixture
def db():
    return Database(":memory:")


# ---------------------------------------------------------------- Module A
def test_object_requires_confirmation_then_moves(db):
    mem = ObjectMemory(db, ZONES, MEM_CFG)
    t = 1000.0
    for i in range(2):
        assert mem.update([det("glasses", 200, 800)], W, H, now=t + i) == []
    ev = mem.update([det("glasses", 200, 800)], W, H, now=t + 2)
    assert ev and ev[0]["event"] == "appeared" and ev[0]["zone"] == "desk"

    # A single flickering frame in another zone does not count as a move.
    assert mem.update([det("glasses", 800, 800)], W, H, now=t + 3) == []
    assert mem.update([det("glasses", 200, 800)], W, H, now=t + 4) == []
    # A sustained presence does.
    evs = [mem.update([det("glasses", 800, 800)], W, H, now=t + 5 + i) for i in range(3)]
    assert evs[-1][0]["event"] == "moved" and evs[-1][0]["from"] == "desk" and evs[-1][0]["zone"] == "table"
    assert db.get_object_state("glasses")["zone"] == "table"


def test_lost_from_view_keeps_last_location(db):
    mem = ObjectMemory(db, ZONES, MEM_CFG)
    for i in range(3):
        mem.update([det("keys", 800, 800)], W, H, now=100 + i)
    ev = mem.update([], W, H, now=150)
    assert ev[0]["event"] == "lost_from_view"
    assert db.get_object_state("keys")["zone"] == "table"
    assert not mem.is_visible("keys", now=150)


def test_memory_resumes_from_db(db):
    mem = ObjectMemory(db, ZONES, MEM_CFG)
    for i in range(3):
        mem.update([det("phone", 200, 800)], W, H, now=10 + i)
    mem2 = ObjectMemory(db, ZONES, MEM_CFG)  # simulated restart
    evs = [mem2.update([det("phone", 800, 800)], W, H, now=50 + i) for i in range(3)]
    assert evs[-1][0]["event"] == "moved" and evs[-1][0]["from"] == "desk"


def test_unmarked_area():
    assert ZONES.zone_for_bbox((480, 10, 520, 30), W, H) == "an unmarked area"


# ---------------------------------------------------------------- Module B
def _frame(open_comp: bool = False):
    img = np.full((200, 400, 3), 90, np.uint8)
    for x in (0, 100, 200, 300):
        cv2.rectangle(img, (x + 20, 40), (x + 80, 160), (200, 200, 200), -1)   # closed lids
    if open_comp:
        cv2.rectangle(img, (120, 40), (180, 160), (30, 30, 30), -1)            # compartment B open
        cv2.circle(img, (150, 100), 15, (255, 255, 255), -1)
    return img


COMPS = [Rect(n, i * 0.25, 0, (i + 1) * 0.25, 1) for i, n in enumerate("ABCD")]
PB_CFG = {"change_threshold": 15, "open_confirm_frames": 3, "close_confirm_frames": 3, "occlusion_ratio": 0.6}


def test_pillbox_open_close_events(db):
    pb = PillboxMonitor(db, COMPS, PB_CFG)
    pb.set_reference(_frame())
    events = []
    for i in range(5):
        events += pb.update(_frame(open_comp=True), now=i)
    for i in range(5):
        events += pb.update(_frame(), now=10 + i)
    assert [(e["compartment"], e["event"]) for e in events] == [("B", "opened"), ("B", "closed")]


def test_pillbox_ignores_occlusion(db):
    pb = PillboxMonitor(db, COMPS, PB_CFG)
    pb.set_reference(_frame())
    hand = _frame()
    hand[:, :350] = np.random.default_rng(0).integers(0, 255, (200, 350, 3), dtype=np.uint8)
    events = []
    for i in range(10):
        events += pb.update(hand, now=i)
    assert events == [] and pb.occluded


def test_pillbox_robust_to_global_brightness(db):
    pb = PillboxMonitor(db, COMPS, PB_CFG)
    pb.set_reference(_frame())
    brighter = cv2.add(_frame(), np.full((200, 400, 3), 40, np.uint8))
    assert sum(len(pb.update(brighter, now=i)) for i in range(10)) == 0


# ---------------------------------------------------------------- schedule
SCHEDULE = {"doses": [{"id": "morning", "label": "Morning medication", "time": "08:00", "compartment": "AM", "window_min": 60}]}


def _ts(h, m):
    return datetime.now().replace(hour=h, minute=m, second=0, microsecond=0).timestamp()


def test_schedule_states_and_reminder(db):
    meds = MedicationTracker(db, SCHEDULE, {"reminder_grace_min": 15})
    assert meds.status_for_day(now=_ts(6, 0))[0]["status"] == UPCOMING
    assert meds.status_for_day(now=_ts(8, 30))[0]["status"] == NO_ACTIVITY
    created = meds.check_reminders(now=_ts(8, 30))
    assert len(created) == 1 and meds.check_reminders(now=_ts(8, 31)) == []  # once per day
    db.acknowledge("morning", datetime.now().date().isoformat())
    assert meds.status_for_day(now=_ts(8, 40))[0]["status"] == ACKNOWLEDGED
    assert db.open_reminders() == []


def test_activity_never_claims_taken(db):
    meds = MedicationTracker(db, SCHEDULE, {})
    db.add_pillbox_event("AM", "opened", 30, ts=_ts(8, 5))
    s = meds.status_for_day(now=_ts(8, 30))[0]
    assert s["status"] == ACTIVITY
    assert "does not confirm" in s["message"]
    ans = Assistant(db, meds).answer("Did I take my pills?")["answer"]
    assert not re.search(r"\byou (have )?took\b|\bwas taken\b|\bhave taken\b", ans.lower().replace("not confirm the medication was actually taken", ""))
    assert "does not confirm" in ans


# ---------------------------------------------------------------- assistant
def test_assistant_where_last_seen_vs_now(db):
    now = datetime.now().timestamp()
    db.upsert_object_state("glasses", "desk", now - 600, now - 600, 0.9, "[]")
    a = Assistant(db, None, visible_timeout_s=5)
    r = a.answer("Where are my specs?", now=now)
    assert r["object"] == "glasses" and "last saw" in r["answer"] and "desk" in r["answer"]
    db.upsert_object_state("glasses", "desk", now - 1, now - 600, 0.9, "[]")
    assert "right now" in a.answer("where are my glasses", now=now)["answer"]


def test_assistant_unknown_and_unseen(db):
    a = Assistant(db, None, supported=["glasses", "keys"])
    assert "haven't seen" in a.answer("Where are my keys?")["answer"]
    assert "not able to recognize" in a.answer("where is my wallet")["answer"]
    assert a.answer("hello there")["intent"] == "unknown"
    assert a.answer("When was my phone last detected?")["intent"] == "when"

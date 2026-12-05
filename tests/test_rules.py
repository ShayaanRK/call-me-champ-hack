"""Rule tests with synthetic frames and fake detections (no camera, no model download)."""
from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guardian.clock import in_window, parse_hhmm  # noqa: E402
from guardian.config import DEFAULT_RULES, _merge  # noqa: E402
from guardian.monitors.fall import FallMonitor, is_lying  # noqa: E402
from guardian.monitors.night_exit import NightExitMonitor  # noqa: E402
from guardian.monitors.objects import ObjectMonitor  # noqa: E402
from guardian.monitors.pills import PillMonitor, cell_changes  # noqa: E402
from guardian.monitors.stove import StoveMonitor, hot_pixel_ratio  # noqa: E402
from guardian.store import Store  # noqa: E402
from guardian.vision import DetectedObject, Person  # noqa: E402

W, H = 640, 360


class FakeClock:
    def __init__(self, t):
        self.t = t
        self.shifted = False

    def now(self):
        return self.t


class FakeAlerts:
    def __init__(self):
        self.sent = []

    def raise_alert(self, kind, severity, title, message, camera=None, frame=None, key=None, cooldown_s=None):
        self.sent.append((kind, severity, title, message))
        return True

    def notify(self, kind, title, message, camera=None, frame=None, severity="info"):
        self.sent.append((kind, severity, title, message))

    def save_snapshot(self, frame, tag):
        return f"snapshots/{tag}.jpg"

    def reset_cooldown(self, key):
        pass

    def kinds(self):
        return [s[0] for s in self.sent]


class FakeVLM:
    available = False


class FakeUnit:
    def __init__(self, zones=None, places=None):
        self.id = "cam"
        self.name = "Test room"
        self.cfg = {"zones": zones or {}, "places": places or {}}


class FakeApp:
    def __init__(self, tmp_path, now, rules=None):
        self.cfg = {"patient_name": "Mom", "rules": _merge(DEFAULT_RULES, rules or {})}
        self.clock = FakeClock(now)
        self.store = Store(tmp_path / "t.db")
        self.alerts = FakeAlerts()
        self.vlm = FakeVLM()
        self.data_dir = tmp_path
        self.last_seen_any = None

    def last_person_seen_any(self):
        return self.last_seen_any


def blank():
    return np.full((H, W, 3), 90, np.uint8)


def kpts_standing(x=320, top=60):
    k = np.zeros((17, 3), np.float32)
    k[:, 2] = 0.9
    k[0] = (x, top, 0.9)
    k[5], k[6] = (x - 25, top + 50, 0.9), (x + 25, top + 50, 0.9)
    k[11], k[12] = (x - 20, top + 150, 0.9), (x + 20, top + 150, 0.9)
    return k


def kpts_lying(y=300, left=150):
    k = np.zeros((17, 3), np.float32)
    k[:, 2] = 0.9
    k[0] = (left, y, 0.9)
    k[5], k[6] = (left + 50, y - 10, 0.9), (left + 50, y + 10, 0.9)
    k[11], k[12] = (left + 170, y - 8, 0.9), (left + 170, y + 8, 0.9)
    return k


STANDING = Person(np.array([280, 50, 360, 330], np.float32), 0.9, kpts_standing())
LYING = Person(np.array([140, 270, 400, 335], np.float32), 0.9, kpts_lying())


# --------------------------------------------------------------------------- helpers
def test_time_window_crosses_midnight():
    s, e = parse_hhmm("22:00"), parse_hhmm("06:00")
    assert in_window(parse_hhmm("03:00"), s, e)
    assert in_window(parse_hhmm("23:30"), s, e)
    assert not in_window(parse_hhmm("12:00"), s, e)


def test_lying_posture_geometry():
    rules = DEFAULT_RULES["fall"]
    assert is_lying(LYING, rules)[0]
    assert not is_lying(STANDING, rules)[0]
    no_kpts = Person(np.array([100, 280, 400, 340], np.float32), 0.9, None)
    assert is_lying(no_kpts, rules)[0]


def test_close_up_head_and_shoulders_is_not_a_fall():
    rules = DEFAULT_RULES["fall"]
    kpts = np.zeros((17, 3), np.float32)
    kpts[[0, 5, 6], 2] = 0.9  # face and shoulders only
    seated = Person(np.array([140, 70, 540, H], np.float32), 0.9, kpts)  # cut off by the frame
    assert not is_lying(seated, rules, (H, W, 3))[0]
    behind_table = Person(np.array([140, 70, 540, 300], np.float32), 0.9, kpts)  # 1.7:1
    assert not is_lying(behind_table, rules, (H, W, 3))[0]


def test_no_escalation_once_the_person_looks_upright_again(tmp_path):
    t0 = datetime(2026, 12, 5, 14, 0, 0)
    app = FakeApp(tmp_path, t0, {"fall": {"escalate_seconds": 20}})
    m = FallMonitor(FakeUnit(), app)
    for i in range(76):   # on the floor for 19 s
        m.process(blank(), [LYING], None, t0 + timedelta(seconds=i * 0.25))
    for i in range(40):   # stands up just before the escalation time
        m.process(blank(), [STANDING], None, t0 + timedelta(seconds=19 + i * 0.25))
    assert "fall_escalation" not in app.alerts.kinds()
    assert "fall_resolved" in app.alerts.kinds()


# --------------------------------------------------------------------------- falls
def test_fall_alarm_after_confirmation_and_recovery(tmp_path):
    t0 = datetime(2026, 12, 5, 14, 0, 0)
    app = FakeApp(tmp_path, t0)
    m = FallMonitor(FakeUnit(), app)
    f = blank()
    for i in range(3):
        m.process(f, [STANDING], None, t0 + timedelta(seconds=i * 0.25))
    for i in range(1, 30):
        m.process(f, [LYING], None, t0 + timedelta(seconds=1 + i * 0.25))
    assert "fall" in app.alerts.kinds()
    later = t0 + timedelta(seconds=20)
    for i in range(20):
        m.process(f, [STANDING], None, later + timedelta(seconds=i * 0.25))
    assert "fall_resolved" in app.alerts.kinds()


def test_lying_in_bed_is_not_a_fall(tmp_path):
    t0 = datetime(2026, 12, 5, 23, 0, 0)
    app = FakeApp(tmp_path, t0)
    m = FallMonitor(FakeUnit(zones={"bed": [0.1, 0.6, 0.8, 1.0]}), app)
    for i in range(80):
        m.process(blank(), [LYING], None, t0 + timedelta(seconds=i * 0.25))
    assert "fall" not in app.alerts.kinds()


def test_losing_sight_of_a_fallen_person_is_not_recovery(tmp_path):
    t0 = datetime(2026, 12, 5, 14, 0, 0)
    app = FakeApp(tmp_path, t0)
    m = FallMonitor(FakeUnit(), app)
    for i in range(30):
        m.process(blank(), [LYING], None, t0 + timedelta(seconds=i * 0.25))
    for i in range(280):  # detector loses them for 70 s
        m.process(blank(), [], None, t0 + timedelta(seconds=8 + i * 0.25))
    assert "fall_resolved" not in app.alerts.kinds()
    assert "fall_escalation" in app.alerts.kinds()


def test_rotated_detections_map_back_and_dedupe():
    import cv2

    from guardian.vision import dedupe, unrotate

    frame = np.zeros((H, W), np.uint8)
    frame[100:140, 50:250] = 255  # a horizontal "body"
    for code in (cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE):
        ys, xs = np.nonzero(cv2.rotate(frame, code))
        turned = Person(np.array([xs.min(), ys.min(), xs.max() + 1, ys.max() + 1], np.float32), 0.9, None)
        assert np.allclose(unrotate(turned, code, W, H).box, [50, 100, 250, 140], atol=1)
    weak = Person(LYING.box + 3, 0.4, None)
    assert dedupe([weak, LYING, STANDING]) == [LYING, STANDING]


# --------------------------------------------------------------------------- night exit
def test_night_door_alarm_and_left_home(tmp_path):
    t0 = datetime(2026, 12, 5, 3, 0, 0)
    app = FakeApp(tmp_path, t0)
    m = NightExitMonitor(FakeUnit(zones={"door": [0.35, 0.0, 0.65, 1.0]}), app)
    for i in range(20):
        m.process(blank(), [STANDING], None, t0 + timedelta(seconds=i * 0.25))
    assert "night_exit" in app.alerts.kinds()
    # lingers 40 s, then walks out: nobody seen anywhere afterwards
    app.last_seen_any = t0 + timedelta(seconds=40)
    for i in range(1, 8):
        m.process(blank(), [], None, t0 + timedelta(minutes=i))
        m.tick(t0 + timedelta(minutes=i))
    assert "left_home" in app.alerts.kinds()


def test_door_during_day_is_ignored(tmp_path):
    t0 = datetime(2026, 12, 5, 15, 0, 0)
    app = FakeApp(tmp_path, t0)
    m = NightExitMonitor(FakeUnit(zones={"door": [0.35, 0.0, 0.65, 1.0]}), app)
    for i in range(40):
        m.process(blank(), [STANDING], None, t0 + timedelta(seconds=i * 0.25))
    assert app.alerts.sent == []


# --------------------------------------------------------------------------- stove
def stove_frame(on: bool):
    f = blank()
    if on:
        f[260:340, 480:600] = (0, 80, 255)  # bright orange glow (BGR)
    return f


def test_hot_pixel_ratio():
    roi_on = stove_frame(True)[250:350, 470:610]
    assert hot_pixel_ratio(roi_on) > 0.5
    assert hot_pixel_ratio(stove_frame(False)[250:350, 470:610]) == 0.0


def test_stove_unattended_alarm(tmp_path):
    t0 = datetime(2026, 12, 5, 12, 0, 0)
    app = FakeApp(tmp_path, t0, {"stove": {"unattended_minutes": 2}})
    m = StoveMonitor(FakeUnit(zones={"stove": [0.7, 0.65, 1.0, 1.0]}), app)
    # cooking with someone present: no alarm
    for i in range(20):
        m.process(stove_frame(True), [STANDING], None, t0 + timedelta(seconds=i * 6))
    assert "stove" not in app.alerts.kinds()
    # person leaves, stove stays on for > 2 min
    t1 = t0 + timedelta(minutes=2)
    for i in range(40):
        m.process(stove_frame(True), [], None, t1 + timedelta(seconds=i * 5))
    assert "stove" in app.alerts.kinds()
    # turned off
    for i in range(20):  # the heat reading is smoothed, so "off" takes a few seconds
        m.process(stove_frame(False), [], None, t1 + timedelta(minutes=5, seconds=i))
    assert "stove_off" in app.alerts.kinds()


def test_stove_alarm_repeats_and_ai_failure_still_alarms(tmp_path):
    from concurrent.futures import ThreadPoolExecutor

    from guardian.vlm import VLM

    class NoCredentials:
        class beta:
            class messages:
                @staticmethod
                def create(**kwargs):
                    raise TypeError("Could not resolve authentication method")

    vlm = VLM({"enabled": False})
    import anthropic

    vlm.enabled, vlm.client, vlm._anthropic = True, NoCredentials(), anthropic
    vlm.pool = ThreadPoolExecutor(max_workers=1)

    t0 = datetime(2026, 12, 5, 12, 0, 0)
    app = FakeApp(tmp_path, t0, {"stove": {"unattended_minutes": 1, "repeat_minutes": 5}})
    app.vlm = vlm
    m = StoveMonitor(FakeUnit(zones={"stove": [0.7, 0.65, 1.0, 1.0]}), app)
    for i in range(80):  # 13 minutes, nobody there
        m.process(stove_frame(True), [], None, t0 + timedelta(seconds=i * 10))
        if m.pending:
            m.pending[0].result()
    assert app.alerts.kinds().count("stove") == 3


# --------------------------------------------------------------------------- pills
def pillbox_frame(full: list[bool], hand: bool = False):
    f = blank()
    x0, y0, cw, ch = 100, 200, 60, 60
    for i, has in enumerate(full):
        x = x0 + i * cw
        f[y0:y0 + ch, x:x + cw - 4] = (230, 230, 230)
        if has:
            f[y0 + 15:y0 + 45, x + 12:x + 44] = (40, 40, 200)  # red pills
    if hand:
        f[180:280, 200:330] = (120, 160, 210)
    return f


PILL_ZONE = [100 / W, 200 / H, 520 / W, 260 / H]


def test_cell_changes_finds_emptied_compartment():
    before = pillbox_frame([True] * 7)[200:260, 100:520]
    after = pillbox_frame([False] + [True] * 6)[200:260, 100:520]
    ch = cell_changes(before, after, 1, 7)
    assert int(ch.argmax()) == 0
    assert ch[0, 0] > 14 > ch[0, 3]


def _take_pills(m, start, emptied_index, full):
    t = start
    for _ in range(5):
        m.process(pillbox_frame(full), [], None, t)
        t += timedelta(seconds=0.5)
    for i in range(6):
        m.process(pillbox_frame(full, hand=(i % 2 == 0)), [], None, t)
        t += timedelta(seconds=0.5)
    full[emptied_index] = False
    for _ in range(12):
        m.process(pillbox_frame(full), [], None, t)
        t += timedelta(seconds=0.5)
    return t


def test_pills_dose_logged_then_double_dose(tmp_path):
    t0 = datetime(2026, 12, 7, 8, 5, 0)  # a Monday
    app = FakeApp(tmp_path, t0)
    m = PillMonitor(FakeUnit(zones={"pillbox": PILL_ZONE}), app)
    full = [True] * 7
    _take_pills(m, t0, 0, full)  # Monday compartment
    doses = app.store.doses_between(t0 - timedelta(hours=1), t0 + timedelta(hours=1))
    assert len(doses) == 1 and doses[0]["compartment"] == "Mon"
    assert "dose_taken" in app.alerts.kinds()
    _take_pills(m, t0 + timedelta(minutes=30), 1, full)  # Tuesday's, 30 min later
    assert "double_dose" in app.alerts.kinds()


def test_pills_wrong_day(tmp_path):
    t0 = datetime(2026, 12, 7, 8, 5, 0)  # Monday
    app = FakeApp(tmp_path, t0)
    m = PillMonitor(FakeUnit(zones={"pillbox": PILL_ZONE}), app)
    _take_pills(m, t0, 3, [True] * 7)  # Thursday compartment
    assert "wrong_day" in app.alerts.kinds()


def test_missed_dose(tmp_path):
    t0 = datetime(2026, 12, 7, 7, 0, 0)
    app = FakeApp(tmp_path, t0)
    m = PillMonitor(FakeUnit(zones={"pillbox": PILL_ZONE}), app)
    m.tick(t0)
    m.tick(datetime(2026, 12, 7, 8, 30))
    assert "missed_dose" not in app.alerts.kinds()
    m.tick(datetime(2026, 12, 7, 9, 1))
    assert "missed_dose" in app.alerts.kinds()
    n = len(app.alerts.sent)
    m.tick(datetime(2026, 12, 7, 9, 2))
    assert len(app.alerts.sent) == n  # only once


def test_dose_dated_later_neither_causes_nor_hides_a_double_dose(tmp_path):
    night = datetime(2026, 12, 7, 2, 55)
    app = FakeApp(tmp_path, night)
    m = PillMonitor(FakeUnit(zones={"pillbox": PILL_ZONE}), app)
    # a daytime rehearsal left a dose that is "in the future" for a --fake-time 02:55 run
    app.store.add_dose(night.replace(hour=14), "Mon", "cam", None, "pixel-diff", "rehearsal")
    m._register_dose(["Mon"], night, blank(), "pixel-diff", "first dose tonight")
    assert "double_dose" not in app.alerts.kinds()
    m._register_dose(["Mon"], night + timedelta(minutes=3), blank(), "pixel-diff", "again")
    assert "double_dose" in app.alerts.kinds()


# --------------------------------------------------------------------------- offline
class Ticks:
    t = 0.0

    def __call__(self):
        return self.t


def _http_error(status):
    import requests

    response = requests.Response()
    response.status_code = status
    return requests.HTTPError(f"{status} error", response=response)


def _sender(log, name, failures):
    def send(delayed):
        if failures:
            raise failures.pop(0)
        log.append((name, delayed))

    return send


def test_phone_alert_is_retried_until_it_gets_through():
    import requests

    from guardian.outbox import Outbox

    ticks, sent = Ticks(), []
    box = Outbox(clock=ticks)
    box.add("ntfy", _sender(sent, "fall", [requests.ConnectionError("offline"), _http_error(502)]), "critical")
    assert box.run_one() and box.waiting == 1
    assert not box.run_one()  # backing off
    ticks.t = 5
    assert box.run_one() and sent == []
    ticks.t = 15
    assert box.run_one()
    assert sent == [("fall", True)] and box.waiting == 0  # marked as delayed


def test_rejected_alert_is_dropped_and_critical_goes_first():
    from guardian.outbox import Outbox

    ticks, sent = Ticks(), []
    box = Outbox(clock=ticks)
    box.add("Telegram", _sender(sent, "bad token", [_http_error(401)]), "critical")
    box.run_one()
    assert box.items == []
    box.add("ntfy", _sender(sent, "dose taken", []), "ok")
    box.add("ntfy", _sender(sent, "missed dose", []), "high")
    box.add("ntfy", _sender(sent, "fall", []), "critical")
    while box.run_one():
        pass
    assert [name for name, _ in sent] == ["fall", "missed dose", "dose taken"]


def test_telegram_refusal_counts_as_not_sent(monkeypatch):
    import requests

    from guardian import alerts

    def refuse(*args, **kwargs):
        r = requests.Response()
        r.status_code = 429
        return r

    monkeypatch.setattr(alerts.requests, "post", refuse)
    with pytest.raises(requests.HTTPError):
        alerts.Telegram("token", "1").send("hello")


def test_critical_alarm_sounds_locally_and_survives_no_internet(tmp_path, monkeypatch):
    import threading
    import time

    import requests

    from guardian import alerts

    def offline(*args, **kwargs):
        raise requests.ConnectionError("no internet")

    monkeypatch.setattr(alerts.requests, "post", offline)
    cfg = {"alerts": {"telegram": {"bot_token": "", "chat_id": ""},
                      "ntfy": {"topic": "t", "server": "https://example.invalid"}}}
    clock = FakeClock(datetime(2026, 12, 5, 14, 0))
    manager = alerts.AlertManager(cfg, Store(tmp_path / "t.db"), clock, tmp_path)
    siren = threading.Event()
    manager.siren = siren.set
    manager.raise_alert("camera_offline", "high", "Camera offline", "x")
    assert not siren.wait(0.2)  # only critical alarms make noise
    manager.raise_alert("fall", "critical", "Possible fall", "x")
    assert siren.wait(2)
    deadline = time.time() + 3
    while manager.outbox.waiting < 2 and time.time() < deadline:
        time.sleep(0.05)
    assert manager.outbox.waiting == 2  # both kept for later


def test_ai_calls_give_up_quickly(monkeypatch):
    import anthropic

    from guardian.config import load_config
    from guardian.vlm import VLM

    seen = {}

    class Client:
        def __init__(self, **kwargs):
            seen.update(kwargs)

        class models:
            @staticmethod
            def retrieve(model):
                return None

    monkeypatch.setattr(anthropic, "Anthropic", Client)
    VLM(load_config(Path(__file__).resolve().parents[1] / "config.yaml")["vlm"])
    assert seen == {"max_retries": 0, "timeout": 20.0}


# --------------------------------------------------------------------------- camera watchdog
def test_dead_camera_raises_one_alarm_and_reports_recovery(tmp_path):
    from guardian.watchdog import CameraWatchdog

    alerts, unit = FakeAlerts(), FakeUnit()
    dog = CameraWatchdog(alerts, 30, started=1000.0)
    dog.check(unit, 1010.0, False, 1039.0)  # 29 s without a frame: still fine
    assert alerts.sent == []
    for t in (1040.0, 1041.0, 1200.0):
        dog.check(unit, 1010.0, False, t)
    assert alerts.kinds() == ["camera_offline"]
    dog.check(unit, 1201.0, False, 1201.5)
    assert alerts.kinds() == ["camera_offline", "camera_back"]
    dog.check(unit, 1201.0, False, 1240.0)  # dies again: a new alarm
    assert alerts.kinds()[-1] == "camera_offline"


def test_camera_that_never_connects_alarms_and_finished_files_do_not():
    from guardian.watchdog import CameraWatchdog

    alerts = FakeAlerts()
    dog = CameraWatchdog(alerts, 30, started=1000.0)
    dog.check(FakeUnit(), 0.0, True, 5000.0)   # a video file that was played once
    assert alerts.sent == []
    dog.check(FakeUnit(), 0.0, False, 1031.0)  # never delivered anything
    assert alerts.kinds() == ["camera_offline"]


def test_stale_frames_are_not_shown_or_searched_as_live():
    from types import SimpleNamespace

    from guardian.app import App

    live = SimpleNamespace(id="a", name="Hall", jpeg=b"1", raw=blank(), online=True)
    dead = SimpleNamespace(id="b", name="Bedroom", jpeg=b"2", raw=blank(), online=False)
    searched = {}
    vlm = SimpleNamespace(available=True, find_object=lambda item, frames: searched.update(frames))
    fake = SimpleNamespace(units=[live, dead], vlm=vlm)
    assert [name for name, _ in App.snapshot(fake)] == ["Hall"]
    App.find_live(fake, "keys")
    assert list(searched) == ["Hall"]


# --------------------------------------------------------------------------- demo config
def test_demo_config_avoids_the_stage_traps():
    from guardian.config import load_config
    from guardian.geometry import contains, rect_px

    cfg = load_config(Path(__file__).resolve().parents[1] / "config.demo.yaml")
    assert cfg["rules"]["stove"]["ai_confirm"] is False
    kitchen = rect_px(cfg["cameras"][0]["zones"]["kitchen"], W, H)
    assert not contains(kitchen, W * 0.45, H * 0.5)  # a presenter in the middle is not "at the stove"
    assert contains(kitchen, W * 0.8, H * 0.5)


# --------------------------------------------------------------------------- pills with the AI check
class AnsweringVLM:
    """Answers every pill check with `answer`; an Exception instance is raised instead."""
    available = True

    def __init__(self, answer):
        self.answer = answer

    def pillbox_change(self, *args):
        if isinstance(self.answer, Exception):
            raise self.answer
        return self.answer

    def submit(self, fn, *args):
        from concurrent.futures import Future

        future = Future()
        try:
            future.set_result(fn(*args))
        except Exception as e:
            future.set_exception(e)
        return future


def _ai_says(dose_taken, confidence, comps=("Mon",)):
    return {"dose_taken": dose_taken, "emptied_compartments": list(comps) if dose_taken else [],
            "lid_left_open": False, "confidence": confidence, "explanation": "x"}


def _ai_pill_check(tmp_path, answer, emptied=(0,), when=datetime(2026, 12, 7, 8, 5)):
    app = FakeApp(tmp_path, when)
    app.vlm = AnsweringVLM(answer)
    m = PillMonitor(FakeUnit(zones={"pillbox": PILL_ZONE}), app)
    before = pillbox_frame([True] * 7)[200:260, 100:520]
    after_frame = pillbox_frame([i not in emptied for i in range(7)])
    m._evaluate(before, after_frame[200:260, 100:520], after_frame, when)
    m._poll_ai(when)
    doses = app.store.doses_between(when - timedelta(hours=1), when + timedelta(hours=1))
    return app, m, [(d["compartment"], d["source"]) for d in doses]


@pytest.mark.parametrize("answer", [
    None,                        # no answer (timeout, offline)
    RuntimeError("broken"),      # the check itself crashed
    _ai_says(True, "low"),
    _ai_says(False, "low"),      # an unsure "no" must not hide a possible dose
])
def test_failed_or_unsure_ai_check_is_unverified(tmp_path, answer):
    app, m, doses = _ai_pill_check(tmp_path, answer)
    assert doses == [("Mon", "unverified")]
    assert app.alerts.kinds() == ["pill_unverified"]  # no "took their pills" reassurance
    assert m.pending == []


def test_confident_ai_answers_are_trusted(tmp_path):
    app, _, doses = _ai_pill_check(tmp_path / "yes", _ai_says(True, "high"))
    assert doses == [("Mon", "ai")] and app.alerts.kinds() == ["dose_taken"]
    app, _, doses = _ai_pill_check(tmp_path / "no", _ai_says(False, "medium"))
    assert doses == [] and app.alerts.sent == []


def test_unverified_dose_asks_to_check_the_box_instead_of_missed(tmp_path):
    app, m, _ = _ai_pill_check(tmp_path, None, when=datetime(2026, 12, 7, 7, 55))
    m.tick(datetime(2026, 12, 7, 7, 56))
    m.tick(datetime(2026, 12, 7, 9, 1))
    assert "dose_unconfirmed" in app.alerts.kinds()
    assert "missed_dose" not in app.alerts.kinds()


def test_ai_failure_keeps_the_local_safety_checks(tmp_path):
    app, _, doses = _ai_pill_check(tmp_path / "two", None, emptied=(0, 1))
    assert doses == [("Mon, Tue", "unverified")]
    assert app.alerts.kinds() == ["multi_compartment"]
    assert "(unverified)" in app.alerts.sent[0][2]
    app, _, doses = _ai_pill_check(tmp_path / "all", None, emptied=tuple(range(7)))
    assert doses == [] and app.alerts.sent == []  # whole box changed: treated as lighting


def test_double_dose_with_an_unverified_dose_is_still_reported(tmp_path):
    app, m, _ = _ai_pill_check(tmp_path, None)
    m._register_dose(["Mon"], datetime(2026, 12, 7, 8, 30), blank(), "ai", "seen")
    kind, severity, title, _message = app.alerts.sent[-1]
    assert (kind, severity) == ("double_dose", "high") and "(unverified)" in title


# --------------------------------------------------------------------------- dashboard
def test_dashboard_never_serves_database_and_ack_needs_header(tmp_path):
    from guardian.dashboard import create_server

    app = FakeApp(tmp_path, datetime(2026, 12, 5, 10, 0, 0))
    app.cfg["dashboard"] = {"password": ""}
    client = create_server(app).test_client()
    assert client.get("/media/t.db").status_code == 404
    assert client.post("/api/alerts/1/ack").status_code == 403
    assert client.post("/api/alerts/1/ack", headers={"X-Guardian": "1"}).status_code == 200
    assert client.get("/").status_code == 200


def test_dashboard_search_does_not_send_pictures_to_the_ai_by_itself():
    from guardian.dashboard import WEB_DIR

    page = (WEB_DIR / "index.html").read_text(encoding="utf-8")
    search = page[page.index("async function find()"):page.index("async function askAi(")]
    assert "/api/where" in search and "/api/find" not in search
    assert 'id="askAi"' in search  # the AI is only asked from this button


# --------------------------------------------------------------------------- objects
def test_object_last_seen_with_place(tmp_path):
    t0 = datetime(2026, 12, 5, 10, 0, 0)
    app = FakeApp(tmp_path, t0)
    m = ObjectMonitor(FakeUnit(places={"nightstand": [0.0, 0.5, 0.3, 1.0]}), app)
    glasses = DetectedObject("glasses", "eyeglasses", np.array([50, 250, 90, 270], np.float32), 0.6)
    m.process(blank(), [], [glasses], t0)
    row = app.store.last_seen("glasses")[0]
    assert row["place"] == "nightstand" and row["camera"] == "Test room"
    assert (tmp_path / row["snapshot"]).exists()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))

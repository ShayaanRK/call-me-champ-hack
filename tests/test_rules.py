"""Tests with synthetic frames and fake detections (no camera, no model download)."""
from __future__ import annotations

import sys
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from guardian.config import DEFAULT_RULES, _merge  # noqa: E402
from guardian.monitors.objects import ObjectMonitor  # noqa: E402
from guardian.gate import MotionGate  # noqa: E402
from guardian.monitors.pills import PillMonitor  # noqa: E402
from guardian.pillreader import cell_changes, read_pillbox  # noqa: E402
from guardian.store import Store  # noqa: E402
from guardian.vision import DetectedObject  # noqa: E402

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
    configured = False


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
        self.demo = {"controls": True, "live_pill_reading": True}


def blank():
    return np.full((H, W, 3), 90, np.uint8)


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
        m.process(pillbox_frame(full), None, t)
        t += timedelta(seconds=0.5)
    for i in range(6):
        m.process(pillbox_frame(full, hand=(i % 2 == 0)), None, t)
        t += timedelta(seconds=0.5)
    full[emptied_index] = False
    for _ in range(12):
        m.process(pillbox_frame(full), None, t)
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


def _watch(m, start, end, full=(True,) * 7):
    """One frame a minute of an untouched pill box, with the schedule checked after each."""
    t = start
    while t <= end:
        m.process(pillbox_frame(list(full)), None, t)
        m.tick(t)
        t += timedelta(minutes=1)


def _pill_monitor(tmp_path, when):
    app = FakeApp(tmp_path, when)
    return app, PillMonitor(FakeUnit(zones={"pillbox": PILL_ZONE}), app)


def test_missed_dose(tmp_path):
    app, m = _pill_monitor(tmp_path, datetime(2026, 12, 7, 6, 55))
    _watch(m, datetime(2026, 12, 7, 6, 55), datetime(2026, 12, 7, 8, 59))
    assert app.alerts.sent == []
    _watch(m, datetime(2026, 12, 7, 9, 0), datetime(2026, 12, 7, 9, 5))
    assert app.alerts.kinds() == ["missed_dose"]  # only once


def test_no_picture_is_not_reported_as_a_missed_dose(tmp_path):
    app, m = _pill_monitor(tmp_path, datetime(2026, 12, 7, 6, 55))
    m.tick(datetime(2026, 12, 7, 6, 55))
    _watch(m, datetime(2026, 12, 7, 7, 0), datetime(2026, 12, 7, 7, 30))  # then the camera dies
    m.tick(datetime(2026, 12, 7, 9, 1))
    assert app.alerts.kinds() == ["pills_not_watched"]
    assert "cannot say" in app.alerts.sent[0][3]


def test_dose_dated_later_neither_causes_nor_hides_a_double_dose(tmp_path):
    night = datetime(2026, 12, 7, 2, 55)
    app = FakeApp(tmp_path, night)
    m = PillMonitor(FakeUnit(zones={"pillbox": PILL_ZONE}), app)
    # a daytime rehearsal left a dose that is "in the future" for a --fake-time 02:55 run
    app.store.add_dose(night.replace(hour=14), "Mon", "cam", None, "local", "rehearsal")
    m._register_dose(["Mon"], night, blank(), "local", "first dose tonight")
    assert "double_dose" not in app.alerts.kinds()
    m._register_dose(["Mon"], night + timedelta(minutes=3), blank(), "local", "again")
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
    box.add("ntfy", _sender(sent, "double dose", [requests.ConnectionError("offline"), _http_error(502)]), "critical")
    assert box.run_one() and box.waiting == 1
    assert not box.run_one()  # backing off
    ticks.t = 5
    assert box.run_one() and sent == []
    ticks.t = 15
    assert box.run_one()
    assert sent == [("double dose", True)] and box.waiting == 0  # marked as delayed


def test_rejected_alert_is_dropped_and_critical_goes_first():
    from guardian.outbox import Outbox

    ticks, sent = Ticks(), []
    box = Outbox(clock=ticks)
    box.add("Telegram", _sender(sent, "bad token", [_http_error(401)]), "critical")
    box.run_one()
    assert box.items == []
    box.add("ntfy", _sender(sent, "dose taken", []), "ok")
    box.add("ntfy", _sender(sent, "missed dose", []), "high")
    box.add("ntfy", _sender(sent, "double dose", []), "critical")
    while box.run_one():
        pass
    assert [name for name, _ in sent] == ["double dose", "missed dose", "dose taken"]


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
    manager.raise_alert("double_dose", "critical", "Possible double dose", "x")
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
    cfg = load_config(Path(__file__).resolve().parents[1] / "config.yaml")["vlm"]
    VLM({**cfg, "enabled": True})
    assert seen == {"max_retries": 0, "timeout": 20.0}


# --------------------------------------------------------------------------- shipped configs
@pytest.mark.parametrize("name", ["config.yaml", "config.demo.yaml"])
def test_shipped_configs_use_only_the_two_features(name):
    from guardian.config import load_config
    from guardian.monitors import REGISTRY

    assert set(REGISTRY) == {"pills", "objects"}
    cfg = load_config(Path(__file__).resolve().parents[1] / name)
    assert set(cfg["rules"]) == {"pills", "objects"}
    used = {m for cam in cfg["cameras"] for m in cam["monitors"]}
    assert used == {"pills", "objects"}
    assert all("pillbox" in cam["zones"] for cam in cfg["cameras"] if "pills" in cam["monitors"])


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


# --------------------------------------------------------------------------- pills with the AI check
class AnsweringVLM:
    """Answers every pill check with `answer`; an Exception instance is raised instead."""
    available = True
    configured = True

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
    # the AI says "nothing taken" but the camera check saw pills go: ask a person
    app, _, doses = _ai_pill_check(tmp_path / "no", _ai_says(False, "high"))
    assert doses == [("Mon", "unverified")] and app.alerts.kinds() == ["pill_unverified"]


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
    app, m, doses = _ai_pill_check(tmp_path / "all", None, emptied=tuple(range(7)))
    assert doses == [] and app.alerts.kinds() == ["pill_unverified"]  # never silent
    assert m.unclear


# --------------------------------------------------------------------------- the on-device pill reading
def _read(before_full, after_full):
    before = pillbox_frame(before_full)[200:260, 100:520]
    after = pillbox_frame(after_full)[200:260, 100:520]
    return read_pillbox(before, after, 1, 7, ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"])


@pytest.mark.parametrize("emptied", [1, 2, 3, 5, 7])
def test_reading_reports_every_emptied_compartment(emptied):
    reading = _read([True] * 7, [i >= emptied for i in range(7)])
    assert reading["verdict"] == "removed" and len(reading["cells"]) == emptied


def test_reading_tells_a_refill_from_a_dose_and_admits_doubt():
    assert _read([False] * 7, [True] + [False] * 6)["verdict"] == "added"
    assert _read([True] + [False] * 6, [False, True] + [False] * 5)["verdict"] == "unsure"  # moved, or both
    assert _read([True] * 7, [True] * 7)["verdict"] == "no_change"


def test_large_removal_without_ai_raises_an_alarm(tmp_path):
    app, m = _pill_monitor(tmp_path, datetime(2026, 12, 7, 8, 5))
    after = pillbox_frame([False] * 5 + [True] * 2)
    m._evaluate(pillbox_frame([True] * 7)[200:260, 100:520], after[200:260, 100:520], after, datetime(2026, 12, 7, 8, 5))
    assert app.alerts.kinds() == ["multi_compartment"] and "5 compartments" in app.alerts.sent[0][2]


def test_refill_is_not_counted_as_a_dose(tmp_path):
    app, m = _pill_monitor(tmp_path, datetime(2026, 12, 7, 8, 5))
    after = pillbox_frame([True] + [False] * 6)
    m._evaluate(pillbox_frame([False] * 7)[200:260, 100:520], after[200:260, 100:520], after, datetime(2026, 12, 7, 8, 5))
    assert app.alerts.kinds() == ["pill_added"]
    assert app.store.doses_between(datetime(2026, 12, 7), datetime(2026, 12, 8)) == []


def test_ai_that_was_switched_on_but_broke_does_not_give_reassurance(tmp_path):
    app, m = _pill_monitor(tmp_path, datetime(2026, 12, 7, 8, 5))
    app.vlm = type("Broken", (), {"available": False, "configured": True})()
    after = pillbox_frame([False] + [True] * 6)
    m._evaluate(pillbox_frame([True] * 7)[200:260, 100:520], after[200:260, 100:520], after, datetime(2026, 12, 7, 8, 5))
    assert app.alerts.kinds() == ["pill_unverified"]


def test_ai_is_off_unless_asked_for():
    from guardian.config import load_config

    root = Path(__file__).resolve().parents[1]
    for name in ("config.yaml", "config.demo.yaml"):
        assert load_config(root / name)["vlm"]["enabled"] is False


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
def _glasses(x, conf=0.6):
    return DetectedObject("glasses", "eyeglasses", np.array([x, 250, x + 40, 270], np.float32), conf)


def test_object_last_seen_with_place(tmp_path):
    t0 = datetime(2026, 12, 5, 10, 0, 0)
    app = FakeApp(tmp_path, t0)
    m = ObjectMonitor(FakeUnit(places={"nightstand": [0.0, 0.5, 0.3, 1.0]}), app)
    m.process(blank(), [_glasses(50)], t0)
    assert app.store.last_seen("glasses") == []  # one detection is not enough
    m.process(blank(), [_glasses(50)], t0)
    row = app.store.last_seen("glasses")[0]
    assert row["place"] == "nightstand" and row["camera"] == "Test room"
    assert (tmp_path / row["snapshot"]).exists()
    m.process(blank(), [_glasses(500, 0.26)], t0)  # a stray detection elsewhere
    assert app.store.last_seen("glasses")[0]["place"] == "nightstand"


def test_each_camera_keeps_its_own_photo(tmp_path):
    t0 = datetime(2026, 12, 5, 10, 0, 0)
    app = FakeApp(tmp_path, t0)
    kitchen, hall = FakeUnit(), FakeUnit()
    kitchen.id, hall.id = "kitchen", "hall"
    names = []
    for unit in (kitchen, hall):
        m = ObjectMonitor(unit, app)
        for _ in range(2):
            m.process(blank(), [_glasses(50)], t0)
        names.append(app.store.last_seen("glasses")[0]["snapshot"])
    assert names == ["last_seen/glasses_kitchen.jpg", "last_seen/glasses_hall.jpg"]


def test_motion_gate_skips_a_still_room_but_looks_again_after_a_change():
    gate = MotionGate(confirm_runs=2, heartbeat_s=60)
    still = blank()
    moved = blank()
    moved[100:140, 300:360] = 220
    assert [gate.should_run(still, t) for t in (0, 2, 4, 6)] == [True, True, False, False]
    assert [gate.should_run(moved, t) for t in (8, 10, 12)] == [True, True, False]
    assert gate.should_run(moved, 75)  # heartbeat
    assert all(MotionGate(enabled=False).should_run(still, t) for t in range(5))


def test_missing_object_model_does_not_stop_the_pill_monitor(tmp_path, monkeypatch):
    import ultralytics

    from guardian.vision import Vision

    def offline(*args, **kwargs):
        raise OSError("no internet")

    monkeypatch.setattr(ultralytics, "YOLO", offline)
    v = Vision({"object_model": "none-world.pt", "fallback_object_model": str(tmp_path / "missing.pt")},
               [{"name": "keys"}], True)
    assert v.object_backend == "none" and v.objects(blank(), 0.2) == []


# --------------------------------------------------------------------------- demo controls
def test_demo_button_runs_the_real_rules_and_is_labelled(tmp_path):
    app, m = _pill_monitor(tmp_path, datetime(2026, 12, 8, 8, 5))  # a Tuesday
    m.labels = [f"{d} AM" for d in ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]]
    m.simulate_dose("Tue AM", datetime(2026, 12, 8, 8, 5), blank())
    m.simulate_dose("Wed AM", datetime(2026, 12, 8, 10, 20), blank())
    assert app.alerts.kinds() == ["dose_taken", "double_dose"]
    assert app.alerts.sent[1][1] == "critical" and "2.2 h" in app.alerts.sent[1][3]
    assert all("[Demo:" in sent[3] for sent in app.alerts.sent)
    with pytest.raises(ValueError):
        m.simulate_dose("Funday", datetime(2026, 12, 8, 11, 0), blank())


def test_paused_live_reading_records_nothing(tmp_path):
    app, m = _pill_monitor(tmp_path, datetime(2026, 12, 7, 8, 5))
    app.demo["live_pill_reading"] = False
    after = pillbox_frame([False] + [True] * 6)
    m._evaluate(pillbox_frame([True] * 7)[200:260, 100:520], after[200:260, 100:520], after, datetime(2026, 12, 7, 8, 5))
    assert app.alerts.sent == [] and app.store.doses_between(datetime(2026, 12, 7), datetime(2026, 12, 8)) == []


def test_demo_endpoints_need_the_flag_and_the_header(tmp_path):
    from types import SimpleNamespace

    from guardian.dashboard import create_server

    calls = []
    app = SimpleNamespace(cfg={"dashboard": {"password": ""}}, demo={"controls": False, "live_pill_reading": True},
                          demo_clock=lambda m: calls.append(m), demo_reset=lambda: calls.append("reset"))
    client = create_server(app).test_client()
    assert client.post("/api/demo/clock", json={"minutes": 15}, headers={"X-Guardian": "1"}).status_code == 403
    app.demo["controls"] = True
    assert client.post("/api/demo/clock", json={"minutes": 15}).status_code == 403
    assert client.post("/api/demo/clock", json={"minutes": 15}, headers={"X-Guardian": "1"}).status_code == 200
    assert client.post("/api/demo/clock", json={"minutes": -60}, headers={"X-Guardian": "1"}).status_code == 400
    assert calls == [15.0]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))

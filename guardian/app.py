"""Wires cameras, models, monitors, alerts and storage together and runs the processing loop."""
from __future__ import annotations

import logging
import threading
import time
from datetime import datetime, timedelta
from pathlib import Path

import cv2
import numpy as np

from .alerts import AlertManager
from .camera import CameraStream
from .monitors import REGISTRY
from .monitors.base import Monitor, put_label
from .store import Store
from .vision import SKELETON, Vision
from .vlm import VLM
from .watchdog import CameraWatchdog

log = logging.getLogger("guardian")


class CameraUnit:
    def __init__(self, cfg: dict, stream: CameraStream):
        self.cfg = cfg
        self.id: str = cfg["id"]
        self.name: str = cfg["name"]
        self.stream = stream
        self.monitors: list[Monitor] = []
        self.jpeg: bytes | None = None
        self.raw: np.ndarray | None = None
        self.last_ts = 0.0
        self.last_person_seen: datetime | None = None
        self.last_objects_run = 0.0
        self.last_rotation_run = 0.0
        self.persons_now = 0
        self.fps = 0.0

    @property
    def online(self) -> bool:
        _, ts = self.stream.latest()
        return ts > 0 and time.time() - ts < 5

    @property
    def needs_objects(self) -> bool:
        return any(m.needs_objects for m in self.monitors)


class App:
    def __init__(self, cfg: dict, clock):
        self.cfg = cfg
        self.clock = clock
        self.data_dir = Path(cfg["data_dir"]).resolve()
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.store = Store(self.data_dir / "guardian.db")
        self.alerts = AlertManager(cfg, self.store, clock, self.data_dir)
        self.vlm = VLM(cfg["vlm"])
        self._stop = threading.Event()

        self.units: list[CameraUnit] = []
        for cam in cfg["cameras"]:
            stream = CameraStream(cam["id"], cam["source"], width=int(cam.get("width", 960)), loop_files=bool(cam.get("loop", True)))
            unit = CameraUnit(cam, stream)
            for name in cam["monitors"]:
                if name not in REGISTRY:
                    raise ValueError(f"Unknown monitor '{name}' on camera '{cam['id']}'. Options: {', '.join(REGISTRY)}")
                unit.monitors.append(REGISTRY[name](unit, self))
            self.units.append(unit)
        if not self.units:
            raise ValueError("No cameras configured")

        need_objects = any(u.needs_objects for u in self.units)
        self.vision = Vision(cfg["vision"], cfg["rules"]["objects"]["items"], need_objects)
        self.watchdog = CameraWatchdog(self.alerts, cfg["camera_offline_seconds"], time.time())
        self.thread = threading.Thread(target=self._loop, daemon=True, name="pipeline")

    # ---------------------------------------------------------------- lifecycle
    def start(self) -> None:
        self.watchdog.started = time.time()  # model loading must not count against the cameras
        for u in self.units:
            u.stream.start()
        self.thread.start()
        self.store.add_event(self.clock.now(), "system", None, "Guardian started")

    def stop(self) -> None:
        self._stop.set()
        for u in self.units:
            u.stream.stop()

    @property
    def all_files_finished(self) -> bool:
        return all(u.stream.finished for u in self.units)

    # ---------------------------------------------------------------- main loop
    def _loop(self) -> None:
        period = 1.0 / max(0.5, float(self.cfg["process_fps"]))
        obj_interval = float(self.cfg["rules"]["objects"]["interval_seconds"])
        obj_conf = float(self.cfg["rules"]["objects"]["min_conf"])
        while not self._stop.is_set():
            t0 = time.monotonic()
            now = self.clock.now()
            for unit in self.units:
                frame, ts = unit.stream.latest()
                if frame is None or ts == unit.last_ts:
                    continue
                dt = ts - unit.last_ts if unit.last_ts else 0
                unit.last_ts = ts
                if dt > 0:
                    unit.fps = 0.8 * unit.fps + 0.2 * (1 / dt) if unit.fps else 1 / dt
                try:
                    self._process(unit, frame, now, obj_interval, obj_conf)
                except Exception:
                    log.exception("Processing failed on camera %s", unit.id)
            for unit in self.units:
                try:
                    self.watchdog.check(unit, unit.stream.latest()[1], unit.stream.finished, time.time())
                except Exception:
                    log.exception("Camera check failed on %s", unit.id)
                for m in unit.monitors:
                    try:
                        m.tick(now)
                    except Exception:
                        log.exception("Rule %s failed on camera %s", m.kind, unit.id)
            spare = period - (time.monotonic() - t0)
            if spare > 0:
                self._stop.wait(spare)

    def _process(self, unit: CameraUnit, frame: np.ndarray, now: datetime, obj_interval: float, obj_conf: float) -> None:
        rotate = (
            any(m.kind == "fall" for m in unit.monitors)
            and time.monotonic() - unit.last_rotation_run >= float(self.cfg["vision"]["rotation_check_seconds"])
        )
        if rotate:
            unit.last_rotation_run = time.monotonic()
        persons = self.vision.persons(frame, check_rotations=rotate)
        unit.persons_now = len(persons)
        if persons:
            unit.last_person_seen = now
        objects = None
        if unit.needs_objects and time.monotonic() - unit.last_objects_run >= obj_interval:
            unit.last_objects_run = time.monotonic()
            objects = self.vision.objects(frame, obj_conf)
        for m in unit.monitors:
            try:
                m.process(frame, persons, objects, now)
            except Exception:
                log.exception("Rule %s failed on camera %s", m.kind, unit.id)

        unit.raw = frame
        out = frame.copy()
        for p in persons:
            x1, y1, x2, y2 = map(int, p.box)
            cv2.rectangle(out, (x1, y1), (x2, y2), (255, 160, 0), 2)
            if p.kpts is not None:
                for a, b in SKELETON:
                    if p.kpts[a, 2] > 0.35 and p.kpts[b, 2] > 0.35:
                        cv2.line(out, tuple(map(int, p.kpts[a, :2])), tuple(map(int, p.kpts[b, :2])), (255, 220, 0), 2)
        for m in unit.monitors:
            m.draw(out)
        put_label(out, f"{unit.name}  {now:%a %H:%M:%S}", (8, 22))
        ok, buf = cv2.imencode(".jpg", out, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            unit.jpeg = buf.tobytes()

    # ---------------------------------------------------------------- queries
    def last_person_seen_any(self) -> datetime | None:
        seen = [u.last_person_seen for u in self.units if u.last_person_seen]
        return max(seen) if seen else None

    def pill_monitor(self):
        for u in self.units:
            for m in u.monitors:
                if m.kind == "pills":
                    return m
        return None

    def doses_today(self) -> list[dict]:
        now = self.clock.now()
        start = datetime.combine(now.date(), datetime.min.time())
        return self.store.doses_between(start, now + timedelta(minutes=1))

    def where(self, item: str) -> dict | None:
        item = item.strip().lower()
        rows = self.store.last_seen()
        for r in rows:
            if r["item"].lower() == item:
                return r
        for r in rows:  # loose match: "glass" -> "glasses"
            if item in r["item"].lower() or r["item"].lower() in item:
                return r
        return None

    def find_live(self, item: str) -> dict | None:
        """Ask the vision model to look for an item in the current frame of every camera."""
        if not self.vlm.available:
            return None
        # an offline camera still holds its last frame, which must not be reported as "now"
        frames = {u.name: u.raw for u in self.units if u.raw is not None and u.online}
        if not frames:
            return None
        return self.vlm.find_object(item, frames)

    def snapshot(self, cam: str | None = None) -> list[tuple[str, bytes]]:
        out = []
        for u in self.units:
            if u.jpeg and u.online and (cam is None or cam.lower() in (u.id.lower(), u.name.lower())):
                out.append((u.name, u.jpeg))
        return out

    def state(self) -> dict:
        now = self.clock.now()
        pm = self.pill_monitor()
        return {
            "now": now.isoformat(timespec="seconds"),
            "patient": self.cfg["patient_name"],
            "clock_shifted": self.clock.shifted,
            "ai_checks": self.vlm.available,
            "object_backend": self.vision.object_backend,
            "cameras": [
                {
                    "id": u.id,
                    "name": u.name,
                    "online": u.online,
                    "fps": round(u.fps, 1),
                    "persons": u.persons_now,
                    "last_person_seen": u.last_person_seen.isoformat(timespec="seconds") if u.last_person_seen else None,
                    "monitors": [m.status() for m in u.monitors],
                }
                for u in self.units
            ],
            "alerts": self.store.list_alerts(30),
            "events": self.store.list_events(40),
            "last_seen": self.store.last_seen(),
            "doses_today": self.doses_today(),
            "schedule": self.cfg["rules"]["pills"]["schedule"] if pm else [],
            "next_dose": pm.next_dose(now) if pm else None,
            "unsent_alerts": self.alerts.outbox.waiting,
        }

    def status_text(self) -> str:
        s = self.state()
        lines = [f"<b>{s['patient']}</b> - {datetime.fromisoformat(s['now']):%a %H:%M}"]
        for c in s["cameras"]:
            seen = c["last_person_seen"][11:16] if c["last_person_seen"] else "never"
            mons = "; ".join(f"{m['monitor']}: {m['text']}" for m in c["monitors"] if m["text"])
            lines.append(f"{'🟢' if c['online'] else '🔴'} <b>{c['name']}</b> - person last seen {seen}" + (f"\n   {mons}" if mons else ""))
        if s["schedule"]:
            taken = ", ".join(
                f"{d['ts'][11:16]} ({d['compartment']}{', unverified' if d['source'] == 'unverified' else ''})"
                for d in s["doses_today"]
            ) or "none yet"
            lines.append(f"💊 Doses today: {taken}. Next: {s['next_dose']}")
        open_alerts = [a for a in s["alerts"] if not a["acknowledged"]]
        lines.append(f"🔔 Unacknowledged alerts: {len(open_alerts)}")
        if s["unsent_alerts"]:
            lines.append(f"📵 Alerts still waiting to be sent: {s['unsent_alerts']}")
        return "\n".join(lines)

"""Alert fan-out: console, SQLite, Telegram (text + photo) and ntfy push notifications."""
from __future__ import annotations

import logging
import os
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import requests

from .outbox import Outbox
from .store import Store

log = logging.getLogger("guardian.alerts")

ICONS = {"critical": "\U0001F6A8", "high": "⚠️", "info": "ℹ️", "ok": "✅"}
NTFY_PRIORITY = {"critical": "5", "high": "4", "info": "3", "ok": "2"}
NTFY_TAGS = {"critical": "rotating_light", "high": "warning", "info": "information_source", "ok": "white_check_mark"}
COLORS = {"critical": "\033[41;97m", "high": "\033[43;30m", "info": "\033[44;97m", "ok": "\033[42;30m"}


class Telegram:
    def __init__(self, token: str, chat_id: str):
        self.token = token
        self.chat_id = chat_id
        self.base = f"https://api.telegram.org/bot{token}"

    @property
    def ready(self) -> bool:
        return bool(self.token and self.chat_id)

    def send(self, text: str, photo: str | Path | None = None, chat_id: str | None = None) -> None:
        chat = chat_id or self.chat_id
        if photo and Path(photo).exists():
            with open(photo, "rb") as f:
                r = requests.post(
                    f"{self.base}/sendPhoto",
                    data={"chat_id": chat, "caption": text[:1024], "parse_mode": "HTML"},
                    files={"photo": f},
                    timeout=(5, 30),
                )
        else:
            r = requests.post(
                f"{self.base}/sendMessage",
                data={"chat_id": chat, "text": text[:4096], "parse_mode": "HTML"},
                timeout=(5, 30),
            )
        r.raise_for_status()  # a rejected message must count as not sent


def play_siren() -> None:
    """Audible alarm from this computer's speaker. Needs no internet and no open browser."""
    if os.name != "nt":
        print("\a", end="", flush=True)  # terminal bell
        return
    import winsound

    for _ in range(3):
        winsound.Beep(1200, 350)
        winsound.Beep(800, 350)


class AlertManager:
    def __init__(self, cfg: dict, store: Store, clock, data_dir: Path):
        self.cfg = cfg
        self.store = store
        self.clock = clock
        self.snap_dir = data_dir / "snapshots"
        self.snap_dir.mkdir(parents=True, exist_ok=True)
        acfg = cfg["alerts"]
        self.default_cooldown = float(acfg.get("default_cooldown_minutes", 5)) * 60
        self.telegram = Telegram(acfg["telegram"]["bot_token"], acfg["telegram"]["chat_id"])
        self.ntfy_topic = acfg["ntfy"]["topic"]
        self.ntfy_server = acfg["ntfy"]["server"].rstrip("/")
        self._last: dict[str, float] = {}
        self.local_sound = bool(acfg.get("local_sound", True))
        self.siren = play_siren
        self._siren_playing = threading.Lock()
        self.outbox = Outbox(secrets=(self.telegram.token, self.ntfy_topic))
        threading.Thread(target=self.outbox.run_forever, daemon=True, name="alert-sender").start()
        channels = ["console", "dashboard"]
        if self.telegram.ready:
            channels.append("telegram")
        if self.ntfy_topic:
            channels.append("ntfy")
        log.info("Alert channels: %s", ", ".join(channels))

    def save_snapshot(self, frame: np.ndarray, tag: str) -> str:
        name = f"{self.clock.now():%Y%m%d_%H%M%S}_{tag}.jpg"
        path = self.snap_dir / name
        cv2.imwrite(str(path), frame, [cv2.IMWRITE_JPEG_QUALITY, 85])
        return f"snapshots/{name}"

    def raise_alert(
        self,
        kind: str,
        severity: str,
        title: str,
        message: str,
        camera: str | None = None,
        frame: np.ndarray | None = None,
        key: str | None = None,
        cooldown_s: float | None = None,
    ) -> bool:
        """Records and sends an alert. Returns False if suppressed by the cooldown for `key`."""
        key = key or f"{kind}:{camera}"
        cooldown = self.default_cooldown if cooldown_s is None else cooldown_s
        now_m = time.monotonic()
        if key in self._last and now_m - self._last[key] < cooldown:
            return False
        self._last[key] = now_m

        ts = self.clock.now()
        snapshot = self.save_snapshot(frame, kind) if frame is not None else None
        if severity in ("critical", "high"):
            self.store.add_alert(ts, kind, severity, title, message, camera, snapshot)
        self.store.add_event(ts, kind, camera, f"{title}: {message}")

        color = COLORS.get(severity, "")
        print(f"{color} {severity.upper()} \033[0m {ts:%H:%M:%S} [{camera or '-'}] {title} - {message}", flush=True)
        if severity == "critical" and self.local_sound:
            self._sound_siren()
        self._queue_phone_alert(severity, title, message, camera, snapshot, ts)
        return True

    def _sound_siren(self) -> None:
        if not self._siren_playing.acquire(blocking=False):
            return  # already sounding

        def run() -> None:
            try:
                self.siren()
            except Exception as e:  # no sound device
                log.warning("Local alarm sound failed: %s", e)
            finally:
                self._siren_playing.release()

        threading.Thread(target=run, daemon=True, name="siren").start()

    def notify(self, kind: str, title: str, message: str, camera: str | None = None,
               frame: np.ndarray | None = None, severity: str = "info") -> None:
        """A non-alarm message (dose taken, person got up). Never suppressed."""
        self.raise_alert(kind, severity, title, message, camera, frame, key=f"{kind}:{time.monotonic()}", cooldown_s=0)

    def reset_cooldown(self, key: str) -> None:
        self._last.pop(key, None)

    def _queue_phone_alert(self, severity, title, message, camera, snapshot, ts) -> None:
        icon = ICONS.get(severity, "")
        where = f" ({camera})" if camera else ""
        text = f"{icon} <b>{_esc(title)}</b>{_esc(where)}\n{_esc(message)}\n<i>{ts:%a %H:%M:%S}</i>"
        photo = self.snap_dir.parent / snapshot if snapshot else None

        if self.telegram.ready:
            def telegram(delayed: bool) -> None:
                # the note goes first: a photo caption is cut at 1024 characters
                note = f"\u23f1 <b>DELAYED</b>: happened {ts:%a %H:%M}, could not be sent then.\n" if delayed else ""
                self.telegram.send(note + text, photo)

            self.outbox.add("Telegram", telegram, severity)

        if self.ntfy_topic:
            def ntfy(delayed: bool) -> None:
                note = f"[DELAYED, happened {ts:%a %H:%M}] " if delayed else ""
                requests.post(
                    f"{self.ntfy_server}/{self.ntfy_topic}",
                    data=f"{note}{message}{where}".encode("utf-8"),
                    headers={
                        "Title": title.encode("ascii", "ignore").decode() or "Guardian alert",
                        "Priority": NTFY_PRIORITY.get(severity, "3"),
                        "Tags": NTFY_TAGS.get(severity, ""),
                    },
                    timeout=(5, 15),
                ).raise_for_status()

            self.outbox.add("ntfy", ntfy, severity)


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def fmt_time(ts: datetime | str) -> str:
    if isinstance(ts, str):
        ts = datetime.fromisoformat(ts)
    return ts.strftime("%H:%M")

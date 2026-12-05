"""Alert fan-out: console, SQLite, Telegram (text + photo) and ntfy push notifications."""
from __future__ import annotations

import logging
import queue
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import requests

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
                    timeout=30,
                )
        else:
            r = requests.post(
                f"{self.base}/sendMessage",
                data={"chat_id": chat, "text": text[:4096], "parse_mode": "HTML"},
                timeout=30,
            )
        if not r.ok:
            log.warning("Telegram send failed: %s %s", r.status_code, r.text[:200])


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
        self._q: queue.Queue = queue.Queue()
        threading.Thread(target=self._worker, daemon=True, name="alert-sender").start()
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
        self._q.put((severity, title, message, camera, snapshot, ts))
        return True

    def notify(self, kind: str, title: str, message: str, camera: str | None = None,
               frame: np.ndarray | None = None, severity: str = "info") -> None:
        """A non-alarm message (dose taken, person got up). Never suppressed."""
        self.raise_alert(kind, severity, title, message, camera, frame, key=f"{kind}:{time.monotonic()}", cooldown_s=0)

    def reset_cooldown(self, key: str) -> None:
        self._last.pop(key, None)

    def _worker(self) -> None:
        data_dir = self.snap_dir.parent
        while True:
            severity, title, message, camera, snapshot, ts = self._q.get()
            icon = ICONS.get(severity, "")
            where = f" ({camera})" if camera else ""
            text = f"{icon} <b>{_esc(title)}</b>{_esc(where)}\n{_esc(message)}\n<i>{ts:%a %H:%M:%S}</i>"
            photo = data_dir / snapshot if snapshot else None
            if self.telegram.ready:
                try:
                    self.telegram.send(text, photo)
                except requests.RequestException as e:
                    log.warning("Telegram error: %s", str(e).replace(self.telegram.token, "<token>"))
            if self.ntfy_topic:
                try:
                    requests.post(
                        f"{self.ntfy_server}/{self.ntfy_topic}",
                        data=f"{message}{where}".encode("utf-8"),
                        headers={
                            "Title": title.encode("ascii", "ignore").decode() or "Guardian alert",
                            "Priority": NTFY_PRIORITY.get(severity, "3"),
                            "Tags": NTFY_TAGS.get(severity, ""),
                        },
                        timeout=15,
                    )
                except requests.RequestException as e:
                    log.warning("ntfy error: %s", e)


def _esc(s: str) -> str:
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def fmt_time(ts: datetime | str) -> str:
    if isinstance(ts, str):
        ts = datetime.fromisoformat(ts)
    return ts.strftime("%H:%M")

"""Queue for phone alerts that keeps retrying, so an internet outage delays an alert instead of
losing it. The queue lives in memory: alerts still waiting when Guardian is closed are not sent."""
from __future__ import annotations

import logging
import threading
import time
from dataclasses import dataclass
from typing import Callable

import requests

log = logging.getLogger("guardian.alerts")

PRIORITY = {"critical": 0, "high": 1}  # everything else is sent after these


@dataclass
class Delivery:
    channel: str
    send: Callable[[bool], None]  # send(delayed) raises if it did not get through
    priority: int
    seq: int
    created: float
    next_try: float
    attempts: int = 0


class Outbox:
    def __init__(self, clock=time.monotonic, secrets: tuple[str, ...] = (), max_age_s: float = 24 * 3600,
                 max_items: int = 200):
        self.clock = clock
        self.secrets = tuple(s for s in secrets if s)  # bot token, ntfy topic: keep out of the log
        self.max_age_s = max_age_s
        self.max_items = max_items
        self.items: list[Delivery] = []
        self.lock = threading.Lock()
        self.wake = threading.Event()
        self._seq = 0

    def add(self, channel: str, send: Callable[[bool], None], severity: str) -> None:
        with self.lock:
            now = self.clock()
            self._seq += 1
            self.items.append(Delivery(channel, send, PRIORITY.get(severity, 2), self._seq, now, now))
            if len(self.items) > self.max_items:  # drop the oldest of the least urgent
                victim = max(self.items, key=lambda d: (d.priority, -d.seq))
                self.items.remove(victim)
                log.error("Too many unsent alerts: dropped one for %s", victim.channel)
        self.wake.set()

    @property
    def waiting(self) -> int:
        """Alerts that have failed at least once and have not got through yet."""
        with self.lock:
            return sum(1 for d in self.items if d.attempts)

    def run_one(self) -> bool:
        """Tries the most urgent delivery that is due. Returns False if nothing was due."""
        with self.lock:
            now = self.clock()
            due = [d for d in self.items if d.next_try <= now]
            if not due:
                return False
            item = min(due, key=lambda d: (d.priority, d.seq))
        delayed = item.attempts > 0 or now - item.created > 60
        try:
            item.send(delayed)
        except requests.RequestException as e:
            status = getattr(e.response, "status_code", None)
            if status is not None and 400 <= status < 500 and status not in (408, 429):
                log.error("%s rejected an alert, not retrying (check the token / chat id / topic): %s",
                          item.channel, self._clean(e))
            elif self.clock() - item.created > self.max_age_s:
                log.error("Giving up on a %s alert after %.0f h: %s", item.channel, self.max_age_s / 3600, self._clean(e))
            else:
                item.attempts += 1
                wait = min(60, 5 * 2 ** min(item.attempts - 1, 4))
                item.next_try = self.clock() + wait
                log.warning("%s alert not sent (attempt %d), retrying in %d s: %s",
                            item.channel, item.attempts, wait, self._clean(e))
                return True
        except Exception as e:  # a bug or an unreadable file: retrying would not help
            log.error("%s alert could not be sent: %s", item.channel, self._clean(e))
        else:
            if item.attempts:
                log.info("%s alert delivered after %d failed attempt(s)", item.channel, item.attempts)
        with self.lock:
            if item in self.items:
                self.items.remove(item)
        return True

    def run_forever(self) -> None:
        while True:
            if not self.run_one():
                self.wake.wait(1.0)
                self.wake.clear()

    def _clean(self, e: Exception) -> str:
        text = str(e)
        for s in self.secrets:
            text = text.replace(s, "<secret>")
        return text

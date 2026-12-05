"""A clock that can be shifted, so the pill schedule can be demoed at any time of day."""
from __future__ import annotations

from datetime import datetime, time, timedelta


class Clock:
    def __init__(self, fake_start: str | None = None):
        self.offset = timedelta(0)
        if fake_start:
            now = datetime.now()
            if len(fake_start) <= 5:  # "HH:MM"
                t = time.fromisoformat(fake_start)
                target = datetime.combine(now.date(), t)
            else:
                target = datetime.fromisoformat(fake_start)
            self.offset = target - now

    def now(self) -> datetime:
        return datetime.now() + self.offset

    @property
    def shifted(self) -> bool:
        return abs(self.offset.total_seconds()) > 1


def parse_hhmm(value: str) -> time:
    return time.fromisoformat(value)


def human_duration(seconds: float) -> str:
    if seconds < 90:
        return f"{seconds:.0f} seconds"
    return f"{seconds / 60:.0f} minutes"

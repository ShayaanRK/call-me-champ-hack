"""Compares observed pillbox activity with the caregiver-configured schedule.

Safety rules (enforced in the wording of every message produced here):
  * Never state that medication was *taken*. We only observe compartment activity.
  * Never recommend doses or changes to medication.
"""
from __future__ import annotations

import time
from dataclasses import dataclass
from datetime import date, datetime, timedelta

from .db import Database
from .timefmt import clock

DAYS = ["mon", "tue", "wed", "thu", "fri", "sat", "sun"]
DISCLAIMER = "An opened compartment does not confirm the medication was actually taken."

# Status values
UPCOMING = "upcoming"
DUE = "due"
ACTIVITY = "activity_observed"
ACKNOWLEDGED = "acknowledged"
NO_ACTIVITY = "no_activity"


@dataclass
class Dose:
    id: str
    label: str
    time: str            # "HH:MM"
    compartment: str
    window_min: int
    days: list[str] | None = None

    def scheduled_at(self, day: date) -> datetime:
        h, m = map(int, self.time.split(":"))
        return datetime(day.year, day.month, day.day, h, m)

    def applies_on(self, day: date) -> bool:
        return not self.days or DAYS[day.weekday()] in [d.lower()[:3] for d in self.days]


class MedicationTracker:
    def __init__(self, db: Database, schedule: dict | None, cfg: dict):
        self.db = db
        default_window = int(cfg.get("default_window_min", 60))
        self.grace = int(cfg.get("reminder_grace_min", 15))
        self.doses = [
            Dose(d["id"], d.get("label", d["id"]), d["time"], d.get("compartment", ""),
                 int(d.get("window_min", default_window)), d.get("days"))
            for d in (schedule or {}).get("doses", [])
        ]

    def dose(self, dose_id: str) -> Dose | None:
        return next((d for d in self.doses if d.id == dose_id), None)

    def status_for_day(self, day: date | None = None, now: float | None = None) -> list[dict]:
        now = now if now is not None else time.time()
        day = day or datetime.fromtimestamp(now).date()
        out = []
        for d in self.doses:
            if not d.applies_on(day):
                continue
            at = d.scheduled_at(day)
            start = (at - timedelta(minutes=d.window_min)).timestamp()
            end = (at + timedelta(minutes=d.window_min)).timestamp()
            reminder_at = (at + timedelta(minutes=self.grace)).timestamp()
            activity = [e for e in self.db.pillbox_events_between(start, min(end, now))
                        if e["compartment"] == d.compartment and e["event"] in ("opened", "settled")]
            ack = self.db.get_acknowledgement(d.id, day.isoformat())

            if ack:
                status = ACKNOWLEDGED
                msg = f"Acknowledged at {clock(ack['ts'])}."
            elif activity:
                status = ACTIVITY
                msg = (f"Compartment {d.compartment} was opened at {clock(activity[0]['ts'])}. "
                       f"{DISCLAIMER} Please confirm.")
            elif now < start:
                status = UPCOMING
                msg = f"Scheduled for {d.time}."
            elif now < reminder_at:
                status = DUE
                msg = f"Scheduled for {d.time} — no compartment activity observed yet."
            else:
                status = NO_ACTIVITY
                msg = f"No activity was observed on compartment {d.compartment} around {d.time}."
            out.append({
                "dose_id": d.id, "label": d.label, "time": d.time, "compartment": d.compartment,
                "date": day.isoformat(), "status": status, "message": msg,
                "activity": [{"ts": e["ts"], "event": e["event"]} for e in activity],
                "acknowledged_at": ack["ts"] if ack else None,
            })
        return out

    def check_reminders(self, now: float | None = None) -> list[dict]:
        """Creates (once per dose per day) a reminder for scheduled doses that are past their
        grace period with no observed activity and no acknowledgement."""
        created = []
        for s in self.status_for_day(now=now):
            if s["status"] != NO_ACTIVITY:
                continue
            msg = (f"Reminder: {s['label']} was scheduled at {s['time']}. "
                   f"No activity was seen on compartment {s['compartment']}. "
                   "Please check the pill organizer, or contact your caregiver.")
            if self.db.add_reminder(s["dose_id"], s["date"], msg):
                created.append({"dose_id": s["dose_id"], "message": msg})
        return created

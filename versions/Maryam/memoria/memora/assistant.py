"""Natural-language questions -> answers from the local database.

Deterministic, rule-based parsing on purpose: it runs anywhere, offline, instantly, and it can
never hallucinate a location or claim that medication was taken.
"""
from __future__ import annotations

import re
import time
from typing import Callable

from .db import Database
from .medication import ACKNOWLEDGED, ACTIVITY, DISCLAIMER, DUE, NO_ACTIVITY, MedicationTracker
from .timefmt import ago, clock

# word/phrase -> canonical label (labels follow detector aliases)
SYNONYMS = {
    "glasses": "glasses", "eyeglasses": "glasses", "spectacles": "glasses", "specs": "glasses",
    "reading glasses": "glasses", "sunglasses": "glasses",
    "keys": "keys", "key": "keys", "house keys": "keys", "car keys": "keys",
    "wallet": "wallet", "purse": "wallet",
    "phone": "phone", "cell phone": "phone", "mobile": "phone", "cellphone": "phone", "smartphone": "phone",
    "remote": "remote", "remote control": "remote", "tv remote": "remote",
    "hearing aid": "hearing aid", "hearing aids": "hearing aid",
    "cup": "cup", "mug": "cup", "book": "book", "bottle": "bottle",
    "handbag": "handbag", "bag": "handbag", "backpack": "backpack", "scissors": "scissors",
}
MED_WORDS = ("medication", "medicine", "medicines", "pill", "pills", "dose", "tablet", "tablets", "pillbox")
LIST_PATTERNS = ("what have you seen", "everything", "all objects", "all my things", "list")


PLURAL = {"glasses", "keys", "scissors", "sunglasses"}


def _pronoun(label: str) -> str:
    return "they" if label in PLURAL else "it"


def _obj(label: str) -> str:
    return "them" if label in PLURAL else "it"


def _are(label: str) -> str:
    return "are" if _pronoun(label) == "they" else "is"


def _zone_phrase(zone: str | None) -> str:
    if not zone:
        return "somewhere I could not place"
    if zone.startswith("an "):
        return f"in {zone}"
    return f"on the {zone}" if zone in ("desk", "table", "shelf", "counter", "nightstand") else f"at the {zone}"


class Assistant:
    def __init__(self, db: Database, meds: MedicationTracker | None,
                 is_visible: Callable[[str], bool] | None = None,
                 supported: list[str] | None = None, visible_timeout_s: float = 5.0):
        self.db = db
        self.meds = meds
        self._is_visible = is_visible
        self.supported = supported
        self.visible_timeout = visible_timeout_s

    def find_object(self, text: str) -> str | None:
        t = text.lower()
        for phrase in sorted(SYNONYMS, key=len, reverse=True):
            if re.search(rf"\b{re.escape(phrase)}\b", t):
                return SYNONYMS[phrase]
        return None

    def visible(self, label: str, state: dict, now: float) -> bool:
        if self._is_visible is not None:
            return self._is_visible(label)
        return now - state["last_seen"] <= self.visible_timeout

    def answer(self, question: str, now: float | None = None) -> dict:
        now = now or time.time()
        q = question.lower().strip()
        if any(re.search(rf"\b{w}\b", q) for w in MED_WORDS):
            return {"intent": "medication", "answer": self._medication()}
        label = self.find_object(q)
        if label is None:
            if any(p in q for p in LIST_PATTERNS):
                return {"intent": "list", "answer": self._list(now)}
            return {"intent": "unknown", "answer": (
                "Sorry, I didn't understand. You can ask things like "
                "\"Where are my glasses?\", \"When did you last see my keys?\" or "
                "\"Did I open my pillbox this morning?\"")}
        intent = "when" if q.startswith("when") or "what time" in q else "where"
        return {"intent": intent, "object": label, "answer": self._where(label, intent, now)}

    def _where(self, label: str, intent: str, now: float) -> str:
        state = self.db.get_object_state(label)
        if state is None:
            if self.supported is not None and label not in self.supported:
                return (f"I'm not able to recognize {label} with the current camera model. "
                        f"I can look for: {', '.join(self.supported)}.")
            return f"I haven't seen your {label} yet."
        place = _zone_phrase(state["zone"])
        if self.visible(label, state, now):
            return f"Your {label} {_are(label)} {place} — I can see {_obj(label)} right now."
        when = f"{clock(state['last_seen'])} ({ago(state['last_seen'], now)})"
        if intent == "when":
            return (f"I last saw your {label} at {when}, {place}. "
                    f"{_pronoun(label).capitalize()} may have been moved since then.")
        return (f"I last saw your {label} {place} at {when}. "
                f"That is where I last observed {_obj(label)} — "
                f"{_pronoun(label)} may not be there anymore.")

    def _list(self, now: float) -> str:
        states = self.db.all_object_states()
        if not states:
            return "I haven't seen any of your objects yet."
        parts = []
        for s in states:
            if self.visible(s["label"], s, now):
                parts.append(f"{s['label']}: {_zone_phrase(s['zone'])} (visible now)")
            else:
                parts.append(f"{s['label']}: last seen {_zone_phrase(s['zone'])}, {ago(s['last_seen'], now)}")
        return "Here is what I remember — " + "; ".join(parts) + "."

    def _medication(self) -> str:
        if self.meds is None or not self.meds.doses:
            return "No medication schedule has been configured by your caregiver."
        items = self.meds.status_for_day()
        if not items:
            return "There is no scheduled medication today."
        lines = []
        for s in items:
            if s["status"] == ACKNOWLEDGED:
                lines.append(f"{s['label']} ({s['time']}): you acknowledged it.")
            elif s["status"] == ACTIVITY:
                first = s["activity"][0]["ts"]
                lines.append(f"{s['label']} ({s['time']}): compartment {s['compartment']} was opened at {clock(first)}.")
            elif s["status"] == NO_ACTIVITY:
                lines.append(f"{s['label']} ({s['time']}): I did not see compartment {s['compartment']} being opened.")
            elif s["status"] == DUE:
                lines.append(f"{s['label']} is scheduled at {s['time']}; nothing observed yet.")
            else:
                lines.append(f"{s['label']} is scheduled at {s['time']}.")
        return " ".join(lines) + " " + DISCLAIMER + " If you are unsure, please ask your caregiver."

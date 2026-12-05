"""Two-way Telegram bot: the caregiver gets alerts and can ask questions.

Commands:  /status  /where <item>  /find <item>  /pills  /snap [camera]  /alerts
Only the configured chat id gets answers; anyone else is told their chat id (useful for setup).
"""
from __future__ import annotations

import logging
import threading
from datetime import datetime

import requests

log = logging.getLogger("guardian.telegram")

HELP = (
    "I watch over {who} with the home cameras.\n"
    "/status - how everything looks right now\n"
    "/where glasses - where an item was last seen\n"
    "/find keys - search all cameras right now with AI\n"
    "/pills - today's doses\n"
    "/snap [camera] - live photo from the cameras\n"
    "/alerts - recent alarms"
)


class TelegramBot(threading.Thread):
    def __init__(self, app):
        super().__init__(daemon=True, name="telegram-bot")
        self.app = app
        self.tg = app.alerts.telegram
        self.offset = 0

    def run(self) -> None:
        while True:
            try:
                r = requests.get(
                    f"{self.tg.base}/getUpdates",
                    params={"timeout": 25, "offset": self.offset, "allowed_updates": '["message"]'},
                    timeout=35,
                )
                if not r.ok:  # a wrong token or a server problem: do not hammer Telegram
                    log.warning("Telegram refused the request (HTTP %s); check the bot token", r.status_code)
                    threading.Event().wait(60)
                    continue
                for upd in r.json().get("result", []):
                    self.offset = upd["update_id"] + 1
                    msg = upd.get("message") or {}
                    if "text" in msg:
                        self._handle(str(msg["chat"]["id"]), msg["text"].strip())
            except Exception as e:  # network hiccup: keep polling
                log.debug("Telegram poll error: %s", str(e).replace(self.tg.token, "<token>"))
                threading.Event().wait(5)

    def _reply(self, chat: str, text: str, photo=None) -> None:
        try:
            self.tg.send(text, photo, chat_id=chat)
        except requests.RequestException as e:
            log.warning("Telegram reply failed: %s", str(e).replace(self.tg.token, "<token>"))

    def _reply_photo_bytes(self, chat: str, caption: str, jpeg: bytes) -> None:
        requests.post(f"{self.tg.base}/sendPhoto", data={"chat_id": chat, "caption": caption[:1024]},
                      files={"photo": ("snap.jpg", jpeg, "image/jpeg")}, timeout=30)

    def _handle(self, chat: str, text: str) -> None:
        if not self.tg.chat_id or chat != self.tg.chat_id:
            self._reply(chat, f"Hello! Your chat id is <code>{chat}</code>.\nPut it in config.yaml under "
                              "alerts.telegram.chat_id (or TELEGRAM_CHAT_ID) and restart Guardian.")
            return
        cmd, _, arg = text.partition(" ")
        cmd = cmd.split("@")[0].lower()
        app, who = self.app, self.app.cfg["patient_name"]

        if cmd in ("/start", "/help"):
            self._reply(chat, HELP.format(who=who))
        elif cmd == "/status":
            self._reply(chat, app.status_text())
        elif cmd == "/where":
            if not arg:
                items = ", ".join(i["name"] for i in app.cfg["rules"]["objects"]["items"])
                self._reply(chat, f"Which item? I track: {items}")
                return
            r = app.where(arg)
            if not r:
                self._reply(chat, f"I haven't seen the {arg} yet. Try /find {arg} for a live AI search.")
                return
            ago = _ago(app.clock.now(), r["ts"])
            photo = app.data_dir / r["snapshot"] if r.get("snapshot") else None
            self._reply(chat, f"🔎 <b>{r['item']}</b> last seen {ago} in the <b>{r['camera']}</b>, {r['place']} (detector score {r['conf']:.2f}; check the photo).", photo)
        elif cmd == "/find":
            if not arg:
                self._reply(chat, "What should I look for? e.g. /find glasses")
                return
            if not app.vlm.available:
                self._reply(chat, "AI search is not configured (needs Claude credentials).")
                return
            self._reply(chat, f"Looking for the {arg} on all cameras...")
            res = app.find_live(arg)
            if not res:
                self._reply(chat, "The AI search did not return an answer, try again in a moment.")
            elif res["found"]:
                shots = app.snapshot(res["camera"])
                caption = f"🔎 Found the {arg} in the {res['camera']}: {res['location_description']} (confidence: {res['confidence']})"
                if shots:
                    self._reply_photo_bytes(chat, caption, shots[0][1])
                else:
                    self._reply(chat, caption)
            else:
                self._reply(chat, f"I can't see the {arg} on any camera right now. {res['location_description']}")
        elif cmd == "/pills":
            doses = app.doses_today()
            lines = [f"💊 Schedule: {', '.join(app.cfg['rules']['pills']['schedule'])}"]
            lines += [f"{'❓' if d['source'] == 'unverified' else '✅'} {d['ts'][11:16]} - {d['compartment']} ({d['source']})"
                      for d in doses] or ["No doses recorded today."]
            self._reply(chat, "\n".join(lines))
        elif cmd == "/snap":
            shots = app.snapshot(arg or None)
            if not shots:
                self._reply(chat, "No camera image available.")
            for name, jpeg in shots:
                self._reply_photo_bytes(chat, f"{name} - {app.clock.now():%H:%M:%S}", jpeg)
        elif cmd == "/alerts":
            rows = app.store.list_alerts(8)
            text = "\n".join(f"{a['ts'][5:16].replace('T', ' ')} - {a['title']}" for a in rows) or "No alerts. 🙂"
            self._reply(chat, text)
        else:
            self._reply(chat, HELP.format(who=who))


def _ago(now: datetime, ts: str) -> str:
    secs = (now - datetime.fromisoformat(ts)).total_seconds()
    if secs < 90:
        return "just now"
    if secs < 3600:
        return f"{secs / 60:.0f} min ago"
    if secs < 86400:
        return f"{secs / 3600:.1f} h ago (at {ts[11:16]})"
    return f"on {ts[:10]} at {ts[11:16]}"

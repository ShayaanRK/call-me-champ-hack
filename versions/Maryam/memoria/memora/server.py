"""Local web API + dashboard (binds to 127.0.0.1 by default; no cloud calls)."""
from __future__ import annotations

import time
from datetime import date

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from pydantic import BaseModel

from .config import ROOT
from .guardian import Guardian
from .medication import DISCLAIMER

STATIC = ROOT / "memora" / "static"


class Ask(BaseModel):
    question: str


class Ack(BaseModel):
    dose_id: str
    date: str | None = None
    by: str = "user"


def create_app(g: Guardian) -> FastAPI:
    app = FastAPI(title="MEMORA", version="0.1.0")

    @app.get("/", response_class=HTMLResponse)
    def index():
        return (STATIC / "index.html").read_text(encoding="utf-8")

    @app.get("/api/status")
    def status():
        return {**g.status, "zones": [z.name for z in g.zones.zones],
                "pillbox": {"configured": bool(g.pillbox.comps), "ready": g.pillbox.ready,
                            "occluded": g.pillbox.occluded, "compartments": g.pillbox.states()},
                "supported_objects": g.assistant.supported, "time": time.time()}

    @app.get("/api/objects")
    def objects():
        now = time.time()
        out = []
        for s in g.db.all_object_states():
            vis = g.memory.is_visible(s["label"], now) if g.use_camera else False
            out.append({**s, "visible_now": vis})
        return out

    @app.get("/api/objects/{label}/history")
    def history(label: str, limit: int = 50):
        return g.db.object_history(label, limit)

    @app.get("/api/events")
    def events(limit: int = 50):
        return {"objects": g.db.object_history(None, limit), "pillbox": g.db.recent_pillbox_events(limit)}

    @app.post("/api/ask")
    def ask(body: Ask):
        return g.assistant.answer(body.question)

    @app.get("/api/medication/today")
    def med_today():
        return {"doses": g.meds.status_for_day(), "reminders": g.db.open_reminders(),
                "disclaimer": DISCLAIMER}

    @app.post("/api/medication/ack")
    def med_ack(body: Ack):
        if g.meds.dose(body.dose_id) is None:
            raise HTTPException(404, "Unknown dose")
        g.db.acknowledge(body.dose_id, body.date or date.today().isoformat(), body.by)
        return {"ok": True}

    @app.post("/api/pillbox/reference")
    def pillbox_reference():
        if not g.recapture_pillbox_reference():
            raise HTTPException(409, "No camera frame or no compartments configured")
        return {"ok": True}

    @app.get("/snapshots/{name}")
    def snapshot(name: str):
        p = g.snapshot_path(name)
        if p is None:
            raise HTTPException(404)
        return FileResponse(p)

    @app.get("/video_feed")
    def video_feed():
        def gen():
            while True:
                jpg = g.latest_jpeg()
                if jpg:
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                time.sleep(0.1)
        return StreamingResponse(gen(), media_type="multipart/x-mixed-replace; boundary=frame")

    return app

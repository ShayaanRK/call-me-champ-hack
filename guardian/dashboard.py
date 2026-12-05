"""Family dashboard: live annotated camera streams, alerts, pill log and "where is...?" search."""
from __future__ import annotations

import logging
import socket
import threading
import time
from pathlib import Path

from flask import Flask, Response, abort, jsonify, request, send_from_directory

log = logging.getLogger("guardian.dashboard")
WEB_DIR = Path(__file__).parent / "web"


def create_server(app) -> Flask:
    server = Flask(__name__)
    dcfg = app.cfg["dashboard"]

    @server.before_request
    def _auth():
        if not dcfg.get("password"):
            return None
        a = request.authorization
        if a and a.username == dcfg.get("username") and a.password == dcfg["password"]:
            return None
        return Response("Login required", 401, {"WWW-Authenticate": 'Basic realm="Guardian"'})

    @server.get("/")
    def index():
        return send_from_directory(WEB_DIR, "index.html")

    @server.get("/api/state")
    def state():
        return jsonify(app.state())

    @server.post("/api/alerts/<int:alert_id>/ack")
    def ack(alert_id: int):
        if request.headers.get("X-Guardian") != "1":  # blocks other web pages from silencing alarms
            abort(403)
        app.store.ack_alert(alert_id)
        return jsonify(ok=True)

    def _demo_guard():
        if not app.demo["controls"] or request.headers.get("X-Guardian") != "1":
            abort(403)
        return request.get_json(silent=True) or {}

    @server.post("/api/demo/dose")
    def demo_dose():
        body = _demo_guard()
        try:
            app.demo_dose(str(body.get("compartment", "")))
        except ValueError as e:
            return jsonify(ok=False, error=str(e)), 400
        return jsonify(ok=True)

    @server.post("/api/demo/clock")
    def demo_clock():
        minutes = float(_demo_guard().get("minutes", 0))
        if not 0 < minutes <= 24 * 60:
            abort(400)
        app.demo_clock(minutes)
        return jsonify(ok=True)

    @server.post("/api/demo/live")
    def demo_live():
        app.demo["live_pill_reading"] = bool(_demo_guard().get("on", True))
        return jsonify(ok=True)

    @server.post("/api/demo/reset")
    def demo_reset():
        _demo_guard()
        app.demo_reset()
        return jsonify(ok=True)

    @server.get("/api/where")
    def where():
        return jsonify(app.where(request.args.get("item", "")))

    @server.post("/api/find")
    def find():
        item = (request.get_json(silent=True) or {}).get("item", "").strip()
        if not item:
            abort(400)
        return jsonify(app.find_live(item))

    @server.get("/media/<path:path>")
    def media(path: str):
        if not (path.startswith(("snapshots/", "last_seen/")) and path.endswith(".jpg")):
            abort(404)  # never serve the database or anything else in the data folder
        return send_from_directory(app.data_dir, path)

    @server.get("/stream/<cam_id>")
    def stream(cam_id: str):
        unit = next((u for u in app.units if u.id == cam_id), None)
        if unit is None:
            abort(404)

        def gen():
            last = None
            while True:
                jpeg = unit.jpeg
                if jpeg is not None and jpeg is not last:
                    last = jpeg
                    yield b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpeg + b"\r\n"
                time.sleep(0.08)

        return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

    return server


def free_port(host: str, port: int, tries: int = 20) -> int:
    for candidate in range(port, port + tries):
        with socket.socket() as probe:
            probe.settimeout(0.3)
            if probe.connect_ex(("127.0.0.1", candidate)) == 0:
                continue  # something else is already listening
        with socket.socket() as s:
            try:
                s.bind((host, candidate))
                return candidate
            except OSError:
                continue
    raise RuntimeError(f"No free port for the dashboard between {port} and {port + tries - 1}")


def start_dashboard(app) -> None:
    dcfg = app.cfg["dashboard"]
    server = create_server(app)
    if dcfg["host"] not in ("127.0.0.1", "localhost") and not dcfg.get("password"):
        log.warning("Dashboard is reachable from the network WITHOUT a password. Set dashboard.password.")
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    port = free_port(dcfg["host"], int(dcfg["port"]))
    if port != int(dcfg["port"]):
        log.warning("Port %s is used by another program; the dashboard is on port %s instead", dcfg["port"], port)
    t = threading.Thread(
        target=lambda: server.run(host=dcfg["host"], port=port, threaded=True, use_reloader=False),
        daemon=True, name="dashboard",
    )
    t.start()
    log.info("Dashboard: http://%s:%s", "localhost" if dcfg["host"] in ("0.0.0.0", "127.0.0.1") else dcfg["host"], port)

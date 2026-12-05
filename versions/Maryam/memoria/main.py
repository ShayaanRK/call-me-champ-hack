"""MEMORA entry point.

    python main.py                       # webcam 0 + dashboard at http://127.0.0.1:8000
    python main.py --source demo.mp4     # run on a recorded video (loops)
    python main.py --backend coco        # smaller COCO model instead of YOLO-World
    python main.py --no-camera           # dashboard/API only (e.g. after scripts/demo_seed.py)
"""
from __future__ import annotations

import argparse
import logging

import uvicorn

from memora.config import Settings
from memora.guardian import Guardian
from memora.server import create_app


def main() -> None:
    ap = argparse.ArgumentParser(description="MEMORA – Local AI Home Guardian")
    ap.add_argument("--source", help="camera index or video file path")
    ap.add_argument("--backend", choices=["yolo-world", "coco"])
    ap.add_argument("--no-camera", action="store_true")
    ap.add_argument("--host")
    ap.add_argument("--port", type=int)
    args = ap.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    settings = Settings.load()
    g = Guardian(settings, use_camera=not args.no_camera, source=args.source, backend=args.backend)
    g.start()
    srv = settings["server"]
    host, port = args.host or srv["host"], args.port or srv["port"]
    print(f"\n  MEMORA dashboard: http://{host}:{port}\n")
    try:
        uvicorn.run(create_app(g), host=host, port=port, log_level="warning")
    finally:
        g.stop()


if __name__ == "__main__":
    main()

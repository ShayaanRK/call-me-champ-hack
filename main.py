"""Guardian - tracks pills and lost items for a person living with Alzheimer's and alerts their family.

    python main.py                         # uses config.yaml
    python main.py --config config.demo.yaml
    python main.py --fake-time 07:55       # start just before the 08:00 dose (demo the pill schedule)
"""
from __future__ import annotations

import argparse
import logging
import os
import sys
import time

from guardian.app import App
from guardian.clock import Clock
from guardian.config import load_config


def main() -> int:
    ap = argparse.ArgumentParser(description="Guardian: pill and lost-item monitor")
    ap.add_argument("--config", default="config.yaml")
    ap.add_argument("--fake-time", help="start the clock at HH:MM (or an ISO datetime), to demo the pill schedule")
    ap.add_argument("--no-dashboard", action="store_true")
    ap.add_argument("--duration", type=float, default=0, help="stop after N seconds (testing)")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args()

    logging.basicConfig(
        level=logging.DEBUG if args.verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    if os.name == "nt":
        os.system("")  # enable ANSI colours in the Windows console
        try:
            sys.stdout.reconfigure(encoding="utf-8")
        except Exception:
            pass

    cfg = load_config(args.config)
    clock = Clock(args.fake_time)
    app = App(cfg, clock)
    app.start()

    if cfg["dashboard"]["enabled"] and not args.no_dashboard:
        from guardian.dashboard import start_dashboard

        start_dashboard(app)
    if app.alerts.telegram.token:
        from guardian.telegram_bot import TelegramBot

        TelegramBot(app).start()
        logging.info("Telegram bot listening for commands (/status, /where, /find, /pills, /snap)")

    logging.info("Guardian is watching over %s with %d camera(s). Ctrl+C to stop.", cfg["patient_name"], len(app.units))
    t0 = time.monotonic()
    try:
        while True:
            time.sleep(0.5)
            if args.duration and time.monotonic() - t0 > args.duration:
                break
            if app.all_files_finished:
                logging.info("All video files finished")
                time.sleep(2)
                break
    except KeyboardInterrupt:
        pass
    app.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())

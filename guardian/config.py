"""Loads config.yaml and fills in defaults. Secrets can come from environment variables."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

DEFAULT_RULES = {
    "pills": {
        "rows": 1,
        "cols": 7,
        "row_labels": [""],
        "col_labels": ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"],
        "schedule": ["08:00", "20:00"],
        "window_minutes": 60,        # a dose counts if taken within +/- this window
        "min_hours_between_doses": 4,
        "motion_threshold": 6.0,     # mean pixel change in the pillbox zone that counts as "touched"
        "settle_seconds": 3,
        "cell_change_threshold": 14.0,
        "fill_delta": 0.02,          # change in a compartment's edge share that counts as more / fewer pills
        "edge_threshold": 0.3,       # how strong an outline must be (relative to brightness) to count
        "min_watched_share": 0.9,    # below this, Guardian says "could not check" instead of "not taken"
        "check_weekday": True,       # warn if the wrong day's compartment was emptied
        "notify_on_dose": True,      # send a reassuring "dose taken" message
    },
    "objects": {
        "interval_seconds": 2.0,
        "min_conf": 0.25,
        "min_hits": 2,               # detections in a row before the saved location changes
        "motion_gate": True,         # skip the detector while nothing in view moves
        "heartbeat_seconds": 60,     # ... but look at least this often
        "items": [
            {"name": "glasses", "prompts": ["eyeglasses", "glasses"]},
            {"name": "keys", "prompts": ["keys", "key ring"]},
            {"name": "wallet", "prompts": ["wallet"]},
            {"name": "hearing aid", "prompts": ["hearing aid"]},
            {"name": "phone", "prompts": ["cell phone", "mobile phone"]},
        ],
    },
}


def _merge(defaults: dict, override: dict | None) -> dict:
    out = dict(defaults)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_config(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f) or {}

    cfg.setdefault("patient_name", "Mom")
    cfg.setdefault("caregiver_name", "")
    cfg.setdefault("data_dir", "data")
    cfg.setdefault("process_fps", 4)
    cfg.setdefault("demo_controls", False)  # demo buttons on the dashboard; every use is labelled
    cfg.setdefault("camera_offline_seconds", 30)  # alarm when a camera sends nothing for this long
    cfg.setdefault("cameras", [])
    cfg["rules"] = _merge(DEFAULT_RULES, cfg.get("rules"))
    cfg["vision"] = _merge(
        {
            "object_model": "yolov8s-worldv2.pt",
            "fallback_object_model": "yolo11n.pt",
            "imgsz": 640,
            "cache_vocabulary": True,  # save the detector with the item names built in
        },
        cfg.get("vision"),
    )
    cfg["vlm"] = _merge(
        # short and without retries: the pill record and its alerts wait for the answer
        # off by default: with it off, no picture is sent to any AI service
        {"enabled": False, "model": "claude-opus-5-5", "timeout_seconds": 20, "max_retries": 0,
         "search_timeout_seconds": 60},
        cfg.get("vlm"),
    )
    cfg["dashboard"] = _merge(
        {"enabled": True, "host": "127.0.0.1", "port": 8000, "username": "family", "password": ""},
        cfg.get("dashboard"),
    )

    alerts = cfg.setdefault("alerts", {})
    tg = alerts.setdefault("telegram", {})
    tg["bot_token"] = os.environ.get("TELEGRAM_BOT_TOKEN") or tg.get("bot_token") or ""
    tg["chat_id"] = str(os.environ.get("TELEGRAM_CHAT_ID") or tg.get("chat_id") or "")
    ntfy = alerts.setdefault("ntfy", {})
    ntfy["topic"] = os.environ.get("NTFY_TOPIC") or ntfy.get("topic") or ""
    ntfy.setdefault("server", "https://ntfy.sh")
    alerts.setdefault("default_cooldown_minutes", 5)
    alerts.setdefault("local_sound", True)  # siren from this computer on critical alarms
    cfg["dashboard"]["password"] = os.environ.get("GUARDIAN_DASHBOARD_PASSWORD") or cfg["dashboard"]["password"]

    for cam in cfg["cameras"]:
        if "id" not in cam:
            raise ValueError(f"Every camera needs an 'id': {cam}")
        cam.setdefault("name", cam["id"].replace("_", " ").title())
        cam.setdefault("zones", {})
        cam.setdefault("places", {})
        cam.setdefault("monitors", [])
    return cfg

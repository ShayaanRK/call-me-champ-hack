"""Loads config.yaml and fills in defaults. Secrets can come from environment variables."""
from __future__ import annotations

import os
from pathlib import Path

import yaml

DEFAULT_RULES = {
    "fall": {
        "confirm_seconds": 6,        # lying posture must persist this long before alarming
        "torso_angle_deg": 55,       # torso tilt from vertical that counts as lying
        "aspect_ratio": 1.25,        # box width/height that counts as lying (when keypoints are unclear)
        "aspect_ratio_no_hips": 2.0, # stricter when the hips cannot be seen
        "min_kpt_conf": 0.35,
        "escalate_seconds": 60,      # second alarm if still on the floor
        "ignore_zones": ["bed", "sofa"],
    },
    "night_exit": {
        "night_start": "22:00",
        "night_end": "06:00",
        "dwell_seconds": 3,          # how long someone must stand at the door
        "left_home_minutes": 3,      # escalate if nobody is seen on any camera afterwards
        "cooldown_minutes": 10,
        "ai_describe": True,         # ask the vision model whether they look dressed to go out
    },
    "stove": {
        "method": "color",           # color | vlm
        "on_ratio": 0.015,           # share of "hot" (flame / glowing) pixels in the stove zone
        "unattended_minutes": 5,
        "repeat_minutes": 5,
        "max_on_minutes": 90,
        "ai_confirm": True,          # confirm with the vision model before alarming
        "vlm_interval_seconds": 60,  # only used when method == vlm
    },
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
        "check_weekday": True,       # warn if the wrong day's compartment was emptied
        "notify_on_dose": True,      # send a reassuring "dose taken" message
    },
    "objects": {
        "interval_seconds": 2.0,
        "min_conf": 0.25,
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
    cfg.setdefault("camera_offline_seconds", 30)  # alarm when a camera sends nothing for this long
    cfg.setdefault("cameras", [])
    cfg["rules"] = _merge(DEFAULT_RULES, cfg.get("rules"))
    cfg["vision"] = _merge(
        {
            "pose_model": "yolo11n-pose.pt",
            "object_model": "yolov8s-worldv2.pt",
            "fallback_object_model": "yolo11n.pt",
            "person_conf": 0.45,
            "imgsz": 640,
            "rotation_check_seconds": 1.0,  # extra turned-frame pass so lying people are not missed
        },
        cfg.get("vision"),
    )
    cfg["vlm"] = _merge(
        # short and without retries: stove alarms and pill records wait for the answer
        {"enabled": True, "model": "claude-opus-5-5", "timeout_seconds": 20, "max_retries": 0,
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

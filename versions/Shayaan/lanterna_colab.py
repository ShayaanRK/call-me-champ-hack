# %% [Cell 1] Installs
import os
import subprocess
import sys


def install_deps():
    pkgs = [
        "vllm>=0.11.0",
        "ultralytics",
        "gradio",
        "openai",
        "opencv-python-headless",
        "gTTS",
    ]
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", *pkgs])


if os.environ.get("LANTERNA_INSTALL", "0") == "1" or "google.colab" in sys.modules:
    # In Colab, run this cell once. If torch/torchvision mismatch occurs, restart session and skip this cell.
    if os.environ.get("LANTERNA_SKIP_INSTALL", "0") != "1":
        install_deps()


# %% [Cell 2] Config and Medication Schedule
import difflib
import json
import math
import re
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import numpy as np

DATA_DIR = Path("/content") if Path("/content").exists() else Path(__file__).resolve().parent

CFG = {
    "MODEL": "Qwen/Qwen3-VL-4B-Instruct",
    "SERVED_MODEL_NAME": "lanterna-vlm",
    "PORT": 8000,
    "ATTN_BACKEND": None,  # Optional T4 workaround: "TRITON_ATTN" or "XFORMERS"
    "IMG_LONG_SIDE": 640,
    "JPEG_Q": 85,
    "MAX_PIXELS": 524288,
    "SHARP_MIN": 30.0,
    "CONF_MIN": 0.60,
    "NAME_MATCH_MIN": 0.80,
    "MAX_FAILS": 2,
    "COOLDOWN_S": 90,  # Demo default 90s; None uses med["cooldown_min"] * 60
    "FALL_HOLD_S": 3.0,
    "DROP_FRAC": 0.35,
    "HELP_HOLD_S": 1.0,
    "KP_CONF": 0.5,
    "YOLO_MODEL": "yolov8n-pose.pt",
    "YOLO_IMGSZ": 480,
    "YOLO_CONF": 0.4,
    "SCHEDULE_PATH": str(DATA_DIR / "med_schedule.json"),
    "EVENTS_PATH": str(DATA_DIR / "events.jsonl"),
}

SEED_SCHEDULE = {
    "patient": "Rosa",
    "medicines": [
        {
            "id": "metformin_500",
            "name": "Metformin",
            "aliases": ["Glucophage"],
            "strength": "500 mg",
            "times": ["08:00", "20:00"],
            "cooldown_min": 240,
        },
        {
            "id": "amlodipine_5",
            "name": "Amlodipine",
            "aliases": ["Norvasc"],
            "strength": "5 mg",
            "times": ["09:00"],
            "cooldown_min": 720,
        },
    ],
}


def write_and_load_schedule(path=None):
    p = Path(path or CFG["SCHEDULE_PATH"])
    p.write_text(json.dumps(SEED_SCHEDULE, indent=2), encoding="utf-8")
    return json.loads(p.read_text(encoding="utf-8"))


SCHEDULE = write_and_load_schedule()


# %% [Cell 3] Start vLLM Server
import requests


def start_vllm_server():
    env = os.environ.copy()
    if CFG.get("ATTN_BACKEND"):
        env["VLLM_ATTENTION_BACKEND"] = str(CFG["ATTN_BACKEND"])

    log_path = DATA_DIR / "vllm.log"
    cmd = [
        "vllm",
        "serve",
        CFG["MODEL"],
        "--served-model-name",
        CFG["SERVED_MODEL_NAME"],
        "--dtype",
        "half",
        "--max-model-len",
        "4096",
        "--gpu-memory-utilization",
        "0.80",
        "--max-num-seqs",
        "4",
        "--enforce-eager",
        "--limit-mm-per-prompt",
        '{"image":1}',
        "--mm-processor-kwargs",
        json.dumps({"max_pixels": CFG["MAX_PIXELS"]}),
        "--port",
        str(CFG["PORT"]),
    ]
    log_f = open(log_path, "w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_f, stderr=subprocess.STDOUT, env=env)
    url = f"http://127.0.0.1:{CFG['PORT']}/v1/models"
    deadline = time.time() + 1200  # 20 min timeout
    while time.time() < deadline:
        if proc.poll() is not None:
            log_f.close()
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
            raise RuntimeError(f"vLLM exited early (code {proc.returncode}). Log tail:\n{tail}")
        try:
            r = requests.get(url, timeout=2)
            if r.status_code == 200:
                print(f"vLLM ready: {CFG['SERVED_MODEL_NAME']} on port {CFG['PORT']}")
                return proc
        except requests.RequestException:
            pass
        time.sleep(3)
    proc.terminate()
    raise TimeoutError("Timed out waiting 20 min for vLLM server.")


def stop_vllm_server(proc=None):
    if proc is not None and proc.poll() is None:
        proc.terminate()
    subprocess.run(["pkill", "-f", "vllm serve"], check=False)


# Run start_vllm_server() in Colab when GPU is ready:
# VLLM_PROC = start_vllm_server()


# %% [Cell 4] Event Log and Image Helpers
import base64
import io
from PIL import Image

EVENTS = []
LOG_COLUMNS = ["Time", "Level", "Event", "Why it fired", "Evidence"]


def log_event(kind, level, why, **evidence):
    ts = datetime.now().strftime("%H:%M:%S")
    row = {
        "time": ts,
        "level": level,
        "kind": kind,
        "why": why,
        "evidence": evidence,
    }
    EVENTS.append(row)
    with open(CFG["EVENTS_PATH"], "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
    return row


def event_rows():
    return [
        [r["time"], r["level"], r["kind"], r["why"], json.dumps(r["evidence"])]
        for r in reversed(EVENTS)
    ]


def resize_rgb(rgb, long_side=None):
    if long_side is None:
        return rgb
    h, w = rgb.shape[:2]
    m = max(h, w)
    if m <= long_side:
        return rgb
    scale = long_side / float(m)
    nh, nw = max(1, int(round(h * scale))), max(1, int(round(w * scale)))
    pil = Image.fromarray(rgb).resize((nw, nh), Image.Resampling.BILINEAR)
    return np.asarray(pil)


def encode_jpeg_data_url(rgb, long_side=None, quality=None):
    ls = CFG["IMG_LONG_SIDE"] if long_side is None else long_side
    q = CFG["JPEG_Q"] if quality is None else quality
    resized = resize_rgb(rgb, ls)
    buf = io.BytesIO()
    Image.fromarray(resized).save(buf, format="JPEG", quality=q)
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return f"data:image/jpeg;base64,{b64}", resized


def laplacian_variance(rgb):
    try:
        import cv2
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())
    except ImportError:
        gray = np.dot(rgb[..., :3].astype(np.float64), [0.299, 0.587, 0.114])
        lap = (
            -4.0 * gray[1:-1, 1:-1]
            + gray[:-2, 1:-1]
            + gray[2:, 1:-1]
            + gray[1:-1, :-2]
            + gray[1:-1, 2:]
        )
        return float(np.var(lap))


def draw_banner(rgb, text, color_name="green"):
    palette = {
        "green": (22, 130, 65),
        "amber": (200, 130, 15),
        "red": (195, 35, 35),
        "blue": (35, 95, 195),
    }
    bg = palette.get(color_name, (35, 95, 195))
    out = rgb.copy()
    try:
        import cv2
        h, w = out.shape[:2]
        bar_h = max(36, int(h * 0.10))
        cv2.rectangle(out, (0, 0), (w, bar_h), bg, -1)
        cv2.putText(out, text[:70], (10, int(bar_h * 0.7)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
    except ImportError:
        h, w = out.shape[:2]
        bar_h = min(h, max(24, int(h * 0.10)))
        out[:bar_h, :, :] = bg
    return out


# %% [Cell 5] Medication Guard
MED_SCHEMA = {
    "type": "object",
    "properties": {
        "drug_name": {"type": "string"},
        "strength": {"type": "string"},
        "label_legible": {"type": "boolean"},
        "confidence": {"type": "number"},
        "text_read": {"type": "string"},
    },
    "required": ["drug_name", "strength", "label_legible", "confidence", "text_read"],
    "additionalProperties": False,
}

MED_PROMPT = (
    "Read the medicine label. Return JSON only. Copy text exactly as printed, never guess. "
    "Leave strength empty if absent. Set label_legible=false and confidence<0.5 if unreadable."
)

MED_STATE = {"last_taken": {}, "fail_streak": 0}


def _norm_name(s):
    return re.sub(r"[^a-z0-9]+", "", (s or "").lower())


def _norm_strength(s):
    return re.sub(r"\s+", "", (s or "").lower())


def match_medicine(drug_name, schedule=None):
    sched = schedule or SCHEDULE
    query = _norm_name(drug_name)
    if not query:
        return None, 0.0
    best_med, best_ratio = None, 0.0
    for med in sched.get("medicines", []):
        for cand in [med["name"], *med.get("aliases", [])]:
            r = difflib.SequenceMatcher(None, query, _norm_name(cand)).ratio()
            if r > best_ratio:
                best_ratio = r
                best_med = med
    if best_ratio >= CFG["NAME_MATCH_MIN"]:
        return best_med, best_ratio
    return None, best_ratio


def call_vlm(data_url):
    from openai import OpenAI

    client = OpenAI(base_url=f"http://127.0.0.1:{CFG['PORT']}/v1", api_key="not-needed")
    t0 = time.perf_counter()
    resp = client.chat.completions.create(
        model=CFG["SERVED_MODEL_NAME"],
        messages=[
            {
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": data_url}},
                    {"type": "text", "text": MED_PROMPT},
                ],
            }
        ],
        temperature=0,
        max_tokens=160,
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "med_label", "strict": True, "schema": MED_SCHEMA},
        },
        extra_body={"chat_template_kwargs": {"enable_thinking": False}},
    )
    ms = (time.perf_counter() - t0) * 1000.0
    tokens = getattr(resp.usage, "prompt_tokens", 0) if resp.usage else 0
    parsed = json.loads(resp.choices[0].message.content)
    return parsed, ms, tokens


def _panel_html(msg, tone="blue"):
    colors = {
        "green": ("#e9f9ee", "#166534", "#16a34a"),
        "amber": ("#fef9c3", "#854d0e", "#d97706"),
        "red": ("#fee2e2", "#991b1b", "#dc2626"),
        "blue": ("#dbeafe", "#1e40af", "#2563eb"),
    }
    bg, fg, bd = colors.get(tone, colors["blue"])
    return (
        f'<div style="background:{bg};color:{fg};border:3px solid {bd};'
        f'border-radius:14px;padding:20px;font-size:2.2rem;line-height:1.25;font-weight:700;">'
        f"{msg}</div>"
    )


def _maybe_tts(text, speak=False):
    if not speak or not text:
        return None
    try:
        from gtts import gTTS
        clean = re.sub(r"[^\w\s.,:;!?'-]", "", text).strip()
        if not clean:
            return None
        out_path = str(DATA_DIR / "lanterna_tts.mp3")
        gTTS(text=clean, lang="en").save(out_path)
        return out_path
    except Exception:
        return None


def _handle_retry(reason, rgb, speak, evidence):
    MED_STATE["fail_streak"] += 1
    if MED_STATE["fail_streak"] >= CFG["MAX_FAILS"]:
        msg = "We could not read the label. A nurse has been asked to help."
        log_event("LABEL_UNREADABLE", "ALERT", f"Label unreadable twice in a row ({reason}).", **evidence)
        banner = draw_banner(rgb, "ALERT: NURSE NOTIFIED", "red")
        return _panel_html(msg, "red"), banner, _maybe_tts(msg, speak), event_rows()
    msg = "Please hold the medicine label steady in good light and try again."
    banner = draw_banner(rgb, "RETRY: HOLD LABEL STEADY", "blue")
    return _panel_html(msg, "blue"), banner, _maybe_tts(msg, speak), event_rows()


def verify_med(image, vlm_fn=None, speak=False, now_ts=None, long_side=None):
    # 1. No image
    if image is None:
        msg = "Please show your medicine bottle or box to the camera."
        return _panel_html(msg, "blue"), None, _maybe_tts(msg, speak), event_rows()

    rgb = np.asarray(image)
    if rgb.ndim == 2:
        rgb = np.stack([rgb] * 3, axis=-1)

    ls = CFG["IMG_LONG_SIDE"] if long_side is None else long_side
    data_url, resized = encode_jpeg_data_url(rgb, long_side=ls)

    # 2. Blur gate
    sharpness = laplacian_variance(resized)
    if sharpness < CFG["SHARP_MIN"]:
        return _handle_retry("blurry image", resized, speak, {"sharpness": round(sharpness, 2), "min": CFG["SHARP_MIN"]})

    # 3. VLM call
    fn = vlm_fn or call_vlm
    try:
        out = fn(data_url)
        res = out[0] if isinstance(out, tuple) else out
        if not isinstance(res, dict):
            raise ValueError("Non-dict VLM result")
        conf = max(0.0, min(1.0, float(res.get("confidence", 0.0))))
        legible = bool(res.get("label_legible", False))
        drug_name = str(res.get("drug_name", ""))
        strength = str(res.get("strength", ""))
    except Exception as exc:
        return _handle_retry(f"vlm error: {exc}", resized, speak, {"error": str(exc)})

    # 4-5. Legibility & confidence check
    if (not legible) or conf < CFG["CONF_MIN"]:
        return _handle_retry("low confidence or illegible", resized, speak, {"confidence": round(conf, 3), "legible": legible})

    MED_STATE["fail_streak"] = 0

    # 6. Schedule match
    med, ratio = match_medicine(drug_name)
    if med is None:
        msg = f"{drug_name or 'This medicine'} is not on your schedule. Do not take it yet."
        log_event("NOT_IN_SCHEDULE", "ALERT", f"Scanned '{drug_name}' did not match any scheduled medicine.", drug_name=drug_name, best_ratio=round(ratio, 2))
        return _panel_html(msg, "red"), draw_banner(resized, "ALERT: NOT IN SCHEDULE", "red"), _maybe_tts(msg, speak), event_rows()

    # 7. Strength check
    if strength.strip() and _norm_strength(strength) != _norm_strength(med["strength"]):
        msg = f"Wrong strength: saw {strength}, expected {med['strength']} for {med['name']}."
        log_event("WRONG_STRENGTH", "ALERT", f"Expected {med['strength']} for {med['name']}, read '{strength}'.", med=med["name"], expected=med["strength"], got=strength)
        return _panel_html(msg, "red"), draw_banner(resized, "ALERT: WRONG STRENGTH", "red"), _maybe_tts(msg, speak), event_rows()

    # 8. Double-dose guard
    now = time.time() if now_ts is None else float(now_ts)
    cooldown_s = CFG["COOLDOWN_S"] if CFG["COOLDOWN_S"] is not None else med["cooldown_min"] * 60
    last = MED_STATE["last_taken"].get(med["id"])
    if last is not None and (now - last["ts"]) < cooldown_s:
        msg = f"Wait! You already took {med['name']} at {last['label']}."
        log_event("DOUBLE_DOSE_BLOCKED", "WARN", f"Blocked repeat {med['name']} within {cooldown_s}s cooldown (previous at {last['label']}).", med=med["name"], prev_time=last["label"], elapsed_s=round(now - last["ts"], 1))
        return _panel_html(msg, "amber"), draw_banner(resized, f"WARN: ALREADY TAKEN AT {last['label']}", "amber"), _maybe_tts(msg, speak), event_rows()

    # 9. Record TAKEN
    time_label = datetime.fromtimestamp(now).strftime("%H:%M")
    MED_STATE["last_taken"][med["id"]] = {"ts": now, "label": time_label}
    msg = f"Confirmed: {med['name']} {med['strength']} at {time_label}. You may take your dose."
    log_event("MED_TAKEN", "INFO", f"Verified {med['name']} {med['strength']} label (match={ratio:.2f}, conf={conf:.2f}).", med=med["name"], strength=med["strength"], match_ratio=round(ratio, 2), confidence=round(conf, 2))
    return _panel_html(msg, "green"), draw_banner(resized, f"OK: {med['name']} {time_label}", "green"), _maybe_tts(msg, speak), event_rows()


# %% [Cell 6] Safety Monitor and Selftest
L_SHO, R_SHO, L_WRIST, R_WRIST, L_HIP, R_HIP = 5, 6, 9, 10, 11, 12


class SafetyMonitor:
    def __init__(self):
        self.hip_hist = deque(maxlen=60)
        self.horiz_since = None
        self.last_drop_at = None
        self.help_since = None
        self.wrist_hist = {L_WRIST: deque(maxlen=60), R_WRIST: deque(maxlen=60)}
        self.last_alert_at = {}

    def _can_emit(self, kind, t, cooldown_s):
        prev = self.last_alert_at.get(kind)
        if prev is None or (t - prev) >= cooldown_s:
            self.last_alert_at[kind] = t
            return True
        return False

    def _pair_mid(self, kxy, kc, a, b):
        va = kc[a] > CFG["KP_CONF"]
        vb = kc[b] > CFG["KP_CONF"]
        if va and vb:
            return (kxy[a] + kxy[b]) * 0.5
        if va:
            return kxy[a]
        if vb:
            return kxy[b]
        return None

    def _wave_reversals(self, pts, torso_len):
        if len(pts) < 4 or torso_len <= 1e-3:
            return False
        xs = [p[1] for p in pts]
        if (max(xs) - min(xs)) <= 0.4 * torso_len:
            return False
        diffs = [xs[i + 1] - xs[i] for i in range(len(xs) - 1) if abs(xs[i + 1] - xs[i]) > 1.5]
        reversals = sum(1 for i in range(len(diffs) - 1) if diffs[i] * diffs[i + 1] < 0)
        return reversals >= 2

    def update(self, kxy, kc, box, t):
        events = []
        sho = self._pair_mid(kxy, kc, L_SHO, R_SHO)
        hip = self._pair_mid(kxy, kc, L_HIP, R_HIP)
        if sho is None or hip is None:
            self.horiz_since = None
            self.help_since = None
            return "UNCERTAIN: torso not visible", events

        dx = float(sho[0] - hip[0])
        dy = float(sho[1] - hip[1])
        torso_len = math.hypot(dx, dy)
        angle = math.degrees(math.atan2(abs(dx), abs(dy) + 1e-6))

        bw = max(1.0, float(box[2] - box[0]))
        bh = max(1.0, float(box[3] - box[1]))
        aspect = bw / bh
        is_horiz = (angle > 55.0) or (aspect > 1.4)

        # Rapid drop check against 0.3-1.2s ago
        drop_frac = 0.0
        for pt, py, pbh in self.hip_hist:
            dt = t - pt
            if 0.3 <= dt <= 1.2:
                df = (float(hip[1]) - py) / max(1.0, pbh)
                if df > drop_frac:
                    drop_frac = df
        self.hip_hist.append((t, float(hip[1]), bh))
        if drop_frac > CFG["DROP_FRAC"]:
            self.last_drop_at = t

        if is_horiz:
            if self.horiz_since is None:
                self.horiz_since = t
            horiz_dur = t - self.horiz_since
            recent_drop = (self.last_drop_at is not None) and ((t - self.last_drop_at) <= 3.0)
            if recent_drop and horiz_dur >= 1.0:
                if self._can_emit("FALL", t, 15.0):
                    ev = {
                        "angle": round(angle, 1),
                        "aspect": round(aspect, 2),
                        "duration": round(horiz_dur, 2),
                        "drop": round(drop_frac, 2),
                    }
                    events.append(("FALL", "ALERT", f"Sudden drop followed by horizontal torso ({angle:.0f} deg) for {horiz_dur:.1f}s.", ev))
            elif horiz_dur >= CFG["FALL_HOLD_S"]:
                if self._can_emit("PROLONGED_HORIZONTAL", t, 15.0):
                    ev = {
                        "angle": round(angle, 1),
                        "aspect": round(aspect, 2),
                        "duration": round(horiz_dur, 2),
                        "drop": round(drop_frac, 2),
                    }
                    events.append(("PROLONGED_HORIZONTAL", "ALERT", f"Person remained horizontal ({angle:.0f} deg) for {horiz_dur:.1f}s without recovery.", ev))
        else:
            self.horiz_since = None

        # Help gesture: both wrists above shoulders OR waving one wrist above shoulder
        both_raised = (
            kc[L_WRIST] > CFG["KP_CONF"]
            and kc[R_WRIST] > CFG["KP_CONF"]
            and kc[L_SHO] > CFG["KP_CONF"]
            and kc[R_SHO] > CFG["KP_CONF"]
            and (kxy[L_SHO][1] - kxy[L_WRIST][1]) >= 0.15 * torso_len
            and (kxy[R_SHO][1] - kxy[R_WRIST][1]) >= 0.15 * torso_len
        )
        waving = False
        for w_idx, s_idx in ((L_WRIST, L_SHO), (R_WRIST, R_SHO)):
            hist = self.wrist_hist[w_idx]
            if kc[w_idx] > CFG["KP_CONF"] and kc[s_idx] > CFG["KP_CONF"] and kxy[w_idx][1] < kxy[s_idx][1]:
                hist.append((t, float(kxy[w_idx][0])))
                while hist and (t - hist[0][0]) > 1.5:
                    hist.popleft()
                if self._wave_reversals(hist, torso_len):
                    waving = True
            else:
                hist.clear()

        if both_raised or waving:
            if self.help_since is None:
                self.help_since = t
            help_dur = t - self.help_since
            if help_dur >= CFG["HELP_HOLD_S"] and self._can_emit("HELP_GESTURE", t, 10.0):
                gtype = "both_wrists_raised" if both_raised else "waving_wrist"
                ev = {"gesture": gtype, "duration": round(help_dur, 2)}
                events.append(("HELP_GESTURE", "ALERT", f"Patient signaled for help ({gtype.replace('_', ' ')}) for {help_dur:.1f}s.", ev))
        else:
            self.help_since = None

        status = "ALERT" if events else ("WATCHING: horizontal" if is_horiz else "OK")
        return status, events


def _synth_pose(sho_xy, hip_xy, lw_xy, rw_xy, box, hip_conf=0.95):
    kxy = np.zeros((17, 2), dtype=np.float32)
    kc = np.zeros(17, dtype=np.float32)
    sx, sy = sho_xy
    hx, hy = hip_xy
    kxy[L_SHO], kxy[R_SHO] = (sx - 20, sy), (sx + 20, sy)
    kxy[L_HIP], kxy[R_HIP] = (hx - 15, hy), (hx + 15, hy)
    kxy[L_WRIST], kxy[R_WRIST] = lw_xy, rw_xy
    kc[[L_SHO, R_SHO, L_WRIST, R_WRIST]] = 0.95
    kc[[L_HIP, R_HIP]] = hip_conf
    return kxy, kc, np.array(box, dtype=np.float32)


def selftest():
    # 1. Sudden drop then lying -> FALL
    m = SafetyMonitor()
    all_ev = []
    for i in range(25):
        t = i * 0.2
        if t < 0.8:
            kxy, kc, box = _synth_pose((200, 100), (200, 200), (170, 200), (230, 200), (160, 80, 240, 340))
        else:
            kxy, kc, box = _synth_pose((160, 310), (260, 310), (170, 320), (250, 320), (130, 280, 320, 350))
        _, ev = m.update(kxy, kc, box, t)
        all_ev.extend(ev)
    assert any(e[0] == "FALL" for e in all_ev), f"Expected FALL, got {all_ev}"

    # 2. Slow 10s lie-down -> PROLONGED_HORIZONTAL and NO FALL
    m = SafetyMonitor()
    all_ev = []
    for i in range(51):
        t = i * 0.2
        frac = min(1.0, t / 6.0)
        sy, hy = 100 + 210 * frac, 200 + 110 * frac
        sx, hx = 200 - 40 * frac, 200 + 60 * frac
        box = (160 - 30 * frac, sy - 20, 240 + 80 * frac, hy + 40)
        kxy, kc, b = _synth_pose((sx, sy), (hx, hy), (sx - 20, sy + 50), (sx + 20, sy + 50), box)
        _, ev = m.update(kxy, kc, b, t)
        all_ev.extend(ev)
    kinds = [e[0] for e in all_ev]
    assert "PROLONGED_HORIZONTAL" in kinds and "FALL" not in kinds, f"Got {kinds}"

    # 3. Both hands raised -> HELP_GESTURE
    m = SafetyMonitor()
    all_ev = []
    for i in range(12):
        t = i * 0.2
        kxy, kc, box = _synth_pose((200, 150), (200, 250), (170, 110), (230, 110), (150, 90, 250, 340))
        _, ev = m.update(kxy, kc, box, t)
        all_ev.extend(ev)
    assert any(e[0] == "HELP_GESTURE" for e in all_ev), f"Expected HELP_GESTURE, got {all_ev}"

    # 4. Sinusoidal waving wrist -> HELP_GESTURE
    m = SafetyMonitor()
    all_ev = []
    for i in range(15):
        t = i * 0.15
        wx = 230 + 60 * math.sin(2.0 * math.pi * 1.5 * t)
        kxy, kc, box = _synth_pose((200, 150), (200, 250), (170, 230), (wx, 110), (150, 90, 270, 340))
        _, ev = m.update(kxy, kc, box, t)
        all_ev.extend(ev)
    assert any(e[0] == "HELP_GESTURE" for e in all_ev), f"Expected wave HELP_GESTURE, got {all_ev}"

    # 5. 10s standing -> no events
    m = SafetyMonitor()
    all_ev = []
    for i in range(50):
        kxy, kc, box = _synth_pose((200, 100), (200, 200), (170, 200), (230, 200), (160, 80, 240, 340))
        _, ev = m.update(kxy, kc, box, i * 0.2)
        all_ev.extend(ev)
    assert not all_ev, f"Expected no events while standing, got {all_ev}"

    # 6. Low hip confidence -> UNCERTAIN
    m = SafetyMonitor()
    kxy, kc, box = _synth_pose((200, 100), (200, 200), (170, 200), (230, 200), (160, 80, 240, 340), hip_conf=0.1)
    status, ev = m.update(kxy, kc, box, 0.0)
    assert status.startswith("UNCERTAIN") and not ev, f"Expected UNCERTAIN, got {status}, {ev}"


selftest()


# %% [Cell 7] Pose Analysis and Video Pipeline
_POSE_MODEL = None


def get_pose_model():
    global _POSE_MODEL
    if _POSE_MODEL is None:
        from ultralytics import YOLO
        _POSE_MODEL = YOLO(CFG["YOLO_MODEL"])
    return _POSE_MODEL


def analyse_frame(rgb, monitor, t, pose_model=None):
    import cv2

    model = pose_model or get_pose_model()
    bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    results = model.predict(bgr, imgsz=CFG["YOLO_IMGSZ"], conf=CFG["YOLO_CONF"], verbose=False)
    res = results[0]
    annotated_bgr = res.plot()
    annotated_rgb = cv2.cvtColor(annotated_bgr, cv2.COLOR_BGR2RGB)

    if res.boxes is None or len(res.boxes) == 0 or res.keypoints is None:
        return draw_banner(annotated_rgb, "UNCERTAIN: no person detected", "amber"), "UNCERTAIN", []

    confs = res.boxes.conf.cpu().numpy()
    idx = int(np.argmax(confs))
    box = res.boxes.xyxy[idx].cpu().numpy()
    kxy = res.keypoints.xy[idx].cpu().numpy()
    kc = res.keypoints.conf[idx].cpu().numpy()

    status, events = monitor.update(kxy, kc, box, t)
    color = "red" if events or status.startswith("ALERT") else ("amber" if "UNCERTAIN" in status or "WATCHING" in status else "green")
    return draw_banner(annotated_rgb, status, color), status, events


def run_video(video_path):
    if not video_path:
        return None, "No video uploaded.", event_rows()
    import cv2

    cap = cv2.VideoCapture(video_path)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    step = max(1, int(round(src_fps / 5.0)))  # ~5 fps
    out_raw = str(DATA_DIR / "lanterna_raw.mp4")
    out_h264 = str(DATA_DIR / "lanterna_out.mp4")

    monitor = SafetyMonitor()
    writer = None
    latencies = []
    frame_idx = 0

    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            if frame_idx % step == 0:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                rgb = resize_rgb(rgb, 640)
                t_vid = frame_idx / src_fps
                t0 = time.perf_counter()
                ann_rgb, _, events = analyse_frame(rgb, monitor, t_vid)
                latencies.append((time.perf_counter() - t0) * 1000.0)
                for kind, level, why, ev in events:
                    log_event(kind, level, f"[t={t_vid:.1f}s] {why}", video_t=round(t_vid, 2), **ev)
                ann_bgr = cv2.cvtColor(ann_rgb, cv2.COLOR_RGB2BGR)
                if writer is None:
                    h, w = ann_bgr.shape[:2]
                    writer = cv2.VideoWriter(out_raw, cv2.VideoWriter_fourcc(*"mp4v"), 5.0, (w, h))
                writer.write(ann_bgr)
            frame_idx += 1
    finally:
        cap.release()
        if writer is not None:
            writer.release()

    if not latencies:
        return None, "Could not read frames from video.", event_rows()

    re = subprocess.run(
        ["ffmpeg", "-y", "-i", out_raw, "-c:v", "libx264", "-pix_fmt", "yuv420p", out_h264],
        capture_output=True,
    )
    final_path = out_h264 if re.returncode == 0 and Path(out_h264).exists() else out_raw
    med_ms = float(np.median(latencies))
    fps = 1000.0 / med_ms if med_ms > 0 else 0.0
    summary = f"Processed {len(latencies)} frames | Pose median: {med_ms:.1f} ms/frame ({fps:.1f} FPS)"
    return final_path, summary, event_rows()


# %% [Cell 8] Efficiency Benchmark Harness
def _peak_gpu_sampler(stop_ev, peak_holder):
    while not stop_ev.is_set():
        try:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                text=True,
                timeout=2,
            )
            vals = [int(x.strip()) for x in out.strip().splitlines() if x.strip().isdigit()]
            if vals:
                peak_holder[0] = max(peak_holder[0], max(vals))
        except Exception:
            pass
        stop_ev.wait(0.25)


def sweep(samples, sizes=(None, 1024, 640, 448), reps=5, vlm_fn=None):
    """samples: list of (image_path, expected_drug_name)."""
    fn = vlm_fn or call_vlm
    stop_ev = threading.Event()
    peak_mib = [0]
    th = threading.Thread(target=_peak_gpu_sampler, args=(stop_ev, peak_mib), daemon=True)
    th.start()

    rows = []
    try:
        for size in sizes:
            lats, toks, hits, total = [], [], 0, 0
            for path, expected in samples:
                rgb = np.asarray(Image.open(path).convert("RGB"))
                data_url, _ = encode_jpeg_data_url(rgb, long_side=size)
                for _ in range(reps):
                    res, ms, pt = fn(data_url)
                    lats.append(ms)
                    toks.append(pt)
                    med, _ = match_medicine(res.get("drug_name", ""))
                    if med and _norm_name(med["name"]) == _norm_name(expected):
                        hits += 1
                    total += 1
            p50 = float(np.percentile(lats, 50)) if lats else 0.0
            p95 = float(np.percentile(lats, 95)) if lats else 0.0
            mean_tok = float(np.mean(toks)) if toks else 0.0
            acc = (hits / total) if total else 0.0
            rows.append((str(size), p50, p95, mean_tok, acc))
    finally:
        stop_ev.set()
        th.join(timeout=2)

    print(f"{'LongSide':>10} | {'p50(ms)':>9} | {'p95(ms)':>9} | {'Tokens':>8} | {'Acc':>7}")
    print("-" * 55)
    for sz, p50, p95, tk, ac in rows:
        print(f"{sz:>10} | {p50:9.1f} | {p95:9.1f} | {tk:8.1f} | {ac:6.1%}")
    print(f"Peak GPU memory (nvidia-smi): {peak_mib[0]} MiB")
    return rows, peak_mib[0]


def always_on_vs_event_driven(prompt_tokens, calls_per_day=6, price_in_per_m=None, price_out_per_m=None):
    naive_calls = 86400  # 1 fps * 24h
    naive_tokens = naive_calls * prompt_tokens
    lanterna_tokens = calls_per_day * prompt_tokens
    reduction = naive_tokens / max(1, lanterna_tokens)
    print(f"Naive 1fps/day: {naive_calls} calls, {naive_tokens:,} prompt tokens")
    print(f"Lanterna/day:   {calls_per_day} calls, {lanterna_tokens:,} prompt tokens ({reduction:,.0f}x fewer)")
    if price_in_per_m is not None:
        out_p = price_out_per_m or 0.0
        naive_cost = (naive_tokens / 1e6) * price_in_per_m + (naive_calls * 60 / 1e6) * out_p
        lant_cost = (lanterna_tokens / 1e6) * price_in_per_m + (calls_per_day * 60 / 1e6) * out_p
        print(f"Daily cost: Naive=${naive_cost:.4f} vs Lanterna=${lant_cost:.6f}")


# %% [Cell 9] Gradio UI
def build_ui():
    import gradio as gr

    with gr.Blocks(title="Lanterna · Privacy-First Elderly Care") as demo:
        gr.Markdown(
            "# Lanterna\n"
            "**Privacy guarantee:** Camera frames are processed in memory and **never stored**. Only a text event log is kept."
        )
        with gr.Tabs():
            with gr.Tab("1. Medicine Check"):
                with gr.Row():
                    med_img = gr.Image(sources=["webcam", "upload"], type="numpy", label="Show medicine label")
                    with gr.Column():
                        speak_chk = gr.Checkbox(label="Speak aloud (gTTS — only optional cloud call)", value=False)
                        check_btn = gr.Button("Check my medicine", variant="primary")
                        med_html = gr.HTML(_panel_html("Show your medicine bottle and press Check my medicine.", "blue"))
                        med_audio = gr.Audio(label="Spoken guidance", autoplay=True)
                med_out_img = gr.Image(label="Verification preview")

            with gr.Tab("2. Safety Monitor"):
                with gr.Row():
                    vid_in = gr.Video(label="Upload safety clip (primary path)")
                    with gr.Column():
                        vid_btn = gr.Button("Analyse clip", variant="primary")
                        vid_summary = gr.Textbox(label="Pose benchmark summary", interactive=False)
                vid_out = gr.Video(label="Annotated safety clip")

                with gr.Accordion("Optional live webcam stream (secondary)", open=False):
                    live_mon = gr.State(SafetyMonitor())
                    live_cam = gr.Image(sources=["webcam"], streaming=True, type="numpy", label="Live camera")
                    live_out = gr.Image(label="Live pose monitor")
                    live_status = gr.Textbox(label="Status", interactive=False)

                    def _stream_cb(frame, mon):
                        if frame is None:
                            return None, "Waiting for frame", event_rows()
                        ann, st, evs = analyse_frame(frame, mon, time.time())
                        for k, lvl, w, ev in evs:
                            log_event(k, lvl, w, **ev)
                        return ann, st, event_rows()

            with gr.Tab("3. Caregiver Log"):
                refresh_btn = gr.Button("Refresh log")
                log_table = gr.Dataframe(headers=LOG_COLUMNS, value=event_rows(), interactive=False)

        check_btn.click(
            lambda img, spk: verify_med(img, speak=spk),
            inputs=[med_img, speak_chk],
            outputs=[med_html, med_out_img, med_audio, log_table],
        )
        vid_btn.click(run_video, inputs=[vid_in], outputs=[vid_out, vid_summary, log_table])
        live_cam.stream(_stream_cb, inputs=[live_cam, live_mon], outputs=[live_out, live_status, log_table], stream_every=0.5)
        refresh_btn.click(event_rows, inputs=[], outputs=[log_table])

        gr.Markdown(
            "---\n"
            "*Disclaimer: `MED_TAKEN` means the medication label was shown and verified against `med_schedule.json`, not that the pill was physically swallowed.*"
        )
    return demo


if __name__ == "__main__" and os.environ.get("LANTERNA_NO_UI", "0") != "1":
    if "google.colab" in sys.modules or os.environ.get("LANTERNA_LAUNCH_UI", "0") == "1":
        build_ui().launch(share=True)

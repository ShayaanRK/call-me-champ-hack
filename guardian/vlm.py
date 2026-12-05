"""Vision-language checks with Claude, used where pixel rules alone are not reliable:
which pill compartment was emptied, is the stove really on, does the person look ready
to go outside, and a live "find my glasses" search across all cameras.

Every call runs on a worker thread and returns a Future, so the video loop never waits.
"""
from __future__ import annotations

import base64
import json
import logging
from concurrent.futures import Future, ThreadPoolExecutor

import cv2
import numpy as np

log = logging.getLogger("guardian.vlm")

SYSTEM = (
    "You are the vision component of a home-safety monitor for an older person living with "
    "Alzheimer's disease. Their family relies on your answers to decide whether to call or rush "
    "over, so report only what is visible in the still frames from fixed home cameras. If the "
    "image is unclear (dark, blurred, blocked), say so and use low confidence instead of guessing."
)

CONFIDENCE = {"type": "string", "enum": ["low", "medium", "high"]}


def _jpeg_b64(img: np.ndarray, max_side: int = 1024) -> str:
    h, w = img.shape[:2]
    scale = max_side / max(h, w)
    if scale < 1:
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.standard_b64encode(buf.tobytes()).decode("ascii")


class VLM:
    def __init__(self, cfg: dict):
        self.model = cfg.get("model", "claude-opus-5-5")
        self.enabled = bool(cfg.get("enabled", True))
        self.search_timeout = float(cfg.get("search_timeout_seconds", 60))
        self.client = None
        self.pool = ThreadPoolExecutor(max_workers=2, thread_name_prefix="vlm")
        if not self.enabled:
            return
        try:
            import anthropic

            self._anthropic = anthropic
            self.client = anthropic.Anthropic(
                max_retries=int(cfg.get("max_retries", 0)), timeout=float(cfg.get("timeout_seconds", 20))
            )
            self.pool.submit(self._verify)
        except Exception as e:
            log.warning("AI vision checks disabled: %s", e)
            self.enabled = False

    def _verify(self) -> None:
        """Free model lookup, so missing credentials show up at startup, not during an emergency."""
        a = self._anthropic
        try:
            self.client.models.retrieve(self.model)
            log.info("AI vision checks enabled (%s)", self.model)
        except a.APIConnectionError as e:
            log.warning("Cannot reach the Claude API right now (%s); will retry on the next check", e)
        except Exception as e:
            self.enabled = False
            log.warning("AI vision checks OFF (run `ant auth login` or set ANTHROPIC_API_KEY): %s", e)

    @property
    def available(self) -> bool:
        return self.enabled and self.client is not None

    def _ask(self, images: list[tuple[str, np.ndarray]], prompt: str, schema: dict, effort: str = "low",
             timeout: float | None = None) -> dict | None:
        content: list[dict] = []
        for label, img in images:
            content.append({"type": "text", "text": label})
            content.append({"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": _jpeg_b64(img)}})
        content.append({"type": "text", "text": prompt})
        a = self._anthropic
        extra = {} if timeout is None else {"timeout": timeout}
        try:
            resp = self.client.beta.messages.create(
                **extra,
                model=self.model,
                max_tokens=16000,
                system=SYSTEM,
                thinking={"type": "adaptive"},
                output_config={"effort": effort, "format": {"type": "json_schema", "schema": schema}},
                betas=["server-side-fallback-2026-07-01"],
                fallbacks="default",
                messages=[{"role": "user", "content": content}],
            )
        except a.AuthenticationError:
            log.error("Claude credentials missing or invalid: AI checks turned off (run `ant auth login` or set ANTHROPIC_API_KEY)")
            self.enabled = False
            return None
        except a.RateLimitError:
            log.warning("Claude rate limited; skipping this AI check")
            return None
        except a.APIStatusError as e:
            log.warning("Claude API error %s: %s", e.status_code, e.message)
            return None
        except a.APIConnectionError as e:
            log.warning("Cannot reach Claude API: %s", e)
            return None
        except Exception as e:  # e.g. no credentials at all: the rules must carry on without AI
            log.error("AI check failed: %s", e)
            return None

        if resp.stop_reason == "refusal":
            log.warning("AI check declined: %s", getattr(resp.stop_details, "category", None))
            return None
        if resp.stop_reason == "max_tokens":
            log.warning("AI check was cut off")
            return None
        text = next((b.text for b in resp.content if b.type == "text"), None)
        if not text:
            return None
        try:
            return json.loads(text)
        except json.JSONDecodeError:
            log.warning("AI check returned invalid JSON: %s", text[:200])
            return None

    def submit(self, fn, *args) -> Future:
        return self.pool.submit(fn, *args)

    # ---- specific checks -------------------------------------------------

    def pillbox_change(self, before: np.ndarray, after: np.ndarray, layout: str, labels: list[str]) -> dict | None:
        schema = {
            "type": "object",
            "properties": {
                "dose_taken": {"type": "boolean"},
                "emptied_compartments": {"type": "array", "items": {"type": "string", "enum": labels}},
                "lid_left_open": {"type": "boolean"},
                "confidence": CONFIDENCE,
                "explanation": {"type": "string"},
            },
            "required": ["dose_taken", "emptied_compartments", "lid_left_open", "confidence", "explanation"],
            "additionalProperties": False,
        }
        prompt = (
            "These are two crops of the same pill organizer from a fixed camera. Image A was taken just "
            "BEFORE the person touched it and image B just AFTER.\n"
            f"Layout: {layout}\n"
            f"Compartment labels in reading order (left to right, top to bottom): {', '.join(labels)}\n\n"
            "Compare the compartments. List every compartment that held pills in A and is empty or has "
            "fewer pills in B. Set dose_taken to true only if pills were removed from at least one "
            "compartment. Set lid_left_open if a compartment lid is visibly open in B. Keep the "
            "explanation to one sentence a family member can read."
        )
        return self._ask([("Image A (before):", before), ("Image B (after):", after)], prompt, schema, effort="medium")

    def stove_state(self, frame: np.ndarray) -> dict | None:
        schema = {
            "type": "object",
            "properties": {
                "stove_on": {"type": "boolean"},
                "evidence": {"type": "string"},
                "confidence": CONFIDENCE,
            },
            "required": ["stove_on", "evidence", "confidence"],
            "additionalProperties": False,
        }
        prompt = (
            "This frame is from a kitchen camera; the stove or cooktop is inside the green box. "
            "Is any burner, hob or the oven switched on? Signs include a visible flame, a glowing red "
            "element, a lit indicator light, or a pot steaming or boiling. Give the evidence in one short sentence."
        )
        return self._ask([("Kitchen camera:", frame)], prompt, schema)

    def exit_check(self, frame: np.ndarray) -> dict | None:
        schema = {
            "type": "object",
            "properties": {
                "appears_leaving": {"type": "boolean"},
                "outdoor_clothing": {"type": "boolean"},
                "description": {"type": "string"},
            },
            "required": ["appears_leaving", "outdoor_clothing", "description"],
            "additionalProperties": False,
        }
        prompt = (
            "This frame is from the camera that watches the front door, at night. Describe in one "
            "sentence what the person is doing. Are they wearing outdoor clothing (coat, jacket, shoes, "
            "hat)? Do they appear to be leaving (opening the door, holding the handle, carrying a bag)?"
        )
        return self._ask([("Front door camera:", frame)], prompt, schema)

    def find_object(self, item: str, frames: dict[str, np.ndarray]) -> dict | None:
        cams = list(frames)
        schema = {
            "type": "object",
            "properties": {
                "found": {"type": "boolean"},
                "camera": {"type": "string", "enum": cams + ["none"]},
                "location_description": {"type": "string"},
                "confidence": CONFIDENCE,
            },
            "required": ["found", "camera", "location_description", "confidence"],
            "additionalProperties": False,
        }
        prompt = (
            f"A family member is looking for the person's {item}. Look carefully at each camera view, "
            f"including small objects on tables, shelves, sofas and beds. If you can see the {item}, say "
            "which camera and describe exactly where (e.g. 'on the armrest of the grey sofa, left side'). "
            "If not visible in any view, set found to false and camera to 'none'."
        )
        images = [(f"Camera '{name}':", img) for name, img in frames.items()]
        # a person is waiting for this answer and no alarm depends on it, so it may take longer
        return self._ask(images, prompt, schema, effort="medium", timeout=getattr(self, "search_timeout", 60))

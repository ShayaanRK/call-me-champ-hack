"""Generate 12 synthetic medication label images (OpenCV + NumPy only) and samples.json."""
import json
from pathlib import Path

import cv2
import numpy as np


def _draw_label(drug_line, strength_line):
    img = np.full((360, 640, 3), 245, dtype=np.uint8)
    cv2.rectangle(img, (28, 28), (612, 332), (210, 215, 225), 3)
    cv2.rectangle(img, (28, 28), (612, 95), (35, 90, 175), -1)
    cv2.putText(img, "PRESCRIPTION LABEL", (48, 72), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 255, 255), 2)
    cv2.putText(img, drug_line, (52, 175), cv2.FONT_HERSHEY_SIMPLEX, 1.5, (20, 25, 35), 3)
    cv2.putText(img, strength_line, (52, 240), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (45, 55, 70), 2)
    cv2.putText(img, "Take as directed by physician", (52, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (90, 95, 105), 2)
    return img


def _add_glare(img):
    out = img.astype(np.float32)
    h, w = out.shape[:2]
    yy, xx = np.mgrid[0:h, 0:w]
    blob = np.exp(-(((xx - w * 0.65) ** 2) / (2 * 95.0**2) + ((yy - h * 0.48) ** 2) / (2 * 55.0**2)))
    out += blob[..., None] * 180.0
    return np.clip(out, 0, 255).astype(np.uint8)


def _low_contrast(img):
    return np.clip(img.astype(np.float32) * 0.35 + 115.0, 0, 255).astype(np.uint8)


def _rotate(img, angle=14):
    h, w = img.shape[:2]
    mat = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
    return cv2.warpAffine(img, mat, (w, h), borderValue=(220, 220, 220))


def generate_samples(out_dir="samples"):
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    meds = [
        ("Metformin", "500 mg"),
        ("Amlodipine", "5 mg"),
    ]
    variants = [
        ("clean", lambda x: x),
        ("blur_mild", lambda x: cv2.GaussianBlur(x, (9, 9), 2.5)),
        ("blur_heavy", lambda x: cv2.GaussianBlur(x, (21, 21), 8.0)),
        ("glare", _add_glare),
        ("low_contrast", _low_contrast),
        ("rotated", lambda x: _rotate(x, 14)),
    ]

    manifest = []
    for drug, strength in meds:
        base = _draw_label(drug, strength)
        for vname, fn in variants:
            fname = f"{drug.lower()}_{vname}.jpg"
            fpath = out / fname
            cv2.imwrite(str(fpath), fn(base))
            manifest.append({"file": str(fpath), "expected": drug, "variant": vname})

    manifest_path = out / "samples.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Wrote {len(manifest)} synthetic label images to {out} and {manifest_path}")
    return manifest


if __name__ == "__main__":
    generate_samples()

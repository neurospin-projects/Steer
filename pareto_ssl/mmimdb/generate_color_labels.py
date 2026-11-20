"""
Compute pixel-level color statistics for every MM-IMDb poster.

All labels are derived purely from the poster image — no metadata, no ML model.

Output: color_labels.json
  {
    "movie_id": {
      "mean_brightness":  float,   # mean V channel (0-1)
      "mean_saturation":  float,   # mean S channel (0-1)
      "mean_hue":         float,   # mean H of saturated pixels (0-360), null if achromatic
      "warm_pixel_ratio": float,   # fraction of saturated pixels with warm hue (0-1)

      "brightness_label": str,     # "dark" | "medium" | "bright"
      "saturation_label": str,     # "greyscale" | "muted" | "vivid"
      "warmth_label":     str,     # "cool" | "neutral" | "warm"
      "dominant_hue":     str      # "red"|"orange"|"yellow"|"green"|"cyan"|"blue"|"purple"|"achromatic"
    }
  }

Thresholds
----------
  Brightness : dark < 0.35 <= medium < 0.65 <= bright
  Saturation : greyscale < 0.10 <= muted < 0.35 <= vivid
  Warmth     : cool < 0.35 <= neutral < 0.65 <= warm
  Saturated pixel: S > 0.15 (used for hue statistics)
"""

import json
import logging
import argparse
import collections
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

BASE = Path("/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/pareto_ssl/mmimdb")

# ── thresholds ────────────────────────────────────────────────────────────────
BRIGHT_THRESHOLDS   = (0.35, 0.65)   # dark | medium | bright
SAT_THRESHOLDS      = (0.10, 0.35)   # greyscale | muted | vivid
WARM_THRESHOLDS     = (0.35, 0.65)   # cool | neutral | warm
SAT_PIXEL_MIN       = 0.15           # minimum S to count a pixel as "colored"

# Warm hues: reds/oranges/yellows (0-70°) + magentas/reds wrapping (290-360°)
WARM_HUE_RANGES = [(0, 70), (290, 360)]


# ── label helpers ─────────────────────────────────────────────────────────────

def brightness_label(v: float) -> str:
    if v < BRIGHT_THRESHOLDS[0]:  return "dark"
    if v < BRIGHT_THRESHOLDS[1]:  return "medium"
    return "bright"


def saturation_label(s: float) -> str:
    if s < SAT_THRESHOLDS[0]:  return "greyscale"
    if s < SAT_THRESHOLDS[1]:  return "muted"
    return "vivid"


def warmth_label(ratio: float) -> str:
    if ratio < WARM_THRESHOLDS[0]:  return "cool"
    if ratio < WARM_THRESHOLDS[1]:  return "neutral"
    return "warm"


def dominant_hue_label(mean_hue: float | None) -> str:
    if mean_hue is None:
        return "achromatic"
    h = mean_hue
    if h < 20 or h >= 340:   return "red"
    if h < 50:                return "orange"
    if h < 90:                return "yellow"
    if h < 150:               return "green"
    if h < 200:               return "cyan"
    if h < 270:               return "blue"
    return "purple"


# ── core computation ──────────────────────────────────────────────────────────

def compute_stats(img: Image.Image) -> dict:
    # Resize to fixed size for speed — statistics are robust to resolution
    img = img.resize((256, 256), Image.BILINEAR).convert("RGB")
    arr = np.array(img, dtype=np.float32) / 255.0  # (256, 256, 3)

    R, G, B = arr[..., 0], arr[..., 1], arr[..., 2]
    V = arr.max(axis=2)                             # Value
    m = arr.min(axis=2)
    delta = V - m

    # Saturation (avoid division by zero on black pixels)
    S = np.where(V > 0, delta / V, 0.0)

    # Hue in degrees [0, 360)
    H = np.zeros_like(V)
    mask_r = (delta > 0) & (V == R)
    mask_g = (delta > 0) & (V == G)
    mask_b = (delta > 0) & (V == B)
    H[mask_r] = (60 * ((G[mask_r] - B[mask_r]) / delta[mask_r])) % 360
    H[mask_g] = (60 * ((B[mask_g] - R[mask_g]) / delta[mask_g]) + 120) % 360
    H[mask_b] = (60 * ((R[mask_b] - G[mask_b]) / delta[mask_b]) + 240) % 360

    mean_V = float(V.mean())
    mean_S = float(S.mean())

    # Hue stats only on saturated (colored) pixels
    saturated = S > SAT_PIXEL_MIN
    n_saturated = saturated.sum()

    if n_saturated > 0:
        H_sat = H[saturated]
        mean_hue = float(H_sat.mean())

        # Warm pixel ratio
        is_warm = np.zeros(n_saturated, dtype=bool)
        for lo, hi in WARM_HUE_RANGES:
            is_warm |= (H_sat >= lo) & (H_sat < hi)
        warm_ratio = float(is_warm.mean())
    else:
        mean_hue  = None
        warm_ratio = 0.0

    return {
        "mean_brightness":  round(mean_V, 4),
        "mean_saturation":  round(mean_S, 4),
        "mean_hue":         round(mean_hue, 2) if mean_hue is not None else None,
        "warm_pixel_ratio": round(warm_ratio, 4),
        "brightness_label": brightness_label(mean_V),
        "saturation_label": saturation_label(mean_S),
        "warmth_label":     warmth_label(warm_ratio),
        "dominant_hue":     dominant_hue_label(mean_hue),
    }


# ── main ──────────────────────────────────────────────────────────────────────

def process_dataset(dataset_dir: Path, output_path: Path, resume: bool = True):
    jpeg_files = sorted(dataset_dir.glob("*.jpeg"))
    log.info(f"Found {len(jpeg_files)} posters")

    results: dict = {}
    if resume and output_path.exists():
        with open(output_path) as f:
            results = json.load(f)
        log.info(f"Resuming — {len(results)} already processed")

    to_process = [p for p in jpeg_files if p.stem not in results]
    log.info(f"Remaining: {len(to_process)}")

    errors = []

    for p in tqdm(to_process, desc="Color stats"):
        try:
            img = Image.open(p)
            results[p.stem] = compute_stats(img)
        except Exception as e:
            log.warning(f"Failed {p.name}: {e}")
            errors.append(p.stem)
            results[p.stem] = {
                "mean_brightness": None, "mean_saturation": None,
                "mean_hue": None, "warm_pixel_ratio": None,
                "brightness_label": "error", "saturation_label": "error",
                "warmth_label": "error", "dominant_hue": "error",
            }

        if len(results) % 1000 == 0:
            with open(output_path, "w") as f:
                json.dump(results, f)

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    _print_summary(results, errors)


def _print_summary(results: dict, errors: list):
    valid = {k: v for k, v in results.items() if v["brightness_label"] != "error"}
    log.info("=" * 55)
    log.info(f"Complete. Total: {len(results)} | Errors: {len(errors)}")

    for field in ("brightness_label", "saturation_label", "warmth_label", "dominant_hue"):
        dist = collections.Counter(v[field] for v in valid.values())
        log.info(f"\n{field}:")
        for label, n in dist.most_common():
            log.info(f"  {label:<12} {n:>6}  ({100*n/len(valid):.1f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", default=str(BASE / "dataset"))
    parser.add_argument("--output",      default=str(BASE / "color_labels.json"))
    parser.add_argument("--no_resume",   action="store_true")
    args = parser.parse_args()

    process_dataset(
        dataset_dir=Path(args.dataset_dir),
        output_path=Path(args.output),
        resume=not args.no_resume,
    )

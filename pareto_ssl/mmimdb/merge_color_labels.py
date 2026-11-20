"""
Merge color statistics from color_labels.json into each movie's .json file,
processed split by split (test → val → train) so you can inspect results early.

Adds a "color_stats" key to every dataset_split/{split}/{movie_id}.json:

  "color_stats": {
    "mean_brightness":  0.3821,
    "mean_saturation":  0.2134,
    "mean_hue":         214.5,
    "warm_pixel_ratio": 0.1820,
    "brightness_label": "medium",
    "saturation_label": "muted",
    "warmth_label":     "cool",
    "dominant_hue":     "blue"
  }

Files in dataset_split/ are symlinks → writes go through to dataset/ originals.
Safe to re-run — overwrites existing "color_stats" keys.
"""

import json
import logging
from pathlib import Path
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

BASE          = Path("/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/pareto_ssl/mmimdb")
LABELS_FILE   = BASE / "color_labels.json"
SPLIT_DIR     = BASE / "dataset_split"
SPLIT_ORDER   = ["test", "val", "train"]


def main():
    if not LABELS_FILE.exists():
        log.error(f"{LABELS_FILE.name} not found — run generate_color_labels.py first")
        return

    with open(LABELS_FILE) as f:
        labels: dict = json.load(f)
    log.info(f"Loaded {len(labels)} entries from {LABELS_FILE.name}")

    for split in SPLIT_ORDER:
        split_dir = SPLIT_DIR / split
        if not split_dir.exists():
            log.warning(f"Split folder not found: {split_dir} — skipping")
            continue

        json_files = sorted(split_dir.glob("*.json"))
        log.info(f"\n[{split.upper()}]  {len(json_files)} movies")

        missing, errors = [], []

        for json_path in tqdm(json_files, desc=split):
            movie_id = json_path.stem

            if movie_id not in labels:
                missing.append(movie_id)
                continue

            try:
                with open(json_path) as f:
                    meta = json.load(f)

                meta["color_stats"] = labels[movie_id]

                with open(json_path, "w") as f:
                    json.dump(meta, f, indent=4)

            except Exception as e:
                log.warning(f"Failed {movie_id}: {e}")
                errors.append(movie_id)

        updated = len(json_files) - len(missing) - len(errors)
        log.info(f"[{split.upper()}]  updated:{updated}  missing_label:{len(missing)}  errors:{len(errors)}")

    log.info("\nDone.")


if __name__ == "__main__":
    main()

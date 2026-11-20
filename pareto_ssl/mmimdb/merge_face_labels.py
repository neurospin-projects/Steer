"""
Merge face detection results from face_labels.json into each movie's .json file.

Adds a "face_detection" key to every dataset/{movie_id}.json:

  "face_detection": {
    "face_count":  2,
    "confidences": [0.9999, 0.9821],
    "mean_conf":   0.9910,
    "min_conf":    0.9821,
    "split":       "test"
  }

Safe to re-run — existing "face_detection" keys are overwritten with the
latest values from face_labels.json.
"""

import json
import logging
from pathlib import Path
from tqdm import tqdm

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

BASE        = Path("/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/pareto_ssl/mmimdb")
LABELS_FILE = BASE / "face_labels.json"
DATASET_DIR = BASE / "dataset"


def main():
    with open(LABELS_FILE) as f:
        labels: dict = json.load(f)
    log.info(f"Loaded {len(labels)} entries from {LABELS_FILE.name}")

    missing, errors = [], []

    for movie_id, face_data in tqdm(labels.items(), desc="Merging"):
        json_path = DATASET_DIR / f"{movie_id}.json"

        if not json_path.exists():
            missing.append(movie_id)
            continue

        try:
            with open(json_path) as f:
                meta = json.load(f)

            meta["face_detection"] = {
                "face_count":  face_data["face_count"],
                "confidences": face_data["confidences"],
                "mean_conf":   face_data["mean_conf"],
                "min_conf":    face_data["min_conf"],
                "split":       face_data["split"],
            }

            with open(json_path, "w") as f:
                json.dump(meta, f, indent=4)

        except Exception as e:
            log.warning(f"Failed on {movie_id}: {e}")
            errors.append(movie_id)

    log.info(f"Done. Updated: {len(labels) - len(missing) - len(errors)}")
    if missing:
        log.warning(f"Missing .json files: {len(missing)}")
    if errors:
        log.warning(f"Write errors: {len(errors)}")


if __name__ == "__main__":
    main()

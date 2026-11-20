"""
Generate face-count pseudo-labels for MM-IMDb posters using MTCNN (GPU).

Outputs
-------
face_labels.json   — per-movie detection results
face_splits.json   — train/val/test split (70/10/20), created once and reused on resume

Per-entry schema in face_labels.json:
  {
    "face_count":   int,          # raw detected faces (−1 = error)
    "confidences":  [float, ...], # per-face MTCNN score (empty list if 0 faces)
    "mean_conf":    float | null, # mean score across detected faces
    "min_conf":     float | null, # lowest score — the most uncertain face
    "split":        str           # "test" | "val" | "train"
  }

Processing order: test → val → train
  Results are saved after every 1 000 images so you can inspect test/val
  well before training is finished.

Confidence interpretation
  MTCNN returns a score in (0, 1) for every detected face.
  Detections with min_conf < 0.90 are worth a manual look.
"""

import json
import logging
import argparse
import collections
import random
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
import torch
from facenet_pytorch import MTCNN

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
)
log = logging.getLogger(__name__)

SPLIT_RATIOS = {"test": 0.20, "val": 0.10, "train": 0.70}
PROCESS_ORDER = ["test", "val", "train"]   # check results on small splits first
UNCERTAIN_THRESHOLD = 0.90                 # min_conf below this → worth reviewing


# ── split helpers ────────────────────────────────────────────────────────────

def make_split(ids: list[str], seed: int = 42) -> dict[str, list[str]]:
    """Create a reproducible 70/10/20 split and return {split: [ids]}."""
    rng = random.Random(seed)
    shuffled = ids[:]
    rng.shuffle(shuffled)
    n = len(shuffled)
    n_test  = int(round(n * SPLIT_RATIOS["test"]))
    n_val   = int(round(n * SPLIT_RATIOS["val"]))
    return {
        "test":  shuffled[:n_test],
        "val":   shuffled[n_test: n_test + n_val],
        "train": shuffled[n_test + n_val:],
    }


def load_or_create_split(jpeg_files: list[Path], split_path: Path) -> dict[str, list[str]]:
    if split_path.exists():
        with open(split_path) as f:
            split = json.load(f)
        log.info(
            f"Loaded existing split from {split_path.name} — "
            f"test:{len(split['test'])}  val:{len(split['val'])}  train:{len(split['train'])}"
        )
    else:
        all_ids = [p.stem for p in jpeg_files]
        split = make_split(all_ids)
        with open(split_path, "w") as f:
            json.dump(split, f, indent=2)
        log.info(
            f"Created new split → {split_path.name} — "
            f"test:{len(split['test'])}  val:{len(split['val'])}  train:{len(split['train'])}"
        )
    return split


# ── detection ────────────────────────────────────────────────────────────────

def detect_batch(mtcnn: MTCNN, images: list, valid_ids: list[str]) -> dict[str, dict]:
    """Run batch detection; return {movie_id: raw_result}."""
    out = {}
    try:
        batch_boxes, batch_probs = mtcnn.detect(images)
        for movie_id, boxes, probs in zip(valid_ids, batch_boxes, batch_probs):
            if boxes is None or len(boxes) == 0:
                out[movie_id] = {"face_count": 0, "confidences": []}
            else:
                confs = [float(p) for p in probs]
                out[movie_id] = {"face_count": len(boxes), "confidences": confs}
    except Exception as e:
        log.warning(f"Batch failed ({e}), falling back to single-image mode")
        for movie_id, img in zip(valid_ids, images):
            try:
                boxes, probs = mtcnn.detect(img)
                if boxes is None or len(boxes) == 0:
                    out[movie_id] = {"face_count": 0, "confidences": []}
                else:
                    confs = [float(p) for p in probs]
                    out[movie_id] = {"face_count": len(boxes), "confidences": confs}
            except Exception as e2:
                log.warning(f"Single-image failed {movie_id}: {e2}")
                out[movie_id] = {"face_count": -1, "confidences": []}
    return out


def enrich(raw: dict, split_label: str) -> dict:
    """Add mean_conf, min_conf, split to a raw detection entry."""
    confs = raw["confidences"]
    return {
        "face_count":  raw["face_count"],
        "confidences": confs,
        "mean_conf":   float(np.mean(confs)) if confs else None,
        "min_conf":    float(np.min(confs))  if confs else None,
        "split":       split_label,
    }


# ── main loop ────────────────────────────────────────────────────────────────

def process_dataset(
    dataset_dir: Path,
    output_path: Path,
    split_path: Path,
    batch_size: int = 16,
    resume: bool = True,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Using device: {device}")

    mtcnn = MTCNN(
        keep_all=True,
        device=device,
        post_process=False,
        min_face_size=20,
        thresholds=[0.6, 0.7, 0.7],
    )

    jpeg_files = sorted(dataset_dir.glob("*.jpeg"))
    log.info(f"Found {len(jpeg_files)} posters")

    split = load_or_create_split(jpeg_files, split_path)
    id_to_split = {mid: s for s, ids in split.items() for mid in ids}

    results: dict[str, dict] = {}
    if resume and output_path.exists():
        with open(output_path) as f:
            results = json.load(f)
        log.info(f"Resuming — {len(results)} already processed")

    # Build ordered list: test → val → train
    id_to_path = {p.stem: p for p in jpeg_files}
    ordered_ids = []
    for s in PROCESS_ORDER:
        ordered_ids.extend(split[s])

    to_process = [id_to_path[mid] for mid in ordered_ids
                  if mid not in results and mid in id_to_path]
    log.info(f"Remaining: {len(to_process)}")

    errors = []

    for batch_start in tqdm(range(0, len(to_process), batch_size), desc="MTCNN"):
        batch_paths = to_process[batch_start: batch_start + batch_size]
        images, valid_ids = [], []

        for p in batch_paths:
            try:
                img = Image.open(p).convert("RGB").resize((512, 512), Image.BILINEAR)
                images.append(img)
                valid_ids.append(p.stem)
            except Exception as e:
                log.warning(f"Cannot open {p.name}: {e}")
                errors.append(p.stem)
                results[p.stem] = enrich({"face_count": -1, "confidences": []}, id_to_split[p.stem])

        if not images:
            continue

        raw = detect_batch(mtcnn, images, valid_ids)
        for movie_id, r in raw.items():
            results[movie_id] = enrich(r, id_to_split[movie_id])
            if r["face_count"] == -1:
                errors.append(movie_id)

        processed_so_far = batch_start + len(batch_paths)
        if processed_so_far % 1000 < batch_size:
            with open(output_path, "w") as f:
                json.dump(results, f)
            # Progress per split
            done_per_split = collections.Counter(
                v["split"] for v in results.values() if v["face_count"] >= 0
            )
            log.info(
                f"Checkpoint {len(results)} total — "
                + "  ".join(f"{s}:{done_per_split[s]}/{len(split[s])}" for s in PROCESS_ORDER)
            )

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    _print_summary(results, split, errors)


def _print_summary(results: dict, split: dict[str, list], errors: list):
    log.info("=" * 60)
    log.info(f"Complete. Total: {len(results)} | Errors: {len(errors)}")

    for s in PROCESS_ORDER:
        subset = {k: v for k, v in results.items()
                  if v.get("split") == s and v["face_count"] >= 0}
        total_in_split = len(split[s])
        if not subset:
            continue
        counts = [v["face_count"] for v in subset.values()]
        n_uncertain = sum(
            1 for v in subset.values()
            if v["min_conf"] is not None and v["min_conf"] < UNCERTAIN_THRESHOLD
        )
        dist = collections.Counter(counts)
        log.info(
            f"\n[{s.upper()}]  processed:{len(subset)}/{total_in_split}  "
            f"uncertain (min_conf<{UNCERTAIN_THRESHOLD}): {n_uncertain} ({100*n_uncertain/len(subset):.1f}%)"
        )
        log.info(f"  face count stats — min:{min(counts)}  max:{max(counts)}  "
                 f"mean:{np.mean(counts):.2f}  median:{np.median(counts):.1f}")
        log.info("  count distribution (top 10):")
        for count, n in sorted(dist.items())[:10]:
            log.info(f"    {count:3d} faces: {n:5d}  ({100*n/len(subset):.1f}%)")


# ── CLI ──────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--dataset_dir",
        default="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/pareto_ssl/mmimdb/dataset",
    )
    parser.add_argument(
        "--output",
        default="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/pareto_ssl/mmimdb/face_labels.json",
    )
    parser.add_argument(
        "--split_file",
        default="/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/pareto_ssl/mmimdb/face_splits.json",
    )
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--no_resume", action="store_true")
    args = parser.parse_args()

    process_dataset(
        dataset_dir=Path(args.dataset_dir),
        output_path=Path(args.output),
        split_path=Path(args.split_file),
        batch_size=args.batch_size,
        resume=not args.no_resume,
    )

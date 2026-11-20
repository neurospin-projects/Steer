"""
Organise MM-IMDb posters + metadata into train / val / test folders
using the split defined in face_splits.json (produced by generate_face_labels.py).

Output layout
-------------
  dataset_split/
    train/   ← 70 %
    val/     ← 10 %
    test/    ← 20 %

Each subfolder contains the .jpeg poster and the matching .json metadata
file for every movie in that split.

By default files are symlinked (fast, no extra disk usage).
Pass --copy to make real copies instead.
"""

import json
import shutil
import argparse
import logging
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)


def build_folders(
    dataset_dir: Path,
    split_file: Path,
    output_dir: Path,
    use_copy: bool,
):
    with open(split_file) as f:
        split: dict[str, list[str]] = json.load(f)

    total = sum(len(v) for v in split.values())
    log.info(f"Split loaded — train:{len(split['train'])}  val:{len(split['val'])}  test:{len(split['test'])}  total:{total}")

    for split_name, ids in split.items():
        dest_dir = output_dir / split_name
        dest_dir.mkdir(parents=True, exist_ok=True)

        missing_jpeg = []
        missing_json = []
        done = 0

        for movie_id in ids:
            for ext in (".jpeg", ".json"):
                src = dataset_dir / f"{movie_id}{ext}"
                dst = dest_dir / f"{movie_id}{ext}"

                if not src.exists():
                    (missing_jpeg if ext == ".jpeg" else missing_json).append(movie_id)
                    continue

                if dst.exists() or dst.is_symlink():
                    dst.unlink()

                if use_copy:
                    shutil.copy2(src, dst)
                else:
                    dst.symlink_to(src.resolve())

            done += 1

        action = "copied" if use_copy else "symlinked"
        log.info(f"[{split_name:5s}]  {done} movies {action} → {dest_dir}")
        if missing_jpeg:
            log.warning(f"  {len(missing_jpeg)} missing .jpeg files")
        if missing_json:
            log.warning(f"  {len(missing_json)} missing .json files")

    log.info(f"Done. Output: {output_dir}")


if __name__ == "__main__":
    BASE = Path("/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/pareto_ssl/mmimdb")

    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir",  default=str(BASE / "dataset"))
    parser.add_argument("--split_file",   default=str(BASE / "face_splits.json"))
    parser.add_argument("--output_dir",   default=str(BASE / "dataset_split"))
    parser.add_argument("--copy",         action="store_true",
                        help="Copy files instead of symlinking (uses more disk space)")
    args = parser.parse_args()

    build_folders(
        dataset_dir=Path(args.dataset_dir),
        split_file=Path(args.split_file),
        output_dir=Path(args.output_dir),
        use_copy=args.copy,
    )

"""
Face counting for MM-IMDb posters using Qwen2.5-VL-7B-Instruct.

The model assigns one of 5 categories and reports its own confidence:
  0 = no_face  — abstract, object, scene, or title-only poster
  1 = solo     — exactly 1 face
  2 = duo      — exactly 2 faces
  3 = group    — 3 to 5 faces
  4 = crowd    — 6 or more faces

Results are written both to face_labels_vlm.json and merged directly
into each movie's JSON file under the key "faces_vlm", split by split
(test → val → train).

Requirements
------------
  pip install transformers qwen-vl-utils accelerate
"""

import re
import json
import logging
import argparse
import collections
import torch
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from transformers import Qwen2_5_VLForConditionalGeneration, AutoProcessor
from qwen_vl_utils import process_vision_info

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

BASE          = Path("/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/pareto_ssl/mmimdb")
SPLIT_DIR     = BASE / "dataset_split"
MODEL_ID      = "Qwen/Qwen2.5-VL-7B-Instruct"
PROCESS_ORDER = ["test", "val", "train"]

PROMPT = """Look at this movie poster and count every human face that is fully or partially visible.
Include illustrated, painted, drawn, and stylised faces.

Choose exactly one category based on the number of faces:
  0 = no faces at all — abstract, object, landscape, or title-only poster
  1 = solo            — exactly 1 face visible
  2 = duo             — exactly 2 faces visible
  3 = group           — 3 to 5 faces visible
  4 = crowd           — 6 or more faces visible

Then rate how confident you are from 0 to 100.

Reply in this exact format and nothing else:
CATEGORY: <number>
CONFIDENCE: <number>"""


# ── output parsing ────────────────────────────────────────────────────────────

def parse_response(text: str) -> tuple[int, int, bool]:
    """
    Returns (category, confidence, is_clean).
    is_clean = True when both fields parsed correctly from the expected format.
    """
    text = text.strip()

    cat_match  = re.search(r"CATEGORY\s*:\s*(\d+)", text, re.IGNORECASE)
    conf_match = re.search(r"CONFIDENCE\s*:\s*(\d+)", text, re.IGNORECASE)

    if cat_match and conf_match:
        cat  = min(int(cat_match.group(1)), 4)   # cap at category 4
        conf = max(0, min(100, int(conf_match.group(1))))
        return cat, conf, True

    # fallback: grab first two integers in the text
    numbers = re.findall(r"\b(\d+)\b", text)
    if len(numbers) >= 2:
        cat  = min(int(numbers[0]), 4)
        conf = max(0, min(100, int(numbers[1])))
        return cat, conf, False
    if len(numbers) == 1:
        return min(int(numbers[0]), 4), -1, False

    return -1, -1, False


# ── batched inference ─────────────────────────────────────────────────────────

def run_batch(
    model: Qwen2_5_VLForConditionalGeneration,
    processor: AutoProcessor,
    images: list[Image.Image],
) -> list[str]:
    batch_messages = [
        [{
            "role": "user",
            "content": [
                {"type": "image", "image": img},
                {"type": "text",  "text": PROMPT},
            ],
        }]
        for img in images
    ]

    texts = [
        processor.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        for msgs in batch_messages
    ]

    all_image_inputs = []
    for msgs in batch_messages:
        img_inputs, _ = process_vision_info(msgs)
        if img_inputs:
            all_image_inputs.extend(img_inputs)

    inputs = processor(
        text=texts,
        images=all_image_inputs if all_image_inputs else None,
        padding=True,
        return_tensors="pt",
    ).to("cuda")

    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=20,   # enough for two lines
            do_sample=False,
        )

    trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    return processor.batch_decode(trimmed, skip_special_tokens=True)


# ── merge into individual movie JSON ─────────────────────────────────────────

def merge_into_movie_json(split_dir: Path, split: str, movie_id: str, entry: dict):
    json_path = split_dir / split / f"{movie_id}.json"
    if not json_path.exists():
        return
    try:
        with open(json_path) as f:
            meta = json.load(f)
        meta["faces_vlm"] = entry
        with open(json_path, "w") as f:
            json.dump(meta, f, indent=4)
    except Exception as e:
        log.warning(f"Could not merge into {json_path.name}: {e}")


# ── main ──────────────────────────────────────────────────────────────────────

def process_dataset(
    dataset_dir: Path,
    split_file: Path,
    output_path: Path,
    batch_size: int,
    resume: bool,
):
    log.info(f"Loading {MODEL_ID} in bf16 ...")
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    processor.tokenizer.padding_side = "left"
    log.info("Model ready.")

    with open(split_file) as f:
        split: dict[str, list[str]] = json.load(f)

    id_to_split = {mid: s for s, ids in split.items() for mid in ids}
    id_to_path  = {p.stem: p for p in sorted(dataset_dir.glob("*.jpeg"))}

    results: dict = {}
    if resume and output_path.exists():
        with open(output_path) as f:
            results = json.load(f)
        log.info(f"Resuming — {len(results)} already processed")

    ordered_ids = [mid for s in PROCESS_ORDER for mid in split[s]]
    to_process  = [id_to_path[mid] for mid in ordered_ids
                   if mid not in results and mid in id_to_path]
    log.info(f"Remaining: {len(to_process)}")

    errors = []

    for batch_start in tqdm(range(0, len(to_process), batch_size), desc="VLM"):
        batch_paths = to_process[batch_start: batch_start + batch_size]
        images, valid_ids = [], []

        for p in batch_paths:
            try:
                images.append(Image.open(p).convert("RGB"))
                valid_ids.append(p.stem)
            except Exception as e:
                log.warning(f"Cannot open {p.name}: {e}")
                errors.append(p.stem)
                s = id_to_split.get(p.stem, "unknown")
                entry = {"category": -1, "confidence": -1,
                         "raw_response": "open_error", "is_clean": False, "split": s}
                results[p.stem] = entry
                merge_into_movie_json(SPLIT_DIR, s, p.stem, entry)

        if not images:
            continue

        try:
            responses = run_batch(model, processor, images)
        except Exception as e:
            log.warning(f"Batch failed ({e}), falling back to single-image mode")
            responses = []
            for img in images:
                try:
                    responses.append(run_batch(model, processor, [img])[0])
                except Exception as e2:
                    log.warning(f"Single-image failed: {e2}")
                    responses.append("ERROR")

        for movie_id, raw in zip(valid_ids, responses):
            cat, conf, clean = parse_response(raw)
            s = id_to_split.get(movie_id, "unknown")
            entry = {
                "category":     cat,
                "confidence":   conf,
                "raw_response": raw.strip(),
                "is_clean":     clean,
                "split":        s,
            }
            results[movie_id] = entry
            merge_into_movie_json(SPLIT_DIR, s, movie_id, entry)
            if cat == -1:
                errors.append(movie_id)

        if (batch_start // batch_size) % max(1, 500 // batch_size) == 0:
            with open(output_path, "w") as f:
                json.dump(results, f)

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    _print_summary(results, split, errors)


def _print_summary(results: dict, split: dict, errors: list):
    log.info("=" * 60)
    log.info(f"Complete. Total:{len(results)}  Parse errors:{len(errors)}")

    for s in PROCESS_ORDER:
        subset = {k: v for k, v in results.items()
                  if v.get("split") == s and v["category"] >= 0}
        if not subset:
            continue

        cats     = [v["category"]   for v in subset.values()]
        confs    = [v["confidence"] for v in subset.values() if v["confidence"] >= 0]
        n_dirty  = sum(1 for v in subset.values() if not v["is_clean"])
        dist     = collections.Counter(cats)

        log.info(f"\n[{s.upper()}]  {len(subset)}/{len(split[s])}  "
                 f"ambiguous:{n_dirty} ({100*n_dirty/len(subset):.1f}%)")
        if confs:
            log.info(f"  confidence — mean:{sum(confs)/len(confs):.1f}  "
                     f"min:{min(confs)}  max:{max(confs)}")
        log.info("  category distribution:")
        labels = {0:"no_face", 1:"solo", 2:"duo", 3:"group", 4:"crowd"}
        for c in sorted(dist):
            log.info(f"    cat {c} ({labels[c]:<10}): "
                     f"{dist[c]:5d}  ({100*dist[c]/len(subset):.1f}%)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", default=str(BASE / "dataset"))
    parser.add_argument("--split_file",  default=str(BASE / "face_splits.json"))
    parser.add_argument("--output",      default=str(BASE / "face_labels_vlm.json"))
    parser.add_argument("--batch_size",  type=int, default=8)
    parser.add_argument("--no_resume",   action="store_true")
    args = parser.parse_args()

    process_dataset(
        dataset_dir=Path(args.dataset_dir),
        split_file=Path(args.split_file),
        output_path=Path(args.output),
        batch_size=args.batch_size,
        resume=not args.no_resume,
    )

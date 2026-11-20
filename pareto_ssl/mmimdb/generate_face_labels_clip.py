"""
Human face presence classification for MM-IMDb posters using CLIP zero-shot.

CLIP computes a similarity score between the image and each text prompt —
no generation, no hallucination, fully deterministic.

Categories
----------
  0  no_person  — no human faces visible in the poster
  1  single     — exactly one human face
  2  duo        — exactly two human faces
  3  group      — three or more human faces

Multiple prompts per class are averaged into one class embedding (ensembling),
which improves robustness over a single prompt.

Output
------
  face_labels_clip.json  — central results file
  Each movie's JSON in dataset_split/{split}/ gets a "faces_clip" key added.

Requirements
------------
  pip install transformers accelerate
"""

import json
import logging
import collections
import torch
import torch.nn.functional as F
import numpy as np
from pathlib import Path
from PIL import Image
from tqdm import tqdm
from transformers import CLIPProcessor, CLIPModel

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger(__name__)

BASE          = Path("/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/pareto_ssl/mmimdb")
SPLIT_DIR     = BASE / "dataset_split"
MODEL_ID      = "openai/clip-vit-large-patch14-336"
PROCESS_ORDER = ["test", "val", "train"]
BATCH_SIZE    = 128   # CLIP is light — H100 can handle large batches

CATEGORY_NAMES = {0: "no_person", 1: "single", 2: "duo", 3: "group"}

# Multiple prompts per class — embeddings are averaged (ensemble).
# Prompts are written to match what CLIP saw during training.
CLASS_PROMPTS = {
    0: [
        "a movie poster with no human faces",
        "a movie poster featuring only objects, animals, or scenery and no people",
        "a movie poster with no people, just text or abstract imagery",
        "a film poster showing no human beings",
    ],
    1: [
        "a movie poster featuring exactly one human face",
        "a movie poster with a single person's portrait",
        "a film poster showing one person looking at the camera",
        "a movie poster with one human face prominently displayed",
    ],
    2: [
        "a movie poster featuring exactly two human faces",
        "a movie poster with two people side by side",
        "a film poster showing a couple or two characters",
        "a movie poster with two human faces visible",
    ],
    3: [
        "a movie poster featuring three or more human faces",
        "a movie poster with a group of people",
        "a film poster showing many characters or an ensemble cast",
        "a movie poster with multiple human faces crowding the frame",
    ],
}


# ── build class embeddings ────────────────────────────────────────────────────

def get_text_feats(model: CLIPModel, inputs: dict) -> torch.Tensor:
    out = model.text_model(**{k: v for k, v in inputs.items()
                               if k in ("input_ids", "attention_mask")})
    return model.text_projection(out.pooler_output)


def get_image_feats(model: CLIPModel, inputs: dict) -> torch.Tensor:
    out = model.vision_model(pixel_values=inputs["pixel_values"])
    return model.visual_projection(out.pooler_output)


@torch.no_grad()
def build_class_embeddings(model: CLIPModel, processor: CLIPProcessor, device: torch.device) -> torch.Tensor:
    """Returns (4, embed_dim) tensor — one averaged embedding per class."""
    class_embeddings = []
    for cat in sorted(CLASS_PROMPTS):
        prompts = CLASS_PROMPTS[cat]
        inputs  = processor(text=prompts, return_tensors="pt", padding=True).to(device)
        feats   = get_text_feats(model, inputs)
        feats   = F.normalize(feats, dim=-1)
        class_embeddings.append(feats.mean(dim=0))

    class_emb = torch.stack(class_embeddings)          # (4, embed_dim)
    return F.normalize(class_emb, dim=-1)


# ── classify one batch of images ─────────────────────────────────────────────

@torch.no_grad()
def classify_batch(
    model: CLIPModel,
    processor: CLIPProcessor,
    class_emb: torch.Tensor,
    images: list[Image.Image],
    device: torch.device,
) -> tuple[list[int], list[float]]:
    """Returns (categories, confidences) for each image in the batch."""
    inputs    = processor(images=images, return_tensors="pt", padding=True).to(device)
    img_feats = get_image_feats(model, inputs)
    img_feats = F.normalize(img_feats, dim=-1)          # (B, embed_dim)

    # cosine similarity → softmax probabilities
    logits = (img_feats @ class_emb.T) * 100           # scale like CLIP does
    probs  = F.softmax(logits, dim=-1)                 # (B, 4)

    categories  = probs.argmax(dim=-1).cpu().tolist()
    confidences = (probs.max(dim=-1).values * 100).cpu().tolist()
    return categories, confidences


# ── merge into individual movie JSON ─────────────────────────────────────────

def merge_into_movie_json(split: str, movie_id: str, entry: dict):
    json_path = SPLIT_DIR / split / f"{movie_id}.json"
    if not json_path.exists():
        return
    try:
        with open(json_path) as f:
            meta = json.load(f)
        meta["faces_clip"] = entry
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
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    log.info(f"Using device: {device}")

    log.info(f"Loading {MODEL_ID} ...")
    model     = CLIPModel.from_pretrained(MODEL_ID, torch_dtype=torch.bfloat16).to(device)
    processor = CLIPProcessor.from_pretrained(MODEL_ID)
    model.eval()

    log.info("Building class embeddings ...")
    class_emb = build_class_embeddings(model, processor, device)
    for cat, name in CATEGORY_NAMES.items():
        log.info(f"  class {cat} ({name}) embedding ready")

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

    for batch_start in tqdm(range(0, len(to_process), batch_size), desc="CLIP"):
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
                entry = {"category": -1, "category_name": "error",
                         "confidence": -1, "split": s}
                results[p.stem] = entry
                merge_into_movie_json(s, p.stem, entry)

        if not images:
            continue

        try:
            categories, confidences = classify_batch(
                model, processor, class_emb, images, device
            )
        except Exception as e:
            log.warning(f"Batch failed ({e}), falling back to single-image mode")
            categories, confidences = [], []
            for img in images:
                try:
                    cats, confs = classify_batch(model, processor, class_emb, [img], device)
                    categories.append(cats[0])
                    confidences.append(confs[0])
                except Exception as e2:
                    log.warning(f"Single-image failed: {e2}")
                    categories.append(-1)
                    confidences.append(-1)

        for movie_id, cat, conf in zip(valid_ids, categories, confidences):
            s = id_to_split.get(movie_id, "unknown")
            entry = {
                "category":      cat,
                "category_name": CATEGORY_NAMES.get(cat, "error"),
                "confidence":    round(conf, 1),
                "split":         s,
            }
            results[movie_id] = entry
            merge_into_movie_json(s, movie_id, entry)

        if batch_start % (5000 // batch_size * batch_size) == 0 and batch_start > 0:
            with open(output_path, "w") as f:
                json.dump(results, f)
            log.info(f"Checkpoint at {len(results)} entries")

    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)

    _print_summary(results, split, errors)


def _print_summary(results: dict, split: dict, errors: list):
    log.info("=" * 60)
    log.info(f"Complete. Total:{len(results)}  Errors:{len(errors)}")

    for s in PROCESS_ORDER:
        subset = {k: v for k, v in results.items()
                  if v.get("split") == s and v["category"] >= 0}
        if not subset:
            continue

        cats  = [v["category"]   for v in subset.values()]
        confs = [v["confidence"] for v in subset.values()]
        dist  = collections.Counter(cats)

        log.info(f"\n[{s.upper()}]  {len(subset)}/{len(split[s])}")
        log.info(f"  confidence — mean:{np.mean(confs):.1f}  "
                 f"min:{min(confs):.1f}  max:{max(confs):.1f}")
        log.info("  category distribution:")
        for c in sorted(dist):
            name = CATEGORY_NAMES[c]
            log.info(f"    {c} ({name:<10}): {dist[c]:5d}  ({100*dist[c]/len(subset):.1f}%)")


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset_dir", default=str(BASE / "dataset"))
    parser.add_argument("--split_file",  default=str(BASE / "face_splits.json"))
    parser.add_argument("--output",      default=str(BASE / "face_labels_clip.json"))
    parser.add_argument("--batch_size",  type=int, default=BATCH_SIZE)
    parser.add_argument("--no_resume",   action="store_true")
    args = parser.parse_args()

    process_dataset(
        dataset_dir=Path(args.dataset_dir),
        split_file=Path(args.split_file),
        output_path=Path(args.output),
        batch_size=args.batch_size,
        resume=not args.no_resume,
    )

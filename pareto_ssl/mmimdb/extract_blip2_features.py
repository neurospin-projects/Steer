"""
One-time BLIP2 feature extraction for MM-IMDb — Stage 1 pre-extraction.

Saves to features_dir (from mmimdb_config.yaml):
  train_img_views.npy   (N_train, num_img_views, 768)  — K augmented image views
  train_txt_views.npy   (N_train, num_txt_views, 768)  — K random synopsis views
  train_labels.npy      (N_train, 23)
  {dev,test}_img_eval.npy  (N, 768)  — center-crop, deterministic
  {dev,test}_txt_eval.npy  (N, 768)  — first synopsis, deterministic
  {dev,test}_labels.npy    (N, 23)

Usage:
  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program
  python pareto_ssl/mmimdb/extract_blip2_features.py
"""

import os, sys, json, warnings
from pathlib import Path

import logging
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import yaml
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from PIL import Image
Image.MAX_IMAGE_PIXELS = None

from pareto_ssl.mmimdb.mmimdb_dataset import (
    GENRES, _MLB, TRAIN_AUG, EVAL_TRANSFORM, _load_split
)

# ── Load config ───────────────────────────────────────────────────────────────

_CFG_PATH = Path(__file__).resolve().parent / "mmimdb_config.yaml"
with open(_CFG_PATH) as f:
    _CFG = yaml.safe_load(f)

_BASE        = Path(__file__).resolve().parents[2]
_PATHS       = _CFG["paths"]
DATASET_DIR  = str(_BASE / _PATHS["dataset_dir"])
SPLIT_FILE   = str(_BASE / _PATHS["split_file"])
STAGE1_CKPT  = str(_BASE / _PATHS["blip2_stage1_ckpt"])
HF_BLIP2     = "Salesforce/blip2-opt-2.7b"

_S1          = _CFG["stage1"]
FEATURES_DIR = str(_BASE / _S1["features_dir"])
K_IMG        = _S1["num_img_views"]
K_TXT        = _S1["num_txt_views"]
BATCH_SIZE   = _S1["extract_batch_size"]

_R           = _CFG["run"]
DEVICE       = ("cuda" if torch.cuda.is_available() else "cpu") if _R["device"] == "auto" else _R["device"]
NUM_WORKERS  = _R["num_workers"]


# ── Dataset helpers ───────────────────────────────────────────────────────────

class _AugDataset(Dataset):
    """Returns (img_path, plots, genre_label) for one split."""
    def __init__(self, split):
        self.samples = _load_split(SPLIT_FILE, DATASET_DIR, split)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, plots, genres = self.samples[idx]
        label = torch.tensor(_MLB.transform([genres])[0], dtype=torch.float32)
        return img_path, plots, label


# ── BLIP2 loading ─────────────────────────────────────────────────────────────

def load_blip2():
    from transformers import Blip2ForConditionalGeneration, BertModel, BertTokenizerFast
    from transformers import logging as hf_logging
    hf_logging.set_verbosity_error()

    print(f"  Loading BLIP2 from {HF_BLIP2}...")
    full = Blip2ForConditionalGeneration.from_pretrained(
        HF_BLIP2, torch_dtype=torch.float16, low_cpu_mem_usage=True)
    vision_model = full.vision_model.to(DEVICE).eval()
    qformer      = full.qformer.to(DEVICE).eval()
    query_tokens = full.query_tokens.to(DEVICE)
    del full.language_model, full
    torch.cuda.empty_cache()

    tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
    bert = BertModel.from_pretrained("bert-base-uncased").to(DEVICE).eval()

    if os.path.isfile(STAGE1_CKPT):
        print(f"  Loading stage-1 weights from {STAGE1_CKPT}...")
        ckpt  = torch.load(STAGE1_CKPT, map_location="cpu", weights_only=False)
        state = ckpt.get("model", ckpt)
        lavis = {k[len("Qformer.bert."):]: v
                 for k, v in state.items() if k.startswith("Qformer.bert.")}

        hf_qf   = set(qformer.state_dict().keys())
        qf_s    = {k: v.to(torch.float16) for k, v in lavis.items() if k in hf_qf}
        qformer.load_state_dict(qf_s, strict=False)
        print(f"    Q-Former: {len(qf_s)}/{len(hf_qf)} keys loaded")

        hf_bert = set(bert.state_dict().keys())
        bert_s  = {}
        for k, v in lavis.items():
            if k not in hf_bert: continue
            if k == "embeddings.word_embeddings.weight" and v.shape[0] > 30522:
                v = v[:30522]
            bert_s[k] = v.to(torch.float16)
        bert.load_state_dict(bert_s, strict=False)
        print(f"    BERT:     {len(bert_s)}/{len(hf_bert)} keys loaded")

        if "query_tokens" in state:
            query_tokens.data.copy_(state["query_tokens"].to(DEVICE, dtype=torch.float16))
            print("    query_tokens: loaded")

    for p in list(vision_model.parameters()) + list(qformer.parameters()) + list(bert.parameters()):
        p.requires_grad_(False)

    return vision_model, qformer, query_tokens, bert, tokenizer


# ── Encode helpers ────────────────────────────────────────────────────────────

@torch.no_grad()
def encode_img_pil(vision_model, qformer, query_tokens, pil_img, transform):
    """Single PIL image → (768,) float32."""
    t   = transform(pil_img).unsqueeze(0).to(DEVICE, dtype=torch.float16)
    vis = vision_model(pixel_values=t).last_hidden_state
    attn = torch.ones(1, vis.shape[1], device=DEVICE, dtype=torch.long)
    q   = query_tokens.expand(1, -1, -1)
    out = qformer(query_embeds=q, encoder_hidden_states=vis, encoder_attention_mask=attn)
    return out.last_hidden_state.mean(dim=1).squeeze(0).float().cpu().numpy()


@torch.no_grad()
def encode_txt(bert, tokenizer, texts):
    """List[str] → (B, 768) float32."""
    enc  = tokenizer(texts, return_tensors="pt", padding=True, truncation=True, max_length=512)
    ids  = enc.input_ids.to(DEVICE)
    attn = enc.attention_mask.to(DEVICE)
    out  = bert(input_ids=ids, attention_mask=attn)
    return out.last_hidden_state[:, 0, :].float().cpu().numpy()


# ── Extraction ────────────────────────────────────────────────────────────────

def extract_train(vision_model, qformer, query_tokens, bert, tokenizer):
    print(f"\n[train]  K_img={K_IMG}  K_txt={K_TXT}")
    ds      = _AugDataset("train")
    N       = len(ds)
    img_out = np.zeros((N, K_IMG, 768), dtype=np.float32)
    txt_out = np.zeros((N, K_TXT, 768), dtype=np.float32)
    lbl_out = np.zeros((N, 23),         dtype=np.float32)

    # ── image views ───────────────────────────────────────────────────────────
    for k in range(K_IMG):
        print(f"  image view {k+1}/{K_IMG} ...", end="\r")
        for idx in range(N):
            img_path, _, _ = ds.samples[idx]
            img = Image.open(img_path).convert("RGB")
            img_out[idx, k] = encode_img_pil(
                vision_model, qformer, query_tokens, img, TRAIN_AUG)
    print()

    # ── text views + labels ───────────────────────────────────────────────────
    print(f"  text views ...")
    for idx in range(N):
        _, plots, genres = ds.samples[idx]
        label = _MLB.transform([genres])[0].astype(np.float32)
        lbl_out[idx] = label
        views  = []
        for _ in range(K_TXT):
            txt = np.random.choice(plots) if plots else ""
            views.append(txt)
        feats = encode_txt(bert, tokenizer, views)         # (K_TXT, 768)
        txt_out[idx] = feats
        if idx % 500 == 0:
            print(f"    {idx}/{N}", end="\r")
    print()

    out = FEATURES_DIR
    np.save(f"{out}/train_img_views.npy", img_out)
    np.save(f"{out}/train_txt_views.npy", txt_out)
    np.save(f"{out}/train_labels.npy",    lbl_out)
    print(f"  Saved train → {out}/train_*.npy  shapes: img{img_out.shape} txt{txt_out.shape}")


def extract_eval(vision_model, qformer, query_tokens, bert, tokenizer, split):
    print(f"\n[{split}]  eval (center-crop, first synopsis)")
    ds  = _AugDataset(split)
    N   = len(ds)
    img = np.zeros((N, 768), dtype=np.float32)
    txt = np.zeros((N, 768), dtype=np.float32)
    lbl = np.zeros((N, 23),  dtype=np.float32)

    for idx in range(N):
        img_path, plots, genres = ds.samples[idx]
        pil = Image.open(img_path).convert("RGB")
        img[idx] = encode_img_pil(vision_model, qformer, query_tokens, pil, EVAL_TRANSFORM)
        t        = plots[0] if plots else ""
        lbl[idx] = _MLB.transform([genres])[0].astype(np.float32)
        if idx % 500 == 0:
            print(f"  {idx}/{N}", end="\r")

    # batch text
    all_texts = [ds.samples[i][1][0] if ds.samples[i][1] else "" for i in range(N)]
    for start in range(0, N, BATCH_SIZE):
        batch = all_texts[start:start+BATCH_SIZE]
        txt[start:start+len(batch)] = encode_txt(bert, tokenizer, batch)

    out = FEATURES_DIR
    np.save(f"{out}/{split}_img_eval.npy", img)
    np.save(f"{out}/{split}_txt_eval.npy", txt)
    np.save(f"{out}/{split}_labels.npy",   lbl)
    print(f"\n  Saved {split} → {out}/{split}_*.npy  shapes: img{img.shape} txt{txt.shape}")


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(FEATURES_DIR, exist_ok=True)
    print(f"Output directory: {FEATURES_DIR}")
    print(f"Device: {DEVICE}")

    vision_model, qformer, query_tokens, bert, tokenizer = load_blip2()

    extract_train(vision_model, qformer, query_tokens, bert, tokenizer)
    for split in ("dev", "test"):
        extract_eval(vision_model, qformer, query_tokens, bert, tokenizer, split)

    print("\nDone. Run mmimdb_benchmark.py to train.")


if __name__ == "__main__":
    main()

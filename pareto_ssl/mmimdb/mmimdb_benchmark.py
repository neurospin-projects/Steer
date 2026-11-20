"""
Pareto-SSL benchmark on MM-IMDb — BLIP2 backbone, FiLM projection heads.

Architecture (Stage 1 — heads only, backbone frozen)
------------------------------------------------------
  Frozen BLIP2 image encoder  : raw poster → two random crops → Q-Former → mean-pool → 768-d
  Frozen BLIP2 text  encoder  : random plot synopsis → (optional token masking) → CLS → 768-d
  Trainable FiLMProjectionHead: 768-d → proj_dim, λ-conditioned via FiLM layers

  4 heads per method:
    proj_img_r(x, λ)  shared   image
    proj_txt_r(x, λ)  shared   text
    proj_img_u(x, λ)  unique   image
    proj_txt_u(x, λ)  unique   text

Loss (same formula as trifeatures benchmark):
  simclr_single_per_batch:
    L(λ) = 2λ·L_cross + 2(1−λ)·(L_U1+L_U2)/2
  factorcl_warmup:
    same + CLUB disentanglement + phased λ curriculum

Probe
-----
  23-class multi-label genre classification.
  Metrics (matching CoMM's test_linear_probe for multilabel):
    f1_mean     — macro F1     (weights every class equally)
    f1_weighted — weighted F1  (weights by support)

Config
------
  All hyper-parameters live in mmimdb_config.yaml (same directory).
  CLI flags override config values.

Usage
-----
  cd /neurospin/dico/babdelghani/Runs/02_champollion_v1/Program
  python pareto_ssl/mmimdb/mmimdb_benchmark.py
  python pareto_ssl/mmimdb/mmimdb_benchmark.py --epochs 50 --batch_size 32
  python pareto_ssl/mmimdb/mmimdb_benchmark.py --probe_only
"""

import argparse
import os
import sys
import json
import warnings
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import numpy as np
import torch
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.multioutput import MultiOutputClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import f1_score
from sklearn.exceptions import ConvergenceWarning


warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

import logging
logging.getLogger("transformers").setLevel(logging.ERROR)
logging.getLogger("huggingface_hub").setLevel(logging.ERROR)
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "3")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")

from pareto_ssl.networks import FiLMProjectionHead
from pareto_ssl.losses import nt_xent, infonce_cross
from pareto_ssl.factorcl import CLUBInfoNCECritic
from pareto_ssl.mmimdb.mmimdb_dataset import (
    MMIMDBTrainDataset, MMIMDBProbeDataset, MMIMDBFeatDataset, GENRES
)
def set_seed(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark     = False

def sample_lambda(dist: str = "uniform", alpha: float = 1.0, beta_param: float = None) -> float:
    if dist == "uniform":
        return torch.rand(1).item()
    elif dist in ("beta", "dirichlet"):
        b = beta_param if beta_param is not None else alpha
        return float(torch.distributions.Beta(torch.tensor(alpha), torch.tensor(b)).sample().item())
    else:
        raise ValueError(f"Unknown lam_dist {dist!r}")

def sample_lambda_warmup(epoch: int, total_epochs: int, phases: list) -> float:
    progress = (epoch - 1) / max(total_epochs - 1, 1)
    cumulative = 0.0
    for phase in phases:
        cumulative += phase["frac"]
        if progress <= cumulative + 1e-9:
            return sample_lambda(dist=phase.get("dist", "uniform"), alpha=phase.get("alpha", 1.0), beta_param=phase.get("beta", phase.get("alpha", 1.0)))
    last = phases[-1]
    return sample_lambda(last.get("dist", "uniform"), last.get("alpha", 1.0), last.get("beta", last.get("alpha", 1.0)))

# ── Load config ───────────────────────────────────────────────────────────────

_CFG_PATH = Path(__file__).resolve().parent / "mmimdb_config.yaml"
with open(_CFG_PATH) as _f:
    _CFG = yaml.safe_load(_f)

_BASE = Path(__file__).resolve().parents[2]

_P = _CFG["paths"]
DEFAULT_DATASET_DIR = str(_BASE / _P["dataset_dir"])
DEFAULT_SPLIT_FILE  = str(_BASE / _P["split_file"])
DEFAULT_OUT_DIR     = str(_BASE / _P["out_dir"])
DEFAULT_METHODS     = _CFG["methods"]
RUN_STAGE           = _CFG.get("run_stage", 1)

_S1 = _CFG["stage1"]
S1_EPOCHS     = _S1["epochs"]
S1_LR         = _S1["lr"]
S1_BATCH_SIZE = _S1["batch_size"]
S1_PROJ_DIM   = _S1["proj_dim"]
S1_SEED       = _S1["seed"]

_S2 = _CFG["stage2"]
S2_EPOCHS            = _S2["epochs"]
S2_LR                = _S2["lr"]
S2_BATCH_SIZE        = _S2["batch_size"]
S2_PROJ_DIM          = _S2["proj_dim"]
S2_SEED              = _S2["seed"]
S2_UNFREEZE_QFORMER  = _S2["unfreeze_qformer"]
S2_UNFREEZE_VISION   = _S2["unfreeze_vision"]
S2_WARMSTART         = _S2["warmstart_from_stage1"]

_A = _CFG["augmentation"]
DEFAULT_MASK_PROB = _A["mask_prob"]

_L = _CFG["loss_weights"]
LAM_CLUB = _L["lam_club"]

_S = _CFG["lambda_sampling"]
DEFAULT_LAM_DIST        = _S["dist"]
DEFAULT_DIRICHLET_ALPHA = _S["dirichlet_alpha"]

_WU = _CFG["lambda_warmup"]
LAMBDA_WARMUP_PHASES = _WU["phases"]

_PR = _CFG["probe"]
LAMBDA_GRID_PROBE = _PR["lambda_grid"]

_R = _CFG["run"]
_cfg_device = _R["device"]
DEFAULT_DEVICE      = (("cuda" if torch.cuda.is_available() else "cpu")
                       if _cfg_device == "auto" else _cfg_device)
DEFAULT_NUM_WORKERS = _R["num_workers"]

BLIP2_DIM = 768   # Q-Former output dim

# HuggingFace checkpoint — ViT-g + Q-Former weights are the same across all BLIP2 variants
HF_BLIP2 = "Salesforce/blip2-opt-2.7b"

# ── BLIP2 loading (no LAVIS — uses transformers directly) ─────────────────────

_STAGE1_CKPT = str(_BASE / _CFG["paths"].get(
    "blip2_stage1_ckpt", "pareto_ssl/mmimdb/blip2_pretrained.pth"))


def _load_stage1_weights(qformer, query_tokens, bert, ckpt_path: str, device: str):
    """
    Override HF Q-Former (image) and BertModel (text) with LAVIS stage-1 checkpoint.
    Uses set-intersection loading: only supply keys that actually exist in the target
    model, so no key-name guessing or remapping is needed.
    """
    ckpt  = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    state = ckpt.get("model", ckpt)

    lavis = {k[len("Qformer.bert."):]: v
             for k, v in state.items() if k.startswith("Qformer.bert.")}

    # ── Image Q-Former ────────────────────────────────────────────────────────
    # Only load keys that exist in the HF Q-Former (avoids text-only FFN keys
    # and embedding keys that HF Q-Former doesn't have)
    hf_qf_keys = set(qformer.state_dict().keys())
    qf_state   = {k: v.to(torch.float16) for k, v in lavis.items() if k in hf_qf_keys}
    miss_q, _  = qformer.load_state_dict(qf_state, strict=False)
    print(f"  Stage-1 Q-Former (image): {len(qf_state)}/{len(hf_qf_keys)} keys loaded"
          f"  ({len(miss_q)} kept at stage-2)")

    # ── BERT text encoder ─────────────────────────────────────────────────────
    # Only load keys that exist in BertModel; fix vocab size mismatch:
    # LAVIS Q-Former adds [DEC] token → vocab 30523 vs bert-base-uncased 30522
    hf_bert_keys = set(bert.state_dict().keys())
    bert_state   = {}
    for k, v in lavis.items():
        if k not in hf_bert_keys:
            continue
        if k == "embeddings.word_embeddings.weight" and v.shape[0] > 30522:
            v = v[:30522]
        bert_state[k] = v.to(torch.float16)
    miss_b, _ = bert.load_state_dict(bert_state, strict=False)
    print(f"  Stage-1 BERT   (text)  : {len(bert_state)}/{len(hf_bert_keys)} keys loaded"
          f"  ({len(miss_b)} kept at init)")

    # ── query_tokens ──────────────────────────────────────────────────────────
    if "query_tokens" in state:
        query_tokens.data.copy_(
            state["query_tokens"].to(device=device, dtype=torch.float16))
        print("  Stage-1 query_tokens : loaded")


def _load_blip2(device: str, mask_prob: float = DEFAULT_MASK_PROB):
    """
    Load BLIP2 vision encoder + Q-Former via HuggingFace transformers (no LAVIS).

    Image : ViT-g → Q-Former (32 query tokens) → mean-pool → 768-d
    Text  : BertModel with Q-Former's stage-1 BERT weights → CLS → 768-d
            Equivalent to LAVIS extract_features(mode='text') — pure BERT self-attention,
            no query tokens prepended, no cross-attention to image.

    Returns (vision_model, qformer, query_tokens, bert, tokenizer).
    """
    from transformers import Blip2ForConditionalGeneration, BertModel, BertTokenizerFast

    from transformers import logging as hf_logging
    hf_logging.set_verbosity_error()

    print(f"  Loading BLIP2 from {HF_BLIP2} (vision + Q-Former, discarding LLM)...")
    full = Blip2ForConditionalGeneration.from_pretrained(
        HF_BLIP2, torch_dtype=torch.float16, low_cpu_mem_usage=True)
    vision_model = full.vision_model.to(device).eval()
    qformer      = full.qformer.to(device).eval()
    query_tokens = full.query_tokens.to(device)
    del full.language_model, full
    torch.cuda.empty_cache()

    tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
    bert = BertModel.from_pretrained("bert-base-uncased").to(device).eval()

    if os.path.isfile(_STAGE1_CKPT):
        print(f"  Loading stage-1 weights from: {_STAGE1_CKPT}")
        _load_stage1_weights(qformer, query_tokens, bert, _STAGE1_CKPT, device)
    else:
        print(f"  WARNING: stage-1 checkpoint not found at {_STAGE1_CKPT}")
        print("  Run: wget https://storage.googleapis.com/sfr-vision-language-research"
              "/LAVIS/models/BLIP2/blip2_pretrained.pth -O pareto_ssl/mmimdb/blip2_pretrained.pth")

    for p in (list(vision_model.parameters()) +
              list(qformer.parameters()) +
              list(bert.parameters())):
        p.requires_grad_(False)

    return (vision_model, qformer, query_tokens, bert, tokenizer)


@torch.no_grad()
def _encode_img(blip2, img_tensor: torch.Tensor, device: str) -> torch.Tensor:
    """(B,3,224,224) → (B,768) via Q-Former 32 query tokens mean-pooled."""
    vision_model, qformer, query_tokens, _, _ = blip2
    pv   = img_tensor.to(device, dtype=torch.float16)
    vis  = vision_model(pixel_values=pv).last_hidden_state           # (B, N, 1408)
    B    = vis.shape[0]
    attn = torch.ones(B, vis.shape[1], device=device, dtype=torch.long)
    q    = query_tokens.expand(B, -1, -1)
    out  = qformer(query_embeds=q, encoder_hidden_states=vis,
                   encoder_attention_mask=attn)
    return out.last_hidden_state.mean(dim=1).float()                 # (B, 768)


@torch.no_grad()
def _encode_txt(blip2, txt_list: list, device: str,
                mask_prob: float = 0.0) -> torch.Tensor:
    """
    List[str] → (B,768) BERT CLS with stage-1 Q-Former weights.
    Equivalent to LAVIS extract_features(mode='text'): pure BERT self-attention,
    no query tokens, no image cross-attention.
    """
    _, _, _, bert, tokenizer = blip2
    enc  = tokenizer(txt_list, return_tensors="pt", padding=True,
                     truncation=True, max_length=512)
    ids  = enc.input_ids.to(device)
    attn = enc.attention_mask.to(device)
    if mask_prob > 0:
        prob    = torch.rand_like(ids, dtype=torch.float)
        special = ((ids == tokenizer.cls_token_id) |
                   (ids == tokenizer.sep_token_id) |
                   (ids == tokenizer.pad_token_id))
        ids = ids.clone()
        ids[~special & (prob < mask_prob)] = tokenizer.mask_token_id
    out = bert(input_ids=ids, attention_mask=attn)
    return out.last_hidden_state[:, 0, :].float()                    # CLS, (B, 768)


def _params(*modules):
    return [p for m in modules for p in m.parameters()]


def _sample_lam(method: str, epoch: int, epochs: int) -> float:
    if method == "factorcl_warmup":
        return sample_lambda_warmup(epoch, epochs, LAMBDA_WARMUP_PHASES)
    return sample_lambda(DEFAULT_LAM_DIST, DEFAULT_DIRICHLET_ALPHA)


# ── Collate ───────────────────────────────────────────────────────────────────

def _collate_train(batch):
    img_a  = torch.stack([b[0][0] for b in batch])
    img_b  = torch.stack([b[0][1] for b in batch])
    txts   = [b[1] for b in batch]
    return [img_a, img_b], txts


def _collate_feat(batch):
    """Collate for MMIMDBFeatDataset: ((img_a, img_b, txt), label)."""
    img_a  = torch.stack([b[0][0] for b in batch])
    img_b  = torch.stack([b[0][1] for b in batch])
    txt    = torch.stack([b[0][2] for b in batch])
    labels = torch.stack([b[1]    for b in batch])
    return (img_a, img_b, txt), labels


def _collate_probe(batch):
    imgs   = torch.stack([b[0][0] for b in batch])
    txts   = [b[0][1] for b in batch]
    labels = torch.stack([b[1] for b in batch])
    return [imgs, txts], labels


# ── Stage 1: frozen BLIP2, online augmentation, train heads only (CoMM protocol) ─

def train_stage1(method: str, dataset_dir: str, split_file: str, out_dir: str,
                 device: str, epochs: int, lr: float, batch_size: int,
                 proj_dim: int, mask_prob: float, seed: int, num_workers: int):
    """
    Frozen BLIP2 + online augmentation + trainable FiLM heads — exactly CoMM's setup.
    BLIP2 runs inside torch.no_grad() so no gradients flow through it.
    Infinite augmentation diversity since raw images are re-augmented every batch.
    """
    set_seed(seed)
    os.makedirs(out_dir, exist_ok=True)

    loader = DataLoader(
        MMIMDBTrainDataset(dataset_dir, split_file, split="train"),
        batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=True, drop_last=True, collate_fn=_collate_train,
    )

    print(f"  Loading BLIP2 (frozen, mask_prob={mask_prob})...")
    blip2 = _load_blip2(device, mask_prob)

    proj_img_r = FiLMProjectionHead(BLIP2_DIM, proj_dim).to(device)
    proj_txt_r = FiLMProjectionHead(BLIP2_DIM, proj_dim).to(device)
    proj_img_u = FiLMProjectionHead(BLIP2_DIM, proj_dim).to(device)
    proj_txt_u = FiLMProjectionHead(BLIP2_DIM, proj_dim).to(device)

    if method == "simclr_single_per_batch":
        trainable = _params(proj_img_r, proj_txt_r, proj_img_u, proj_txt_u)
        opt = optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
        sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        for epoch in range(1, epochs + 1):
            total = 0.0
            pbar = tqdm(loader, desc=f"[{method}] epoch {epoch}/{epochs}", leave=False)
            for (img_a, img_b), txts in pbar:
                lam = _sample_lam(method, epoch, epochs)
                h_img_a = _encode_img(blip2, img_a, device)
                h_img_b = _encode_img(blip2, img_b, device)
                h_txt_a = _encode_txt(blip2, txts, device, mask_prob)
                h_txt_b = _encode_txt(blip2, txts, device, mask_prob)

                z_img_r  = proj_img_r(h_img_a, lam);  z_txt_r  = proj_txt_r(h_txt_a, lam)
                L_cross  = infonce_cross(z_img_r, z_txt_r)
                z_img_ua = proj_img_u(h_img_a, lam);  z_img_ub = proj_img_u(h_img_b, lam)
                z_txt_ua = proj_txt_u(h_txt_a, lam);  z_txt_ub = proj_txt_u(h_txt_b, lam)
                L_U1 = nt_xent(z_img_ua, z_img_ub)
                L_U2 = nt_xent(z_txt_ua, z_txt_ub)
                loss = 2 * lam * L_cross + 2 * (1.0 - lam) * (L_U1 + L_U2) / 2

                opt.zero_grad(); loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, 1.0)
                opt.step();  total += loss.item()
                pbar.set_postfix(loss=f"{loss.item():.4f}", lam=f"{lam:.2f}")

            sch.step()
            avg_loss = total / len(loader)
            print(f"  [{method}] epoch {epoch:3d}/{epochs}  loss={avg_loss:.4f}")

    elif method == "factorcl_warmup":
        club_img = CLUBInfoNCECritic(proj_dim, proj_dim, hidden_dim=512, layers=1, activation='relu').to(device)
        club_txt = CLUBInfoNCECritic(proj_dim, proj_dim, hidden_dim=512, layers=1, activation='relu').to(device)
        enc_p  = _params(proj_img_r, proj_txt_r, proj_img_u, proj_txt_u)
        opt_e  = optim.AdamW(enc_p,                         lr=lr, weight_decay=1e-4)
        opt_c  = optim.AdamW(_params(club_img, club_txt),   lr=lr, weight_decay=1e-4)
        sch_e  = optim.lr_scheduler.CosineAnnealingLR(opt_e, T_max=epochs)
        sch_c  = optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=epochs)

        for epoch in range(1, epochs + 1):
            enc_tot = 0.0;  crit_tot = 0.0
            pbar = tqdm(loader, desc=f"[{method}] epoch {epoch}/{epochs}", leave=False)
            for (img_a, img_b), txts in pbar:
                lam = _sample_lam(method, epoch, epochs)
                h_img_a = _encode_img(blip2, img_a, device)
                h_img_b = _encode_img(blip2, img_b, device)
                h_txt_a = _encode_txt(blip2, txts, device, mask_prob)
                h_txt_b = _encode_txt(blip2, txts, device, mask_prob)

                z_img_r  = proj_img_r(h_img_a, lam);  z_txt_r  = proj_txt_r(h_txt_a, lam)
                z_img_ua = proj_img_u(h_img_a, lam);  z_img_ub = proj_img_u(h_img_b, lam)
                z_txt_ua = proj_txt_u(h_txt_a, lam);  z_txt_ub = proj_txt_u(h_txt_b, lam)

                opt_c.zero_grad()
                cl = (club_img.learning_loss(z_img_ua.detach(), z_img_r.detach()) +
                      club_txt.learning_loss(z_txt_ua.detach(), z_txt_r.detach()))
                cl.backward();  torch.nn.utils.clip_grad_norm_(_params(club_img, club_txt), 1.0)
                opt_c.step();   crit_tot += cl.item()

                opt_e.zero_grad()
                L_cross = infonce_cross(z_img_r, z_txt_r)
                L_U1 = nt_xent(z_img_ua, z_img_ub) + LAM_CLUB * torch.clamp(club_img(z_img_ua, z_img_r.detach()), min=0.0)
                L_U2 = nt_xent(z_txt_ua, z_txt_ub) + LAM_CLUB * torch.clamp(club_txt(z_txt_ua, z_txt_r.detach()), min=0.0)
                loss = 2 * lam * L_cross + 2 * (1.0 - lam) * (L_U1 + L_U2) / 2
                loss.backward();  torch.nn.utils.clip_grad_norm_(enc_p, 1.0)
                opt_e.step();     enc_tot += loss.item()
                pbar.set_postfix(loss=f"{loss.item():.4f}", crit=f"{cl.item():.4f}", lam=f"{lam:.2f}")

            sch_e.step();  sch_c.step()
            avg_loss = enc_tot / len(loader);  avg_crit = crit_tot / len(loader)
            print(f"  [{method}] epoch {epoch:3d}/{epochs}  loss={avg_loss:.4f}  crit={avg_crit:.4f}")

        torch.save(club_img.state_dict(), os.path.join(out_dir, "club_img.pth"))
        torch.save(club_txt.state_dict(), os.path.join(out_dir, "club_txt.pth"))

    torch.save(proj_img_r.state_dict(), os.path.join(out_dir, "proj_img_r.pth"))
    torch.save(proj_txt_r.state_dict(), os.path.join(out_dir, "proj_txt_r.pth"))
    torch.save(proj_img_u.state_dict(), os.path.join(out_dir, "proj_img_u.pth"))
    torch.save(proj_txt_u.state_dict(), os.path.join(out_dir, "proj_txt_u.pth"))
    print(f"  Saved → {out_dir}")


# ── Stage 2: encoder fine-tuning (online BLIP2) ───────────────────────────────

def train_stage2(method: str, dataset_dir: str, split_file: str, out_dir: str,
                 stage1_dir: str, device: str, epochs: int, lr: float,
                 batch_size: int, proj_dim: int, mask_prob: float, seed: int,
                 num_workers: int, unfreeze_qformer: bool, unfreeze_vision: bool):
    """
    Fine-tune BLIP2 encoders online, warm-started from stage-1 projection heads.
    """
    set_seed(seed)
    os.makedirs(out_dir, exist_ok=True)

    loader = DataLoader(
        MMIMDBTrainDataset(dataset_dir, split_file, split="train"),
        batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=True, drop_last=True, collate_fn=_collate_train,
    )

    print(f"  Loading BLIP2 (mask_prob={mask_prob})...")
    blip2 = _load_blip2(device, mask_prob)
    vision_model, qformer, _, bert, _ = blip2

    # Unfreeze selected components
    if unfreeze_qformer:
        for p in list(qformer.parameters()) + list(bert.parameters()):
            p.requires_grad_(True)
        print("  Q-Former + BERT: unfrozen")
    if unfreeze_vision:
        for p in vision_model.parameters():
            p.requires_grad_(True)
        print("  ViT-g: unfrozen")

    def _load_head(name):
        h = FiLMProjectionHead(BLIP2_DIM, proj_dim).to(device)
        ckpt = os.path.join(stage1_dir, name)
        if os.path.isfile(ckpt):
            h.load_state_dict(torch.load(ckpt, map_location=device, weights_only=True))
            print(f"  Loaded stage-1 head: {name}")
        return h

    proj_img_r = _load_head("proj_img_r.pth")
    proj_txt_r = _load_head("proj_txt_r.pth")
    proj_img_u = _load_head("proj_img_u.pth")
    proj_txt_u = _load_head("proj_txt_u.pth")

    backbone_params = ([p for p in qformer.parameters() if p.requires_grad] +
                       [p for p in bert.parameters()        if p.requires_grad] +
                       [p for p in vision_model.parameters() if p.requires_grad])
    head_params = _params(proj_img_r, proj_txt_r, proj_img_u, proj_txt_u)

    opt = optim.AdamW([{"params": backbone_params, "lr": lr},
                       {"params": head_params,     "lr": lr * 5}],
                      weight_decay=1e-4)
    sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    for epoch in range(1, epochs + 1):
        total = 0.0
        pbar = tqdm(loader, desc=f"[{method}] epoch {epoch}/{epochs}", leave=False)
        for (img_a, img_b), txts in pbar:
            lam = _sample_lam(method, epoch, epochs)
            h_img_a = _encode_img(blip2, img_a, device)
            h_img_b = _encode_img(blip2, img_b, device)
            h_txt_a = _encode_txt(blip2, txts, device, mask_prob)
            h_txt_b = _encode_txt(blip2, txts, device, mask_prob)

            z_img_r  = proj_img_r(h_img_a, lam);  z_txt_r  = proj_txt_r(h_txt_a, lam)
            z_img_ua = proj_img_u(h_img_a, lam);  z_img_ub = proj_img_u(h_img_b, lam)
            z_txt_ua = proj_txt_u(h_txt_a, lam);  z_txt_ub = proj_txt_u(h_txt_b, lam)
            L_cross  = infonce_cross(z_img_r, z_txt_r)
            L_U1 = nt_xent(z_img_ua, z_img_ub)
            L_U2 = nt_xent(z_txt_ua, z_txt_ub)
            loss = 2 * lam * L_cross + 2 * (1.0 - lam) * (L_U1 + L_U2) / 2

            opt.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(head_params + backbone_params, 1.0)
            opt.step();  total += loss.item()
            pbar.set_postfix(loss=f"{loss.item():.4f}", lam=f"{lam:.2f}")

        sch.step()
        avg_loss = total / len(loader)
        print(f"  [{method}] epoch {epoch:3d}/{epochs}  loss={avg_loss:.4f}")

    torch.save(proj_img_r.state_dict(), os.path.join(out_dir, "proj_img_r.pth"))
    torch.save(proj_txt_r.state_dict(), os.path.join(out_dir, "proj_txt_r.pth"))
    torch.save(proj_img_u.state_dict(), os.path.join(out_dir, "proj_img_u.pth"))
    torch.save(proj_txt_u.state_dict(), os.path.join(out_dir, "proj_txt_u.pth"))
    if unfreeze_qformer:
        torch.save(qformer.state_dict(), os.path.join(out_dir, "qformer_ft.pth"))
        torch.save(bert.state_dict(),    os.path.join(out_dir, "bert_ft.pth"))
    print(f"  Saved → {out_dir}")


# ── Legacy stage-2-style online training (kept for backward compat) ───────────

def train(method: str, dataset_dir: str, split_file: str, out_dir: str,
          device: str, epochs: int, lr: float, batch_size: int,
          proj_dim: int, mask_prob: float, seed: int, num_workers: int):

    set_seed(seed)
    os.makedirs(out_dir, exist_ok=True)

    loader = DataLoader(
        MMIMDBTrainDataset(dataset_dir, split_file, split="train"),
        batch_size=batch_size, shuffle=True, num_workers=num_workers,
        pin_memory=True, drop_last=True, collate_fn=_collate_train,
    )

    print(f"  Loading BLIP2 (mask_prob={mask_prob})...")
    blip2 = _load_blip2(device, mask_prob)

    proj_img_r = FiLMProjectionHead(BLIP2_DIM, proj_dim).to(device)
    proj_txt_r = FiLMProjectionHead(BLIP2_DIM, proj_dim).to(device)
    proj_img_u = FiLMProjectionHead(BLIP2_DIM, proj_dim).to(device)
    proj_txt_u = FiLMProjectionHead(BLIP2_DIM, proj_dim).to(device)

    if method == "simclr_single_per_batch":
        trainable = _params(proj_img_r, proj_txt_r, proj_img_u, proj_txt_u)
        opt = optim.AdamW(trainable, lr=lr, weight_decay=1e-4)
        sch = optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

        for epoch in range(1, epochs + 1):
            total = 0.0
            for (img_a, img_b), txts in loader:
                lam = _sample_lam(method, epoch, epochs)

                h_img_a = _encode_img(blip2, img_a, device)
                h_img_b = _encode_img(blip2, img_b, device)
                h_txt_a = _encode_txt(blip2, txts, device, mask_prob)
                h_txt_b = _encode_txt(blip2, txts, device, mask_prob)

                z_img_r  = proj_img_r(h_img_a, lam)
                z_txt_r  = proj_txt_r(h_txt_a, lam)
                L_cross  = infonce_cross(z_img_r, z_txt_r)

                z_img_ua = proj_img_u(h_img_a, lam);  z_img_ub = proj_img_u(h_img_b, lam)
                z_txt_ua = proj_txt_u(h_txt_a, lam);  z_txt_ub = proj_txt_u(h_txt_b, lam)
                L_U1 = nt_xent(z_img_ua, z_img_ub)
                L_U2 = nt_xent(z_txt_ua, z_txt_ub)

                loss = 2 * lam * L_cross + 2 * (1.0 - lam) * (L_U1 + L_U2) / 2

                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
                opt.step()
                total += loss.item()

            sch.step()
            if epoch % 10 == 0 or epoch == 1:
                print(f"  [{method}] epoch {epoch:3d}/{epochs}"
                      f"  loss={total/len(loader):.4f}")

    elif method == "factorcl_warmup":
        club_img = CLUBInfoNCECritic(
            proj_dim, proj_dim, hidden_dim=512, layers=1, activation='relu').to(device)
        club_txt = CLUBInfoNCECritic(
            proj_dim, proj_dim, hidden_dim=512, layers=1, activation='relu').to(device)

        enc_params = _params(proj_img_r, proj_txt_r, proj_img_u, proj_txt_u)
        opt_enc    = optim.AdamW(enc_params, lr=lr, weight_decay=1e-4)
        opt_critic = optim.AdamW(_params(club_img, club_txt), lr=lr, weight_decay=1e-4)
        sch_enc    = optim.lr_scheduler.CosineAnnealingLR(opt_enc,    T_max=epochs)
        sch_critic = optim.lr_scheduler.CosineAnnealingLR(opt_critic, T_max=epochs)

        for epoch in range(1, epochs + 1):
            enc_tot = 0.0;  crit_tot = 0.0
            for (img_a, img_b), txts in loader:
                lam = _sample_lam(method, epoch, epochs)

                h_img_a = _encode_img(blip2, img_a, device)
                h_img_b = _encode_img(blip2, img_b, device)
                h_txt_a = _encode_txt(blip2, txts, device, mask_prob)
                h_txt_b = _encode_txt(blip2, txts, device, mask_prob)

                z_img_r  = proj_img_r(h_img_a, lam);  z_txt_r  = proj_txt_r(h_txt_a, lam)
                z_img_ua = proj_img_u(h_img_a, lam);  z_img_ub = proj_img_u(h_img_b, lam)
                z_txt_ua = proj_txt_u(h_txt_a, lam);  z_txt_ub = proj_txt_u(h_txt_b, lam)

                # Critic step
                opt_critic.zero_grad()
                crit_loss = (
                    club_img.learning_loss(z_img_ua.detach(), z_img_r.detach()) +
                    club_txt.learning_loss(z_txt_ua.detach(), z_txt_r.detach())
                )
                crit_loss.backward()
                torch.nn.utils.clip_grad_norm_(_params(club_img, club_txt), 1.0)
                opt_critic.step()
                crit_tot += crit_loss.item()

                # Encoder step
                opt_enc.zero_grad()
                L_cross = infonce_cross(z_img_r, z_txt_r)
                L_U1 = (nt_xent(z_img_ua, z_img_ub) +
                        LAM_CLUB * torch.clamp(club_img(z_img_ua, z_img_r.detach()), min=0.0))
                L_U2 = (nt_xent(z_txt_ua, z_txt_ub) +
                        LAM_CLUB * torch.clamp(club_txt(z_txt_ua, z_txt_r.detach()), min=0.0))
                loss = 2 * lam * L_cross + 2 * (1.0 - lam) * (L_U1 + L_U2) / 2

                loss.backward()
                torch.nn.utils.clip_grad_norm_(enc_params, 1.0)
                opt_enc.step()
                enc_tot += loss.item()

            sch_enc.step();  sch_critic.step()
            if epoch % 10 == 0 or epoch == 1:
                print(f"  [{method}] epoch {epoch:3d}/{epochs}"
                      f"  loss={enc_tot/len(loader):.4f}"
                      f"  crit={crit_tot/len(loader):.4f}")

        torch.save(club_img.state_dict(), os.path.join(out_dir, "club_img.pth"))
        torch.save(club_txt.state_dict(), os.path.join(out_dir, "club_txt.pth"))

    else:
        raise ValueError(f"Unknown method: {method}")

    torch.save(proj_img_r.state_dict(), os.path.join(out_dir, "proj_img_r.pth"))
    torch.save(proj_txt_r.state_dict(), os.path.join(out_dir, "proj_txt_r.pth"))
    torch.save(proj_img_u.state_dict(), os.path.join(out_dir, "proj_img_u.pth"))
    torch.save(proj_txt_u.state_dict(), os.path.join(out_dir, "proj_txt_u.pth"))
    print(f"  Saved → {out_dir}")


# ── Probe feature extraction ──────────────────────────────────────────────────

@torch.no_grad()
def _project_eval_features(enc_dir: str, features_dir: str, device: str,
                            proj_dim: int, split: str):
    """
    Stage-1 probe: load pre-extracted eval features and apply projection heads.
    Returns (N, proj_dim) fused features for each λ — called once per split,
    then swept over λ in memory.
    """
    def _load(name):
        h = FiLMProjectionHead(BLIP2_DIM, proj_dim).to(device)
        h.load_state_dict(torch.load(os.path.join(enc_dir, name),
                                     map_location=device, weights_only=True))
        h.eval()
        return h

    proj_img_r = _load("proj_img_r.pth")
    proj_txt_r = _load("proj_txt_r.pth")

    h_img = torch.from_numpy(
        np.load(os.path.join(features_dir, f"{split}_img_eval.npy"))).to(device)
    h_txt = torch.from_numpy(
        np.load(os.path.join(features_dir, f"{split}_txt_eval.npy"))).to(device)
    labels = np.load(os.path.join(features_dir, f"{split}_labels.npy"))

    return proj_img_r, proj_txt_r, h_img, h_txt, labels


@torch.no_grad()
def extract_probe_features_online(enc_dir: str, dataset_dir: str, split_file: str,
                                  device: str, proj_dim: int, lam: float,
                                  split: str, batch_size: int, num_workers: int):
    """Stage-2 probe: run BLIP2 online (backbone may have been fine-tuned)."""
    def _load(name):
        h = FiLMProjectionHead(BLIP2_DIM, proj_dim).to(device)
        h.load_state_dict(torch.load(os.path.join(enc_dir, name),
                                     map_location=device, weights_only=True))
        h.eval()
        return h

    proj_img_r = _load("proj_img_r.pth")
    proj_txt_r = _load("proj_txt_r.pth")
    blip2 = _load_blip2(device, mask_prob=0.0)

    loader = DataLoader(
        MMIMDBProbeDataset(dataset_dir, split_file, split=split),
        batch_size=batch_size, shuffle=False, num_workers=num_workers,
        collate_fn=_collate_probe,
    )
    feats, labels = [], []
    for (imgs, txts), lbl in loader:
        h_img = _encode_img(blip2, imgs, device)
        h_txt = _encode_txt(blip2, txts, device, mask_prob=0.0)
        z = F.normalize(proj_img_r(h_img, lam) + proj_txt_r(h_txt, lam), dim=-1)
        feats.append(z.cpu().numpy())
        labels.append(lbl.numpy())
    return np.concatenate(feats), np.concatenate(labels)


# ── Multi-label probe (macro F1 + weighted F1 matching CoMM) ──────────────────

def _probe_f1(tr_f, tr_l, te_f, te_l,
              Cs=(1e-4, 1e-2, 1.0, 1e2)):
    """
    MultiOutputClassifier(LogisticRegression) → macro F1 + weighted F1.
    Matches CoMM's use_sklearn=True multilabel probe with MultiOutputClassifier.
    C selected on a held-out 20% validation subset.
    """
    sc = StandardScaler()
    tr = sc.fit_transform(tr_f)
    te = sc.transform(te_f)

    n = len(tr)
    rng = np.random.default_rng(42)
    val_idx   = rng.choice(n, size=max(1, n // 5), replace=False)
    train_idx = np.setdiff1d(np.arange(n), val_idx)

    best_C, best_val = Cs[0], -1.0
    for C in Cs:
        clf = MultiOutputClassifier(
            LogisticRegression(C=C, max_iter=1000, random_state=42))
        clf.fit(tr[train_idx], tr_l[train_idx])
        pred = clf.predict(tr[val_idx])
        val_f1 = f1_score(tr_l[val_idx], pred, average="macro", zero_division=0)
        if val_f1 > best_val:
            best_val, best_C = val_f1, C

    clf = MultiOutputClassifier(
        LogisticRegression(C=best_C, max_iter=1000, random_state=42))
    clf.fit(tr, tr_l)
    pred = clf.predict(te)

    f1_macro    = float(f1_score(te_l, pred, average="macro",    zero_division=0))
    f1_weighted = float(f1_score(te_l, pred, average="weighted", zero_division=0))
    return f1_macro, f1_weighted


# ── Lambda sweep ──────────────────────────────────────────────────────────────

def probe_sweep_stage1(enc_dir: str, dataset_dir: str, split_file: str,
                       device: str, proj_dim: int, batch_size: int, num_workers: int):
    """Stage-1 probe: same as stage-2 — BLIP2 online, center-crop eval, λ sweep."""
    return probe_sweep_online(enc_dir, dataset_dir, split_file, device,
                              proj_dim, batch_size, num_workers)


def probe_sweep_online(enc_dir: str, dataset_dir: str, split_file: str,
                       device: str, proj_dim: int, batch_size: int, num_workers: int):
    """Sweep λ on dev (λ-selection), then report test metrics at best λ."""
    dev_f1_macros, dev_f1_weighteds = [], []

    print("  Sweeping λ on dev set for λ selection...")
    for lam in LAMBDA_GRID_PROBE:
        tr_f, tr_l = extract_probe_features_online(
            enc_dir, dataset_dir, split_file, device, proj_dim, lam, "train", batch_size, num_workers)
        dv_f, dv_l = extract_probe_features_online(
            enc_dir, dataset_dir, split_file, device, proj_dim, lam, "dev",   batch_size, num_workers)
        f1_mac, f1_wt = _probe_f1(tr_f, tr_l, dv_f, dv_l)
        dev_f1_macros.append(round(f1_mac, 4))
        dev_f1_weighteds.append(round(f1_wt, 4))
        print(f"    λ={lam:.1f}  dev_f1_mean={f1_mac:.4f}  dev_f1_weighted={f1_wt:.4f}")

    best_idx = int(np.argmax(dev_f1_macros))
    best_lam = LAMBDA_GRID_PROBE[best_idx]
    print(f"\n  Best λ={best_lam:.1f} selected on dev → evaluating on test...")

    tr_f, tr_l = extract_probe_features_online(
        enc_dir, dataset_dir, split_file, device, proj_dim, best_lam, "train", batch_size, num_workers)
    te_f, te_l = extract_probe_features_online(
        enc_dir, dataset_dir, split_file, device, proj_dim, best_lam, "test",  batch_size, num_workers)
    test_f1_mac, test_f1_wt = _probe_f1(tr_f, tr_l, te_f, te_l)
    print(f"  Test  f1_mean={test_f1_mac:.4f}  f1_weighted={test_f1_wt:.4f}")

    return {
        "lambdas":           LAMBDA_GRID_PROBE,
        "dev_f1_mean":       dev_f1_macros,
        "dev_f1_weighted":   dev_f1_weighteds,
        "best_lam":          best_lam,
        "best_dev_f1_mean":  dev_f1_macros[best_idx],
        "best_dev_f1_weighted": dev_f1_weighteds[best_idx],
        "test_f1_mean":      round(test_f1_mac, 4),
        "test_f1_weighted":  round(test_f1_wt, 4),
    }


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="Pareto-SSL MM-IMDb benchmark (config: mmimdb_config.yaml)")
    parser.add_argument("--methods",      nargs="+", default=DEFAULT_METHODS)
    parser.add_argument("--stage",        type=int,   default=RUN_STAGE,
                        help="1=frozen BLIP2 + heads only, 2=encoder fine-tuning")
    parser.add_argument("--dataset_dir",  default=DEFAULT_DATASET_DIR)
    parser.add_argument("--split_file",   default=DEFAULT_SPLIT_FILE)
    parser.add_argument("--out_dir",      default=DEFAULT_OUT_DIR)
    parser.add_argument("--device",       default=DEFAULT_DEVICE)
    parser.add_argument("--num_workers",  type=int,   default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--seed",         type=int,   default=None, help="Override seed from config")
    parser.add_argument("--probe_only",   action="store_true")
    args = parser.parse_args()

    stage = args.stage
    s1    = _CFG.get("stage1", {})
    s2    = _CFG.get("stage2", {})
    aug   = _CFG.get("augmentation", {})

    if args.seed is not None:
        s1["seed"] = args.seed
        s2["seed"] = args.seed

    all_results = {}

    for method in args.methods:
        enc_dir = os.path.join(args.out_dir, f"stage{stage}", method)
        print(f"\n{'='*60}")
        print(f"  Stage  : {stage}")
        print(f"  Method : {method}")
        print(f"  Config : {_CFG_PATH}")

        if not args.probe_only:
            if stage == 1:
                print(f"  Stage 1: frozen BLIP2 + online augmentation + heads training (CoMM protocol)")
                print(f"  epochs={s1.get('epochs', 100)}  lr={s1.get('lr', 1e-4)}  batch={s1.get('batch_size', 64)}  mask_prob={aug.get('mask_prob', 0.0)}")
                train_stage1(
                    method=method,
                    dataset_dir=args.dataset_dir,
                    split_file=args.split_file,
                    out_dir=enc_dir,
                    device=args.device,
                    epochs=s1.get("epochs", 100),
                    lr=s1.get("lr", 1e-4),
                    batch_size=s1.get("batch_size", 64),
                    proj_dim=s1.get("proj_dim", 256),
                    mask_prob=aug.get("mask_prob", 0.0),
                    seed=s1.get("seed", 42),
                    num_workers=args.num_workers,
                )
            else:
                stage1_dir = os.path.join(args.out_dir, "stage1", method)
                warmstart  = s2.get("warmstart_from_stage1", True)
                print(f"  Stage 2: encoder fine-tuning (warm-start={warmstart})")
                print(f"  epochs={s2.get('epochs', 30)}  lr={s2.get('lr', 5e-5)}  batch={s2.get('batch_size', 32)}")
                train_stage2(
                    method=method,
                    dataset_dir=args.dataset_dir,
                    split_file=args.split_file,
                    out_dir=enc_dir,
                    stage1_dir=stage1_dir if warmstart else "",
                    device=args.device,
                    epochs=s2.get("epochs", 30),
                    lr=s2.get("lr", 5e-5),
                    batch_size=s2.get("batch_size", 32),
                    proj_dim=s2.get("proj_dim", 256),
                    mask_prob=aug.get("mask_prob", 0.0),
                    seed=s2.get("seed", 42),
                    num_workers=args.num_workers,
                    unfreeze_qformer=s2.get("unfreeze_qformer", True),
                    unfreeze_vision=s2.get("unfreeze_vision", False),
                )

        print(f"\n  Probing (λ sweep, metrics: f1_mean + f1_weighted)...")
        if stage == 1:
            res = probe_sweep_stage1(
                enc_dir=enc_dir,
                dataset_dir=args.dataset_dir,
                split_file=args.split_file,
                device=args.device,
                proj_dim=s1.get("proj_dim", 256),
                batch_size=s1.get("batch_size", 64),
                num_workers=args.num_workers,
            )
        else:
            res = probe_sweep_online(
                enc_dir=enc_dir,
                dataset_dir=args.dataset_dir,
                split_file=args.split_file,
                device=args.device,
                proj_dim=s2.get("proj_dim", 256),
                batch_size=s2.get("batch_size", 32),
                num_workers=args.num_workers,
            )

        all_results[method] = res
        print(f"  Best λ={res['best_lam']}  "
              f"dev_f1_mean={res['best_dev_f1_mean']:.4f}  "
              f"test_f1_mean={res['test_f1_mean']:.4f}  "
              f"test_f1_weighted={res['test_f1_weighted']:.4f}")

    os.makedirs(args.out_dir, exist_ok=True)
    out_file = os.path.join(args.out_dir, f"results_stage{stage}.json")
    with open(out_file, "w") as f:
        json.dump(all_results, f, indent=2)
    print(f"\nResults → {out_file}")


if __name__ == "__main__":
    main()

"""
Pareto-SSL MM-IMDb probing script.

Two modes:
  validation  — use full dev set (2608) for λ selection, report on test
  fewshot     — use K ∈ {5, 10, 20, 50} samples from dev for λ selection,
                report on test (averaged over multiple seeds)

Key design: BLIP2 backbone runs ONCE per split; the λ sweep only re-applies
the cheap projection heads on cached features.

Usage (neurospin or Jean-Zay):
  python pareto_ssl/mmimdb/probe.py \\
      --enc_dir pareto_ssl/mmimdb/results/simclr_single_per_batch_seed42 \\
      --method  simclr_single_per_batch \\
      --mode    validation

  python pareto_ssl/mmimdb/probe.py \\
      --enc_dir pareto_ssl/mmimdb/results/factorcl_warmup_seed42 \\
      --method  factorcl_warmup \\
      --mode    fewshot
"""

import argparse
import json
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader
from tqdm import tqdm

warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=UserWarning)

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from pareto_ssl.networks import FiLMProjectionHead
from pareto_ssl.mmimdb.mmimdb_benchmark import (
    _load_blip2,
    _encode_img,
    _encode_txt,
    _collate_probe,
    LAMBDA_GRID_PROBE,
    BLIP2_DIM,
    DEFAULT_DATASET_DIR,
    DEFAULT_SPLIT_FILE,
    DEFAULT_NUM_WORKERS,
    DEFAULT_DEVICE,
)
from pareto_ssl.mmimdb.mmimdb_dataset import MMIMDBProbeDataset

FEWSHOT_K     = [5, 10, 20, 50]
FEWSHOT_SEEDS = [42, 43, 44, 45, 46]
LR_CS         = (1e-4, 1e-2, 1.0, 1e2)
KNN_K         = 5   # neighbors for few-shot kNN


def _multilabel_fit_predict(tr_z, tr_l, te_z, C, seed):
    """Fit one LR per label column; if a column has only one class predict that constant."""
    n_labels = tr_l.shape[1]
    preds = np.zeros((len(te_z), n_labels), dtype=tr_l.dtype)
    for i in range(n_labels):
        col = tr_l[:, i]
        if len(np.unique(col)) < 2:
            preds[:, i] = col[0]
        else:
            lr = LogisticRegression(C=C, max_iter=1000, random_state=seed)
            lr.fit(tr_z, col)
            preds[:, i] = lr.predict(te_z)
    return preds


# ── backbone + projection ─────────────────────────────────────────────────────

def _load_heads(enc_dir: str, proj_dim: int, device: str):
    def _load(name):
        h = FiLMProjectionHead(BLIP2_DIM, proj_dim).to(device)
        h.load_state_dict(torch.load(os.path.join(enc_dir, name),
                                     map_location=device, weights_only=True))
        h.eval()
        return h
    return _load("proj_img_r.pth"), _load("proj_txt_r.pth")


@torch.no_grad()
def extract_backbone(blip2, dataset_dir, split_file, split, device, batch_size, num_workers):
    """Run BLIP2 once per split → (h_img, h_txt, labels) on CPU."""
    loader = DataLoader(
        MMIMDBProbeDataset(dataset_dir, split_file, split=split),
        batch_size=batch_size, shuffle=False,
        num_workers=num_workers, collate_fn=_collate_probe,
    )
    h_imgs, h_txts, labels = [], [], []
    for (imgs, txts), lbl in tqdm(loader, desc=f"  BLIP2 [{split}]", leave=False):
        h_imgs.append(_encode_img(blip2, imgs, device).cpu())
        h_txts.append(_encode_txt(blip2, txts, device, mask_prob=0.0).cpu())
        labels.append(lbl)
    return torch.cat(h_imgs), torch.cat(h_txts), torch.cat(labels).numpy()


@torch.no_grad()
def apply_heads(h_img, h_txt, proj_img_r, proj_txt_r, lam, device, chunk=512):
    """Apply projection heads at fixed λ → numpy z(λ). No BLIP2 needed."""
    zs, n = [], h_img.shape[0]
    for i in range(0, n, chunk):
        hi = h_img[i:i+chunk].to(device)
        ht = h_txt[i:i+chunk].to(device)
        z  = F.normalize(proj_img_r(hi, lam) + proj_txt_r(ht, lam), dim=-1)
        zs.append(z.cpu().numpy())
    return np.concatenate(zs)


# ── logistic regression helpers ───────────────────────────────────────────────

def _fit_score(tr_z, tr_l, te_z, te_l, seed=42):
    """Fit per-column LR (C on internal 20% split) → (macro_f1, weighted_f1) on te."""
    sc  = StandardScaler()
    tr  = sc.fit_transform(tr_z)
    te  = sc.transform(te_z)
    n   = len(tr)
    rng = np.random.default_rng(seed)
    val_idx   = rng.choice(n, size=max(1, n // 5), replace=False)
    train_idx = np.setdiff1d(np.arange(n), val_idx)
    best_C, best_val = LR_CS[0], -1.0
    for C in LR_CS:
        pred = _multilabel_fit_predict(tr[train_idx], tr_l[train_idx], tr[val_idx], C, seed)
        val_f1 = f1_score(tr_l[val_idx], pred, average="macro", zero_division=0)
        if val_f1 > best_val:
            best_val, best_C = val_f1, C
    pred = _multilabel_fit_predict(tr, tr_l, te, best_C, seed)
    return (float(f1_score(te_l, pred, average="macro",    zero_division=0)),
            float(f1_score(te_l, pred, average="weighted", zero_division=0)))


def _knn_predict(z_support, l_support, z_query, k):
    """kNN multilabel prediction. z already L2-normalised → cosine sim = dot product."""
    k    = min(k, len(z_support))
    sim  = z_query @ z_support.T                     # (n_query, n_support)
    top  = np.argsort(sim, axis=1)[:, -k:]           # (n_query, k)
    nbrs = l_support[top]                            # (n_query, k, n_labels)
    return (nbrs.mean(axis=1) > 0.5).astype(int)     # (n_query, n_labels)


def _knn_loo_f1(z_support, l_support, k):
    """Leave-one-out macro-F1 on the support set — used for λ selection in few-shot."""
    n   = len(z_support)
    k   = min(k, n - 1)
    sim = z_support @ z_support.T
    np.fill_diagonal(sim, -np.inf)                   # exclude self
    top  = np.argsort(sim, axis=1)[:, -k:]
    nbrs = l_support[top]
    pred = (nbrs.mean(axis=1) > 0.5).astype(int)
    return float(f1_score(l_support, pred, average="macro", zero_division=0))


# ── validation mode ───────────────────────────────────────────────────────────

def run_validation(enc_dir, dataset_dir, split_file, device, proj_dim, batch_size, num_workers):
    """Full dev → λ selection (CV) → fit on full dev → report on test."""
    blip2 = _load_blip2(device)
    proj_img_r, proj_txt_r = _load_heads(enc_dir, proj_dim, device)

    print("  Extracting backbone features (dev + test)...")
    h_img_dev, h_txt_dev, l_dev = extract_backbone(blip2, dataset_dir, split_file, "dev",  device, batch_size, num_workers)
    h_img_te,  h_txt_te,  l_te  = extract_backbone(blip2, dataset_dir, split_file, "test", device, batch_size, num_workers)

    print("  Pre-computing z(λ) for all λ...")
    z_dev = {lam: apply_heads(h_img_dev, h_txt_dev, proj_img_r, proj_txt_r, lam, device)
             for lam in LAMBDA_GRID_PROBE}
    z_te  = {lam: apply_heads(h_img_te,  h_txt_te,  proj_img_r, proj_txt_r, lam, device)
             for lam in LAMBDA_GRID_PROBE}

    # 80/20 split of dev for λ selection
    n_dev  = len(l_dev)
    rng    = np.random.default_rng(42)
    val_idx   = rng.choice(n_dev, size=n_dev // 5, replace=False)
    train_idx = np.setdiff1d(np.arange(n_dev), val_idx)

    print(f"\n  Sweeping λ on dev (train={len(train_idx)}, val={len(val_idx)})...")
    dev_scores = []
    for lam in LAMBDA_GRID_PROBE:
        pred  = _multilabel_fit_predict(z_dev[lam][train_idx], l_dev[train_idx],
                                        z_dev[lam][val_idx],   C=1.0, seed=42)
        score = float(f1_score(l_dev[val_idx], pred, average="macro", zero_division=0))
        dev_scores.append(round(score, 4))
        print(f"    λ={lam:.1f}  dev_f1={score:.4f}")

    best_idx = int(np.argmax(dev_scores))
    best_lam = LAMBDA_GRID_PROBE[best_idx]
    print(f"\n  Best λ={best_lam:.1f} (dev f1={dev_scores[best_idx]:.4f}) → evaluating on test...")

    mac, wt = _fit_score(z_dev[best_lam], l_dev, z_te[best_lam], l_te)
    print(f"  Test  f1_mean={mac:.4f}  f1_weighted={wt:.4f}")

    return {
        "mode":             "validation",
        "lambdas":          LAMBDA_GRID_PROBE,
        "dev_f1":           dev_scores,
        "best_lam":         best_lam,
        "best_dev_f1":      dev_scores[best_idx],
        "test_f1_mean":     round(mac, 4),
        "test_f1_weighted": round(wt,  4),
    }


# ── few-shot mode ─────────────────────────────────────────────────────────────

def run_fewshot(enc_dir, dataset_dir, split_file, device, proj_dim, batch_size, num_workers):
    """K ∈ {5,10,20,50} from dev → λ selection (CV) → fit on K → test, over seeds."""
    blip2 = _load_blip2(device)
    proj_img_r, proj_txt_r = _load_heads(enc_dir, proj_dim, device)

    print("  Extracting backbone features (dev + test)...")
    h_img_dev, h_txt_dev, l_dev = extract_backbone(blip2, dataset_dir, split_file, "dev",  device, batch_size, num_workers)
    h_img_te,  h_txt_te,  l_te  = extract_backbone(blip2, dataset_dir, split_file, "test", device, batch_size, num_workers)

    print("  Pre-computing z(λ) for all λ (dev + test)...")
    z_dev_all = {lam: apply_heads(h_img_dev, h_txt_dev, proj_img_r, proj_txt_r, lam, device)
                 for lam in LAMBDA_GRID_PROBE}
    z_te_all  = {lam: apply_heads(h_img_te,  h_txt_te,  proj_img_r, proj_txt_r, lam, device)
                 for lam in LAMBDA_GRID_PROBE}

    all_K_results = {}
    n_dev = len(l_dev)

    for K in FEWSHOT_K:
        k_nn = min(KNN_K, K - 1) if K > 1 else 1
        print(f"\n  ── K={K} few-shot (kNN, k={k_nn}) ──")
        print(f"  Protocol: K shots → LOO-kNN λ selection → kNN on test")
        seed_results = []

        for seed in FEWSHOT_SEEDS:
            rng      = np.random.default_rng(seed)
            shot_idx = rng.choice(n_dev, size=K, replace=False)

            # λ selection: LOO-kNN on the K shots (no test data touched)
            lam_loo_scores = []
            for lam in LAMBDA_GRID_PROBE:
                score = _knn_loo_f1(z_dev_all[lam][shot_idx], l_dev[shot_idx], k=k_nn)
                lam_loo_scores.append(round(score, 4))

            best_idx = int(np.argmax(lam_loo_scores))
            best_lam = LAMBDA_GRID_PROBE[best_idx]

            # final: kNN from K shots → test
            pred_te = _knn_predict(z_dev_all[best_lam][shot_idx], l_dev[shot_idx],
                                   z_te_all[best_lam], k=k_nn)
            mac = float(f1_score(l_te, pred_te, average="macro",    zero_division=0))
            wt  = float(f1_score(l_te, pred_te, average="weighted", zero_division=0))

            print(f"    seed={seed}  λ sweep (LOO-kNN on {K} shots):")
            for lam, sc in zip(LAMBDA_GRID_PROBE, lam_loo_scores):
                marker = " ←" if lam == best_lam else ""
                print(f"      λ={lam:.1f}  loo_f1={sc:.4f}{marker}")
            print(f"    → best_λ={best_lam:.1f}  test_f1_mean={mac:.4f}  test_f1_weighted={wt:.4f}")

            seed_results.append({
                "seed":             seed,
                "best_lam":         best_lam,
                "lam_loo_f1":       dict(zip([str(l) for l in LAMBDA_GRID_PROBE], lam_loo_scores)),
                "test_f1_mean":     round(mac, 4),
                "test_f1_weighted": round(wt,  4),
            })

        macs = [r["test_f1_mean"]     for r in seed_results]
        wts  = [r["test_f1_weighted"] for r in seed_results]
        print(f"\n  K={K} summary:  "
              f"f1_mean={np.mean(macs):.4f}±{np.std(macs):.4f}  "
              f"f1_weighted={np.mean(wts):.4f}±{np.std(wts):.4f}")
        all_K_results[str(K)] = {
            "k_nn":              k_nn,
            "seeds":             seed_results,
            "mean_f1_mean":      round(float(np.mean(macs)), 4),
            "std_f1_mean":       round(float(np.std(macs)),  4),
            "mean_f1_weighted":  round(float(np.mean(wts)),  4),
            "std_f1_weighted":   round(float(np.std(wts)),   4),
        }

    return {"mode": "fewshot", "K_results": all_K_results}


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Pareto-SSL MM-IMDb probe")
    parser.add_argument("--enc_dir",     required=True,
                        help="Root output dir (contains stage1/<method>/ or stage2/<method>/)")
    parser.add_argument("--method",      required=True,
                        help="e.g. simclr_single_per_batch")
    parser.add_argument("--stage",       type=int, default=1)
    parser.add_argument("--mode",        choices=["validation", "fewshot"], default="validation",
                        help="validation: full dev for λ selection | fewshot: K∈{5,10,20,50}")
    parser.add_argument("--dataset_dir", default=DEFAULT_DATASET_DIR)
    parser.add_argument("--split_file",  default=DEFAULT_SPLIT_FILE)
    parser.add_argument("--proj_dim",    type=int, default=256)
    parser.add_argument("--batch_size",  type=int, default=64)
    parser.add_argument("--num_workers", type=int, default=DEFAULT_NUM_WORKERS)
    parser.add_argument("--device",      default=DEFAULT_DEVICE)
    parser.add_argument("--out_dir",     default=None,
                        help="Where to write the JSON result (default: enc_dir)")
    args = parser.parse_args()

    enc_dir = os.path.join(args.enc_dir, f"stage{args.stage}", args.method)
    out_dir = args.out_dir or args.enc_dir
    os.makedirs(out_dir, exist_ok=True)

    print(f"\n{'='*60}")
    print(f"  Mode     : {args.mode}")
    print(f"  Method   : {args.method}")
    print(f"  Enc dir  : {enc_dir}")
    print(f"  Device   : {args.device}")

    if args.mode == "validation":
        res = run_validation(enc_dir, args.dataset_dir, args.split_file,
                             args.device, args.proj_dim, args.batch_size, args.num_workers)
    else:
        res = run_fewshot(enc_dir, args.dataset_dir, args.split_file,
                          args.device, args.proj_dim, args.batch_size, args.num_workers)

    out_file = os.path.join(out_dir, f"probe_{args.mode}_stage{args.stage}_{args.method}.json")
    with open(out_file, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nResults → {out_file}")


if __name__ == "__main__":
    main()

"""Exp23 diagnostic (inference only): do same-shape FALSE NEGATIVES in the cross-modal R objective drive pair memorisation?

L_R = symmetric InfoNCE between z_r1 = proj_r1(h1) and z_r2 = proj_r2(h2) (temperature 0.1) over a batch of 128 pairs;
for anchor i the positive is its own partner and the other 127 partners are negatives -- including the ~8 that share the
SAME shape R (false negatives: R is the only factor M1 and M2 share). For each checkpoint, at its R preference (cond: the
R vertex; fixed arms: their own lambda), on 10 training batches (training augmentation, fixed seeds) and 20 validation
batches (unseen pairs, evaluation transform), we measure per anchor (both directions):
  n_sameR            number of same-R negatives in the batch
  p_pos              softmax probability of the true partner;  loss = -log p_pos
  mass_sameR         softmax mass on same-R negatives; share_sameR = mass_sameR / total negative mass
  dloss_sameR        loss minus the loss with same-R negatives removed from the denominator (their loss contribution)
  grad_share_sameR   || sum_{same-R neg} p_ij z_j || / (|| that || + || sum_{diff-R neg} p_ij z_j ||): share of the repulsive
                     gradient on the anchor coming from same-R negatives (d loss / d z_i = (sum_j p_ij z_j - z_pos) / T)
  cos gaps           mean cos(z_r1_i, z_r2_j): true partner, same-R negative, different-R negative
  AUROC (label-free) how well a label-free score separates same-R from different-R negatives: the cross-modal logit itself,
                     within-M2 similarity z_r2_i . z_r2_j, within-M1 similarity z_r1_i . z_r1_j
Ground-truth R is used only to evaluate. Output: <out>/r_negatives.json and a table.

    python3 steer_v2/exp23_r_memorisation/diagnose_r_negatives.py --ckpts <dir> --runs exp08_fixed_R_s42 ... --which best final --out <dir>
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from sklearn.metrics import roc_auc_score
from torch.utils.data import DataLoader, Subset

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference")]
from common import DATA, PREFS, load, trunk, head, mix                        # noqa: E402
from pareto_ssl.datasets import TrifeatureTrainDataset, N_TRAIN, _EVAL         # noqa: E402
import train as TR                                                              # noqa: E402  (EvalViews)

T_ = 0.1


@torch.no_grad()
def zr(m, lam, x1, x2, device):
    (a, b), (c, d) = mix(lam)
    h1 = head(m["enc_m1"], trunk(m["enc_m1"], x1.to(device)), a, b)
    h2 = head(m["enc_m2"], trunk(m["enc_m2"], x2.to(device)), c, d)
    return m["proj_r1"](h1).double().cpu(), m["proj_r2"](h2).double().cpu()


def stats(z1, z2, R):
    out = {k: [] for k in ("n_sameR", "p_pos", "loss", "mass_sameR", "share_sameR", "dloss_sameR", "grad_share_sameR",
                           "cos_pos", "cos_sameR", "cos_diffR")}
    auc = {"logit": [], "within_M2": [], "within_M1": []}
    for A, B, WA, WB in ((z1, z2, z1, z2), (z2, z1, z2, z1)):
        S = A @ B.T
        P = torch.softmax(S / T_, 1)
        n = len(R)
        eye = torch.eye(n, dtype=torch.bool)
        same = (R[:, None] == R[None]) & ~eye
        diff = (R[:, None] != R[None])
        out["n_sameR"].append(same.sum(1).double())
        pp = P[eye]
        out["p_pos"].append(pp); out["loss"].append(-torch.log(pp))
        ms = (P * same).sum(1); md = (P * diff).sum(1)
        out["mass_sameR"].append(ms); out["share_sameR"].append(ms / (ms + md))
        ex = torch.exp(S / T_)
        l_wo = -torch.log(ex[eye] / (ex[eye] + (ex * diff).sum(1)))
        out["dloss_sameR"].append(-torch.log(pp) - l_wo)
        gs = ((P * same) @ B).norm(dim=1); gd = ((P * diff) @ B).norm(dim=1)
        out["grad_share_sameR"].append(gs / (gs + gd))
        out["cos_pos"].append(S[eye]); out["cos_sameR"].append((S * same).sum(1) / same.sum(1).clamp(min=1))
        out["cos_diffR"].append((S * diff).sum(1) / diff.sum(1))
        lab = same[~eye].numpy()
        auc["logit"].append(roc_auc_score(lab, S[~eye].numpy()))
        auc["within_M2"].append(roc_auc_score(lab, (WB @ WB.T)[~eye].numpy()))
        auc["within_M1"].append(roc_auc_score(lab, (WA @ WA.T)[~eye].numpy()))
    r = {k: float(torch.cat(v).mean()) for k, v in out.items()}
    r.update({f"auroc_{k}": float(np.mean(v)) for k, v in auc.items()})
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True)
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--which", nargs="+", default=["best", "final"])
    ap.add_argument("--n-batches", type=int, default=10)
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fp = os.path.join(a.out, "r_negatives.json")
    res = json.load(open(fp)) if os.path.exists(fp) else {}
    recs = json.load(open(os.path.join(DATA, "metadata.json")))
    Rtr = torch.tensor([r["R"] for r in recs[:N_TRAIN]]); Rva = torch.tensor([r["R"] for r in recs[N_TRAIN:N_TRAIN + 200]])
    tr_ds = TrifeatureTrainDataset(DATA)
    va_ds = TR.EvalViews(DATA, N_TRAIN, N_TRAIN + 200)
    batches = {}                                  # the same augmented batches for every checkpoint (fixed seeds), built once
    for split, ds, Rl, bs, nb in (("train", tr_ds, Rtr, 128, a.n_batches), ("val", va_ds, Rva, 100, 2)):
        g = torch.Generator().manual_seed(0); bl = []
        for bi in range(nb):
            idx = torch.randperm(len(ds), generator=g)[:bs] if split == "train" else torch.arange(bi * 100, bi * 100 + 100)
            torch.manual_seed(1000 + bi)
            dl = DataLoader(Subset(ds, idx.tolist()), batch_size=bs, num_workers=0)
            v = next(iter(dl))
            bl.append((v[0][0].half(), v[1][0].half(), Rl[idx]))
        batches[split] = bl
    for run in a.runs:
        for w in a.which:
            key = f"{run}|{w}"
            if key in res:
                continue
            try:
                m, cfg = load(os.path.join(a.ckpts, run), w, a.device)
            except FileNotFoundError:
                continue
            for v in m.values():
                v.eval()
            lam = PREFS["R"] if cfg["arm"] == "cond" else (tuple(cfg["train_lam"]) if cfg.get("train_lam") else PREFS["C"])
            rows = {}
            for split, bl in batches.items():
                acc = []
                for x1, x2, Rb in bl:
                    z1, z2 = zr(m, lam, x1.float(), x2.float(), a.device)
                    acc.append(stats(z1, z2, Rb))
                rows[split] = {k: float(np.mean([r_[k] for r_ in acc])) for k in acc[0]}
            res[key] = rows
            json.dump(res, open(fp, "w"), indent=1)
            print(key, {s: {k: round(v, 3) for k, v in d.items()} for s, d in rows.items()}, flush=True)
    L = ["# EXP23 diagnostic — same-shape false negatives in the cross-modal R objective (inference only)", "",
         "z_r1 / z_r2 at each model's R preference; InfoNCE temperature 0.1; training batches of 128 (augmented) and validation batches of 100 "
         "(unseen pairs). Both directions averaged. R labels only to evaluate. AUROC: label-free scores separating same-R from different-R negatives.", "",
         "| checkpoint | split | same-R negatives / batch | loss | p(true partner) | same-R share of negative mass | loss due to same-R negatives | same-R share of repulsive gradient | cos: partner / same-R / diff-R | AUROC logit / within-M2 / within-M1 |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for key, rows in res.items():
        for split, d in rows.items():
            L.append(f"| {key} | {split} | {d['n_sameR']:.1f} | {d['loss']:.2f} | {d['p_pos']:.3f} | {d['share_sameR']:.3f} | {d['dloss_sameR']:.2f} | "
                     f"{d['grad_share_sameR']:.3f} | {d['cos_pos']:.2f} / {d['cos_sameR']:.2f} / {d['cos_diffR']:.2f} | "
                     f"{d['auroc_logit']:.2f} / {d['auroc_within_M2']:.2f} / {d['auroc_within_M1']:.2f} |")
    open(os.path.join(a.out, "EXP23_r_false_negative_diagnostic.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

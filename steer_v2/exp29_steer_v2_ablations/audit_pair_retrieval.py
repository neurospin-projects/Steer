"""Exp29 verification (Phase 1, item 2): audit of cross-modal pair retrieval (pair_identity.py).

pair_identity.py ranks, for each M1 image i, the M2 images of the SAME shape class by cos(r1(h1_i), r2(h2_j)) at
lambda = R and counts top-1 as rank == 0 with rank = #candidates STRICTLY more similar than the true partner. Known
weaknesses audited here: (1) ties count as hits (a degenerate embedding in which many candidates tie scores 100 %),
(2) one direction only (M1 -> M2), (3) every model is read at lambda = R, off-distribution for fixed specialists.

For each checkpoint this script reports, per record set (original 2,400 training pairs, held-out 3,000) and per
representation (encoder h, shared heads r1 / r2) and preference (the model's TRAINING preference; lambda = R as an
out-of-distribution diagnostic):
  top1_strict   the original rule (ties = hit), for reproduction
  top1_fair     tie-aware: a hit counts 1 / (1 + #ties with the true partner); expected-rank percentile likewise
  both directions (M1 -> M2 and M2 -> M1); within-shape candidate pools; chance = mean 1 / pool size
  degeneracy    fraction of within-class candidate pairs with |S - S_true| < 1e-6, number of distinct embeddings,
                per-dimension std, NaN count
Controls (no training): random-initialised encoder (same build), ground-truth one-hot shape embeddings (all candidates
tie: strict rule -> 100 %, fair rule -> chance), within-shape re-pairing (M2 permuted within class, the "partner" is
then a random same-shape image: must be chance), and shuffled pair indices across classes (negative control).
Independent re-rendering is not done (the benchmark is not regenerated); held-out pairs are independent renderings.

    python3 steer_v2/exp29_steer_v2_ablations/audit_pair_retrieval.py --ckpts <dirs> --out <json> [--controls-only]
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference"), os.path.join(HERE, "..", "exp07_final_benchmark")]
from common import DATA, PREFS, load, build, trunk, head, mix    # noqa: E402
from probe_encoders import Imgs                                  # noqa: E402


def retrieve(z1, z2, R, rng=None, repair=False):
    """within-shape retrieval M1 -> M2; strict (original) and tie-aware scores."""
    s_top, f_top, f_pct, chance, tie = [], [], [], [], []
    for c in np.unique(R):
        idx = np.flatnonzero(R == c)
        tgt = idx.copy()
        if repair:                                   # control: the "partner" becomes a random other same-shape M2
            tgt = rng.permutation(idx)
        S = z1[idx] @ z2[tgt].T
        d = np.diag(S)[:, None]
        gt = (S > d + 1e-6).sum(1)
        eq = (np.abs(S - d) <= 1e-6).sum(1) - 1     # ties excluding the partner itself
        s_top += list((S > d).sum(1) == 0)
        f_top += list((gt == 0) / (1 + eq))
        f_pct += list((gt + eq / 2) / (len(idx) - 1))
        chance.append(1 / len(idx)); tie.append(float(eq.mean() / (len(idx) - 1)))
    return dict(top1_strict=float(np.mean(s_top)), top1_fair=float(np.mean(f_top)), pct_rank_fair=float(np.mean(f_pct)),
                chance=float(np.mean(chance)), tie_fraction=float(np.mean(tie)))


def stats(z):
    return dict(n_distinct=int(len(np.unique(np.round(z, 5), axis=0))), mean_dim_std=float(z.std(0).mean()), n_nan=int(np.isnan(z).sum()))


@torch.no_grad()
def embed(m, recs, lam, device):
    (a, b), (c, d) = mix(lam)
    out = {"h1": [], "h2": [], "r1": [], "r2": []}
    for key, e, w, hk, hn in (("M1_path", "enc_m1", (a, b), "proj_r1", "1"), ("M2_path", "enc_m2", (c, d), "proj_r2", "2")):
        for x in DataLoader(Imgs(DATA, recs, key), batch_size=250, num_workers=8):
            h = head(m[e], trunk(m[e], x.to(device)), *w)
            out["h" + hn].append(h.cpu()); out["r" + hn].append(m[hk](h).cpu())
    return {k: torch.nn.functional.normalize(torch.cat(v), dim=-1).numpy() for k, v in out.items()}


def evaluate(m, sets, lams, device):
    res = {}
    for lname, lam in lams.items():
        for sname, recs in sets.items():
            Z = embed(m, recs, lam, device)
            R = np.array([r["R"] for r in recs])
            for rep in ("h", "r"):
                z1, z2 = Z[rep + "1"], Z[rep + "2"]
                res[f"{lname}|{sname}|{rep}"] = dict(m1_to_m2=retrieve(z1, z2, R), m2_to_m1=retrieve(z2, z1, R),
                                                     repaired_control=retrieve(z1, z2, R, np.random.default_rng(0), repair=True),
                                                     stats_m1=stats(z1), stats_m2=stats(z2))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="*", default=[]); ap.add_argument("--which", default="cwes")
    ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda"); ap.add_argument("--controls-only", action="store_true")
    ap.add_argument("--n-sub", type=int, default=None, help="smoke test: first N records of each set")
    a = ap.parse_args()
    recs = json.load(open(os.path.join(DATA, "metadata.json")))
    sets = {"orig_train": recs[:2400], "heldout": json.load(open(os.path.join(DATA, "metadata_heldout.json")))}
    if a.n_sub:
        sets = {k: v[:a.n_sub] for k, v in sets.items()}
    out = json.load(open(a.out)) if os.path.exists(a.out) else {}
    rng = np.random.default_rng(0)
    # label-only controls
    for sname, rr in sets.items():
        R = np.array([r["R"] for r in rr]); oh = np.eye(15)[R]
        out[f"control_onehot_shape|{sname}"] = retrieve(oh, oh, R)
        z = rng.normal(size=(len(R), 64)); z /= np.linalg.norm(z, axis=1, keepdims=True)
        out[f"control_shuffled_pairs|{sname}"] = retrieve(z, z[rng.permutation(len(R))], R)
    json.dump(out, open(a.out, "w"), indent=1)
    if a.controls_only:
        print(json.dumps({k: v for k, v in out.items() if k.startswith("control")}, indent=1)); return
    # random-initialised encoder (same build as the conditional reference)
    if "random_init" not in out:
        torch.manual_seed(0)
        m = build("cond", a.device, placement="all", seed=0)
        for v in m.values():
            v.eval()
        out["random_init"] = evaluate(m, sets, {"R": PREFS["R"]}, a.device)
        json.dump(out, open(a.out, "w"), indent=1)
    for ck in a.ckpts:
        m, cfg = load(ck, a.which, a.device)
        if cfg["name"] in out:
            continue
        for v in m.values():
            v.eval()
        lams = {"R": PREFS["R"]}
        if cfg["arm"] == "fixed":
            lams = {"train": tuple(cfg["train_lam"]), "R_ood": PREFS["R"]}
        elif cfg["arm"] == "off":
            lams = {"none": PREFS["C"]}
        out[cfg["name"]] = evaluate(m, sets, lams, a.device)
        out[cfg["name"]]["_meta"] = dict(arm=cfg["arm"], train_lam=cfg.get("train_lam"))
        json.dump(out, open(a.out, "w"), indent=1)
        k = next(x for x in out[cfg["name"]] if x != "_meta" and x.endswith("heldout|r"))
        v = out[cfg["name"]][k]["m1_to_m2"]
        print(cfg["name"], k, f"strict {v['top1_strict']:.3f} fair {v['top1_fair']:.3f} ties {v['tie_fraction']:.3f}", flush=True)


if __name__ == "__main__":
    main()

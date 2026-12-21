"""Experiment 42 stage B1 (sections 5-7) on ONE frozen Trifeature checkpoint: critic reliability and preference pooling.

Frozen representations (dropout-free model, eval mode) of R_TRAIN training images (one augmented view, the critic's view a) and
R_HELD held-out images, at the 15 PaLoRA grid preferences: u_k, r_k (k = 1, 2). The CLUB pair is (u_k, r_k) as in STEER V2.0.

Critics (STEER's class and optimiser: Adam 3e-4, the run's own critic as initialisation where stated), each trained on frozen
TRAIN rows for --steps updates with batches of B = 128 per preference, then evaluated on HELD-OUT rows:
  online      the critic saved in the checkpoint, as used in training (no update)
  continued   online critic, further optimised with the training strategy P0
  P0          pooled: one critic, rows of all 15 preferences pooled (N = 15 B), negatives across preferences   (= STEER V2.0)
  P0m         pooled rows, but random groups of B rows (mixed preferences): B negatives per anchor (negative-count control)
  P1          one critic, positives / negatives within each preference (N = B per preference), losses averaged
  P2          preference-conditioned critic: y = [r_k, lambda]; within-preference negatives
  P3          four critics, one per R / U1 / U2 / centroid (trained and evaluated only at its own preference)
  P4          one critic trained at the centroid only, evaluated at every preference
Metrics per critic (held-out, per preference then averaged; identical evaluation pairs and B negatives for every critic):
  InfoNCE learning loss and its floor -log B, paired-vs-shuffled ROC-AUC, CLUB estimate, positive / negative score means and SDs,
  'preference false negatives': score of (u_i(lambda), r_i(lambda')) for the SAME sample at another preference vs random negatives
  (> 0 means the critic treats a cross-preference copy of the same sample as dependent), the gradient d CLUB / d u on held-out rows:
  cosine with the gradient of a REFERENCE critic (P1 trained 4x longer) and norm ratio, and seconds per critic step.
    python3 steer_v2/exp42_factorcl/critic42.py --run exp27_cond_d9600unifullexcl_s42 --which final --out <dir>
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference"), os.path.join(HERE, "..", "exp07_final_benchmark"), os.path.join(HERE, "..", "exp40_fast_club"),
                os.path.join(HERE, "..", "exp11_adapter_placement")]
from common import load, trunk, head, mix, DATA, schedule_prefs   # noqa: E402
from probe_encoders import Imgs, N_TRAIN                          # noqa: E402
from lib.paths import PHASES                                      # noqa: E402
from pareto_ssl.factorcl import CLUBInfoNCECritic                 # noqa: E402
import fast40 as F40                                              # noqa: E402

GRID = [(i / 4, j / 4, (4 - i - j) / 4) for i in range(5) for j in range(5 - i)]
NAMED = {"R": (1.0, 0.0, 0.0), "U1": (0.0, 1.0, 0.0), "U2": (0.0, 0.0, 1.0), "C": (1 / 3, 1 / 3, 1 / 3)}


@torch.no_grad()
def reps(m, X, prefs, dev, bs=500):
    """-> dict k -> (u [P, N, d], r [P, N, d])."""
    out = {1: ([], []), 2: ([], [])}
    for lam in prefs:
        (a, b), (c, d) = mix(lam)
        U = {1: [], 2: []}; Rr = {1: [], 2: []}
        for i in range(0, len(X[0]), bs):
            h1 = head(m["enc_m1"], trunk(m["enc_m1"], X[0][i:i + bs].to(dev)), a, b); h2 = head(m["enc_m2"], trunk(m["enc_m2"], X[1][i:i + bs].to(dev)), c, d)
            U[1].append(m["proj_u1"](h1)); Rr[1].append(m["proj_r1"](h1)); U[2].append(m["proj_u2"](h2)); Rr[2].append(m["proj_r2"](h2))
        for k in (1, 2):
            out[k][0].append(torch.cat(U[k])); out[k][1].append(torch.cat(Rr[k]))
    return {k: (torch.stack(v[0]), torch.stack(v[1])) for k, v in out.items()}


def scores(c, x, y):
    return F40.club_grid(c, x, y)                                 # T[i, j] = f([y_i, x_j])


def lam_feat(P, B, prefs, dev, idx=None):
    L = torch.tensor(prefs, dtype=torch.float32, device=dev)
    return L.repeat_interleave(B, 0) if idx is None else L[idx].repeat_interleave(B, 0)


def train(c, U, R, prefs, strat, steps, B, dev, gen, cond=False, only=None):
    """train critic c on frozen TRAIN tensors U, R [P, N, d] with strategy strat; returns seconds per step."""
    o = torch.optim.Adam(c.parameters(), lr=3e-4)
    P, N = U.shape[0], U.shape[1]
    t0 = time.perf_counter()
    for s in range(steps):
        idx = torch.randint(0, N, (B,), generator=gen).to(dev)
        o.zero_grad()
        if strat == "P0":                                         # pooled: all preferences in one InfoNCE over 15 B rows
            x, y = U[:, idx].reshape(-1, U.shape[-1]), R[:, idx].reshape(-1, R.shape[-1])
            F40.club_learning_backward(c, x, y, True, 256)
        elif strat == "P0m":                                      # pooled rows, random groups of B (mixed preferences)
            x, y = U[:, idx].reshape(-1, U.shape[-1]), R[:, idx].reshape(-1, R.shape[-1])
            perm = torch.randperm(x.shape[0], generator=gen).to(dev)
            for g in range(P):
                sl = perm[g * B:(g + 1) * B]; (F40.club_learning_loss(c, x[sl], y[sl], True) / P).backward()
        else:                                                     # within-preference: P1 / P2 (cond) / P3 & P4 (only = subset)
            ps = range(P) if only is None else only
            for p in ps:
                y = R[p, idx]
                if cond:
                    y = torch.cat([y, torch.tensor(prefs[p], device=dev).expand(B, 3)], 1)
                (F40.club_learning_loss(c, U[p, idx], y, True) / len(ps)).backward()
        o.step()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / max(steps, 1)


@torch.no_grad()
def evaluate(c, U, R, prefs, B, dev, gen, cond=False, only=None):
    """held-out: per preference, 4 random groups of B: InfoNCE loss, AUC, CLUB, score stats, preference false negatives."""
    from sklearn.metrics import roc_auc_score
    P, N = U.shape[0], U.shape[1]
    res = {}
    for p in (range(P) if only is None else only):
        acc = {k: [] for k in ("infonce", "auc", "club", "pos", "neg", "pfn_minus_neg")}
        for g in range(4):
            idx = torch.randint(0, N, (B,), generator=gen).to(dev)
            x, y = U[p, idx], R[p, idx]
            if cond:
                y = torch.cat([y, torch.tensor(prefs[p], device=dev).expand(B, 3)], 1)
            T = scores(c, x, y)
            pos, neg = T.diagonal(), T[~torch.eye(B, dtype=torch.bool, device=dev)]
            acc["infonce"].append(float(-(pos.mean() - (T.logsumexp(1).mean() - np.log(B)))))
            acc["club"].append(float(pos.mean() - T.mean())); acc["pos"].append(float(pos.mean())); acc["neg"].append(float(neg.mean()))
            yl = np.r_[np.ones(B), np.zeros(min(len(neg), 20 * B))]; sc = np.r_[pos.cpu().numpy(), neg[torch.randperm(len(neg), generator=gen)[:20 * B]].cpu().numpy()]
            acc["auc"].append(float(roc_auc_score(yl, sc)))
            if P < 2:                                             # pinned (one-preference) model: no cross-preference copy exists
                acc["pfn_minus_neg"].append(float("nan")); continue
            q = (p + 1 + int(torch.randint(0, P - 1, (1,), generator=gen))) % P              # another preference, same samples
            yq = R[q, idx]
            if cond:
                yq = torch.cat([yq, torch.tensor(prefs[p], device=dev).expand(B, 3)], 1)
            fn = scores(c, x, yq).diagonal()                      # u_i(lambda_p) with r_i(lambda_q): same sample, other preference
            acc["pfn_minus_neg"].append(float(fn.mean() - neg.mean()))
        res[p] = {k: float(np.mean(v)) for k, v in acc.items()}
    keys = next(iter(res.values())).keys()
    return {k: float(np.mean([r[k] for r in res.values()])) for k in keys} | {"per_pref": res, "infonce_floor": float(-np.log(B))}


def club_grad_u(c, U, R, prefs, B, dev, idx, cond=False, only=None):
    """d CLUB / d u on fixed held-out rows, per preference (concatenated)."""
    gs = []
    for p in (range(U.shape[0]) if only is None else only):
        x = U[p, idx].clone().requires_grad_(); y = R[p, idx]
        if cond:
            y = torch.cat([y, torch.tensor(prefs[p], device=dev).expand(B, 3)], 1)
        g, = torch.autograd.grad(F40.club_estimate(c, x, y, True), x); gs.append(g.flatten())
    return torch.cat(gs)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--which", default="final")
    ap.add_argument("--out", required=True); ap.add_argument("--steps", type=int, default=600); ap.add_argument("--n-train", type=int, default=2400)
    ap.add_argument("--n-held", type=int, default=1000); ap.add_argument("--device", default="cuda"); ap.add_argument("--small", action="store_true")
    a = ap.parse_args(); dev = a.device; B = 128
    if a.small:
        a.steps, a.n_train, a.n_held = 20, 512, 512
    ck = os.path.join(str(PHASES["exp29"].parent / "checkpoints"), a.run)
    m, cfg = load(ck, a.which, dev)
    for v in m.values():
        v.eval()
    recs = json.load(open(os.path.join(DATA, "metadata.json"))); held = json.load(open(os.path.join(DATA, "metadata_heldout.json")))
    X = {s: tuple(torch.cat(list(torch.utils.data.DataLoader(Imgs(DATA, rr, key), batch_size=250, num_workers=8))) for key in ("M1_path", "M2_path"))
         for s, rr in (("train", recs[:a.n_train]), ("held", held[:a.n_held]))}
    cond_model = cfg.get("arm") == "cond"
    prefs = [tuple(p) for p in schedule_prefs("palora", GRID, 999, 1000)] if cond_model else [tuple(cfg.get("train_lam") or NAMED["C"])] * 1
    Rtr, Rho = reps(m, X["train"], prefs, dev), reps(m, X["held"], prefs, dev)
    gen = torch.Generator().manual_seed(0)
    named_idx = [min(range(len(prefs)), key=lambda i: sum((x - y) ** 2 for x, y in zip(prefs[i], v))) for v in NAMED.values()] if cond_model else [0]
    out = dict(run=a.run, which=a.which, prefs=[list(p) for p in prefs], cond=cond_model, steps=a.steps, B=B, modalities={})
    for k in (1, 2):
        U, Rr = Rtr[k]; Uh, Rh = Rho[k]
        d = U.shape[-1]; mk = {}
        hidx = torch.randint(0, Uh.shape[1], (B,), generator=torch.Generator().manual_seed(5)).to(dev)
        ref = CLUBInfoNCECritic(d, d, 512, 1, "relu").to(dev); torch.manual_seed(11)
        train(ref, U, Rr, prefs, "P1", 4 * a.steps, B, dev, gen)                 # reference: within-preference, 4x longer
        g_ref = club_grad_u(ref, Uh, Rh, prefs, B, dev, hidx)
        mk["reference_P1_long"] = evaluate(ref, Uh, Rh, prefs, B, dev, gen)
        if f"club_{k}" in m:
            on = m[f"club_{k}"]
            if on._f[0].in_features == 2 * d:                     # own-target critic (exp42 other_h checkpoints are skipped here)
                mk["online"] = evaluate(on, Uh, Rh, prefs, B, dev, gen)
                g = club_grad_u(on, Uh, Rh, prefs, B, dev, hidx); mk["online"]["grad_cos_ref"] = float(F.cosine_similarity(g, g_ref, 0)); mk["online"]["grad_norm_ratio"] = float(g.norm() / g_ref.norm())
                cont = copy.deepcopy(on); mk["continued_P0"] = {"sec_per_step": train(cont, U, Rr, prefs, "P0", a.steps, B, dev, gen)}
                mk["continued_P0"] |= evaluate(cont, Uh, Rh, prefs, B, dev, gen)
                g = club_grad_u(cont, Uh, Rh, prefs, B, dev, hidx); mk["continued_P0"]["grad_cos_ref"] = float(F.cosine_similarity(g, g_ref, 0)); mk["continued_P0"]["grad_cos_online"] = float(F.cosine_similarity(g, club_grad_u(on, Uh, Rh, prefs, B, dev, hidx), 0))
        strategies = {"P0": dict(strat="P0"), "P0m": dict(strat="P0m"), "P1": dict(strat="P1"), "P2": dict(strat="P2", cond=True), "P4": dict(strat="P4", only=[named_idx[-1]])}
        for nm, sp in strategies.items():
            torch.manual_seed(100 + k)
            c = CLUBInfoNCECritic(d, d + (3 if sp.get("cond") else 0), 512, 1, "relu").to(dev)
            sec = train(c, U, Rr, prefs, "P1" if sp["strat"] in ("P2", "P4") else sp["strat"], a.steps, B, dev, gen, cond=sp.get("cond", False), only=sp.get("only"))
            ev = evaluate(c, Uh, Rh, prefs, B, dev, gen, cond=sp.get("cond", False))          # P4 evaluated at every preference
            g = club_grad_u(c, Uh, Rh, prefs, B, dev, hidx, cond=sp.get("cond", False))
            mk[nm] = dict(sec_per_step=sec, grad_cos_ref=float(F.cosine_similarity(g, g_ref, 0)), grad_norm_ratio=float(g.norm() / g_ref.norm())) | ev
        if cond_model:                                            # P3: one critic per named preference, own preference only
            p3 = {}
            for nm, pi in zip(NAMED, named_idx):
                torch.manual_seed(200 + k); c = CLUBInfoNCECritic(d, d, 512, 1, "relu").to(dev)
                sec = train(c, U, Rr, prefs, "P1", a.steps, B, dev, gen, only=[pi]); ev = evaluate(c, Uh, Rh, prefs, B, dev, gen, only=[pi])
                p3[nm] = dict(sec_per_step=sec) | {kk: vv for kk, vv in ev.items() if kk != "per_pref"}
            mk["P3"] = p3
        out["modalities"][k] = mk
        print(f"  {a.run} m{k}: " + " | ".join(f"{nm} auc {mk[nm]['auc']:.3f} cos {mk[nm].get('grad_cos_ref', float('nan')):.2f} pfn {mk[nm]['pfn_minus_neg']:+.2f} t {mk[nm].get('sec_per_step', 0) * 1e3:.0f}ms"
                                         for nm in ("online", "P0", "P0m", "P1", "P2", "P4") if nm in mk), flush=True)
    os.makedirs(a.out, exist_ok=True); fp = os.path.join(a.out, f"critic42_{a.run}__{a.which}.json")
    json.dump(out, open(fp, "w")); print("->", fp)


if __name__ == "__main__":
    main()

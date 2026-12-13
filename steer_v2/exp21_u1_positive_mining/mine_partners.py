"""Exp21 Part A: can deformation similarity be estimated WITHOUT labels well enough to mine cross-shape U1 positives?

No training. Training split of the deformation benchmark (2,400 M1 images). Generator labels (R, U1) are used ONLY to
score the selections. Everything a selector uses is label-free:
  shape clusters   KMeans (k = 15) on the frozen CLIP shape embeddings of Exp13 (assets/clip_m1_train_s42.npy)
  candidates       a partner must be a DIFFERENT shape: CLIP cosine < 0.5 (as Exp18)
  contour          largest dark component of the image (threshold 128), its outer polar radius r(theta) about the
                   centroid at 360 angles, divided by sqrt(silhouette area) (the generator normalises area)
  template         per shape cluster, the MEDIAN of the members' r(theta) after cyclic alignment (+-25 deg) to the
                   cluster median (2 iterations); a deformation is local, so the median over many deformed copies
                   approximates the undeformed template
Descriptors (each z-scored per dimension, compared by cosine):
  curvature_hist   histogram (24 bins) + moments of signed curvature along the arc-length-resampled contour (shape-agnostic)
  polar_fourier    |FFT| of r(theta), harmonics 1-40 (shape-agnostic, rotation-invariant)
  residual_fourier |FFT| of the residual d = r_aligned - template, harmonics 1-40 (shape-normalised, position-invariant)
  residual_profile residual_fourier + sorted residual quantiles (37) + counts of residual peaks / troughs above 0.02 and
                   0.05 + positive / negative residual area (shape-normalised, position-invariant)
  random_alexnet   randomly initialised AlexNetEncoder(512) output h (seed 42)
  exp08_h          the Exp08 fixed-U1 SSL encoder output h at lambda = U1 (label-free training, best checkpoint, seed 42)
  exp08_u1         its u1 projection head (the space the Exp18 mechanism selects in, but fully trained: generous)
Selection: for every anchor, the most similar candidate (different shape) in (a) a random batch of 128 (the training
setting; 20 batch draws) and (b) the full 2,400. Reported: precision (partner has the same U1), the share of partners
that truly differ in R (shape filter check), precision when keeping only the most confident anchors (coverage 100 / 50 /
25 / 10 %, confidence = best similarity minus second best), mutual-nearest-neighbour precision and coverage, and
per-class precision. References: random candidate (about 10 %), the Exp18 online log (15-23 %), the Exp19 oracle (100 %).

    python3 steer_v2/exp21_u1_positive_mining/mine_partners.py
"""
import json
import os
import sys

import cv2
import numpy as np
import torch
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference"), os.path.join(HERE, "..", "exp07_final_benchmark")]
from common import DATA, PREFS, load, trunk, head, mix    # noqa: E402
from probe_encoders import Imgs                           # noqa: E402
from pareto_ssl.networks import AlexNetEncoder            # noqa: E402
from pareto_ssl.datasets import N_TRAIN                   # noqa: E402
from lib.paths import PHASES, out_dir                     # noqa: E402

NAMES = ["narrow bulge", "narrow dent", "two bulges", "two dents", "bulge + dent", "local ripple", "skewed bulge",
         "flat truncation", "3-4 lobes", "fine ripple"]
NA = 360


def contour_of(img):
    m = (np.asarray(img.convert("L")) < 128).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(m)
    m = (lab == 1 + np.argmax(st[1:, cv2.CC_STAT_AREA])).astype(np.uint8)
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(cs, key=len)[:, 0, :].astype(np.float64)
    return c, m


def polar(c, m):
    yx = np.argwhere(m); cy, cx = yx.mean(0)
    v = c - np.array([cx, cy]); ang = (np.degrees(np.arctan2(-v[:, 1], v[:, 0])) + 360) % 360
    rad = np.hypot(v[:, 0], v[:, 1])
    r = np.full(NA, np.nan); b = (ang * NA / 360).astype(int) % NA
    for i in range(NA):
        s = rad[b == i]
        if len(s):
            r[i] = s.max()
    ok = ~np.isnan(r); idx = np.arange(NA)
    r = np.interp(idx, idx[ok], r[ok], period=NA)
    return r / np.sqrt(m.sum())


def curvature(c, n=256):
    d = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(np.vstack([c, c[:1]]), axis=0).T))])
    s = np.linspace(0, d[-1], n, endpoint=False)
    cc = np.vstack([c, c[:1]])
    x, y = np.interp(s, d, cc[:, 0]), np.interp(s, d, cc[:, 1])
    k = 5
    x = np.convolve(np.r_[x[-k:], x, x[:k]], np.ones(k) / k, "same")[k:-k]; y = np.convolve(np.r_[y[-k:], y, y[:k]], np.ones(k) / k, "same")[k:-k]
    dx, dy = np.gradient(x), np.gradient(y); ddx, ddy = np.gradient(dx), np.gradient(dy)
    kap = (dx * ddy - dy * ddx) / np.power(dx * dx + dy * dy, 1.5).clip(1e-6)
    return kap * d[-1] / (2 * np.pi)                   # scale-free curvature


def align(r, ref, max_shift=25):
    sh = range(-max_shift, max_shift + 1)
    best = max(sh, key=lambda s: np.dot(np.roll(r, s) - r.mean(), ref - ref.mean()))
    return np.roll(r, best)


def peaks(d, thr):
    p = ((d > np.roll(d, 1)) & (d >= np.roll(d, -1)) & (d > thr)).sum()
    t = ((d < np.roll(d, 1)) & (d <= np.roll(d, -1)) & (d < -thr)).sum()
    return p, t


def zcos(F):
    F = (F - F.mean(0)) / (F.std(0) + 1e-8)
    F = F / np.linalg.norm(F, axis=1, keepdims=True)
    return F @ F.T


@torch.no_grad()
def enc_feats(recs, device, which):
    dl = torch.utils.data.DataLoader(Imgs(DATA, recs, "M1_path"), batch_size=250, num_workers=8)
    if which == "random_alexnet":
        torch.manual_seed(42); enc = AlexNetEncoder(512).to(device).eval()
        return np.concatenate([enc(x.to(device)).cpu().numpy() for x in dl])
    m, cfg = load(EXP08, "best", device)
    for v in m.values():
        v.eval()
    (a, b), _ = mix(PREFS["U1"])
    out = []
    for x in dl:
        h = head(m["enc_m1"], trunk(m["enc_m1"], x.to(device)), a, b)
        out.append((h if which == "exp08_h" else m["proj_u1"](h)).cpu().numpy())
    return np.concatenate(out)


def select(S, cand, idx_pool):
    """nearest candidate within the pool for every anchor in the pool; returns partner, confidence (best - second)."""
    sub = S[np.ix_(idx_pool, idx_pool)].copy()
    sub[~cand[np.ix_(idx_pool, idx_pool)]] = -np.inf
    o = np.argsort(-sub, 1)
    best = sub[np.arange(len(idx_pool)), o[:, 0]]; second = sub[np.arange(len(idx_pool)), o[:, 1]]
    ok = np.isfinite(best)
    return idx_pool[o[:, 0]], np.where(np.isfinite(second), best - second, 0.0), ok


ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
EXP08 = os.path.join(ROOT, "icml_outputs", "jeanzay", "checkpoints", "exp08_fixed_U1_s42")


def main():
    out = out_dir("exp21", "positive_mining")
    recs = json.load(open(os.path.join(DATA, "metadata.json")))[:N_TRAIN]
    R = np.array([r["R"] for r in recs]); U = np.array([r["U1"] for r in recs])
    E = np.load(os.path.join(HERE, "..", "exp13_u1_hard_negatives", "assets", "clip_m1_train_s42.npy")).astype(np.float64)
    E /= np.linalg.norm(E, axis=1, keepdims=True)
    cand = (E @ E.T) < 0.5
    np.fill_diagonal(cand, False)
    cl = KMeans(15, n_init=20, random_state=0).fit_predict(E)
    # contours
    rs, curv = [], []
    for r in recs:
        c, m = contour_of(Image.open(os.path.join(DATA, r["M1_path"])))
        rs.append(polar(c, m)); curv.append(curvature(c))
    rs = np.array(rs)
    ra = rs.copy(); tmpl = {}
    for k in range(15):
        ii = np.flatnonzero(cl == k)
        ref = np.median(rs[ii], 0)
        for _ in range(2):
            for i in ii:
                ra[i] = align(rs[i], ref)
            ref = np.median(ra[ii], 0)
        tmpl[k] = ref
    res = np.array([ra[i] - tmpl[cl[i]] for i in range(len(recs))])
    F = {}
    F["curvature_hist"] = np.array([np.r_[np.histogram(np.clip(k, -8, 8), 24, (-8, 8))[0] / len(k), k.mean(), k.std(), (k < 0).mean(), np.abs(np.diff(np.sign(k))).sum() / 2]
                                    for k in curv])
    F["polar_fourier"] = np.abs(np.fft.rfft(rs, axis=1))[:, 1:41]
    F["residual_fourier"] = np.abs(np.fft.rfft(res, axis=1))[:, 1:41]
    prof = []
    for d in res:
        p2, t2 = peaks(d, 0.02); p5, t5 = peaks(d, 0.05)
        prof.append(np.r_[np.quantile(d, np.linspace(0, 1, 37)), p2, t2, p5, t5, d.clip(0).sum() / NA, (-d).clip(0).sum() / NA])
    F["residual_profile"] = np.concatenate([F["residual_fourier"], np.array(prof)], 1)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    for w in ("random_alexnet", "exp08_h", "exp08_u1"):
        F[w] = enc_feats(recs, dev, w)
    rng = np.random.default_rng(0)
    res_j = {"clusters_ARI_vs_R": float(adjusted_rand_score(R, cl)), "candidate_filter_true_different_R": float((R[:, None] != R[None])[cand].mean()),
             "candidates_per_anchor_full": float(cand.sum(1).mean()), "random_candidate_precision": float((U[:, None] == U[None])[cand].mean()),
             "descriptors": {}}
    L = ["# EXP21 Part A — label-free mining of cross-shape U1 positives (training split, 2,400 images; labels used only to score)", "",
         f"Shape clusters (KMeans 15 on CLIP): ARI vs true shape {res_j['clusters_ARI_vs_R']:.3f}. Candidate filter (CLIP cosine < 0.5): "
         f"{res_j['candidate_filter_true_different_R'] * 100:.1f} % of candidates truly differ in shape; {res_j['candidates_per_anchor_full']:.0f} candidates per anchor "
         f"in the full set. Random candidate = same U1 in {res_j['random_candidate_precision'] * 100:.1f} %.", "",
         "Precision = the selected partner has the same deformation class (chance about 10 %). Batch = random pools of 128 (the training "
         "setting, 20 draws); full = all 2,400. Confidence = best minus second-best similarity; coverage = share of anchors kept.", "",
         "| selector | batch precision | full precision | full: different R | full precision at coverage 50 / 25 / 10 % | mutual-NN precision (coverage) |",
         "|---|---|---|---|---|---|",
         f"| random candidate | {res_j['random_candidate_precision'] * 100:.1f} | {res_j['random_candidate_precision'] * 100:.1f} | – | – | – |",
         "| Exp18 online (logged, u1 during training) | 15–23 | – | – | – | – |"]
    per_class = {}
    for name, X in F.items():
        S = zcos(X.astype(np.float64)) if name not in ("random_alexnet", "exp08_h", "exp08_u1") else (lambda Z: Z @ Z.T)(X / np.linalg.norm(X, axis=1, keepdims=True))
        bp = []
        for _ in range(20):
            pool = rng.choice(len(recs), 128, replace=False)
            p, _, ok = select(S, cand, pool)
            bp.append((U[p] == U[pool])[ok].mean())
        allp = np.arange(len(recs))
        p, conf, ok = select(S, cand, allp)
        hit = (U[p] == U)
        cov = {}
        for q in (50, 25, 10):
            keep = ok & (conf >= np.percentile(conf[ok], 100 - q))
            cov[q] = hit[keep].mean()
        mutual = ok & (p[p] == allp)
        per_class[name] = [hit[ok & (U == c)].mean() * 100 for c in range(10)]
        d = dict(batch=float(np.mean(bp)), full=float(hit[ok].mean()), diffR=float((R[p] != R)[ok].mean()),
                 cov={str(k): float(v) for k, v in cov.items()}, mutual=float(hit[mutual].mean()) if mutual.any() else None,
                 mutual_cov=float(mutual.mean()), per_class=per_class[name])
        res_j["descriptors"][name] = d
        mstr = "–" if d["mutual"] is None else f"{d['mutual'] * 100:.1f}"
        L.append(f"| {name} | {d['batch'] * 100:.1f} | {d['full'] * 100:.1f} | {d['diffR'] * 100:.1f} | "
                 f"{cov[50] * 100:.1f} / {cov[25] * 100:.1f} / {cov[10] * 100:.1f} | "
                 f"{mstr} ({d['mutual_cov'] * 100:.0f} %) |")
        print(name, {k: (round(v * 100, 1) if isinstance(v, float) else v) for k, v in d.items() if k != "per_class"}, flush=True)
    L += ["| Exp19 oracle (labels) | 100 | 100 | 100 | – | – |", "",
          "## Per-class precision (full set, anchor class; %)", "", "| selector | " + " | ".join(NAMES) + " |", "|---|" + "---|" * 10]
    for name, v in per_class.items():
        L.append(f"| {name} | " + " | ".join(f"{x:.0f}" for x in v) + " |")
    open(out / "EXP21_partA_label_free_positive_mining_precision.md", "w").write("\n".join(L) + "\n")
    json.dump(res_j, open(out / "partA.json", "w"), indent=1)
    np.savez_compressed(out / "templates_and_residuals.npz", clusters=cl, templates=np.array([tmpl[k] for k in range(15)]), residuals=res, polar=rs)
    print("\n".join(L)); print("->", out)


if __name__ == "__main__":
    main()

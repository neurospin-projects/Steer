"""Exp22: label-free residual-profile partner mining (the Exp21 descriptor as a reusable module), the cluster-number
sensitivity audit, and the per-seed training assets.

Leakage rules: everything is fitted on the 2,400 TRAINING M1 images only (metadata.json[:N_TRAIN]); validation, test,
held-out and sealed images are never read. Inputs a selector may use: the image pixels and the frozen CLIP shape embedding
of the same seed (Exp13 assets: encoder of the Exp07 cross-modal CLIP model trained on M1/M2 pairs, no labels, training
images only). Generator labels R / U1 are read ONLY to score precision.

Descriptor (domain knowledge, documented): U1 is a contour deformation of a shape template. The outer polar radius
r(theta) (360 angles, /sqrt(area)) of each silhouette is aligned (cyclic shift +-25 deg) to a TEMPLATE and the residual
d = r - template is summarised position-invariantly: |FFT(d)| harmonics 1-40, 37 sorted-residual quantiles, counts of
residual peaks / troughs above 0.02 and 0.05, positive / negative residual area; z-scored per dimension, cosine.
Template modes:
  kmeans:K   KMeans(K) on the CLIP embeddings, template = cluster median (2 alignment rounds)    (Exp21 used K = 15)
  local:M    NO cluster number: template of image i = median of its M nearest CLIP neighbours (aligned to i), excluding i
Partner rules (always a DIFFERENT-shape candidate: CLIP cosine < 0.5):
  batch      nearest candidate inside the training batch (computed online in train.py from the descriptor)
  full       nearest candidate in the whole training set                     (coverage 100 %)
  mutual     full-set partners that are mutual nearest neighbours            (coverage about 17 %)
  fullsub    full-set partners on a RANDOM anchor subset of the same size as `mutual` (coverage-matched control)

    python3 steer_v2/exp22_mined_positives/residual_mining.py --sensitivity     # audit (writes icml_outputs/exp22...)
    python3 steer_v2/exp22_mined_positives/residual_mining.py --assets          # per-seed assets for train.py
    python3 steer_v2/exp22_mined_positives/residual_mining.py --assets-9600     # Exp24: the 9,600 training pairs

--assets-9600 (Exp24): the same recipe on the 9,600 TRAINING pairs of Exp14 (original 2,400 + the 7,200 extra pairs, in
train.py ExpandedTrain order). The extra images are encoded with the SAME frozen Exp07 CLIP encoder (seed-matched; trained
on the original 2,400 pairs, no labels); KMeans(15) clusters, templates and full-set partners over all 9,600. No
validation / test / held-out / sealed image is read.
"""
import argparse
import json
import os
import sys

import numpy as np
from PIL import Image
from sklearn.cluster import KMeans
from sklearn.metrics import adjusted_rand_score

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference"), os.path.join(HERE, "..", "exp21_u1_positive_mining")]
from common import DATA                                        # noqa: E402
from pareto_ssl.datasets import N_TRAIN                        # noqa: E402
from mine_partners import contour_of, polar, align, peaks, NA  # noqa: E402
from lib.paths import out_dir                                  # noqa: E402

ASSETS = os.path.join(HERE, "assets")
CLIP = os.path.join(HERE, "..", "exp13_u1_hard_negatives", "assets", "clip_m1_train_s{}.npy")


def train_recs():
    recs = json.load(open(os.path.join(DATA, "metadata.json")))[:N_TRAIN]
    assert [r["id"] for r in recs] == list(range(N_TRAIN))
    return recs


def polar_all(recs, cache=os.path.join(ASSETS, "polar_train.npy")):
    if os.path.exists(cache):
        return np.load(cache)
    rs = np.array([polar(*contour_of(Image.open(os.path.join(DATA, r["M1_path"])))) for r in recs])
    os.makedirs(ASSETS, exist_ok=True); np.save(cache, rs)
    return rs


def clip_emb(seed):
    E = np.load(CLIP.format(seed)).astype(np.float64)
    return E / np.linalg.norm(E, axis=1, keepdims=True)


def align_many(X, ref, max_shift=25):
    """vectorised mine_partners.align: each row of X cyclically shifted (|s| <= max_shift) to maximise the centred
    correlation with ref (same argmax rule, ties -> smallest shift index as in max())."""
    Xc = X - X.mean(1, keepdims=True); rc = ref - ref.mean()
    cc = np.fft.irfft(np.fft.rfft(rc)[None] * np.conj(np.fft.rfft(Xc, axis=1)), n=X.shape[1], axis=1)   # cc[:, s] = <roll(x, s), ref>
    sh = np.arange(-max_shift, max_shift + 1)
    best = sh[np.argmax(cc[:, sh % X.shape[1]], 1)]
    idx = (np.arange(X.shape[1])[None] - best[:, None]) % X.shape[1]
    return np.take_along_axis(X, idx, 1)


def residuals(rs, E, mode):
    kind, val = mode.split(":"); val = int(val)
    ra = rs.copy(); res = np.zeros_like(rs)
    if kind == "kmeans":
        cl = KMeans(val, n_init=20, random_state=0).fit_predict(E)
        for k in range(val):
            ii = np.flatnonzero(cl == k)
            ref = np.median(rs[ii], 0)
            for _ in range(2):
                ra[ii] = align_many(rs[ii], ref)
                ref = np.median(ra[ii], 0)
            res[ii] = ra[ii] - ref
        return res, cl
    S = E @ E.T
    np.fill_diagonal(S, -np.inf)
    for i in range(len(rs)):
        nb = np.argsort(-S[i])[:val]
        ref = np.median(rs[nb], 0)
        for _ in range(2):
            ref = np.median(align_many(rs[nb], ref), 0)
        res[i] = align_many(rs[i:i + 1], ref)[0] - ref
    return res, None


def descriptor(res):
    prof = []
    for d in res:
        p2, t2 = peaks(d, 0.02); p5, t5 = peaks(d, 0.05)
        prof.append(np.r_[np.quantile(d, np.linspace(0, 1, 37)), p2, t2, p5, t5, d.clip(0).sum() / NA, (-d).clip(0).sum() / NA])
    F = np.concatenate([np.abs(np.fft.rfft(res, axis=1))[:, 1:41], np.array(prof)], 1)
    F = (F - F.mean(0)) / (F.std(0) + 1e-8)
    return (F / np.linalg.norm(F, axis=1, keepdims=True)).astype(np.float32)


def partners(D, cand):
    S = D @ D.T
    S[~cand] = -np.inf
    p = S.argmax(1)
    ok = np.isfinite(S[np.arange(len(D)), p])
    p[~ok] = -1
    mutual = np.where(ok & (p[np.where(p >= 0, p, 0)] == np.arange(len(D))), p, -1)
    return p, mutual


def batch_precision(D, cand, U, rng, n=20, B=128):
    out = []
    for _ in range(n):
        pool = rng.choice(len(D), B, replace=False)
        S = D[pool] @ D[pool].T
        S[~cand[np.ix_(pool, pool)]] = -np.inf
        p = S.argmax(1); ok = np.isfinite(S[np.arange(B), p])
        out.append((U[pool][p] == U[pool])[ok].mean())
    return float(np.mean(out))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sensitivity", action="store_true")
    ap.add_argument("--assets", action="store_true")
    ap.add_argument("--assets-9600", action="store_true", help="Exp24: full-set partners over the 9,600 training pairs")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--modes", nargs="*", default=None, help="audit only these template rules (results accumulate)")
    a = ap.parse_args()
    recs = train_recs()
    R = np.array([r["R"] for r in recs]); U = np.array([r["U1"] for r in recs])     # scoring only
    rs = polar_all(recs)
    if a.sensitivity:
        out = out_dir("exp22", "mining_audit")
        fp = out / "mining_audit.json"
        rows = json.load(open(fp)) if fp.exists() else []
        for seed in a.seeds:
            E = clip_emb(seed); cand = (E @ E.T) < 0.5; np.fill_diagonal(cand, False)
            modes = ["kmeans:15", "local:50", "local:150"] + ([f"kmeans:{k}" for k in (5, 8, 10, 12, 20, 25, 30, 50)] if seed == 42 else [])
            if a.modes:
                modes = a.modes
            for mode in modes:
                if any(r_["seed"] == seed and r_["mode"] == mode for r_ in rows):
                    continue
                res, cl = residuals(rs, E, mode)
                D = descriptor(res)
                p, mu = partners(D, cand)
                rng = np.random.default_rng(0)
                r_ = dict(seed=seed, mode=mode, ari=None if cl is None else float(adjusted_rand_score(R, cl)),
                          batch=batch_precision(D, cand, U, rng), full=float((U[p] == U)[p >= 0].mean()),
                          mutual=float((U[mu] == U)[mu >= 0].mean()), mutual_cov=float((mu >= 0).mean()),
                          diffR=float((R[p] != R)[p >= 0].mean()))
                rows.append(r_); print(r_, flush=True)
                json.dump(rows, open(fp, "w"), indent=1)
        rows.sort(key=lambda r_: (r_["mode"].split(":")[0], int(r_["mode"].split(":")[1]), r_["seed"]))
        L = ["# EXP22 mining audit — sensitivity of residual-profile partner precision to the template rule", "",
             "Training images only; labels only to score. kmeans:K = K CLIP clusters, cluster-median templates (Exp21: K = 15). "
             "local:M = no cluster number, template = median of each image's M nearest CLIP neighbours. Different-shape candidates: CLIP cosine < 0.5.", "",
             "| template rule | seed | ARI clusters vs shape | batch-128 precision | full-set precision | mutual-NN precision (coverage) | partners truly different shape |",
             "|---|---|---|---|---|---|---|"]
        for r_ in rows:
            ari_s = "–" if r_["ari"] is None else f"{r_['ari']:.2f}"
            L.append(f"| {r_['mode']} | {r_['seed']} | {ari_s} | {r_['batch'] * 100:.1f} | "
                     f"{r_['full'] * 100:.1f} | {r_['mutual'] * 100:.1f} ({r_['mutual_cov'] * 100:.0f} %) | {r_['diffR'] * 100:.1f} |")
        open(out / "EXP22_mining_audit_template_rule_sensitivity.md", "w").write("\n".join(L) + "\n")
        print("\n".join(L))
    if a.assets_9600:
        assets_9600()
    if a.assets:
        os.makedirs(ASSETS, exist_ok=True)
        man = {}
        for seed in (42, 43, 44):
            E = clip_emb(seed); cand = (E @ E.T) < 0.5; np.fill_diagonal(cand, False)
            res, cl = residuals(rs, E, "kmeans:15")
            D = descriptor(res)
            p, mu = partners(D, cand)
            rng = np.random.default_rng([seed, 22])
            sub = np.full(len(D), -1)
            pick = rng.choice(np.flatnonzero(p >= 0), int((mu >= 0).sum()), replace=False)
            sub[pick] = p[pick]
            fn = os.path.join(ASSETS, f"mining_s{seed}.npz")
            np.savez_compressed(fn, desc=D, full=p, mutual=mu, fullsub=sub, clusters=cl)
            man[seed] = dict(full_precision=float((U[p] == U)[p >= 0].mean()), mutual_precision=float((U[mu] == U)[mu >= 0].mean()),
                             mutual_coverage=float((mu >= 0).mean()), fullsub_precision=float((U[sub] == U)[sub >= 0].mean()),
                             fullsub_coverage=float((sub >= 0).mean()))
            print(seed, man[seed], flush=True)
        json.dump(man, open(os.path.join(ASSETS, "manifest.json"), "w"), indent=1)


def assets_9600():
    import torch
    sys.path.insert(0, os.path.join(HERE, "..", "exp07_final_benchmark"))
    from probe_encoders import feats
    from pareto_ssl.networks import AlexNetEncoder
    from lib.paths import PHASES
    xd = PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200"
    recs = train_recs() + [dict(r, M1_path=str(xd / r["M1_path"]), M2_path=str(xd / r["M2_path"]))
                           for r in json.load(open(xd / "metadata_train_extra.json"))]
    assert len(recs) == 9600
    R = np.array([r["R"] for r in recs]); U = np.array([r["U1"] for r in recs])            # scoring only
    cache = os.path.join(ASSETS, "polar_train9600.npy")
    if os.path.exists(cache):
        rs = np.load(cache)
    else:
        rs = np.concatenate([polar_all(recs[:N_TRAIN]),
                             np.array([polar(*contour_of(Image.open(os.path.join(DATA, r["M1_path"])))) for r in recs[N_TRAIN:]])])
        np.save(cache, rs)
    man = {}
    root = os.path.abspath(os.path.join(HERE, "..", ".."))
    for seed in (42, 43, 44):
        enc = AlexNetEncoder(512)
        ck = os.path.join(root, "icml_outputs", "checkpoints", f"exp07_clip_s{seed}", "enc_m1.pth")
        enc.load_state_dict(torch.load(ck, map_location="cpu", weights_only=True))
        E = feats(enc.to("cuda" if torch.cuda.is_available() else "cpu"), DATA, recs, "M1_path", "cuda" if torch.cuda.is_available() else "cpu")
        E = E / np.linalg.norm(E, axis=1, keepdims=True)
        e0 = clip_emb(seed)
        assert np.abs(E[:N_TRAIN] - e0).max() < 5e-3, "re-encoded originals differ from the Exp13 asset"
        cand = (E @ E.T) < 0.5; np.fill_diagonal(cand, False)
        res, cl = residuals(rs, E.astype(np.float64), "kmeans:15")
        D = descriptor(res)
        p, mu = partners(D, cand)
        np.savez_compressed(os.path.join(ASSETS, f"mining9600_s{seed}.npz"), full=p, clusters=cl)
        man[seed] = dict(n=len(p), full_precision=float((U[p] == U)[p >= 0].mean()), diffR=float((R[p] != R)[p >= 0].mean()),
                         ari=float(adjusted_rand_score(R, cl)), clip_checkpoint=os.path.relpath(ck, root))
        print(seed, man[seed], flush=True)
    json.dump(man, open(os.path.join(ASSETS, "manifest9600.json"), "w"), indent=1)


if __name__ == "__main__":
    main()

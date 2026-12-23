"""Exp47 Step B: label-free, cluster-balanced partners for BOTH unique factors on the 9,600 training pairs.
U1  Exp22 residual-profile descriptor (M1 contour residual to the cluster-median template).
U2  texture descriptor of the diagnosis (M2 interior: mask-normalised autocorrelation, LBP uniformity histogram, skewness, contrast).
Clusters: the KMeans(15) of the frozen Exp07 CLIP shape embedding (assets mining9600_s*.npz; no labels). For each anchor and each OTHER cluster,
the nearest image of that cluster; the trainer draws the partner cluster uniformly at every step, so the anchor's shape does not predict the partner's.
Labels are read only to score the assets (EXP47B_mining_audit.md).    python3 steer_v2/exp47b_bottleneck/mine47b.py
"""
import json
import multiprocessing as mp
import os
import sys

import numpy as np
from PIL import Image
from scipy.ndimage import binary_closing, binary_erosion, binary_fill_holes

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp22_mined_positives"), os.path.join(HERE, "..", "exp08_steer_preference")]
import residual_mining as M                                        # noqa: E402
from lib.paths import PHASES                                       # noqa: E402


def texture(path):
    g = np.asarray(Image.open(path).convert("L"), float)
    bg = np.median(np.r_[g[:4].ravel(), g[-4:].ravel()]); m = np.abs(g - bg) > 8
    m = binary_erosion(binary_fill_holes(binary_closing(m, iterations=2)), iterations=3)
    if m.sum() < 200:
        m = np.ones_like(m)
    v = g[m]; z = (g - v.mean()) / (v.std() + 1e-6)
    ps = lambda x: np.fft.irfft2(np.abs(np.fft.rfft2(x, (256, 256))) ** 2)      # noqa: E731
    ac = ps(np.where(m, z, 0)) / np.maximum(ps(m.astype(float)), 1)             # independent of the silhouette
    f = [ac[dy % 256, dx % 256] for dy in range(0, 13) for dx in range(-12, 13)]
    c = z[1:-1, 1:-1]; code = np.zeros_like(c, int)
    for b, (dy, dx) in enumerate(((-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1), (1, 0), (1, -1), (0, -1))):
        code |= (z[1 + dy:z.shape[0] - 1 + dy, 1 + dx:z.shape[1] - 1 + dx] >= c).astype(int) << b
    cnt = np.array([bin(k).count("1") for k in range(256)]); h = np.bincount(code[m[1:-1, 1:-1]], minlength=256); h = h / h.sum()
    return np.array(f + list(np.sqrt(np.bincount(cnt, weights=h, minlength=9))) + [((v - v.mean()) ** 3).mean() / v.std() ** 3 if v.std() > 0 else 0, np.log(v.std() + 1)])


def balanced(D, cl):
    S = D @ D.T; K = cl.max() + 1; Q, V = np.full((len(D), K), -1), np.full((len(D), K), np.nan, np.float32)
    for k in range(K):
        jj, ii = np.flatnonzero(cl == k), np.flatnonzero(cl != k); B = S[np.ix_(ii, jj)]; b = B.argmax(1)
        Q[ii, k], V[ii, k] = jj[b], B[np.arange(len(ii)), b]
    return Q, V


def mi(x, y):
    c = np.zeros((x.max() + 1, y.max() + 1)); np.add.at(c, (x, y), 1); p = c / c.sum(); n = p > 0
    return float((p[n] * np.log2(p[n] / (p.sum(1, keepdims=True) @ p.sum(0, keepdims=True))[n])).sum())


def main():
    xd = PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200"
    recs = [dict(r, p2=os.path.join(M.DATA, r["M2_path"])) for r in M.train_recs()] + [dict(r, p2=str(xd / r["M2_path"])) for r in json.load(open(xd / "metadata_train_extra.json"))]
    assert len(recs) == 9600
    with mp.Pool(24) as pool:
        F = np.array(pool.map(texture, [r["p2"] for r in recs], chunksize=50))
    F = (F - F.mean(0)) / (F.std(0) + 1e-8); D2 = (F / np.linalg.norm(F, axis=1, keepdims=True)).astype(np.float32)
    rs = np.load(os.path.join(M.ASSETS, "polar_train9600.npy")); lab = {f: np.array([r[f] for r in recs]) for f in ("R", "U1", "U2")}     # scoring only
    L = ["# EXP47B mining audit (labels only used here, for scoring)", "", "Partner cluster drawn uniformly among the 14 other clusters. Bits: H(U) = 3.32, H(R) = 3.91.", "",
         "| seed | factor | precision | I(U; U+) | I(R; R+) | same true shape | distinct partners | descriptor cosine |", "|---|---|---|---|---|---|---|---|"]
    for s in (42, 43, 44):
        cl = np.load(os.path.join(M.ASSETS, f"mining9600_s{s}.npz"))["clusters"]; res = np.zeros_like(rs)
        for k in range(cl.max() + 1):
            ii = np.flatnonzero(cl == k); ref = np.median(rs[ii], 0)
            for _ in range(2):
                ra = M.align_many(rs[ii], ref); ref = np.median(ra, 0)
            res[ii] = ra - ref
        o = dict(clusters=cl)
        for u, D in (("1", M.descriptor(res).astype(np.float32)), ("2", D2)):
            Q, V = balanced(D, cl); o["p" + u], o["s" + u] = Q.astype(np.int16), V.astype(np.float16); i, _ = np.where(Q >= 0); j = Q[Q >= 0]; U, R = lab["U" + u], lab["R"]
            L.append(f"| {s} | U{u} | {(U[i] == U[j]).mean():.3f} | {mi(U[i], U[j]):.2f} | {mi(R[i], R[j]):.2f} | {(R[i] == R[j]).mean():.3f} | {len(np.unique(j))} | {np.nanmean(V):.3f} |")
        np.savez_compressed(os.path.join(HERE, "assets", f"balanced9600_s{s}.npz"), **o)
    open(os.path.join(HERE, "EXP47B_mining_audit.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()

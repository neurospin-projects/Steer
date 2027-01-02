"""Exp94, TriFeature on both test sets (3,000 held-out images, 200 test images), all labels: representation of each method chosen on the selection score, then read on the two sets. Shape in the unique heads u1, u2 and in the encoders of STEER and P as well.   python3 tri200_94.py"""
import csv, os, sys      # noqa: E401

import numpy as np

a = sys.argv; sys.argv = ["x", "none"]; import cons94 as X      # noqa: E402,E702
K, C = X.K, X.C; out = []


def row(m, reps, cen=True):
    q = {r: (K.L("tri", m, r, "all"), K.L("tri", m, r, "all", "test200")) for r in reps}; q = {r: v for r, v in q.items() if v[0] is not None}
    if not q: return      # noqa: E701
    i = lambda v: v[:, K.CEN if v.shape[1] > 1 else 0]; r = max(q, key=lambda r: np.nanmean(i(q[r][0][0]))); h, t = i(q[r][0][1]), i(q[r][1][1]); out.append((m, r, len(h), *h.mean(0).round(1), *(h.std(0, ddof=1).round(1) if len(h) > 1 else [""] * 3), *t.mean(0).round(1))); print(f"{m:12s} {r:6s} seeds {len(h)}  held-out {h.mean(0).round(1)}  test200 {t.mean(0).round(1)}")      # noqa: E731


for m in ("CLIP", "CrossSelf", "GMC", "FactorCL", "CoMM", "DeCUR", "FOCALnoTemp", "InfMasking", "SimCLR"): row(m, C.BR)      # noqa: E701
for m in ("P", "A1", "54E"):
    for r in ("heads", "enc", "u1", "u2"): row(m, (r,))      # noqa: E701
with open(os.path.join(X.H, "tables", "tri_both_tests.csv"), "w") as f: csv.writer(f).writerows([("method", "representation", "seeds", *[f"heldout_{t}" for t in ("shape", "deformation", "texture")], *[f"heldout_sd_{t}" for t in ("shape", "deformation", "texture")], *[f"test200_{t}" for t in ("shape", "deformation", "texture")]), *out])      # noqa: E701

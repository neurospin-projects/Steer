"""Exp76: tables of ce76.npz.   python3 ce_table76.py"""
import os, sys      # noqa: E401

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "exp69_unified_heads")); import lib69 as K      # noqa: E402,E702
O = np.load(os.path.join(H, "tables", "ce76.npz"))["O"]; T = ("shape", "deformation", "texture"); VX = (K.R, K.U1, K.U2); CS = (.01, .1, 1, 10); rows = []      # model, seed, rep, pref, task, budget, C, split, metric
for a, m in enumerate(("54E", "A1")):
    for r, rn in enumerate(("heads", "enc")):
        for b, bn in enumerate(("5 %", "10 %", "25 %", "100 %")):
            for t in range(3):
                q = O[a, :, r, :, t, b]; c = int(q[:, :, :, 0, 1].mean((0, 1)).argmin()); v, h = q[:, :, c, 0], q[:, :, c, 1]; x = VX[t]; ce, mg = h[..., 1].mean(0), h[..., 2].mean(0); bv, bh = int(v[..., 1].mean(0).argmin()), int(ce.argmin()); rk = int((ce < ce[x]).sum()) + 1; d = h[:, x, 1] - h[:, bh, 1]
                rows.append([m, rn, bn, T[t], CS[c], *[f"{ce[p]:.4f}" for p in VX + (K.CEN,)], K.nm(bv), K.nm(bh), f"{ce[bh]:.4f}", rk, f"{ce[x] - ce[bh]:+.4f} ({', '.join(f'{z:+.4f}' for z in d)})", *[f"{mg[p]:.2f}" for p in VX + (K.CEN,)], K.nm(int(mg.argmax())), int((mg > mg[x]).sum()) + 1])
hd = ["Model", "Representation", "Labels", "Task", "C", "CE R", "CE U1", "CE U2", "CE centroid", "Best CE, validation", "Best CE, held-out", "its CE", "Rank of the vertex (CE)", "Vertex minus best (seeds)", "Margin R", "Margin U1", "Margin U2", "Margin centroid", "Best margin", "Rank of the vertex (margin)"]
open(os.path.join(H, "tables", "EXP76_table_6_cross_entropy_and_margins.md"), "w").write("# Exp76: cross-entropy and margins on the 3,000 held-out images\n\nSame probe; one regularisation C for all preferences and seeds, chosen on the mean validation cross-entropy; temperature fitted on validation for each classifier. Margin = score of the true class minus the best other class, divided by the standard deviation of all scores. Below 100 %: 3 labelled subsets.\n\n" + "\n".join(["| " + " | ".join(hd) + " |", "|" + "---|" * len(hd)] + ["| " + " | ".join(map(str, z)) + " |" for z in rows]) + "\n")
for z in rows:
    if z[1] == "heads" and (z[0] == "54E" or z[3] == "shape"): print(*z)      # noqa: E701

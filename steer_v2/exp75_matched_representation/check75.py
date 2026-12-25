"""Exp75 check: E at the centroid recomputed by rep75.py against the stored Exp58/64/69 score.   python3 check75.py"""
import glob, json, os, sys      # noqa: E401

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "exp69_unified_heads")); import lib69 as K      # noqa: E402,E702
bad, n, big = 0, 0, 0.
for f in sorted(glob.glob(os.path.join(K.X, "exp75", "real", "*", "*@*.npz"))):
    if f.endswith(".tmp.npz"): continue      # noqa: E701
    fam, ds = f.split("/")[-2].split("_"); m, sd = os.path.basename(f)[:-4].split("@"); q = np.load(f, allow_pickle=True); i = [k for k, x in enumerate(json.loads(str(q["rows"]))) if x["rep"] == "check"][0]; o = K._real(f"{fam}:{ds}", m, int(sd))[0]
    for t, name in enumerate(q["tasks"]):
        c = int(np.argmax(q["valid_bal"][i, t].round(6) - 1e-6 * q["valid_ce"][i, t])); keys = [k for k in o if k[0] == ("cat" if m == "CoMM" else "enc") and k[1] == K.CEN and k[2] == 1. and k[4] == str(name)]
        if not keys: print("no stored score", fam, ds, m, sd, name); continue      # noqa: E701
        d = abs(100 * q["test_bal"][i, t, c] - o[keys[0]]["bal"][1]); big = max(big, d); n += 1; bad += d > .05
        if d > .05: print(fam, ds, m, sd, name, f"new {100 * q['test_bal'][i, t, c]:.2f} stored {o[keys[0]]['bal'][1]:.2f}")      # noqa: E701
print(n, "scores compared,", bad, f"differ by more than 0.05; largest difference {big:.3f}")

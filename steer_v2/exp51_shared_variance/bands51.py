"""Where is the information along the spectrum of a head? Input: "full" models of pca51all.py, whose coordinates are the principal components in decreasing order of variance (fitted without labels).
Three label-free bands: dominant = the components that hold 90 % of the variance, middle = from 90 to 99.5 %, discarded = what adaptive PCA removes. Linear and MLP probes of both factors in each band.
    python3 steer_v2/exp51_shared_variance/bands51.py --runs <full model> ... --out <json>"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from joblib import Parallel, delayed

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "..", "exp47b_bottleneck"), HERE]
import eval47b as W                                                # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--out", required=True); ap.add_argument("--n-jobs", type=int, default=22); a = ap.parse_args(); dev, t0 = "cuda", time.time()
recs = json.load(open(os.path.join(W.DATA, "metadata.json"))); T, V = W.N_TRAIN, W.N_TEST; split = {"train": recs[:T], "val": recs[T:T + V], "test": recs[T + V:T + 2 * V], "heldout": json.load(open(os.path.join(W.DATA, "metadata_heldout.json")))}
lab = {f: {s: np.array([r[f] for r in rr]) for s, rr in split.items()} for f in ("R", "U1", "U2")}; H, todo, res = None, [], {}
for run in a.runs:
    m, cfg = W.load(os.path.join(str(W.PHASES["exp29"].parent / "checkpoints"), run), "final", dev); assert cfg["configuration"] == "full" and set(cfg["head_dims"].values()) == {128}, "needs a full model in PCA coordinates"
    with torch.no_grad():
        if H is None:
            H = {s: {k: torch.cat([m[f"enc_m{k}"](x.to(dev)) for x in torch.utils.data.DataLoader(W.Imgs(W.DATA, rr, f"M{k}_path"), batch_size=250, num_workers=8)]) for k in (1, 2)} for s, rr in split.items()}
        for r in ("u1", "u2"):
            Z = {s: m[f"proj_{r}"](h[int(r[1])]).double() for s, h in H.items()}; q = cfg["pca"][r]; c9, c995 = q["k_at"]["0.9"], q["k"]; v = Z["train"].var(0); res.setdefault(run, {})[r] = dict(k90=c9, k995=c995, variance_share_probe_images=[float(v[i:j].sum() / v.sum()) for i, j in ((0, c9), (c9, c995), (c995, 128))], probes={})
            for b, (i, j) in dict(dominant=(0, c9), middle=(c9, c995), discarded=(c995, 128)).items():
                if j > i:
                    N = {s: z[:, i:j].cpu().numpy()[None] for s, z in Z.items()}; todo += [(run, r, b, f, k, N) for f in ("R", W.FAC[r]) for k in ("linear", "mlp")]
for (run, r, b, f, k, _), p in zip(todo, Parallel(n_jobs=a.n_jobs, backend="loky")(delayed(W.probe_job)(k, N, lab[f]) for *_, f, k, N in todo)):
    res[run][r]["probes"][f"{b}|{f}|{k}"] = p
json.dump(res, open(a.out, "w")); print("->", a.out, f"{(time.time() - t0) / 60:.1f} min")

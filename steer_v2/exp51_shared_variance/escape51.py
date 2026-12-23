"""Exp51 extension: can a factor be read from directions that the whitened penalty hardly sees? Each head is split by the eigenvectors of its covariance (probe training images):
"seen" = variance >= 100 eps (the penalty keeps at least 99 % of its strength), "low" = below. Both parts are probed for the wanted and unwanted factor (linear and MLP, standardised).
    python3 steer_v2/exp51_shared_variance/escape51.py --runs <name> ... --out <json>"""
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

EPS, CUT = 1e-6, 100


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--runs", nargs="+", required=True); ap.add_argument("--out", required=True); ap.add_argument("--n-jobs", type=int, default=22); a = ap.parse_args(); dev, t0 = "cuda", time.time()
    recs = json.load(open(os.path.join(W.DATA, "metadata.json"))); T, V = W.N_TRAIN, W.N_TEST; split = {"train": recs[:T], "val": recs[T:T + V], "test": recs[T + V:T + 2 * V], "heldout": json.load(open(os.path.join(W.DATA, "metadata_heldout.json")))}
    lab = {f: {s: np.array([r[f] for r in rr]) for s, rr in split.items()} for f in ("R", "U1", "U2")}; H, todo, res = None, [], {}
    for run in a.runs:
        m, _ = W.load(os.path.join(str(W.PHASES["exp29"].parent / "checkpoints"), run), "final", dev)
        with torch.no_grad():
            if H is None:                                            # frozen encoders: the same outputs for every run
                H = {s: {k: torch.cat([m[f"enc_m{k}"](x.to(dev)) for x in torch.utils.data.DataLoader(W.Imgs(W.DATA, rr, f"M{k}_path"), batch_size=250, num_workers=8)]) for k in (1, 2)} for s, rr in split.items()}
            for r in ("r1", "r2", "u1", "u2"):
                Z = {s: m[f"proj_{r}"](h[int(r[1])]).double() for s, h in H.items()}; c = Z["train"] - Z["train"].mean(0); ev, Q = torch.linalg.eigh(c.T @ c / len(c)); low = ev < CUT * EPS
                res.setdefault(run, {})[r] = dict(directions_low=int(low.sum()), directions_below_eps=int((ev < EPS).sum()), variance_share_low=float(ev[low].clamp(min=0).sum() / ev.sum()), probes={})
                for part, ix in (("seen", ~low), ("low", low)):
                    if ix.any():
                        N = {s: (z @ Q[:, ix]).cpu().numpy()[None] for s, z in Z.items()}; todo += [(run, r, part, f, k, N) for f in ("R", W.FAC[r]) for k in ("linear", "mlp")]
    for (run, r, part, f, k, _), p in zip(todo, Parallel(n_jobs=a.n_jobs, backend="loky")(delayed(W.probe_job)(k, N, lab[f]) for *_, f, k, N in todo)):
        res[run][r]["probes"][f"{part}|{f}|{k}"] = p
    json.dump(dict(eps=EPS, cut=CUT, runs=res), open(a.out, "w")); print("->", a.out, f"{(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()

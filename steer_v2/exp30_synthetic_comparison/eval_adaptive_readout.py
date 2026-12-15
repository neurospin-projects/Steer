"""Exp30 (ablation E3 and the STEER V1 historical control): preference-dependent ADAPTIVE READ-OUT applied to a model's
head blocks -- a CONTROL, never part of STEER V2.

Read-out (V1 decomp_R `dim`, steer_v2 common.readout, unchanged): blocks R^ = norm((r1(h1) + r2(h2)) / 2), u1(h1), u2(h2)
(256 each); at preference lambda keep the first round(lambda_k * 256) coordinates of each block (largest-remainder split,
256 in total) and L2-normalise. `none` = the full 768-d [R^; u1; u2] (lambda-independent).
  fixed encoder (arm off / fixed): h does not depend on lambda -> all preference dependence comes from the read-out (E3)
  conditional encoder (cond):      h(lambda) and the read-out both depend on lambda (diagnostic only; V1-style STEER)
At every preference point (the 22 of simplex_diagnostics) the probes are the reported protocol: R / U1 / U2 at k = 1, 25
and full, plus linear / MLP I_LB of R, U1, U2 -- same splits, draws and decoders as simplex_diagnostics.

    python3 steer_v2/exp30_synthetic_comparison/eval_adaptive_readout.py --ckpt <dir> --out <dir>
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from joblib import Parallel
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference"), os.path.join(HERE, "..", "exp28_steer_v2_reference")]
import common as C                                       # noqa: E402
import simplex_diagnostics as S                          # noqa: E402
from probe_encoders import Imgs, N_TRAIN, N_TEST         # noqa: E402


@torch.no_grad()
def blocks(m, X, lam, device, bs=500):
    (a, b), (c, d) = C.mix(lam)
    out = {}
    for s, (x1, x2) in X.items():
        acc = []
        for i in range(0, len(x1), bs):
            h1 = C.head(m["enc_m1"], C.trunk(m["enc_m1"], x1[i:i + bs].to(device)), a, b)
            h2 = C.head(m["enc_m2"], C.trunk(m["enc_m2"], x2[i:i + bs].to(device)), c, d)
            Rh, u1, u2, _ = C.fuse(m, h1, h2)
            acc.append((Rh.cpu(), u1.cpu(), u2.cpu()))
        out[s] = tuple(torch.cat([x[j] for x in acc]) for j in range(3))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--which", default="cwes"); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--n-jobs", type=int, default=12); ap.add_argument("--n-train", type=int, default=None)
    a = ap.parse_args()
    t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    m, cfg = C.load(a.ckpt, a.which, a.device)
    recs = json.load(open(os.path.join(C.DATA, "metadata.json"))); held = json.load(open(os.path.join(C.DATA, "metadata_heldout.json")))
    split = {"train": recs[:N_TRAIN], "val": recs[N_TRAIN:N_TRAIN + N_TEST], "test": recs[N_TRAIN + N_TEST:N_TRAIN + 2 * N_TEST], "heldout": held}
    if a.n_train:
        split = {s: v[:a.n_train] for s, v in split.items()}
    lab = {s: {f: np.array([r[f] for r in rr]) for f in ("R", "U1", "U2")} for s, rr in split.items()}
    X = {s: tuple(torch.cat(list(DataLoader(Imgs(C.DATA, rr, key), batch_size=250, num_workers=8))) for key in ("M1_path", "M2_path"))
         for s, rr in split.items()}
    P = {k: v for k, v in S.points().items() if v["kind"] == "pref"}
    cond = cfg["arm"] == "cond"
    fixed_lam = tuple(cfg["train_lam"]) if cfg.get("train_lam") else C.PREFS["C"]
    B0 = None if cond else blocks(m, X, fixed_lam, a.device)      # a fixed encoder: one pass, at its own (training) preference
    res = dict(diag=dict(tag=f"{cfg['name']}_{a.which}", arm=cfg["arm"], conditional_encoder=cond, readouts=["dim", "none"]),
               points={}, acc={}, info={})
    rng = np.random.default_rng(0)
    for name, p in list(P.items()) + [("none_readout", dict(lam=list(C.PREFS["C"])))]:
        lam = tuple(p["lam"])
        Bk = blocks(m, X, lam, a.device) if cond else B0
        mode = "none" if name == "none_readout" else "dim"
        Fe = {s: {"z": C.readout(*Bk[s], lam, mode).numpy()} for s in Bk}
        jobs, meta = S.acc_jobs(Fe, lab, [("z", f, (1, 25, 0)) for f in ("R", "U1", "U2")])
        out = Parallel(n_jobs=a.n_jobs, prefer="threads")(jobs)
        res["points"][name] = dict(kind="pref" if mode == "dim" else "readout_none", lam=list(lam), readout=mode, aliases=[])
        res["acc"][name] = [dict(mm, **{k: v for k, v in o.items() if k != "confusion"}) for mm, o in zip(meta, out)]
        res["info"][name] = S.info_rows(Fe, lab, [("z", "R", None), ("z", "U1", None), ("z", "U2", None)], a.device, rng)
        print(f"{name:24s} " + " ".join(f"{r['factor']} {100 * r['heldout']:.1f}" for r in res["acc"][name] if r["k"] == 0), flush=True)
    res["diag"]["minutes"] = (time.time() - t0) / 60
    fp = os.path.join(a.out, f"{cfg['name']}_{a.which}_readout.json")
    json.dump(res, open(fp, "w"), default=float)
    print("->", fp)


if __name__ == "__main__":
    main()

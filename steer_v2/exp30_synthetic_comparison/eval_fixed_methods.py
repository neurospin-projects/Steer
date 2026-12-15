"""Exp30: evaluate a preference-INDEPENDENT representation (original competing methods, random encoders) with exactly the
probe / decoder code of simplex_diagnostics.py (same splits, labels, probe protocol, k-shot draws, decoders), so every
number is comparable with the STEER V2 diagnostics. One evaluation point, named "none". Output schema = simplex_diagnostics.

Representations per method (V1 inference modes, pareto_ssl.benchmark._extract_pairs, reproduced exactly):
  simclr_both, clip      m1 = enc_0(M1), m2 = enc_1(M2), cat = [m1; m2]
  gmc, comm              m1 = MMFusion(M1 only), m2 = MMFusion(M2 only), cat = MMFusion(M1, M2) joint CLS token, via the list-of-masks
                         call used in training (V1's flat-mask `mmfusion_m1_only` mode passes both inputs and fails an assert)
  factorcl_heads         m1 = enc_0(M1), m2 = enc_1(M2), cat = V1 `factorcl_concat` (normalised [r(h1); u(h1); r(h2); u2(h2)],
                         note: V1 applies M1's R head to M2 features -- reproduced, not corrected), heads r1 = r(h1),
                         u1 = u(h1), u2 = u2(h2); the oracle per-task head read-out = `factorcl_heads` mode
  random                 freshly initialised AlexNet encoders (torch seed = the run seed), m1, m2, cat
Tasks: R from m1 / m2 / cat, U1 from m1 / cat, U2 from m2 / cat at k = 1, 25, full; controls; heads at k = 1 and full.
Information: linear + MLP I_LB for R (m1, m2, cat), U1 (m1, cat), U2 (m2, cat), U1 | R, U2 | R.

    python3 steer_v2/exp30_synthetic_comparison/eval_fixed_methods.py --method clip --seed 42 --out <dir>
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from joblib import Parallel
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference"), os.path.join(HERE, "..", "exp28_steer_v2_reference")]
import common as C                                                  # noqa: E402
import simplex_diagnostics as S                                     # noqa: E402
from probe_encoders import Imgs, N_TRAIN, N_TEST                    # noqa: E402
from lib.paths import PHASES                                        # noqa: E402
from pareto_ssl.networks import AlexNetEncoder, ProjectionHead      # noqa: E402


def load_method(method, seed, device):
    ck = PHASES["exp30"] / "checkpoints" / f"{method}_s{seed}"
    M = {}
    if method == "random":
        torch.manual_seed(seed)
        M["e1"], M["e2"] = AlexNetEncoder(512).to(device), AlexNetEncoder(512).to(device)
    elif method in ("gmc", "comm"):
        import pareto_ssl.benchmark as B
        M["fus"] = B._make_mmfusion(device)
        M["fus"].load_state_dict(torch.load(ck / "mmfusion.pth", map_location=device, weights_only=True))
    else:
        for k, f in (("e1", "enc_0.pth"), ("e2", "enc_1.pth")):
            M[k] = AlexNetEncoder(512).to(device); M[k].load_state_dict(torch.load(ck / f, map_location=device, weights_only=True))
        if method == "factorcl_heads":
            for k, f in (("r", "proj_r.pth"), ("u", "proj_u.pth"), ("u2", "proj_m2_u.pth")):
                M[k] = ProjectionHead(512, 256).to(device); M[k].load_state_dict(torch.load(ck / f, map_location=device, weights_only=True))
    for v in M.values():
        v.eval()
    return M


@torch.no_grad()
def represent(method, M, X, device, bs=250):
    R = {}
    for s, (x1, x2) in X.items():
        acc = {}
        for i in range(0, len(x1), bs):
            a, b = x1[i:i + bs].to(device), x2[i:i + bs].to(device)
            if method in ("gmc", "comm"):
                z = M["fus"]([a, b], mask_modalities=[[True, False], [False, True], [True, True]])   # as in GMC / CoMM training
                d = {"m1": z[0], "m2": z[1], "cat": z[2]}
            else:
                h1, h2 = M["e1"](a), M["e2"](b)
                d = {"m1": h1, "m2": h2, "cat": torch.cat([h1, h2], 1)}
                if method == "factorcl_heads":
                    d.update(r1=M["r"](h1), u1=M["u"](h1), u2=M["u2"](h2),
                             cat=F.normalize(torch.cat([M["r"](h1), M["u"](h1), M["r"](h2), M["u2"](h2)], 1), dim=-1))
            for k, v in d.items():
                acc.setdefault(k, []).append(v.float().cpu())
        R[s] = {k: torch.cat(v).numpy() for k, v in acc.items()}
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=["random", "simclr_both", "clip", "gmc", "comm", "factorcl_heads"], required=True)
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--n-jobs", type=int, default=12); ap.add_argument("--n-train", type=int, default=None)
    a = ap.parse_args()
    t0 = time.time(); os.makedirs(a.out, exist_ok=True)
    recs = json.load(open(os.path.join(C.DATA, "metadata.json"))); held = json.load(open(os.path.join(C.DATA, "metadata_heldout.json")))
    split = {"train": recs[:N_TRAIN], "val": recs[N_TRAIN:N_TRAIN + N_TEST], "test": recs[N_TRAIN + N_TEST:N_TRAIN + 2 * N_TEST], "heldout": held}
    if a.n_train:
        split = {s: v[:a.n_train] for s, v in split.items()}
    lab = {s: {f: np.array([r[f] for r in rr]) for f in ("R", "U1", "U2")} for s, rr in split.items()}
    X = {s: tuple(torch.cat(list(DataLoader(Imgs(C.DATA, rr, key), batch_size=250, num_workers=8))) for key in ("M1_path", "M2_path"))
         for s, rr in split.items()}
    M = load_method(a.method, a.seed, a.device)
    Fe = represent(a.method, M, X, a.device)
    tasks = [(r, f, (1, 25, 0)) for r, f in (("m1", "R"), ("m2", "R"), ("cat", "R"), ("m1", "U1"), ("cat", "U1"), ("m2", "U2"), ("cat", "U2"))]
    tasks += [(r, f, (0,)) for r, f in (("m1", "U2"), ("m2", "U1"))]
    if a.method == "factorcl_heads":
        tasks += [(r, f, (1, 0)) for r, f in (("r1", "R"), ("u1", "U1"), ("u2", "U2"))]
        tasks += [(r, f, (0,)) for r, f in (("u1", "R"), ("u2", "R"), ("r1", "U1"))]
    jobs, meta = S.acc_jobs(Fe, lab, tasks)
    out = Parallel(n_jobs=a.n_jobs, prefer="threads")(jobs)
    rng = np.random.default_rng(0)
    tg = [("m1", "R", None), ("m2", "R", None), ("cat", "R", None), ("m1", "U1", None), ("cat", "U1", None), ("m2", "U2", None),
          ("cat", "U2", None), ("m1", "U1", "R"), ("m2", "U2", "R")]
    res = dict(diag=dict(tag=f"{a.method}_s{a.seed}", method=a.method, seed=a.seed, arm="fixed_method", minutes=None),
               points={"none": dict(kind="fixed", lam=None, aliases=[])},
               acc={"none": [dict(mm, **{k: v for k, v in o.items() if k != "confusion"}) for mm, o in zip(meta, out)]},
               info={"none": S.info_rows(Fe, lab, tg, a.device, rng)})
    res["diag"]["minutes"] = (time.time() - t0) / 60
    fp = os.path.join(a.out, f"{a.method}_s{a.seed}.json")
    json.dump(res, open(fp, "w"), default=float)
    print(a.method, a.seed, " ".join(f"{r['rep']}:{r['factor']} {100 * r['heldout']:.1f}" for r in res["acc"]["none"] if r["k"] == 0), "->", fp)


if __name__ == "__main__":
    main()

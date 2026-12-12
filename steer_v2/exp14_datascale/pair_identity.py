"""Exp14: does the cross-modal R objective memorise training-PAIR identity?

R (shape) is the only factor M1 and M2 share by construction, and the M1 / M2 renderings of a record are drawn from
independent random streams. A model that has learned shape cannot tell a record's own M2 from another M2 of the same
shape. For each M1 image i we therefore rank the M2 images of the SAME shape class (same record set) by cos(r1(h1_i),
r2(h2_j)) at lambda = R (eval transform, the trained heads) and report:
    top-1 partner accuracy  (chance = 1 / size of the same-R group)
    mean percentile rank of the true partner (0.5 = chance, 0 = always first)
Record sets: the original training pairs (2,400; seen by every model), the exp14 extra pairs (7,200; seen only by the
9,600-pair models -- unseen control for the 2,400-pair models), and the held-out pairs (3,000; seen by none).
Above-chance identification on seen pairs but chance on unseen pairs = pair-identity memorisation.
No test-set or sealed data is read.

    python3 steer_v2/exp14_datascale/pair_identity.py --ckpts <ckpt dirs> --which best cwes ep050 --out <json>
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference"), os.path.join(HERE, "..", "exp07_final_benchmark")]
from common import DATA, PREFS, load, trunk, head, mix          # noqa: E402
from probe_encoders import Imgs                                  # noqa: E402
from lib.paths import PHASES                                     # noqa: E402

XD = PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200"


@torch.no_grad()
def embed(m, recs, device):
    (a, b), (c, d) = mix(PREFS["R"])
    z1, z2 = [], []
    for key, e, w, hk, out in (("M1_path", "enc_m1", (a, b), "proj_r1", z1), ("M2_path", "enc_m2", (c, d), "proj_r2", z2)):
        for x in DataLoader(Imgs(DATA, recs, key), batch_size=250, num_workers=8):
            out.append(m[hk](head(m[e], trunk(m[e], x.to(device)), *w)).cpu())
    return torch.nn.functional.normalize(torch.cat(z1), dim=-1).numpy(), torch.nn.functional.normalize(torch.cat(z2), dim=-1).numpy()


def identify(z1, z2, R):
    top1, pct, chance = [], [], []
    for c in np.unique(R):
        idx = np.flatnonzero(R == c)
        S = z1[idx] @ z2[idx].T
        rank = (S > np.diag(S)[:, None]).sum(1)
        top1 += list(rank == 0); pct += list(rank / (len(idx) - 1)); chance.append(1 / len(idx))
    return dict(top1=float(np.mean(top1)), chance=float(np.mean(chance)), mean_pct_rank=float(np.mean(pct)))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="+", required=True)
    ap.add_argument("--which", nargs="+", default=["best", "cwes"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    recs = json.load(open(os.path.join(DATA, "metadata.json")))
    sets = {"orig_train": recs[:2400], "heldout": json.load(open(os.path.join(DATA, "metadata_heldout.json")))}
    sets["extra_train"] = [dict(r, M1_path=str(XD / r["M1_path"]), M2_path=str(XD / r["M2_path"]))
                           for r in json.load(open(XD / "metadata_train_extra.json"))]
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for ck in a.ckpts:
        for w in a.which:
            try:
                m, cfg = load(ck, w, a.device)
            except FileNotFoundError:
                continue
            for v in m.values():
                v.eval()
            r = {}
            for nm, rr in sets.items():
                z1, z2 = embed(m, rr, a.device)
                r[nm] = identify(z1, z2, np.array([x["R"] for x in rr]))
            res[f"{cfg['name']}|{w}"] = r
            print(cfg["name"], w, {k: f"top1 {v['top1']:.3f} (chance {v['chance']:.3f}) pct {v['mean_pct_rank']:.3f}" for k, v in r.items()}, flush=True)
            json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

"""Experiment 41 section 3: decompose the Exp37 deformation gap target (~85) -> residual specialist (~74) -> conditional residual
STEER at the U1 vertex (~57), with the frozen Exp37 teacher and the trained Exp37 students. Labels only in the probes.

Residual on the probe splits (as prep37, ridge alpha from prep37 on teacher train features): e1 = t1(X1) - P21(t2(X2)).
Held-out deformation accessibility (full linear probe, fit on TRAIN, C on VALID) of:
  A target         e1 (clean inputs)                                   what the target carries
  B E[e1|X1]       ridge e1 <- t1(X1), clean (fitted on train)          unpredictability of the target from its own modality
  C augmentation   ridge e1 <- t1(aug X1) fitted on augmented train views, read on clean / augmented held-out; and deformation
                   accessible from t1(aug X1) itself                     information the training augmentation destroys
  D specialist     u1 of exp37_fixed_res_U1 (pinned U1)                 student capacity / optimisation
  E conditional    u1 of exp37_cond_res at the U1 vertex and the centroid    conditional optimisation
Also shape (R) and texture (U2) for every row (residual leakage), and the R^2 of B.
    python3 steer_v2/exp41_cross_residual/diag41_exp37.py --teacher <ckpt dir> --seeds 42,43,44 --out <json>
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from sklearn.linear_model import Ridge

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference"), os.path.join(HERE, "..", "exp07_final_benchmark")]
from common import load, trunk, head, mix, DATA                  # noqa: E402
from probe_encoders import Imgs, probe, N_TRAIN, N_TEST           # noqa: E402
from lib.paths import PHASES                                      # noqa: E402

FACT = ("R", "U1", "U2")


class AugImgs(torch.utils.data.Dataset):
    def __init__(self, recs, key, seed):
        from pareto_ssl.datasets import _remap, _aug_for, PAIR
        self.recs, self.key, self.remap, self.aug = recs, key, _remap, _aug_for(PAIR[0] if key == "M1_path" else PAIR[1])
        self.seed = seed

    def __len__(self):
        return len(self.recs)

    def __getitem__(self, i):
        torch.manual_seed(self.seed * 100003 + i)
        return self.aug(Image.open(self.remap(self.recs[i][self.key], DATA)).convert("RGB"))


@torch.no_grad()
def feats(m, X, lam, which, dev, bs=500):
    (a, b), (c, d) = mix(lam)
    out = []
    for i in range(0, len(X), bs):
        x = X[i:i + bs].to(dev)
        if which == "h1":
            out.append(head(m["enc_m1"], trunk(m["enc_m1"], x), a, b))
        elif which == "h2":
            out.append(head(m["enc_m2"], trunk(m["enc_m2"], x), c, d))
        else:
            out.append(m["proj_u1"](head(m["enc_m1"], trunk(m["enc_m1"], x), a, b)))
    return torch.cat(out).cpu().numpy()


def acc3(Ztr, Zva, Zho, lab):
    return {f: 100 * probe(Ztr, lab["train"][f], Zva, lab["val"][f], {"heldout": (Zho, lab["heldout"][f])}, 0,
                           n_cls=int(max(lab[s][f].max() for s in lab)) + 1)["heldout"] for f in FACT}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--teacher", required=True); ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--alpha", type=float, default=100.0, help="prep37's chosen ridge alpha (Trifeature, P21)"); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--small", action="store_true"); a = ap.parse_args(); dev = a.device
    recs = json.load(open(os.path.join(DATA, "metadata.json"))); held = json.load(open(os.path.join(DATA, "metadata_heldout.json")))
    split = {"train": recs[:N_TRAIN], "val": recs[N_TRAIN:N_TRAIN + N_TEST], "heldout": held}
    if a.small:
        split = {k: v[:300] for k, v in split.items()}
    lab = {s: {f: np.array([r[f] for r in rr]) for f in FACT} for s, rr in split.items()}
    X = {s: {k: torch.cat(list(torch.utils.data.DataLoader(Imgs(DATA, rr, k), batch_size=250, num_workers=8))) for k in ("M1_path", "M2_path")} for s, rr in split.items()}
    XA = {s: torch.cat(list(torch.utils.data.DataLoader(AugImgs(rr, "M1_path", 7), batch_size=250, num_workers=8))) for s, rr in split.items()}
    tm, _ = load(a.teacher, "cwes", dev)
    for v in tm.values():
        v.eval()
    C = (1 / 3, 1 / 3, 1 / 3)
    t1 = {s: feats(tm, X[s]["M1_path"], C, "h1", dev) for s in split}; t2 = {s: feats(tm, X[s]["M2_path"], C, "h2", dev) for s in split}
    t1a = {s: feats(tm, XA[s], C, "h1", dev) for s in split}
    P = Ridge(alpha=a.alpha).fit(t2["train"], t1["train"])
    e1 = {s: t1[s] - P.predict(t2[s]) for s in split}
    res = {"A target e1": acc3(e1["train"], e1["val"], e1["heldout"], lab)}
    B = Ridge(alpha=1.0).fit(t1["train"], e1["train"]); eb = {s: B.predict(t1[s]) for s in split}
    r2 = float(1 - ((e1["heldout"] - eb["heldout"]) ** 2).sum() / ((e1["heldout"] - e1["heldout"].mean(0)) ** 2).sum())
    res["B E[e1|X1] (clean t1)"] = acc3(eb["train"], eb["val"], eb["heldout"], lab); res["B_r2"] = r2
    Ca = Ridge(alpha=1.0).fit(t1a["train"], e1["train"])
    res["C ridge from aug t1, read on clean"] = acc3(Ca.predict(t1["train"]), Ca.predict(t1["val"]), Ca.predict(t1["heldout"]), lab)
    res["C ridge from aug t1, read on aug"] = acc3(Ca.predict(t1a["train"]), Ca.predict(t1a["val"]), Ca.predict(t1a["heldout"]), lab)
    res["C t1 of augmented M1 (no target)"] = acc3(t1a["train"], t1a["val"], t1a["heldout"], lab)
    res["teacher t1 clean"] = acc3(t1["train"], t1["val"], t1["heldout"], lab)
    ck = str(PHASES["exp29"].parent / "checkpoints")
    for tag, run, lams in (("D specialist u1 (pinned U1)", "exp37_fixed_res_U1", {"U1": (0.0, 1.0, 0.0)}),
                           ("E conditional u1", "exp37_cond_res", {"U1": (0.0, 1.0, 0.0), "C": C})):
        for pt, lam in lams.items():
            vals = []
            for sd in a.seeds.split(","):
                d = os.path.join(ck, f"{run}_s{sd}")
                if not os.path.exists(d):
                    continue
                m, _ = load(d, "final", dev)
                for v in m.values():
                    v.eval()
                U = {s: feats(m, X[s]["M1_path"], lam, "u1", dev) for s in split}
                vals.append(acc3(U["train"], U["val"], U["heldout"], lab))
            if vals:
                res[f"{tag} @{pt}"] = {f: float(np.mean([v[f] for v in vals])) for f in FACT} | {"n_seeds": len(vals), "per_seed_U1": [v["U1"] for v in vals]}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)
    for k, v in res.items():
        print(f"  {k:42s} {v if not isinstance(v, dict) else {f: round(v[f], 1) for f in FACT}}")


if __name__ == "__main__":
    main()

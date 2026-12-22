"""Exp45 part 5 (offline): how far did Exp44 actually move u1 / u2, compared with the Exp42 perturbation (eps 0.05 / 0.1 / 0.2)?
Same images (train rows recs[:2400], held-out rows heldout[:1000]), preference fixed at the centroid (Exp44's training point).
  start      exp27_cond_d9600unifullexcl_s42 final (= Exp44 step 0, both arms)
  Exp44      exp44_club_s42 s030 and final (= step 40, prespecified stop); exp44_control_s42 s030 / s090 / s150 / final (step 300)
  Exp42 ref  the semgrad42 perturbation of the start u_k with the C1 critic (u_k | sg r_other), recipe of removal45
Per row: angle between unit vectors (degrees) and L2 distance of the unit vectors (= 2 sin(angle / 2)); mean, median, p90.
    python3 steer_v2/exp45_removal_check/disp45.py --out <dir>
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from removal45 import B, grad_rows, perturb, load, DATA, Imgs, PHASES, PTS, feats, CLUBInfoNCECritic, F40   # noqa: E402

SNAPS = [("exp44_club_s42", "s030", 30), ("exp44_club_s42", "final", 40),
         ("exp44_control_s42", "s030", 30), ("exp44_control_s42", "s090", 90), ("exp44_control_s42", "s150", 150), ("exp44_control_s42", "final", 300)]


def stats(U0, U1):
    a, b = F.normalize(U0, dim=1), F.normalize(U1, dim=1)
    ang = torch.rad2deg(torch.arccos((a * b).sum(1).clamp(-1, 1))).cpu().numpy(); l2 = (a - b).norm(dim=1).cpu().numpy()
    q = lambda v: dict(mean=float(v.mean()), median=float(np.median(v)), p90=float(np.quantile(v, 0.9)))   # noqa: E731
    return dict(angle_deg=q(ang), l2_unit=q(l2))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); ap.add_argument("--start", default="exp27_cond_d9600unifullexcl_s42")
    ap.add_argument("--n-train", type=int, default=2400); ap.add_argument("--n-held", type=int, default=1000); ap.add_argument("--device", default="cuda")
    a = ap.parse_args(); dev = a.device; root = str(PHASES["exp29"].parent / "checkpoints"); lam = PTS["C"]
    recs = json.load(open(os.path.join(DATA, "metadata.json"))); held = json.load(open(os.path.join(DATA, "metadata_heldout.json")))[:a.n_held]
    sp = {"train": recs[:a.n_train], "held": held}
    X = {s: tuple(torch.cat(list(torch.utils.data.DataLoader(Imgs(DATA, rr, k), batch_size=250, num_workers=8))) for k in ("M1_path", "M2_path")) for s, rr in sp.items()}

    def rep(run, which):
        m, _ = load(os.path.join(root, run), which, dev)
        for v in m.values():
            v.eval()
        return {s: feats(m, *X[s], lam, dev) for s in sp}

    F0 = rep(a.start, "final"); out = dict(start=a.start, lam=list(lam), exp44={}, exp42_c1={})
    for run, which, step in SNAPS:
        if which != "final" and not os.path.exists(os.path.join(root, run, f"{which}_proj_u1.pth")):
            continue
        Fs = rep(run, which)
        out["exp44"][f"{run}:{which}"] = dict(step=step, **{f"u{k}": {s: stats(F0[s][f"u{k}"], Fs[s][f"u{k}"]) for s in sp} for k in (1, 2)},
                                              frozen_check={s: float((Fs[s]["r1"] - F0[s]["r1"]).abs().max()) for s in sp})
        print(f"  {run}:{which} (step {step}): u1 held angle {out['exp44'][f'{run}:{which}']['u1']['held']['angle_deg']['mean']:.2f} deg", flush=True)
    for k in (1, 2):
        U, Y = {s: F0[s][f"u{k}"] for s in sp}, {s: F0[s][f"r{3 - k}"] for s in sp}
        torch.manual_seed(7); c = CLUBInfoNCECritic(U["train"].shape[1], Y["train"].shape[1], 512, 1, "relu").to(dev); oc = torch.optim.Adam(c.parameters(), lr=3e-4)
        g_ = torch.Generator().manual_seed(3)
        for _ in range(600):
            idx = torch.randint(0, len(U["train"]), (B,), generator=g_).to(dev); oc.zero_grad(); F40.club_learning_loss(c, U["train"][idx], Y["train"][idx], True).backward(); oc.step()
        G = {s: grad_rows(c, U[s], Y[s]) for s in sp}
        out["exp42_c1"][f"u{k}"] = {str(eps): {s: stats(U[s], perturb(U[s], G[s], eps)) for s in sp} for eps in (0.05, 0.1, 0.2)}
    os.makedirs(a.out, exist_ok=True); fp = os.path.join(a.out, "disp45_exp44_vs_exp42.json"); json.dump(out, open(fp, "w")); print("->", fp)


if __name__ == "__main__":
    main()

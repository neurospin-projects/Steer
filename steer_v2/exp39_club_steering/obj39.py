"""Experiment 39, section 28: raw, unweighted SSL objectives of ONE model (registry name) on identical held-out batches.
L_R (cross-modal InfoNCE), L_U1 / L_U2 (NT-Xent), and the CLUB estimate of the model's own saved critics when present, on
the first --batches validation batches (fixed order, augmentation RNG seeded identically for every model and preference).
Conditional models: the 15-point side-5 grid + the exact centroid; pinned / plain models: their training preference.
    python3 steer_v2/exp39_club_steering/obj39.py --dataset humor --model V2_e39A --seed 42 --out <dir>
"""
import argparse
import json
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp31_real_world"), os.path.join(HERE, "..", "exp33_real_world_audit")]
import train_mb_v2 as TM                                          # noqa: E402
import common33 as C                                              # noqa: E402
import registry33 as R                                            # noqa: E402
MB = TM.MB


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--out", required=True); ap.add_argument("--batches", type=int, default=8)
    ap.add_argument("--device", default="cuda"); a = ap.parse_args()
    d = R.registry(a.dataset)[a.model][0].format(seed=a.seed)
    M = C.load(d, a.dataset, a.device); pvr, ptr, pvu, ptu = M["heads"]
    crit = None
    if os.path.exists(os.path.join(d, "club_v.pth")):
        crit = [MB.CLUBInfoNCECritic(64, 64, 512, 1, "relu").to(a.device) for _ in range(2)]
        for c, f in zip(crit, ("club_v.pth", "club_t.pth")):
            c.load_state_dict(torch.load(os.path.join(d, f), map_location=a.device)); c.eval()
    pts = [tuple(map(float, p)) for p in MB.simplex_grid(5)] + [C.CENTROID] if M["cond"] else [C.pin(M)]
    loader = TM.ssl_val_loader(a.dataset, 128)
    out = {}
    for lam in pts:
        torch.manual_seed(12345); np.random.seed(12345)
        acc, n = np.zeros(5), 0
        (vr, vu), (tr, tu) = C.coeffs(lam, "full")
        for bi, (aug1, aug2) in enumerate(loader):
            if bi == a.batches:
                break
            va, ta, vb, tb = (x.float().to(a.device) for x in (aug1[0], aug1[1], aug2[0], aug2[1]))
            hva, hvb = C.enc_fwd(M["enc_v"], va, vr, vu, M["cond"]), C.enc_fwd(M["enc_v"], vb, vr, vu, M["cond"])
            hta, htb = C.enc_fwd(M["enc_t"], ta, tr, tu, M["cond"]), C.enc_fwd(M["enc_t"], tb, tr, tu, M["cond"])
            zvr, ztr, zvu, ztu = pvr(hva), ptr(hta), pvu(hva), ptu(hta)
            row = [float(MB.infonce_cross(zvr, ztr, temperature=0.1)), float(MB.nt_xent(zvu, pvu(hvb), temperature=0.1)),
                   float(MB.nt_xent(ztu, ptu(htb), temperature=0.1)),
                   float(crit[0](zvu, zvr)) if crit else np.nan, float(crit[1](ztu, ztr)) if crit else np.nan]
            acc += np.array(row); n += 1
        out[",".join(f"{x:.4f}" for x in lam)] = dict(zip(("L_R", "L_U1", "L_U2", "club1", "club2"), (acc / n).tolist()))
    os.makedirs(a.out, exist_ok=True)
    json.dump(dict(dataset=a.dataset, model=a.model, seed=a.seed, dir=d, cond=M["cond"], batches=a.batches, objectives=out),
              open(os.path.join(a.out, f"obj39_{a.dataset}_{a.model}_s{a.seed}.json"), "w"), indent=1)
    print("obj39 done", a.dataset, a.model, a.seed, len(out), "points")


if __name__ == "__main__":
    main()

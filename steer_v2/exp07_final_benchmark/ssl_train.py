"""Exp07 Phase 4: preference-independent SSL baselines on the final benchmark.

Same backbone, data, augmentation, budget and representation for every arm: two
pareto_ssl AlexNetEncoder(512) (one per modality), V1 TrifeatureTrainDataset (2400 train
records, two datasets._AUG views per modality), AdamW(lr 3e-4, wd 1e-4), cosine over
100 epochs stepped per epoch, batch 128, drop_last, proj_dim 256, temperature 0.1 --
the reported V1 configuration (pareto_config.yaml). Losses are V1's own functions.

    simclr       SimCLR-M1 and SimCLR-M2: two INDEPENDENT encoders, heads and optimisers,
                 each L = nt_xent(z_a, z_b) on its own modality (V1 simclr_both, but with
                 separate optimisers instead of one optimiser on (l1 + l2) / 2)
    clip         one cross-modal InfoNCE between paired M1 / M2 first views (V1 clip, verbatim)
    steer_fixed  the STEER decomp_R objective with preference conditioning OFF
                 (V1 simclr_simplex_enc_decomp_R --ablation neither): plain encoders,
                 four plain heads (r1, r2, u1, u2), two CLUB critics, lam_club 0.5,
                 critic step on detached heads, then
                 L = (L_R + L_U1 + L_U2) / 3,  L_R = infonce_cross(r1, r2),
                 L_Ui = nt_xent(u_i, u_i') + lam_club * clamp(CLUB(u_i, r_i.detach()), 0)
                 With conditioning off every grid preference yields the same term, so one
                 pass per step equals V1's 15 identical passes averaged.
Logged per epoch: training loss (train-mode running mean) and, in eval mode on fixed
augmented views, the loss on 200 VALIDATION and 200 TRAINING records (batch 100, so the
two are comparable). Nothing is selected on these; the final epoch is the checkpoint.

    python steer_v2/exp07_final_benchmark/ssl_train.py --data <ds> --arm simclr --seed 42
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
V1_ROOT = os.path.abspath(os.environ.get("STEER_V1_ROOT", ROOT))
sys.path.insert(0, V1_ROOT)
sys.path.insert(0, os.path.join(ROOT, "steer_v2"))
from pareto_ssl.networks import AlexNetEncoder, ProjectionHead      # noqa: E402
from pareto_ssl.losses import nt_xent, infonce_cross                # noqa: E402
from pareto_ssl.factorcl import CLUBInfoNCECritic                   # noqa: E402
from pareto_ssl.datasets import TrifeatureTrainDataset, N_TRAIN     # noqa: E402
from pareto_ssl.benchmark import set_seed                           # noqa: E402
from lib.paths import run_dir, out_dir                              # noqa: E402

LAM_CLUB = 0.5


class EvalViews(TrifeatureTrainDataset):
    """Records [lo, hi) of metadata.json with the training augmentation (two views per modality)."""
    def __init__(self, data, lo, hi):
        super().__init__(data, n_train=hi)
        self.records = self.records[lo:hi]


def build(arm, device, latent=512, proj=256):
    m = {"enc_m1": AlexNetEncoder(latent), "enc_m2": AlexNetEncoder(latent)}
    if arm in ("simclr", "clip"):
        m["proj_m1"] = ProjectionHead(latent, proj); m["proj_m2"] = ProjectionHead(latent, proj)
    else:
        for k in ("proj_r1", "proj_r2", "proj_u1", "proj_u2"):
            m[k] = ProjectionHead(latent, proj)
        m["club_1"] = CLUBInfoNCECritic(proj, proj, 512, 1, "relu")
        m["club_2"] = CLUBInfoNCECritic(proj, proj, 512, 1, "relu")
    return {k: v.to(device) for k, v in m.items()}


def losses(arm, m, views, device):
    """Encoder-side losses for one batch; returns dict of scalar tensors (and 'total')."""
    m1a, m1b = views[0][0].to(device), views[0][1].to(device)
    m2a, m2b = views[1][0].to(device), views[1][1].to(device)
    if arm == "simclr":
        l1 = nt_xent(m["proj_m1"](m["enc_m1"](m1a)), m["proj_m1"](m["enc_m1"](m1b)))
        l2 = nt_xent(m["proj_m2"](m["enc_m2"](m2a)), m["proj_m2"](m["enc_m2"](m2b)))
        return {"simclr_m1": l1, "simclr_m2": l2, "total": (l1 + l2) / 2}
    if arm == "clip":
        l = infonce_cross(m["proj_m1"](m["enc_m1"](m1a)), m["proj_m2"](m["enc_m2"](m2a)))
        return {"clip": l, "total": l}
    f1a, f1b, f2a, f2b = m["enc_m1"](m1a), m["enc_m1"](m1b), m["enc_m2"](m2a), m["enc_m2"](m2b)
    zr1, zu1, zu1b = m["proj_r1"](f1a), m["proj_u1"](f1a), m["proj_u1"](f1b)
    zr2, zu2, zu2b = m["proj_r2"](f2a), m["proj_u2"](f2a), m["proj_u2"](f2b)
    L_R = infonce_cross(zr1, zr2)
    c1 = torch.clamp(m["club_1"](zu1, zr1.detach()), min=0.0)
    c2 = torch.clamp(m["club_2"](zu2, zr2.detach()), min=0.0)
    L_U1 = nt_xent(zu1, zu1b) + LAM_CLUB * c1
    L_U2 = nt_xent(zu2, zu2b) + LAM_CLUB * c2
    return {"L_R": L_R, "L_U1": L_U1, "L_U2": L_U2, "club_1": c1, "club_2": c2,
            "total": (L_R + L_U1 + L_U2) / 3.0}


def critic_step(m, opt, views, device):
    with torch.no_grad():
        f1a = m["enc_m1"](views[0][0].to(device)); f2a = m["enc_m2"](views[1][0].to(device))
        u1, r1 = m["proj_u1"](f1a), m["proj_r1"](f1a)
        u2, r2 = m["proj_u2"](f2a), m["proj_r2"](f2a)
    opt.zero_grad()
    cl = m["club_1"].learning_loss(u1, r1) + m["club_2"].learning_loss(u2, r2)
    cl.backward(); opt.step()
    return float(cl.item())


@torch.no_grad()
def eval_loss(arm, m, ds, device, seed=0):
    for v in m.values():
        v.eval()
    torch.manual_seed(seed)                     # fixed augmentation draw for every epoch
    tot = {}
    dl = DataLoader(ds, batch_size=100, shuffle=False, num_workers=4)
    n = 0
    for views in dl:
        out = losses(arm, m, views, device)
        for k, v in out.items():
            if not k.startswith("_"):
                tot[k] = tot.get(k, 0.0) + float(v)
        n += 1
    for v in m.values():
        v.train()
    return {k: v / n for k, v in tot.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--arm", choices=["simclr", "clip", "steer_fixed"], required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    set_seed(a.seed)
    ck = run_dir("checkpoints", f"exp07_{a.arm}_s{a.seed}")
    m = build(a.arm, a.device)
    if a.arm == "simclr":       # two independent optimisers / schedulers: SimCLR-M1, SimCLR-M2
        groups = {"m1": ["enc_m1", "proj_m1"], "m2": ["enc_m2", "proj_m2"]}
    elif a.arm == "clip":
        groups = {"all": ["enc_m1", "enc_m2", "proj_m1", "proj_m2"]}
    else:
        groups = {"all": ["enc_m1", "enc_m2", "proj_r1", "proj_r2", "proj_u1", "proj_u2"]}
    opts = {g: optim.AdamW([p for k in ks for p in m[k].parameters()], lr=a.lr, weight_decay=1e-4)
            for g, ks in groups.items()}
    scheds = {g: optim.lr_scheduler.CosineAnnealingLR(o, T_max=a.epochs) for g, o in opts.items()}
    if a.arm == "steer_fixed":
        opt_c = optim.Adam(list(m["club_1"].parameters()) + list(m["club_2"].parameters()), lr=a.lr)
        sch_c = optim.lr_scheduler.CosineAnnealingLR(opt_c, T_max=a.epochs)
    loader = DataLoader(TrifeatureTrainDataset(a.data), batch_size=a.batch_size, shuffle=True,
                        num_workers=4, pin_memory=True, drop_last=True)
    val_ds = EvalViews(a.data, N_TRAIN, N_TRAIN + 200)
    trn_ds = Subset(EvalViews(a.data, 0, N_TRAIN), list(range(0, N_TRAIN, 12)))   # 200 training records
    log = []
    t0 = time.time()
    for ep in range(1, a.epochs + 1):
        run, nb, crit = {}, 0, 0.0
        for views in loader:
            if a.arm == "steer_fixed":
                crit += critic_step(m, opt_c, views, a.device)
            out = losses(a.arm, m, views, a.device)
            for o in opts.values():
                o.zero_grad()
            if a.arm == "simclr":
                (out["simclr_m1"] + out["simclr_m2"]).backward()     # disjoint parameters: = two separate backward passes
            else:
                out["total"].backward()
            for o in opts.values():
                o.step()
            for k, v in out.items():
                if not k.startswith("_"):
                    run[k] = run.get(k, 0.0) + float(v)
            nb += 1
        for s in scheds.values():
            s.step()
        if a.arm == "steer_fixed":
            sch_c.step()
        rng_state, cuda_state = torch.get_rng_state(), torch.cuda.get_rng_state_all()
        row = {"epoch": ep, "train_running": {k: v / nb for k, v in run.items()},
               "val": eval_loss(a.arm, m, val_ds, a.device), "train_eval": eval_loss(a.arm, m, trn_ds, a.device)}
        torch.set_rng_state(rng_state); torch.cuda.set_rng_state_all(cuda_state)   # eval must not perturb training
        if a.arm == "steer_fixed":
            row["critic"] = crit / nb
        log.append(row)
        if ep % 10 == 0 or ep == 1:
            print(f"{a.arm} s{a.seed} ep{ep:3d} train {row['train_running']['total']:.4f} "
                  f"val {row['val']['total']:.4f} train-eval {row['train_eval']['total']:.4f}  {time.time()-t0:.0f}s", flush=True)
        json.dump(log, open(ck / "train_log.json", "w"))
    for k, v in m.items():
        torch.save(v.state_dict(), ck / f"{k}.pth")
    json.dump(dict(vars(a), lam_club=LAM_CLUB, proj_dim=256, latent_dim=512, minutes=(time.time() - t0) / 60,
                   aug="datasets._AUG on both modalities (V1 default)",
                   command=" ".join(sys.argv)), open(ck / "config.json", "w"), indent=2)
    print("->", ck)


if __name__ == "__main__":
    main()

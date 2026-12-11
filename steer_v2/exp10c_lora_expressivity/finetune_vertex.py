"""Exp10c: LoRA-expressivity test -- can the existing conditioning pathway represent a vertex specialist at all?

Start from an original conditional STEER model (Exp08 cond best checkpoint) and train at ONE fixed vertex with that
vertex's own loss (the fixed-arm objective, train.objective / critic_step unchanged), with a restricted set of
trainable parameters:
    lora        only the LoRA branches (A_r, B_r, A_u, B_u of both encoders); backbone, base linear W and the four
                heads frozen. At the U2 vertex only enc_m2's U branch receives gradient (M1's coefficients are 0).
    lora_heads  LoRA + the four projection heads (separates adapter capacity from head capacity)
    all         every encoder / head parameter (control: can this start state reach the specialist in this budget?)
The CLUB critics are trained as in every arm (they estimate a loss term, they are not representation capacity).
Budget, optimiser and checkpoint rule as the fixed-preference arm: 100 epochs, batch 128, AdamW(3e-4, wd 1e-4,
LoRA lr x10), cosine per epoch, Adam critic step before every step; best_* = epoch with the lowest validation
objective at the vertex (200 validation records, fixed augmentation draw), * = final. Test data is never read.
Checkpoints are in the common.load format (arm cond, all modules, ref_best/ref_final for the restoration check),
so probe.py --exp exp10c evaluates them with the Exp09 protocol.

Declared change after the first run (2026-12-11): at LoRA lr x10 the `lora` arm diverged (U2 loss 0.40 -> 5.41,
||dW_U|| / ||W|| 1.1 -> 9.3, best epoch 0 = the start). --lora-lr-mult sets the adapter learning-rate multiplier
(default 10 = the original runs); the rerun uses 1 and is named exp10c_<v>_<train>_lr1_s<seed>.

    python3 steer_v2/exp10c_lora_expressivity/finetune_vertex.py --start <ckpts>/exp08_cond_s42 --vertex U2 --train lora --seed 42
"""
import argparse
import json
import os
import sys
import time

import torch
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp08_steer_preference"))
from common import DATA, PREFS, load, reference_embeddings, lam_key            # noqa: E402
from train import objective, critic_step, eval_objective, EvalViews, dw_ratio, LORA_KEYS   # noqa: E402
from common import LORA_LR_MULT                                                # noqa: E402
from pareto_ssl.datasets import TrifeatureTrainDataset, N_TRAIN, _EVAL         # noqa: E402
from pareto_ssl.benchmark import set_seed                                      # noqa: E402
from lib.paths import run_dir                                                  # noqa: E402

ENC_HEAD = ["enc_m1", "enc_m2", "proj_r1", "proj_r2", "proj_u1", "proj_u2"]


def trainable(n_module, n_param, mode):
    lora = any(s in n_param for s in LORA_KEYS)
    if mode == "lora":
        return lora
    if mode == "lora_heads":
        return lora or n_module.startswith("proj_")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", required=True, help="conditional checkpoint dir (best weights are loaded)")
    ap.add_argument("--vertex", choices=["R", "U1", "U2"], required=True)
    ap.add_argument("--train", choices=["lora", "lora_heads", "all"], required=True)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--lora-lr-mult", type=float, default=LORA_LR_MULT)
    a = ap.parse_args()
    set_seed(a.seed)
    m, start_cfg = load(a.start, "best", a.device)
    assert start_cfg["arm"] == "cond", "the start state must be a conditional model"
    sfx = "" if a.lora_lr_mult == LORA_LR_MULT else f"_lr{a.lora_lr_mult:g}"
    name = f"exp10c_{a.vertex}_{a.train}{sfx}_s{a.seed}"
    ck = run_dir("checkpoints", name)
    lam = PREFS[a.vertex]
    for v in m.values():
        v.train()
    named = []
    for k in ENC_HEAD:
        for n, p in m[k].named_parameters():
            p.requires_grad_(trainable(k, n, a.train))
            if p.requires_grad:
                named.append((n, p))
    groups = [{"params": [p for n, p in named if not any(s in n for s in LORA_KEYS)], "lr": a.lr},
              {"params": [p for n, p in named if any(s in n for s in LORA_KEYS)], "lr": a.lr * a.lora_lr_mult}]
    groups = [g for g in groups if g["params"]]
    opt = optim.AdamW(groups, weight_decay=1e-4)
    opt_c = optim.Adam(list(m["club_1"].parameters()) + list(m["club_2"].parameters()), lr=a.lr)
    sch, sch_c = (optim.lr_scheduler.CosineAnnealingLR(o, T_max=a.epochs) for o in (opt, opt_c))
    loader = DataLoader(TrifeatureTrainDataset(a.data), batch_size=a.batch_size, shuffle=True,
                        num_workers=4, pin_memory=True, drop_last=True)
    val_ds = EvalViews(a.data, N_TRAIN, N_TRAIN + 200)
    trn_ds = Subset(EvalViews(a.data, 0, N_TRAIN), list(range(0, N_TRAIN, 12)))
    report = [PREFS[n] for n in ("R", "U1", "U2", "C")]
    log = [dict(epoch=0, val=eval_objective(m, val_ds, [lam], False, report, a.device))]   # the start state
    best, t0 = (log[0]["val"]["total"], 0), time.time()
    for k in m:
        torch.save(m[k].state_dict(), ck / f"best_{k}.pth")
    for ep in range(1, a.epochs + 1):
        run, nb = 0.0, 0
        for views in loader:
            critic_step(m, opt_c, views, [lam], a.device)
            opt.zero_grad()
            loss, _ = objective(m, views, [lam], False, a.device)
            loss.backward(); opt.step()
            run += float(loss); nb += 1
        sch.step(); sch_c.step()
        rs, cs = torch.get_rng_state(), torch.cuda.get_rng_state_all()
        row = {"epoch": ep, "train_running": run / nb, "val": eval_objective(m, val_ds, [lam], False, report, a.device),
               "train_eval": eval_objective(m, trn_ds, [lam], False, report, a.device),
               "dw_m1": dw_ratio(m["enc_m1"]), "dw_m2": dw_ratio(m["enc_m2"])}
        torch.set_rng_state(rs); torch.cuda.set_rng_state_all(cs)
        log.append(row)
        if row["val"]["total"] < best[0]:
            best = (row["val"]["total"], ep)
            for k, v in m.items():
                torch.save(v.state_dict(), ck / f"best_{k}.pth")
        if ep % 10 == 0 or ep == 1:
            print(f"{name} ep{ep:3d} train {row['train_running']:.4f} val {row['val']['total']:.4f} (start {log[0]['val']['total']:.4f}) "
                  f"best@{best[1]}  {time.time() - t0:.0f}s", flush=True)
        json.dump(log, open(ck / "train_log.json", "w"))
    for k, v in m.items():
        torch.save(v.state_dict(), ck / f"{k}.pth")
    recs = json.load(open(os.path.join(a.data, "metadata.json")))[N_TRAIN:N_TRAIN + 16]
    x1 = torch.stack([_EVAL(Image.open(os.path.join(a.data, r["M1_path"])).convert("RGB")) for r in recs]).to(a.device)
    x2 = torch.stack([_EVAL(Image.open(os.path.join(a.data, r["M2_path"])).convert("RGB")) for r in recs]).to(a.device)
    for v in m.values():
        v.eval()
    torch.save(reference_embeddings(m, x1, x2), ck / "ref_final.pt")
    for k in m:
        m[k].load_state_dict(torch.load(ck / f"best_{k}.pth", map_location=a.device, weights_only=True))
    torch.save(reference_embeddings(m, x1, x2), ck / "ref_best.pt")
    n_tr = sum(p.numel() for _, p in named)
    cfg = dict(start_cfg)
    cfg.update(vars(a))
    cfg.update(name=name, arm="cond", train_lam=lam, start=os.path.abspath(a.start), start_name=start_cfg["name"],
               trainable=a.train, n_trainable=n_tr, best_epoch=best[1], best_val=best[0], start_val=log[0]["val"]["total"],
               minutes=(time.time() - t0) / 60, objective=f"fixed-arm loss at {lam_key(lam)}",
               ref_images="metadata.json records N_TRAIN..N_TRAIN+16 (validation)", command=" ".join(sys.argv))
    json.dump(cfg, open(ck / "config.json", "w"), indent=2)
    print(f"-> {ck}  trainable {n_tr:,}  best epoch {best[1]}  val {best[0]:.4f} (start {log[0]['val']['total']:.4f})")


if __name__ == "__main__":
    main()

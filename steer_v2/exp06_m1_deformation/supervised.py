"""Exp06 supervised reference on M1 (exp07: also M2 and U2 via --mod/--target/--phase): exp03 supervised.py (same Net, optimiser, budget,
augmentations), plus what exp06 asks for:

    test (200, protocol split) and held-out (2000 extra records, diagnostic) realizations
    eval augs: clean, simclr (= datasets._AUG, the full SSL pipeline), crop, flip, jitter,
               grey (its components) + translate, cutout (stress tests, NOT in the pipeline)
               + m1safe (a PROPOSED label-preserving pipeline, see M1SAFE)
    per-class accuracy and confusion matrix, clean and simclr, on held-out
    predictions saved with every label, so R accuracy can be broken down by U1

    python steer_v2/exp06_m1_deformation/supervised.py --data <ds> --tag A --arch alexnet --train-aug simclr --target U1
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import transforms as T

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp03_texture_redesign"))
from supervised import M2 as ImgSet, Net, EVAL_AUGS, _TT, _AUG, _EVAL, N_TRAIN, N_TEST   # noqa: E402
from lib.paths import out_dir                                                              # noqa: E402

_WHITE = (255, 255, 255)
AUGS = dict(EVAL_AUGS)
AUGS["translate"] = T.Compose([T.Resize(224), T.RandomAffine(0, translate=(0.1, 0.1), fill=_WHITE)] + _TT)
AUGS["cutout"] = T.Compose([T.Resize(224)] + _TT + [T.RandomErasing(p=1.0, scale=(0.02, 0.1), value=0)])
# PROPOSED label-preserving variant of the SSL pipeline for M1 (not used by STEER): the
# RandomResizedCrop (which can cut the diagnostic part of the outline away) is replaced by a
# zoom-out/shift that keeps the whole silhouette in view; flip, jitter, greyscale unchanged.
M1SAFE = T.Compose([T.RandomAffine(0, translate=(0.08, 0.08), scale=(0.75, 1.0), fill=_WHITE), T.Resize(224),
                    T.RandomHorizontalFlip(),
                    T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8), T.RandomGrayscale(p=0.2)] + _TT)
AUGS["m1safe"] = M1SAFE
# exp15 (colour U1): geometry-only and a PROPOSED colour-preserving variant of the SSL pipeline (no greyscale, no hue
# jitter); evaluated next to the STEER pipeline, never substituted for it.
NOCOLOR = T.Compose([T.RandomResizedCrop(224, scale=(0.5, 1.0)), T.RandomHorizontalFlip()] + _TT)
COLORSAFE = T.Compose([T.RandomResizedCrop(224, scale=(0.5, 1.0)), T.RandomHorizontalFlip(),
                       T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.0)], p=0.8)] + _TT)
AUGS["nocolor"] = NOCOLOR
AUGS["colorsafe"] = COLORSAFE
# exp15 follow-up: the same colour-safe pipeline with a less aggressive crop (minimum area 0.8), and that crop alone
COLORSAFE08 = T.Compose([T.RandomResizedCrop(224, scale=(0.8, 1.0)), T.RandomHorizontalFlip(),
                         T.RandomApply([T.ColorJitter(0.4, 0.4, 0.4, 0.0)], p=0.8)] + _TT)
AUGS["colorsafe08"] = COLORSAFE08
AUGS["crop08"] = T.Compose([T.RandomResizedCrop(224, scale=(0.8, 1.0))] + _TT)
PASSES = {"clean": 1, "flip": 1, "grey": 1}
TRAIN_AUGS = {"none": _EVAL, "simclr": _AUG, "m1safe": M1SAFE, "nocolor": NOCOLOR, "colorsafe": COLORSAFE, "colorsafe08": COLORSAFE08}


@torch.no_grad()
def predict(net, ds, device):
    net.eval()
    out = []
    for x, _ in DataLoader(ds, batch_size=250, shuffle=False, num_workers=8):
        out.append(net(x.to(device)).argmax(1).cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--arch", default="alexnet", choices=["alexnet", "resnet18"])
    ap.add_argument("--train-aug", default="simclr", choices=sorted(TRAIN_AUGS))
    ap.add_argument("--target", default="U1", choices=["R", "U1", "U2"])
    ap.add_argument("--mod", default="M1", choices=["M1", "M2"], help="which image is classified")
    ap.add_argument("--phase", default="exp06")
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    a = ap.parse_args()
    recs = json.load(open(os.path.join(a.data, "metadata.json")))
    held = json.load(open(os.path.join(a.data, "metadata_heldout.json")))
    tr_recs, te_recs = recs[:N_TRAIN], recs[N_TRAIN + N_TEST:N_TRAIN + 2 * N_TEST]
    DS = lambda rr, tf: ImgSet(a.data, rr, tf, a.mod, a.target)
    n_cls = len({r[a.target] for r in recs})
    out = out_dir(a.phase, "supervised") / a.tag
    out.mkdir(parents=True, exist_ok=True)
    name = f"{a.arch}_{a.train_aug}_{a.mod}_{a.target}"
    te = {k: DS(te_recs, tf) for k, tf in AUGS.items()}
    he = {k: DS(held, AUGS[k]) for k in ("clean", "simclr", "colorsafe", "colorsafe08")}   # held-out: clean + full pipelines
    y_he = np.array([r[a.target] for r in held])
    res, preds = [], {}
    for seed in [int(s) for s in a.seeds.split(",")]:
        t0 = time.time()
        torch.manual_seed(seed); np.random.seed(seed)
        dl = DataLoader(DS(tr_recs, TRAIN_AUGS[a.train_aug]), batch_size=a.batch_size, shuffle=True,
                        num_workers=8, drop_last=True, persistent_workers=True)
        net = Net(a.arch, n_cls).to(a.device)
        opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs * len(dl))
        for ep in range(a.epochs):
            net.train()
            tot = cor = 0
            for x, y in dl:
                x, y = x.to(a.device), y.to(a.device)
                logit = net(x)
                loss = F.cross_entropy(logit, y)
                opt.zero_grad(); loss.backward(); opt.step(); sched.step()
                tot += len(y); cor += (logit.argmax(1) == y).sum().item()
            if (ep + 1) % 10 == 0:
                print(f"  {a.tag} {name} s{seed} ep{ep+1} loss {loss.item():.3f} train-acc {cor/tot:.3f}", flush=True)
        y_te = np.array([r[a.target] for r in te_recs])
        y_tr = np.array([r[a.target] for r in tr_recs])
        row = dict(tag=a.tag, arch=a.arch, train_aug=a.train_aug, mod=a.mod, target=a.target, seed=seed,
                   train_acc_last_epoch=cor / tot,
                   train_clean=float((predict(net, DS(tr_recs, _EVAL), a.device) == y_tr).mean()))
        for k, ds in te.items():
            torch.manual_seed(1000 + seed)
            row[f"test_{k}"] = float(np.mean([(predict(net, ds, a.device) == y_te).mean() for _ in range(PASSES.get(k, 10))]))
        for k, ds in he.items():
            torch.manual_seed(2000 + seed)
            p = predict(net, ds, a.device)
            preds[f"s{seed}_{k}"] = p
            row[f"heldout_{k}"] = float((p == y_he).mean())
            cm = np.zeros((n_cls, n_cls), int)
            np.add.at(cm, (y_he, p), 1)
            row[f"heldout_{k}_confusion"] = cm.tolist()
            row[f"heldout_{k}_per_class"] = (cm.diagonal() / np.maximum(cm.sum(1), 1)).round(4).tolist()
        row["minutes"] = (time.time() - t0) / 60
        res.append(row)
        print(json.dumps({k: v for k, v in row.items() if "confusion" not in k}), flush=True)
        json.dump(res, open(out / f"{name}.json", "w"), indent=2)
        np.savez_compressed(out / f"{name}_heldout_preds.npz", **preds,
                            **{f"label_{f}": np.array([r[f] for r in held]) for f in ("R", "U1", "U2")})
    print(f"-> {out}")


if __name__ == "__main__":
    main()

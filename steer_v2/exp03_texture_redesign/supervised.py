"""Supervised reference + augmentation check for U2, on held-out realizations.

Train an encoder + linear head from scratch to predict U2 from the M2 image of the
2400 TRAIN records; evaluate on the 200 TEST records, whose textures are new
realizations (in the original dataset they are copies of training templates).

    --train-aug none    clean images (_EVAL)
    --train-aug simclr  the SSL training augmentation of M2 (datasets._AUG)
Evaluated on clean test images and on test images under the SSL augmentation and
each of its components (crop, flip, colour jitter, greyscale), 10 passes each.
Label preserved  <=>  the simclr-trained model is as accurate on augmented as on
clean images, and the clean-trained model does not collapse under augmentation.

    python steer_v2/exp03_texture_redesign/supervised.py --data <dir> --tag <name> --arch resnet18 --train-aug simclr
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms as T

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
V1_ROOT = os.path.abspath(os.environ.get("STEER_V1_ROOT", ROOT))
sys.path.insert(0, os.path.join(V1_ROOT, "pareto_ssl"))
sys.path.insert(0, os.path.join(ROOT, "steer_v2"))
sys.path.insert(0, os.path.join(ROOT, "steer_v2", "exp02_architecture_audit"))
from datasets import _AUG, _EVAL, _NORM, N_TRAIN, N_TEST   # noqa: E402
from encoders import build                                  # noqa: E402
from lib.paths import out_dir                               # noqa: E402

_TT = [T.ToTensor(), _NORM]
EVAL_AUGS = {
    "clean": _EVAL,
    "simclr": _AUG,
    "crop": T.Compose([T.RandomResizedCrop(224, scale=(0.5, 1.0))] + _TT),
    "flip": T.Compose([T.Resize(224), T.RandomHorizontalFlip(1.0)] + _TT),
    "jitter": T.Compose([T.Resize(224), T.ColorJitter(0.4, 0.4, 0.4, 0.1)] + _TT),
    "grey": T.Compose([T.Resize(224), T.RandomGrayscale(1.0)] + _TT),
}


class M2(Dataset):
    """One modality's images (default M2) with one label (default U2)."""
    def __init__(self, data, recs, tf, mod="M2", target="U2"):
        self.ims = [Image.open(os.path.join(data, r[f"{mod}_path"])).convert("RGB") for r in recs]
        for im in self.ims:
            im.load()
        self.y = [r[target] for r in recs]
        self.tf = tf

    def __len__(self):
        return len(self.y)

    def __getitem__(self, i):
        return self.tf(self.ims[i]), self.y[i]


class Net(nn.Module):
    def __init__(self, arch, n_classes=10):
        super().__init__()
        self.enc = build(arch, 512)               # L2-normalised 512-d, as in the probes
        self.head = nn.Linear(512, n_classes)

    def forward(self, x):
        return self.head(self.enc(x) * 16.0)       # fixed scale: logits from a unit vector


@torch.no_grad()
def evaluate(net, ds, device, passes):
    net.eval()
    accs = []
    for _ in range(passes):
        dl = DataLoader(ds, batch_size=200, shuffle=False, num_workers=8)
        c = n = 0
        for x, y in dl:
            c += (net(x.to(device)).argmax(1).cpu() == y).sum().item(); n += len(y)
        accs.append(c / n)
    return float(np.mean(accs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--arch", default="resnet18", choices=["alexnet", "resnet18", "smallcnn"])
    ap.add_argument("--train-aug", default="simclr", choices=["none", "simclr"])
    ap.add_argument("--seeds", default="42,43,44")
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--phase", default="exp03")
    ap.add_argument("--mod", default="M2", choices=["M1", "M2"])
    ap.add_argument("--target", default="U2", choices=["R", "U1", "U2"])
    a = ap.parse_args()
    MX = lambda recs_, tf: M2(a.data, recs_, tf, a.mod, a.target)
    suffix = "" if (a.mod, a.target) == ("M2", "U2") else f"_{a.mod}_{a.target}"
    recs = json.load(open(os.path.join(a.data, "metadata.json")))
    tr_recs, te_recs = recs[:N_TRAIN], recs[N_TRAIN + N_TEST:N_TRAIN + 2 * N_TEST]
    out = out_dir(a.phase, "supervised") / a.tag
    out.mkdir(parents=True, exist_ok=True)
    res = []
    for seed in [int(s) for s in a.seeds.split(",")]:
        t0 = time.time()
        torch.manual_seed(seed); np.random.seed(seed)
        tr = MX(tr_recs, _AUG if a.train_aug == "simclr" else _EVAL)
        dl = DataLoader(tr, batch_size=a.batch_size, shuffle=True, num_workers=8, drop_last=True,
                        persistent_workers=True)
        net = Net(a.arch, len({r[a.target] for r in recs})).to(a.device)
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
                print(f"  {a.tag} {a.arch} aug={a.train_aug} s{seed} ep{ep+1} loss {loss.item():.3f} train-acc {cor/tot:.3f}", flush=True)
        row = dict(tag=a.tag, arch=a.arch, train_aug=a.train_aug, mod=a.mod, target=a.target, seed=seed,
                   train_acc_last_epoch=cor / tot, train_clean=evaluate(net, MX(tr_recs[:600], _EVAL), a.device, 1))
        te = {k: MX(te_recs, tf) for k, tf in EVAL_AUGS.items()}
        for k, ds in te.items():
            row[f"test_{k}"] = evaluate(net, ds, a.device, 1 if k in ("clean", "flip", "grey") else 10)
        row["minutes"] = (time.time() - t0) / 60
        res.append(row)
        print(json.dumps(row), flush=True)
        json.dump(res, open(out / f"{a.arch}_{a.train_aug}{suffix}.json", "w"), indent=2)
    print(f"-> {out}")


if __name__ == "__main__":
    main()

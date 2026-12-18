"""Experiment 34, Phase C -- supervised reference models for the task-by-modality accessibility matrix.

The SAME encoder architectures as the SSL models (V1's `_make_encoders`, plain variant: no adapters), trained end-to-end
with labels from M1 alone, M2 alone, or both (concatenation of the two 40-d encoder outputs), with a linear head:
  mosei_multitask : one model per input configuration predicts the 5 usable tasks jointly (5 binary logits, BCE; label =
                    score > 0, the definition of mosei_multitask.py)
  avmnist         : 10-class cross-entropy
AdamW lr 3e-4, wd 1e-4, batch 128, no augmentation, at most --epochs epochs, early stopping on the mean VALIDATION accuracy
(patience 6); the test split is read once, at the selected epoch. Reports per task: test accuracy, balanced accuracy,
test cross-entropy in bits and the lower bound I(Y;Z) >= H(Y) - CE (H from the training labels).

    python3 steer_v2/exp34_real_specialists/supervised34.py --dataset mosei_multitask --inputs both --seed 42 --out <dir>
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import balanced_accuracy_score
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp31_real_world")]
import train_mb_v2 as TR                                     # noqa: E402  (V1 code on sys.path via its common.py)
MB = TR.MB


def loaders(ds, bs):
    if ds == "mosei_multitask":
        from pareto_ssl.multibench.mosei_multitask import MoseiMultitask, collate_probe
        from pareto_ssl.multibench.multitask_registry import usable_tasks
        from pareto_ssl.multibench.mosei_multitask import task_index
        root = MB._image_root(ds)
        mk = lambda sp: MoseiMultitask(root, sp, modalities=MB.MODALITIES, task=None)                      # noqa: E731
        tasks = usable_tasks(ds); idx = [task_index(t) for t in tasks]
        coll = collate_probe
    else:
        from pareto_ssl.multibench.image_backends import _build_dataset, _collate_probe
        root = MB._image_root(ds)
        mk = lambda sp: _build_dataset(ds, root, sp, ssl=False)                                               # noqa: E731
        tasks, idx, coll = ["digit"], None, _collate_probe
    out = {sp: DataLoader(mk(sp), batch_size=bs, shuffle=(sp == "train"), num_workers=4, drop_last=False, collate_fn=coll)
           for sp in ("train", "valid", "test")}
    return out, tasks, idx


def targets(y, ds, idx):
    return (y[:, idx] > 0).float() if ds == "mosei_multitask" else y.long()


@torch.no_grad()
def evaluate(model, loader, ds, idx, device, H):
    model.eval()
    logits, ys = [], []
    for X, y in loader:
        logits.append(model(X, device).cpu()); ys.append(targets(y, ds, idx))
    Z, Y = torch.cat(logits), torch.cat(ys)
    res = {}
    if ds == "mosei_multitask":
        for k in range(Y.shape[1]):
            p = torch.sigmoid(Z[:, k]); pred = (p > 0.5).float(); y = Y[:, k]
            ce = float(F.binary_cross_entropy(p.clamp(1e-7, 1 - 1e-7), y)) / math.log(2)
            res[k] = dict(acc=100 * float((pred == y).float().mean()), bacc=100 * balanced_accuracy_score(y.numpy(), pred.numpy()),
                          ce_bits=ce, I_lb_bits=H[k] - ce)
    else:
        pred = Z.argmax(1)
        ce = float(F.cross_entropy(Z, Y)) / math.log(2)
        res[0] = dict(acc=100 * float((pred == Y).float().mean()), bacc=100 * balanced_accuracy_score(Y.numpy(), pred.numpy()),
                      ce_bits=ce, I_lb_bits=H[0] - ce)
    return res


class Sup(nn.Module):
    def __init__(self, ds, inputs, n_out, device):
        super().__init__()
        self.enc_v, self.enc_t, _, _, _ = TR.build(ds, device, plain=True)
        self.inputs = inputs
        d = 40 * (2 if inputs == "both" else 1)
        self.head = nn.Linear(d, n_out).to(device)

    def forward(self, X, device):
        v, t = X[0].float().to(device), X[1].float().to(device)
        hs = []
        if self.inputs in ("M1", "both"):
            hs.append(self.enc_v(v))
        if self.inputs in ("M2", "both"):
            hs.append(self.enc_t(t))
        return self.head(torch.cat(hs, dim=-1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["mosei_multitask", "avmnist"]); ap.add_argument("--inputs", required=True, choices=["M1", "M2", "both"])
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=40); ap.add_argument("--patience", type=int, default=6); ap.add_argument("--max-batches", type=int, default=None)
    a = ap.parse_args()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    L, tasks, idx = loaders(a.dataset, 128)
    ytr = torch.cat([targets(y, a.dataset, idx) for _, y in L["train"]])
    if a.dataset == "mosei_multitask":
        pr = ytr.mean(0).clamp(1e-6, 1 - 1e-6)
        H = [float(-(p * torch.log2(p) + (1 - p) * torch.log2(1 - p))) for p in pr]
        n_out = len(tasks)
    else:
        pr = torch.bincount(ytr, minlength=10).float() / len(ytr)
        H = [float(-(pr[pr > 0] * torch.log2(pr[pr > 0])).sum())]; n_out = 10
    model = Sup(a.dataset, a.inputs, n_out, a.device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    best, best_state, bad, hist, t0 = -1.0, None, 0, [], time.time()
    for ep in range(1, a.epochs + 1):
        model.train()
        for bi, (X, y) in enumerate(L["train"]):
            if a.max_batches and bi == a.max_batches:
                break
            z = model(X, a.device); t = targets(y, a.dataset, idx).to(a.device)
            loss = F.binary_cross_entropy_with_logits(z, t) if a.dataset == "mosei_multitask" else F.cross_entropy(z, t)
            opt.zero_grad(); loss.backward(); opt.step()
        v = evaluate(model, L["valid"], a.dataset, idx, a.device, H)
        score = float(np.mean([r["acc"] for r in v.values()]))
        hist.append(dict(epoch=ep, val_mean_acc=score))
        if score > best:
            best, bad = score, 0
            best_state = {k: x.detach().clone() for k, x in model.state_dict().items()}; best_ep = ep
        else:
            bad += 1
            if bad >= a.patience:
                break
    model.load_state_dict(best_state)
    te, va = evaluate(model, L["test"], a.dataset, idx, a.device, H), evaluate(model, L["valid"], a.dataset, idx, a.device, H)
    res = dict(dataset=a.dataset, inputs=a.inputs, seed=a.seed, selected_epoch=best_ep, epochs_run=len(hist), H_bits=H, minutes=(time.time() - t0) / 60,
               tasks={tasks[k]: dict(test=te[k], valid=va[k]) for k in te}, history=hist,
               protocol="end-to-end supervised, same encoder architecture as SSL (plain), linear head, early stopping on validation")
    os.makedirs(a.out, exist_ok=True)
    fp = os.path.join(a.out, f"sup__{a.dataset}__{a.inputs}__s{a.seed}.json")
    json.dump(res, open(fp, "w"), indent=1)
    print(a.dataset, a.inputs, a.seed, {t: round(r["test"]["acc"], 2) for t, r in res["tasks"].items()}, "->", fp, flush=True)


if __name__ == "__main__":
    main()

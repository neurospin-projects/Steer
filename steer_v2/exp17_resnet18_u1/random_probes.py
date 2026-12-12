"""Exp17 test 1: the random-network floor of ResNet-18 vs AlexNet on the deformation benchmark (no training).

Randomly initialised encoders (pareto_ssl AlexNetEncoder(512) and common.ResNet18Encoder(512): torchvision ResNet-18 ->
Linear(512, 512) -> L2-normalise; eval mode, i.e. BatchNorm with its initial running statistics), seeds 42 / 43 / 44,
evaluation transform. Linear probes (probe_encoders.probe: StandardScaler + logistic, C on validation) of
U1 <- M1, R <- M1, U2 <- M2, R <- M2 fitted on train (2400) with 1, 25 or all labels per class (k-shot: draws 42-51),
reported on the held-out 3000 AND the test 200. Exp07 supervised references are printed alongside to give the
learning gap (supervised - random) per architecture.

    python3 steer_v2/exp17_resnet18_u1/random_probes.py
"""
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference"), os.path.join(HERE, "..", "exp07_final_benchmark")]
from common import DATA, ResNet18Encoder               # noqa: E402
from probe_encoders import Imgs, probe                 # noqa: E402
from pareto_ssl.networks import AlexNetEncoder         # noqa: E402
from pareto_ssl.datasets import N_TRAIN, N_TEST        # noqa: E402
from lib.paths import PHASES, out_dir                  # noqa: E402

TASKS = [("M1", "U1", 10), ("M1", "R", 15), ("M2", "U2", 10), ("M2", "R", 15)]
SUP = PHASES["exp07"] / "20261125_supervised" / "final"


@torch.no_grad()
def encode(enc, recs, key, device):
    return np.concatenate([enc(x.to(device)).cpu().numpy() for x in DataLoader(Imgs(DATA, recs, key), batch_size=250, num_workers=8)])


def supervised(arch, mod, f):
    p = SUP / f"{arch}_simclr_{mod}_{f}.json"
    return float(np.mean([r["heldout_clean"] for r in json.load(open(p))]) * 100) if p.exists() else None


def main():
    out = out_dir("exp17", "random_probes")
    recs = json.load(open(os.path.join(DATA, "metadata.json"))); held = json.load(open(os.path.join(DATA, "metadata_heldout.json")))
    S = {"train": recs[:N_TRAIN], "val": recs[N_TRAIN:N_TRAIN + N_TEST], "test": recs[N_TRAIN + N_TEST:N_TRAIN + 2 * N_TEST], "heldout": held}
    res = {}
    for arch in ("alexnet", "resnet18"):
        for seed in (42, 43, 44):
            torch.manual_seed(seed)
            enc = (AlexNetEncoder(512) if arch == "alexnet" else ResNet18Encoder(512)).cuda().eval()
            F = {mod: {s: encode(enc, rr, f"{mod}_path", "cuda") for s, rr in S.items()} for mod in ("M1", "M2")}
            for mod, f, nc in TASKS:
                y = {s: np.array([r[f] for r in rr]) for s, rr in S.items()}
                tests = {"heldout": (F[mod]["heldout"], y["heldout"]), "test": (F[mod]["test"], y["test"])}
                row = res.setdefault(f"{arch}|{f}<-{mod}", {})
                for k in (1, 25, 0):
                    if k:
                        rr = [probe(F[mod]["train"], y["train"], F[mod]["val"], y["val"], tests, k=k, draw=d) for d in range(42, 52)]
                        v = {t: float(np.mean([r[t] for r in rr])) * 100 for t in tests}
                    else:
                        r = probe(F[mod]["train"], y["train"], F[mod]["val"], y["val"], tests, k=0, n_cls=nc)
                        v = {t: r[t] * 100 for t in tests}
                    row.setdefault(f"k{k or 'full'}", []).append(v)
            print(arch, seed, "done", flush=True)
    L = ["# EXP17 test 1 — random-network floor, ResNet-18 vs AlexNet (deformation benchmark, no training)", "",
         "Mean of 3 random seeds; 1- and 25-shot = mean of 10 draws. Held-out 3000 / test 200. `supervised` = Exp07 supervised "
         "reference (held-out, clean, trained with the SSL augmentation); `gap` = supervised - random full-label (held-out).", "",
         "| task | arch | 1-shot | 25-shot | full | supervised | gap |", "|---|---|---|---|---|---|---|"]
    for mod, f, _ in TASKS:
        for arch in ("alexnet", "resnet18"):
            row = res[f"{arch}|{f}<-{mod}"]
            cell = {k: "{:.1f} / {:.1f}".format(np.mean([v["heldout"] for v in row[k]]), np.mean([v["test"] for v in row[k]])) for k in row}
            sup = supervised(arch, mod, f)
            full_h = np.mean([v["heldout"] for v in row["kfull"]])
            L.append(f"| {f} <- {mod} | {arch} | {cell['k1']} | {cell['k25']} | {cell['kfull']} | "
                     f"{'-' if sup is None else f'{sup:.1f}'} | {'-' if sup is None else f'{sup - full_h:+.1f}'} |")
    open(out / "EXP17_test1_random_floor_resnet18_vs_alexnet.md", "w").write("\n".join(L) + "\n")
    json.dump(res, open(out / "random_probes.json", "w"), indent=1)
    print("\n".join(L)); print("->", out)


if __name__ == "__main__":
    main()

"""STEER V2 -- Experiment 2: architecture audit with random, frozen encoders.

Same protocol as exp01, only the encoder class changes (see encoders.py). Per
seed, two independently initialised encoders of one architecture (M1, M2), frozen,
probed on three fixed representations: m1 (512), m2 (512), concat (1024).

Two probe budgets, both benchmark._probe (StandardScaler, C on an internal split,
LogisticRegression):
    k=1  one exemplar per class, matched draws 42..51 (as exp01)
    k=0  full supervision, all 2400 train pairs (deterministic, one "draw")
k=0 answers "do random features saturate the task"; k=1 is the exp01 regime.

Also logged per seed: parameter count and the effective rank of the m1/m2 test
features, to see whether an architecture wins by keeping more directions.

Outputs: icml_outputs/exp02_architecture_audit/<date>_<tag>/<arch>/
"""

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
V1_ROOT = os.path.abspath(os.environ.get("STEER_V1_ROOT", ROOT))
sys.path.insert(0, os.path.join(V1_ROOT, "pareto_ssl"))
sys.path.insert(0, os.path.join(ROOT, "steer_v2"))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import datasets                                          # noqa: E402
from datasets import PairProbeDataset, TASKS             # noqa: E402
from benchmark import _probe                             # noqa: E402
from lib.paths import out_dir, run_dir                   # noqa: E402
from encoders import ARCHS, build, n_params              # noqa: E402

FACTOR = {"share": "shape", "unique1": "deformation", "unique2": "texture"}
REPS = ("m1", "m2", "concat")


@torch.no_grad()
def extract(enc_m1, enc_m2, data_dir, task, split, batch_size, device, limit=None):
    ds = PairProbeDataset(data_dir, split=split, task=task)
    if limit:   # pairs are stored grouped by shape class: take an evenly spaced subset, not the head
        ds = Subset(ds, np.linspace(0, len(ds) - 1, limit).astype(int).tolist())
    dl = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4)
    z1, z2, ys = [], [], []
    for imgs, y in dl:
        z1.append(enc_m1(imgs[0].to(device)).cpu().numpy())
        z2.append(enc_m2(imgs[1].to(device)).cpu().numpy())
        ys.append(np.asarray(y))
    z1, z2 = np.concatenate(z1), np.concatenate(z2)
    return {"m1": z1, "m2": z2, "concat": np.concatenate([z1, z2], 1)}, np.concatenate(ys)


def eff_rank(z):
    s = np.linalg.svd(z - z.mean(0), compute_uv=False)
    p = s / s.sum()
    return float(np.exp(-(p * np.log(p + 1e-12)).sum()))


def sha(module):
    h = hashlib.sha256()
    for k, v in module.state_dict().items():
        h.update(k.encode()); h.update(v.cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arch", required=True, choices=sorted(ARCHS))
    ap.add_argument("--data-dir", default="CoMM/data/tri15_corr00")
    ap.add_argument("--seeds", default="42,43,44,45,46")
    ap.add_argument("--draws", default="42,43,44,45,46,47,48,49,50,51")
    ap.add_argument("--k-shots", default="1,0", help="0 = full supervision")
    ap.add_argument("--latent-dim", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--pair", default="M1,M2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="tri15_corr00")
    ap.add_argument("--smoke", action="store_true",
                    help="1 seed, 1 draw, k=1, 512 train / 128 evenly spaced test pairs; checks the pipeline only")
    a = ap.parse_args()

    os.chdir(V1_ROOT)
    datasets.set_pair(a.pair)
    seeds = [int(s) for s in a.seeds.split(",")]
    draws = [int(d) for d in a.draws.split(",")]
    kshots = [int(k) for k in a.k_shots.split(",")]
    lim_tr = lim_te = None
    if a.smoke:
        seeds, draws, kshots, lim_tr, lim_te = seeds[:1], draws[:1], [1], 512, 128
        a.tag = "SMOKE_" + a.tag
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    out = out_dir("exp02", a.tag) / a.arch
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(a), open(out / "config.json", "w"), indent=2)
    print(f"out: {out}\nV1 code/data (read-only): {V1_ROOT}")

    rows, diag = [], []
    for seed in seeds:
        t0 = time.time()
        torch.manual_seed(seed)
        enc_m1 = build(a.arch, a.latent_dim).to(a.device).eval()
        enc_m2 = build(a.arch, a.latent_dim).to(a.device).eval()
        for p in list(enc_m1.parameters()) + list(enc_m2.parameters()):
            p.requires_grad_(False)
        if not a.smoke:
            ck = run_dir("checkpoints", f"exp02_{a.arch}_s{seed}")
            torch.save(enc_m1.state_dict(), ck / "enc_0.pth")
            torch.save(enc_m2.state_dict(), ck / "enc_1.pth")
        h1, h2 = sha(enc_m1), sha(enc_m2)

        for task in TASKS:
            tr, tr_y = extract(enc_m1, enc_m2, a.data_dir, task, "train", a.batch_size, a.device, lim_tr)
            te, te_y = extract(enc_m1, enc_m2, a.data_dir, task, "test", a.batch_size, a.device, lim_te)
            if task == TASKS[0]:
                diag.append(dict(seed=seed, n_params=n_params(enc_m1),
                                 eff_rank_m1=eff_rank(te["m1"]), eff_rank_m2=eff_rank(te["m2"])))
                print(f"  s{seed} params {diag[-1]['n_params']:,}  eff-rank m1 {diag[-1]['eff_rank_m1']:.1f}  m2 {diag[-1]['eff_rank_m2']:.1f}")
            for k in kshots:
                for rep in REPS:
                    for d in (draws if k > 0 else [None]):
                        acc = _probe(tr[rep], tr_y, te[rep], te_y, k_shot=k,
                                     subsample_seed=d if d is not None else 42)
                        rows.append(dict(arch=a.arch, seed=seed, task=task, factor=FACTOR[task],
                                         k_shot=k, rep=rep, draw=d, acc=float(acc),
                                         n_classes=int(len(np.unique(tr_y))),
                                         enc_m1_sha=h1, enc_m2_sha=h2))
                    accs = [r["acc"] for r in rows if (r["seed"], r["task"], r["rep"], r["k_shot"]) == (seed, task, rep, k)]
                    print(f"  s{seed} k={k} {FACTOR[task]:11s} {rep:6s} {np.mean(accs):.4f}")
        print(f"seed {seed} done in {time.time() - t0:.0f}s")
        with open(out / "cells.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        json.dump(diag, open(out / "diagnostics.json", "w"), indent=2)

    summ = {}
    for k in kshots:
        for task in TASKS:
            for rep in REPS:
                cell = lambda s: [r["acc"] for r in rows if (r["seed"], r["task"], r["rep"], r["k_shot"]) == (s, task, rep, k)]
                per_seed = [np.mean(cell(s)) for s in seeds]
                n_cls = next(r["n_classes"] for r in rows if r["task"] == task)
                summ[f"k{k}/{FACTOR[task]}/{rep}"] = dict(
                    mean=float(np.mean(per_seed)),
                    sd_seeds=float(np.std(per_seed, ddof=1)) if len(seeds) > 1 else 0.0,
                    mean_sd_draws=float(np.mean([np.std(cell(s)) for s in seeds])),
                    chance=1.0 / n_cls, per_seed=[float(x) for x in per_seed])
    json.dump(summ, open(out / "summary.json", "w"), indent=2)
    print(json.dumps({k: round(v["mean"] * 100, 2) for k, v in summ.items()}, indent=1))


if __name__ == "__main__":
    main()

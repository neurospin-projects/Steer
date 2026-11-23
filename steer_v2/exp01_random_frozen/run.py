"""STEER V2 -- Experiment 1: two random, frozen AlexNet encoders on Trifeature.

No projection head, no LoRA, no SSL training, no adaptive read-out. Each seed
draws two independently initialised AlexNetEncoders (M1, M2), freezes them, and
probes three fixed representations on every task:

    m1      enc_m1(M1)                      512-d
    m2      enc_m2(M2)                      512-d
    concat  [enc_m1(M1), enc_m2(M2)]        1024-d, fixed, identical for every task

Protocol = the original one: PairProbeDataset pairs, benchmark._probe at
k_shot=1 (StandardScaler, C chosen on an internal split, LogisticRegression).
Exemplar draws are MATCHED: draw d uses subsample_seed d for every encoder seed
and every representation, so all cells of one draw see the same exemplars.
Draws 42..51 include the paper's single draw (42).

Everything is written under icml_outputs/ via steer_v2/lib/paths.py.
"""

import argparse
import hashlib
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
# V1 code and data are read (never written) from STEER_V1_ROOT; locally that is
# this same tree, on Jean-Zay $SCRATCH/pareto_ssl_multibench.
V1_ROOT = os.path.abspath(os.environ.get("STEER_V1_ROOT", ROOT))
sys.path.insert(0, os.path.join(V1_ROOT, "pareto_ssl"))
sys.path.insert(0, os.path.join(ROOT, "steer_v2"))

from networks import AlexNetEncoder                      # noqa: E402
import datasets                                          # noqa: E402
from datasets import PairProbeDataset, TASKS             # noqa: E402
from benchmark import _probe                             # noqa: E402
from lib.paths import out_dir, run_dir                   # noqa: E402

FACTOR = {"share": "shape", "unique1": "deformation", "unique2": "texture"}
REPS = ("m1", "m2", "concat")


@torch.no_grad()
def extract(enc_m1, enc_m2, data_dir, task, split, batch_size, device):
    dl = DataLoader(PairProbeDataset(data_dir, split=split, task=task),
                    batch_size=batch_size, shuffle=False, num_workers=4)
    z1, z2, ys = [], [], []
    for imgs, y in dl:
        z1.append(enc_m1(imgs[0].to(device)).cpu().numpy())
        z2.append(enc_m2(imgs[1].to(device)).cpu().numpy())
        ys.append(np.asarray(y))
    z1, z2 = np.concatenate(z1), np.concatenate(z2)
    return {"m1": z1, "m2": z2, "concat": np.concatenate([z1, z2], 1)}, np.concatenate(ys)


def sha(module):
    h = hashlib.sha256()
    for k, v in module.state_dict().items():
        h.update(k.encode()); h.update(v.cpu().numpy().tobytes())
    return h.hexdigest()[:16]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default="CoMM/data/tri15_corr00")
    ap.add_argument("--seeds", default="42,43,44,45,46")
    ap.add_argument("--draws", default="42,43,44,45,46,47,48,49,50,51")
    ap.add_argument("--k-shot", type=int, default=1)
    ap.add_argument("--latent-dim", type=int, default=512)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--pair", default="M1,M2")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--tag", default="tri15_corr00_1shot")
    ap.add_argument("--phase", default="exp01",
                    help="output phase; outside exp01 the encoders are NOT saved (same seeds = the exp01 weights)")
    a = ap.parse_args()

    os.chdir(V1_ROOT)   # data dir is relative to the V1 tree
    datasets.set_pair(a.pair)
    seeds = [int(s) for s in a.seeds.split(",")]
    draws = [int(d) for d in a.draws.split(",")]
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

    out = out_dir(a.phase, a.tag)
    json.dump(vars(a), open(out / "config.json", "w"), indent=2)
    print(f"out: {out}\nV1 code/data (read-only): {V1_ROOT}")

    rows = []
    for seed in seeds:
        t0 = time.time()
        torch.manual_seed(seed)
        enc_m1 = AlexNetEncoder(a.latent_dim).to(a.device).eval()
        enc_m2 = AlexNetEncoder(a.latent_dim).to(a.device).eval()
        for p in list(enc_m1.parameters()) + list(enc_m2.parameters()):
            p.requires_grad_(False)
        if a.phase == "exp01":
            ck = run_dir("checkpoints", f"exp01_random_frozen_s{seed}")
            torch.save(enc_m1.state_dict(), ck / "enc_0.pth")
            torch.save(enc_m2.state_dict(), ck / "enc_1.pth")
        h1, h2 = sha(enc_m1), sha(enc_m2)

        for task in TASKS:
            tr, tr_y = extract(enc_m1, enc_m2, a.data_dir, task, "train", a.batch_size, a.device)
            te, te_y = extract(enc_m1, enc_m2, a.data_dir, task, "test", a.batch_size, a.device)
            for rep in REPS:
                for d in draws:
                    acc = _probe(tr[rep], tr_y, te[rep], te_y,
                                 k_shot=a.k_shot, subsample_seed=d)
                    rows.append(dict(seed=seed, task=task, factor=FACTOR[task],
                                     rep=rep, draw=d, acc=float(acc),
                                     n_classes=int(len(np.unique(tr_y))),
                                     enc_m1_sha=h1, enc_m2_sha=h2))
                accs = [r["acc"] for r in rows if r["seed"] == seed and r["task"] == task and r["rep"] == rep]
                print(f"  s{seed} {FACTOR[task]:11s} {rep:6s} {np.mean(accs):.4f} +- {np.std(accs):.4f} (draws)")
        print(f"seed {seed} done in {time.time() - t0:.0f}s")
        with open(out / "cells.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")

    # summary: per seed average the draws, then mean +- sd across seeds
    summ = {}
    for task in TASKS:
        for rep in REPS:
            per_seed = [np.mean([r["acc"] for r in rows if r["seed"] == s and r["task"] == task and r["rep"] == rep]) for s in seeds]
            draw_sd = [np.std([r["acc"] for r in rows if r["seed"] == s and r["task"] == task and r["rep"] == rep]) for s in seeds]
            n_cls = next(r["n_classes"] for r in rows if r["task"] == task)
            summ[f"{FACTOR[task]}/{rep}"] = dict(
                mean=float(np.mean(per_seed)), sd_seeds=float(np.std(per_seed, ddof=1)) if len(seeds) > 1 else 0.0,
                mean_sd_draws=float(np.mean(draw_sd)), chance=1.0 / n_cls, per_seed=[float(x) for x in per_seed])
    json.dump(summ, open(out / "summary.json", "w"), indent=2)

    lines = [f"Random frozen AlexNet x2, {a.k_shot}-shot, {len(seeds)} seeds x {len(draws)} matched draws",
             f"mean +- sd(seeds)   [mean sd over draws]   chance", ""]
    lines.append(f"{'':8s}" + "".join(f"{FACTOR[t]:>28s}" for t in TASKS))
    for rep in REPS:
        cells = [summ[f"{FACTOR[t]}/{rep}"] for t in TASKS]
        lines.append(f"{rep:8s}" + "".join(f"  {c['mean']*100:6.2f} +- {c['sd_seeds']*100:5.2f} [{c['mean_sd_draws']*100:5.2f}]  " for c in cells))
    lines.append(f"{'chance':8s}" + "".join(f"{summ[f'{FACTOR[t]}/m1']['chance']*100:26.2f}  " for t in TASKS))
    open(out / "summary.txt", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()

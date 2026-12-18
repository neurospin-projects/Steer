"""Experiment 35, Phase G (section 26), part 1 -- effective training signal per vertex under the EXACT preference schedule
of the trainers (no model, no data: the schedule is deterministic).

MultiBench STEER V2 (train_mb_v2): 15 grid preferences in every update (PrefCycle with M = 15 = full grid), power annealing
anneal_simplex(grid, tau, q = 1) with tau = step / (steps - 1). Trifeature STEER V2.0: PaLoRA schedule (exponent 5 t).
Per epoch: share of preference slots at a pure vertex (max coordinate >= 0.999) and near a vertex (>= 0.9), mean lambda_k
(loss weight of objective k), mean lambda_k^2 (LoRA adapters of family k receive gradient ~ forward coefficient x loss
weight = lambda_k^2), and the share of the U1 adapters' lambda^2-weighted signal that comes from the U1 vertex itself.
A fixed U1 specialist has 100 % of its signal at the U1 vertex.
    python3 steer_v2/exp35_club_strength/signal35.py --out <dir>
"""
import argparse
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.environ.get("STEER_V1_ROOT", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")))
from pareto_ssl.multibench.benchmark_multibench import anneal_simplex, simplex_grid        # noqa: E402

RUNS = {"mosei_multitask": (127, 200, "steer"), "avmnist": (429, 100, "steer"), "trifeature_v2": (18, 200, "palora")}


def prefs_at(schedule, grid, step, total):
    if schedule == "steer":
        return anneal_simplex(grid, min(1.0, step / max(1, total - 1)), 1.0, mode="power")
    return anneal_simplex(grid, min(1.0, (step + 1) / total), 1.0 / 5.0, mode="power")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", required=True); a = ap.parse_args()
    grid = simplex_grid(5)
    res = {}
    for name, (bpe, ep, sched) in RUNS.items():
        total = bpe * ep; rows = []
        for e in range(ep):
            P = np.array([p for s in range(e * bpe, (e + 1) * bpe) for p in prefs_at(sched, grid, s, total)])
            mx = P.max(1)
            u1v = (P[:, 1] >= 0.999)
            sq = P ** 2
            rows.append(dict(epoch=e + 1, vertex_share=float((mx >= 0.999).mean()), near_vertex_share=float((mx >= 0.9).mean()),
                             mean_lambda=P.mean(0).round(4).tolist(), mean_lambda_sq=sq.mean(0).round(4).tolist(),
                             u1_vertex_share_of_u1_adapter_signal=float(sq[u1v, 1].sum() / max(sq[:, 1].sum(), 1e-12)),
                             u2_vertex_share_of_u2_adapter_signal=float(sq[P[:, 2] >= 0.999, 2].sum() / max(sq[:, 2].sum(), 1e-12)),
                             r_vertex_share_of_r_adapter_signal=float(sq[P[:, 0] >= 0.999, 0].sum() / max(sq[:, 0].sum(), 1e-12))))
        res[name] = dict(batches_per_epoch=bpe, epochs=ep, schedule=sched, per_epoch=rows)
        f, l = rows[0], rows[-1]; mid = rows[len(rows) // 2]
        print(f"{name:15s} ({sched}) vertex slots {f['vertex_share']:.3f} -> {l['vertex_share']:.3f} | near-vertex {f['near_vertex_share']:.3f} -> {mid['near_vertex_share']:.3f} -> {l['near_vertex_share']:.3f} | "
              f"mean lambda {l['mean_lambda']} | mean lambda^2 {l['mean_lambda_sq']} | U1-vertex share of U1-adapter signal {f['u1_vertex_share_of_u1_adapter_signal']:.3f} -> {l['u1_vertex_share_of_u1_adapter_signal']:.3f}")
    os.makedirs(a.out, exist_ok=True)
    json.dump(res, open(os.path.join(a.out, "vertex_signal_schedule.json"), "w"))


if __name__ == "__main__":
    main()

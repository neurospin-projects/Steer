"""Exp10a step 2: preference-specific gradients of fixed model states on fixed minibatches, before and after the
annealing transformation (no training).

States: a fresh conditional initialisation (seed 42) and the Exp08 conditional best checkpoints (original STEER,
seeds 42-44). Preference sets (the 15 vectors the optimiser would average at that point of a schedule):
    grid          raw side-5 grid (= STEER at 100 %, = no annealing)
    steer@25/50   current STEER power annealing, Q = 1, at 25 / 50 % of training
    palora@25/50/100   official PaLoRA exponent 5 t at 25 / 50 / 100 % of training
Raw gradients only: the checkpoints carry no optimiser state, so the AdamW update is measured during training
(train.py --diag, step 4). Same 4 fixed training minibatches (training augmentation, drawn once with seed 0) for
every state and set; dropout masks identical across preferences.

    python3 steer_v2/exp10a_annealing_gradients/audit_checkpoints.py --ckpts <exp08_cond_s42> <...>
"""
import argparse
import json
import os
import sys

import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "exp08_steer_preference")]
from common import DATA, build, load                       # noqa: E402
from pareto_ssl.datasets import TrifeatureTrainDataset     # noqa: E402
from pareto_ssl.benchmark import set_seed                  # noqa: E402
from lib.paths import out_dir                              # noqa: E402
from gradlib import audit, GROUPS                          # noqa: E402
from schedule_audit import prefs as schedule_prefs, T      # noqa: E402

SETS = {"grid": ("fixed", 0.0), "steer@25": ("steer", 0.25), "steer@50": ("steer", 0.5),
        "palora@25": ("palora", 0.25), "palora@50": ("palora", 0.5), "palora@100": ("palora", 1.0)}
MAIN = ["backbone", "W", "lora_R", "lora_U1", "lora_U2", "heads"]


def fixed_batches(data, n, bs):
    set_seed(0)
    dl = DataLoader(TrifeatureTrainDataset(data), batch_size=bs, shuffle=True, num_workers=4, drop_last=True,
                    generator=torch.Generator().manual_seed(0))
    out = []
    for v in dl:
        out.append(v)
        if len(out) == n:
            break
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="*", default=[])
    ap.add_argument("--n-batches", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--date", default=None)
    a = ap.parse_args()
    out = out_dir("exp10a", "checkpoint_audit", date=a.date)
    batches = fixed_batches(DATA, a.n_batches, a.batch_size)
    set_seed(42)
    states = [("init_s42", build("cond", a.device))]
    for ck in a.ckpts:
        m, cfg = load(ck, "best", a.device)
        states.append((cfg["name"] + "_best", m))
    res = {}
    for name, m in states:
        res[name] = {}
        for sname, (sch, frac) in SETS.items():
            P = schedule_prefs(sch, min(T - 1, int(round(frac * (T - 1)))))
            res[name][sname] = audit(m, batches, a.device, P)
            g = res[name][sname]
            print(name, sname, " ".join(f"{k}:{g[k]['mean_vs_centroid']:.3f}" for k in MAIN if g.get(k)), flush=True)
        json.dump(res, open(out / "checkpoint_audit.json", "w"))
    trained = [n for n in res if not n.startswith("init")]

    def mean_over(names, s, k, path):
        vals = []
        for n in names:
            v = res[n][s].get(k)
            for p in path:
                v = None if v is None else v.get(p)
            if v is not None:
                vals.append(v)
        return sum(vals) / len(vals) if vals else None

    def f(x, d=3):
        return "–" if x is None else f"{x:.{d}f}"
    L = ["# EXP10a step 2 — gradients of fixed checkpoints, before and after the annealing transformation", "",
         f"{a.n_batches} fixed minibatches of {a.batch_size}. `trained` = mean over the Exp08 conditional best checkpoints "
         f"({', '.join(trained)}); `init` = fresh initialisation (seed 42). Raw gradients (no optimiser state in checkpoints). "
         "Full per-preference norms, 15×15 cosine matrices and vertex gradients in checkpoint_audit.json.", ""]
    for title, path, d in (("cos(mean preference gradient, centroid gradient)", ["mean_vs_centroid"], 3),
                           ("mean pairwise cosine between preference gradients", ["cos_mean"], 3),
                           ("share of negative preference pairs", ["neg_share"], 3),
                           ("preference-dependent direction share", ["dir_share"], 3),
                           ("shared / unique gradient magnitude ||ḡ|| / rms ||g_p − ḡ||", ["shared_unique_ratio"], 2)):
        L += [f"## {title}", "", "| preference set | " + " | ".join(f"{k} trained" for k in MAIN) + " | " + " | ".join(f"{k} init" for k in MAIN) + " |",
              "|---|" + "---|" * (2 * len(MAIN))]
        for s in SETS:
            L.append(f"| {s} | " + " | ".join(f(mean_over(trained, s, k, path), d) for k in MAIN) + " | "
                     + " | ".join(f(mean_over(["init_s42"], s, k, path), d) for k in MAIN) + " |")
        L.append("")
    s0 = "grid"
    L += ["## Vertex gradients at the raw grid (trained checkpoints): norm R / U1 / U2 and cosine with the mean gradient", "",
          "| group | ‖g_R‖ | ‖g_U1‖ | ‖g_U2‖ | cos(g_R, ḡ) | cos(g_U1, ḡ) | cos(g_U2, ḡ) | cos R−U1 | cos R−U2 | cos U1−U2 |", "|---|" + "---|" * 9]
    for k in GROUPS:
        L.append(f"| {k} | " + " | ".join(f(mean_over(trained, s0, k, ["vertex_norm", v]), 4) for v in ("R", "U1", "U2")) + " | "
                 + " | ".join(f(mean_over(trained, s0, k, ["vertex_vs_mean", v]), 2) for v in ("R", "U1", "U2")) + " | "
                 + " | ".join(f(mean_over(trained, s0, k, ["vertex_cos", v]), 2) for v in ("R-U1", "R-U2", "U1-U2")) + " |")
    L += ["", "## SSL-loss contributions to the mean gradient at the raw grid (trained): ‖ḡ_k‖/‖ḡ‖ (cos with ḡ); unweighted cosines at λ = C", "",
          "| group | L_R | L_U1 | L_U2 | cos L_R−L_U1 | cos L_R−L_U2 | cos L_U1−L_U2 |", "|---|---|---|---|---|---|---|"]
    for k in GROUPS:
        L.append(f"| {k} | " + " | ".join(f"{f(mean_over(trained, s0, k, ['comp_share', c]), 2)} ({f(mean_over(trained, s0, k, ['comp_cos_with_mean', c]), 2)})"
                                         for c in ("L_R", "L_U1", "L_U2")) + " | "
                 + " | ".join(f(mean_over(trained, s0, k, ["comp_cos_at_C", c]), 2) for c in ("R-U1", "R-U2", "U1-U2")) + " |")
    L += ["", "## Gradient norm per preference at the raw grid (trained, mean over checkpoints), grid order as in schedule_audit", ""]
    for k in MAIN:
        vals = [res[n][s0][k]["norm_per_pref"] for n in trained if res[n][s0].get(k)]
        if vals:
            mean = [sum(v[i] for v in vals) / len(vals) for i in range(len(vals[0]))]
            L.append(f"- {k}: " + ", ".join(f"{x:.4f}" for x in mean))
    open(out / "EXP10a_checkpoint_gradient_audit_before_after_annealing.md", "w").write("\n".join(L) + "\n")
    print("->", out)


if __name__ == "__main__":
    main()

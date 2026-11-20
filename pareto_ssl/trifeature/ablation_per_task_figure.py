#!/usr/bin/env python3
"""Per-task (R / U1 / U2) ablation table + component-contribution figure.

Four arms, 5 seeds, Trifeature. lambda enters STEER at two sites and the arms
vary them independently:

    arm         encoder W(lambda)   loss weights
    neither     off                 uniform        <- lambda absent from training
    loss_only   off                 lambda-wtd
    lora_only   on                  uniform
    full        on                  lambda-wtd     <- reported STEER

ACCURACY PER TASK. Each run probes a 15-point preference grid, so "the accuracy
of task t" needs an operating point. We report BEST-OVER-GRID, i.e.
max over the 15 preferences, because that is the operating point the method
claims: each task selects its own preference. Mean over the grid is also written
to the JSON as a robustness check (it shows the same pattern).

PAIRED DIFFERENCES. Seeds 42-46 are shared across arms, so every contrast is
computed per seed and then averaged. That is both correct and far more powerful
than differencing two independent means.

THE 2x2 DECOMPOSITION, computed per seed:
    main effect (A) LoRA = [(lora_only - neither) + (full - loss_only)] / 2
    main effect (B) loss = [(loss_only - neither) + (full - lora_only)] / 2
    interaction          = (full - lora_only) - (loss_only - neither)

Usage:
    python3 pareto_ssl/trifeature/ablation_per_task_figure.py
    python3 ... --parts_root <dir> --out <dir>
"""
import argparse
import json
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ARMS = ["neither", "loss_only", "lora_only", "full"]
LABEL = {"neither": "neither\n(λ absent)", "loss_only": "+ loss weights",
         "lora_only": "+ LoRA W(λ)", "full": "full STEER\n(both)"}
TASKS = [("R", "share"), ("U1", "unique1"), ("U2", "unique2")]
COLOR = {"neither": "#9e9e9e", "loss_only": "#4e79a7",
         "lora_only": "#e8883a", "full": "#2e7d32"}


def load(parts_root, arm, seed):
    p = os.path.join(parts_root, f"{arm}_s{seed}", "results.json")
    res = json.load(open(p))
    for v in res.values():
        if isinstance(v, dict) and "curve" in v:
            return v["curve"]
    raise RuntimeError(f"no curve in {p}")


def _ms(v):
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts_root", default="pareto_ssl/results_ablation_mech/_parts")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44, 45, 46])
    ap.add_argument("--out", default="pareto_ssl/results_ablation_mech/figures_20261029")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    S = args.seeds

    # best = per-seed max over the 15 preferences; avg = per-seed mean over them
    best = {a: {k: [max(load(args.parts_root, a, s)[c]) for s in S] for k, c in TASKS}
            for a in ARMS}
    avg = {a: {k: [st.mean(load(args.parts_root, a, s)[c]) for s in S] for k, c in TASKS}
           for a in ARMS}

    # ---- table ------------------------------------------------------------
    print(f"ablation: {len(ARMS)} arms x {len(S)} seeds   seeds={S}")
    print("\n=== best-over-grid accuracy per task (mean +- sd over seeds) ===")
    print(f"  {'arm':<12}" + "".join(f"{k:>20}" for k, _ in TASKS))
    for a in ARMS:
        print(f"  {a:<12}" + "".join(f"{_ms(best[a][k])[0]:>12.4f}+-{_ms(best[a][k])[1]:<7.4f}"
                                     for k, _ in TASKS))

    print("\n=== added accuracy vs `neither`, PAIRED per seed ===")
    print("  (n/5 = seeds where the component helped that task)")
    deltas = {}
    for a in ARMS[1:]:
        deltas[a] = {}
        cells = []
        for k, _ in TASKS:
            d = [best[a][k][i] - best["neither"][k][i] for i in range(len(S))]
            deltas[a][k] = d
            m, sd = _ms(d)
            cells.append(f"{m:>+9.4f}+-{sd:<6.4f}{sum(x > 0 for x in d)}/{len(S)}")
        print(f"  {a:<12}" + "  ".join(cells))

    # ---- 2x2 decomposition, per seed --------------------------------------
    eff = {}
    for k, _ in TASKS:
        A = [((best["lora_only"][k][i] - best["neither"][k][i])
              + (best["full"][k][i] - best["loss_only"][k][i])) / 2 for i in range(len(S))]
        Bm = [((best["loss_only"][k][i] - best["neither"][k][i])
               + (best["full"][k][i] - best["lora_only"][k][i])) / 2 for i in range(len(S))]
        I = [(best["full"][k][i] - best["lora_only"][k][i])
             - (best["loss_only"][k][i] - best["neither"][k][i]) for i in range(len(S))]
        eff[k] = {"lora_W": A, "loss_weights": Bm, "interaction": I}
    print("\n=== 2x2 effect decomposition (paired, mean +- sd) ===")
    for k, _ in TASKS:
        print(f"  {k:<4}" + "  ".join(
            f"{n}={_ms(eff[k][n])[0]:+.4f}+-{_ms(eff[k][n])[1]:.4f}"
            for n in ("lora_W", "loss_weights", "interaction")))

    # ---- figure -----------------------------------------------------------
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    x = range(len(TASKS))
    w = 0.2

    ax = axes[0]
    for j, a in enumerate(ARMS):
        m = [_ms(best[a][k])[0] for k, _ in TASKS]
        e = [_ms(best[a][k])[1] for k, _ in TASKS]
        ax.bar([i + (j - 1.5) * w for i in x], m, w, yerr=e, capsize=3,
               color=COLOR[a], label=LABEL[a].replace("\n", " "))
    ax.set_xticks(list(x)); ax.set_xticklabels([k for k, _ in TASKS])
    ax.set_ylabel("best-over-grid probe accuracy")
    ax.set_title("(a) accuracy per task")
    ax.legend(fontsize=7.5, loc="upper right")
    ax.grid(axis="y", alpha=.3, lw=.5)

    ax = axes[1]
    for j, a in enumerate(ARMS[1:]):
        m = [_ms(deltas[a][k])[0] for k, _ in TASKS]
        e = [_ms(deltas[a][k])[1] for k, _ in TASKS]
        ax.bar([i + (j - 1) * w for i in x], m, w, yerr=e, capsize=3,
               color=COLOR[a], label=LABEL[a].replace("\n", " "))
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(list(x)); ax.set_xticklabels([k for k, _ in TASKS])
    ax.set_ylabel("Δ accuracy vs λ-absent baseline")
    ax.set_title("(b) added accuracy per component\n(error bars crossing 0 = no effect)",
                 fontsize=10)
    ax.legend(fontsize=7.5)
    ax.grid(axis="y", alpha=.3, lw=.5)

    ax = axes[2]
    names = ["lora_W", "loss_weights", "interaction"]
    nice = {"lora_W": "W(λ) main", "loss_weights": "loss main", "interaction": "interaction"}
    cols = ["#e8883a", "#4e79a7", "#8e6ea8"]
    for j, n in enumerate(names):
        m = [_ms(eff[k][n])[0] for k, _ in TASKS]
        e = [_ms(eff[k][n])[1] for k, _ in TASKS]
        ax.bar([i + (j - 1) * 0.25 for i in x], m, 0.25, yerr=e, capsize=3,
               color=cols[j], label=nice[n])
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(list(x)); ax.set_xticklabels([k for k, _ in TASKS])
    ax.set_ylabel("effect size (accuracy)")
    ax.set_title("(c) 2×2 decomposition", fontsize=10)
    ax.legend(fontsize=7.5)
    ax.grid(axis="y", alpha=.3, lw=.5)

    fig.suptitle("STEER mechanism ablation on Trifeature — per-task accuracy, "
                 f"{len(S)} seeds (paired)", fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.out, f"ablation_per_task.{ext}"), dpi=200)

    json.dump({"seeds": S, "best_over_grid": best, "mean_over_grid": avg,
               "paired_delta_vs_neither": deltas, "decomposition_2x2": eff},
              open(os.path.join(args.out, "ablation_per_task.json"), "w"), indent=2)
    print(f"\nwrote {args.out}/ablation_per_task.{{png,pdf,json}}")


if __name__ == "__main__":
    main()

"""Exp10a step 1: what preference vectors does each schedule actually train on? (no model, no data)

Schedules over the same 15 side-5 grid points (train.py: 18 steps/epoch x 100 epochs = 1800 updates):
  steer    current STEER (train.py + benchmark.anneal_simplex, mode power, Q = 1):
           tau = step / (T - 1);  lam = g^tau / sum g^tau  (tau = 0 -> every point = centroid)
  fixed    the raw grid at every step (no annealing)
  palora   official PaLoRA (github.com/nik-dim/palora, src/callbacks/methods/utils/samplers.py AnnealingSampler,
           configs/general/ray_sampler/annealing.yaml mul = 5; src/trainer/base_trainer.py t = (step + 1) / T):
           lam = g^(5 t) / sum g^(5 t). The paper's Eq. 3 writes the exponent as tau / Q; the released config's
           mul = 5 corresponds to Q = 1/5.
Printed and plotted at 0, 25, 50, 75 and 100 % of training. Summaries per milestone: mean distance to the
centroid, mean max coordinate, mean entropy, and the LoRA routing ratio E[lam_R^2] / E[lam_R lam_U1] (how
specifically the R branch is trained by L_R rather than L_U1; same for the other branches by symmetry).

    python3 steer_v2/exp10a_annealing_gradients/schedule_audit.py
"""
import json
import os
import sys

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp08_steer_preference"))
import common                                                   # noqa: E402,F401  (sets the V1 path)
from pareto_ssl.benchmark import simplex_grid, anneal_simplex   # noqa: E402
from lib.paths import out_dir                                   # noqa: E402

T = 1800
GRID = simplex_grid(5)
PALORA_MUL = 5.0
FRACS = (0.0, 0.25, 0.5, 0.75, 1.0)


def prefs(schedule, step, total=T):
    """The 15 preference vectors used at optimisation step `step` (0-based) -- train.py's definition."""
    if schedule == "steer":
        return anneal_simplex(GRID, min(1.0, step / max(1, total - 1)), 1.0, mode="power")
    if schedule == "fixed":
        return list(GRID)
    if schedule == "palora":
        return anneal_simplex(GRID, min(1.0, (step + 1) / total), 1.0 / PALORA_MUL, mode="power")
    raise ValueError(schedule)


def summary(P):
    P = np.array(P)
    c = np.full(3, 1 / 3)
    ent = -(np.where(P > 0, P * np.log(np.clip(P, 1e-12, 1)), 0)).sum(1)
    return {"dist_to_centroid": float(np.linalg.norm(P - c, axis=1).mean()), "max_coord": float(P.max(1).mean()),
            "entropy": float(ent.mean()), "routing_ratio_R": float((P[:, 0] ** 2).mean() / max((P[:, 0] * P[:, 1]).mean(), 1e-12)),
            "mean_weights": P.mean(0).round(4).tolist()}


def main():
    out = out_dir("exp10a", "schedule_audit")
    res, L = {}, ["# EXP10a step 1 — preference vectors actually used by each schedule", "",
                  "Same 15 side-5 grid points; T = 1800 optimisation steps. `steer` = current code (Q = 1, τ = step/(T−1)); "
                  "`palora` = official release (exponent 5·t, t = (step+1)/T); `fixed` = raw grid.", ""]
    for s in ("steer", "fixed", "palora"):
        res[s] = {}
        L += [f"## {s}", "", "| grid point | " + " | ".join(f"{int(f * 100)}%" for f in FRACS) + " |", "|---|" + "---|" * len(FRACS)]
        mil = {f: prefs(s, min(T - 1, int(round(f * (T - 1))))) for f in FRACS}
        for i, g in enumerate(GRID):
            L.append(f"| ({g[0]:.2f}, {g[1]:.2f}, {g[2]:.2f}) | " + " | ".join("(" + ", ".join(f"{x:.2f}" for x in mil[f][i]) + ")" for f in FRACS) + " |")
        L += ["", "| milestone | mean distance to centroid | mean max coordinate | mean entropy | routing ratio E[λ_R²]/E[λ_R λ_U1] | mean weights |",
              "|---|---|---|---|---|---|"]
        for f in FRACS:
            sm = summary(mil[f]); res[s][f"{int(f * 100)}%"] = dict(prefs=[list(map(float, p)) for p in mil[f]], **sm)
            L.append(f"| {int(f * 100)}% | {sm['dist_to_centroid']:.3f} | {sm['max_coord']:.3f} | {sm['entropy']:.3f} | {sm['routing_ratio_R']:.2f} | {sm['mean_weights']} |")
        avg = [summary(prefs(s, t)) for t in range(0, T, 10)]
        res[s]["training_average"] = {k: float(np.mean([a[k] for a in avg])) for k in ("dist_to_centroid", "max_coord", "entropy", "routing_ratio_R")}
        L += [f"| average over training | {res[s]['training_average']['dist_to_centroid']:.3f} | {res[s]['training_average']['max_coord']:.3f} | "
              f"{res[s]['training_average']['entropy']:.3f} | {res[s]['training_average']['routing_ratio_R']:.2f} | |", ""]
    # figure: ternary scatter per schedule x milestone
    V = np.array([[0, 0], [1, 0], [0.5, np.sqrt(3) / 2]])       # R, U1, U2 corners
    fig, ax = plt.subplots(3, len(FRACS), figsize=(3.2 * len(FRACS), 9.2))
    for r, s in enumerate(("steer", "fixed", "palora")):
        for c, f in enumerate(FRACS):
            P = np.array(res[s][f"{int(f * 100)}%"]["prefs"]) @ V
            G = np.array(GRID) @ V
            a = ax[r, c]
            a.plot(*np.vstack([V, V[:1]]).T, color="0.6", lw=0.8)
            a.scatter(*G.T, s=14, facecolors="none", edgecolors="0.6", label="grid")
            a.scatter(*P.T, s=22, color=f"C{r}", label="used")
            for g, p in zip(G, P):
                a.plot([g[0], p[0]], [g[1], p[1]], color=f"C{r}", lw=0.5, alpha=0.6)
            a.scatter([0.5], [np.sqrt(3) / 6], marker="x", color="k", s=20)
            a.set_aspect("equal"); a.axis("off")
            a.set_title(f"{s} {int(f * 100)}%", fontsize=9)
            if c == 0:
                for v, n in zip(V, ("R", "U1", "U2")):
                    a.annotate(n, v, fontsize=8, ha="center", va="top" if v[1] == 0 else "bottom")
    ax[0, 0].legend(fontsize=6, loc="upper left")
    fig.suptitle("Preference vectors used at each training milestone (open = grid point, filled = used, x = centroid)")
    fig.tight_layout(); fig.savefig(out / "preference_schedules.png", dpi=130); plt.close(fig)
    open(out / "EXP10a_schedule_audit_steer_anneals_outward_like_palora_but_stops_at_the_grid.md", "w").write("\n".join(L) + "\n")
    json.dump(res, open(out / "schedule_audit.json", "w"), indent=1)
    print("\n".join(L)); print("->", out)


if __name__ == "__main__":
    main()

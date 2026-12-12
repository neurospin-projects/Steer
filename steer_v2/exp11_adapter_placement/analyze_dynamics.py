"""Exp11 dynamics: why do R and the unique objectives learn at different rates? (existing logs, checkpoints, probes only)

Runs: the conditional conv-adapter models B_late / B_all at 100 epochs (Exp11) and 200 epochs (Exp11b), seeds 42-44.
  1. Losses: train (eval-mode loss on 200 training records, `train_eval`) and validation (200 validation records) per
     component, each at its own vertex (L_R at lambda = R, L_U1 at lambda = U1, L_U2 at lambda = U2): curves, each
     component's best-validation epoch (raw and trailing-5 mean), the slope over the last 20 epochs, the
     generalisation gap (val - train) at the component minimum and at the end.
  2. Probes vs epoch at the checkpoints that exist (100 ep: best, final; 200 ep: best, cwes, final): R / U1 / U2 at their
     own vertex and at C, full / k = 25 / k = 1, held-out and small test separately.
  3. R geometry at the 200-epoch best (ep 50-72) vs cwes (ep 190-198) checkpoints, from the saved held-out encoder
     features at lambda = R: within-R and between-R cosine, R margin, and the share of between-class variance
     (Fisher ratio) -- does R information disappear, or does its class geometry change?
  4. Checkpoint rules computed from VALIDATION losses only (no probe, no test data): aggregate mean (current best_),
     component-wise early stopping (cwes), sum of component losses each divided by its own minimum (normalised),
     minimax normalised regret, final epoch. For each rule: selected epoch and every component's normalised regret
     (V_k(e) - min_k) / (V_k(start) - min_k) at that epoch. Probe values are shown only where the selected epoch
     coincides with a probed checkpoint; no rule is chosen on probe accuracy.
  5. U1 per seed and per preference at 200 vs 100 epochs (consistency; U1-specific vs uniform gain).

    python3 steer_v2/exp11_adapter_placement/analyze_dynamics.py --root icml_outputs/jeanzay --out <dir>
"""
import argparse
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp08_steer_preference"))
from common import PREFS, lam_key                              # noqa: E402

K = {c: lam_key(PREFS[c]) for c in ("R", "U1", "U2")}
RUNS = {"B_late_100": "exp11_cond_B_late_s{}", "B_all_100": "exp11_cond_B_all_s{}",
        "B_late_200": "exp11_cond_B_late_e200_s{}", "B_all_200": "exp11_cond_B_all_e200_s{}"}
PROBES = {"B_late_100": ("exp11_adapter_placement/20261211_probes", ("best", "final")),
          "B_all_100": ("exp11_adapter_placement/20261211_probes", ("best", "final")),
          "B_late_200": ("exp11_adapter_placement/20261211_e200_probes", ("best", "cwes", "final")),
          "B_all_200": ("exp11_adapter_placement/20261211_e200_probes", ("best", "cwes", "final"))}
ENC = {"R": ("m1", "R"), "U1": ("m1", "U1"), "U2": ("m2", "U2")}
SEEDS = (42, 43, 44)


def curves(log, split):
    return {c: np.array([r[split][K[c]] for r in log]) for c in K}


def ma(v, w=5):
    return np.array([v[max(0, i - w + 1):i + 1].mean() for i in range(len(v))])


def rules(log):
    V = curves(log, "val")
    n = len(log)
    tot = np.array([r["val"]["total"] for r in log])
    S = {c: ma(v) for c, v in V.items()}
    mins = {c: S[c].min() for c in S}
    start = {c: S[c][0] for c in S}
    reg = {c: (S[c] - mins[c]) / max(start[c] - mins[c], 1e-9) for c in S}
    on = {}
    for c in S:                                                    # cwes onset (0.2 % rule)
        best, be = np.inf, 0
        for i, x in enumerate(S[c]):
            if x < best * (1 - 0.002):
                best, be = x, i
        on[c] = be
    out = {"aggregate mean (current best_)": int(np.argmin(tot)),
           "cwes (latest component minimum)": int(max(on.values())),
           "normalised sum  Σ V_k / min V_k": int(np.argmin(sum(S[c] / mins[c] for c in S))),
           "minimax normalised regret": int(np.argmin(np.max(np.stack([reg[c] for c in S]), 0))),
           "final epoch": n - 1}
    return out, reg, on


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True, help="dir holding checkpoints/ and exp11_adapter_placement/ (the pulled tree)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    R_ = a.root
    L = ["# EXP11 dynamics tables — R vs unique-objective learning rates, checkpoint rules and U1 (existing runs only)", "",
         "Losses: each component at its own vertex (L_R at λ = R, …). `train` = eval-mode loss on 200 training records, `val` = 200 validation records. "
         "Epochs 1-based. No test data is used for any rule.", ""]
    logs = {f: {s: json.load(open(os.path.join(R_, "checkpoints", p.format(s), "train_log.json"))) for s in SEEDS} for f, p in RUNS.items()}
    # 1. curves + per-component statistics
    fig, ax = plt.subplots(2, 3, figsize=(16, 8.5))
    L += ["## 1. Per-component loss dynamics (mean over seeds)", "",
          "| run | component | best val epoch (raw / 5-ep mean) | val at min | val at end | Δval last 20 ep | train at end | gap (val − train) at min → end |",
          "|---|---|---|---|---|---|---|---|"]
    for r_, f in enumerate(("B_late_200", "B_all_200")):
        for c_, comp in enumerate(K):
            vs = np.array([curves(logs[f][s], "val")[comp] for s in SEEDS]); ts = np.array([curves(logs[f][s], "train_eval")[comp] for s in SEEDS])
            ep = np.arange(1, vs.shape[1] + 1)
            ax[r_, c_].plot(ep, vs.mean(0), label="validation", color="C3"); ax[r_, c_].plot(ep, ts.mean(0), label="train (eval mode)", color="C0")
            ax[r_, c_].fill_between(ep, vs.min(0), vs.max(0), color="C3", alpha=0.15); ax[r_, c_].fill_between(ep, ts.min(0), ts.max(0), color="C0", alpha=0.15)
            ax[r_, c_].set_title(f"{f}: L_{comp} at its own vertex"); ax[r_, c_].set_xlabel("epoch")
            if r_ == 0 and c_ == 0:
                ax[r_, c_].legend()
    for f in RUNS:
        for comp in K:
            rows = []
            for s in SEEDS:
                v, t = curves(logs[f][s], "val")[comp], curves(logs[f][s], "train_eval")[comp]
                e_raw, e_ma = int(np.argmin(v)), int(np.argmin(ma(v)))
                rows.append((e_raw + 1, e_ma + 1, v.min(), v[-1], v[-1] - v[-21], t[-1], v[e_ma] - t[e_ma], v[-1] - t[-1]))
            m = np.array(rows)
            L.append(f"| {f} | L_{comp} | {m[:, 0].mean():.0f} / {m[:, 1].mean():.0f} | {m[:, 2].mean():.3f} | {m[:, 3].mean():.3f} | {m[:, 4].mean():+.3f} | "
                     f"{m[:, 5].mean():.3f} | {m[:, 6].mean():+.3f} → {m[:, 7].mean():+.3f} |")
    fig.tight_layout(); fig.savefig(out / "loss_dynamics_200ep.png", dpi=130); plt.close(fig)
    L.append("")
    # 2. probes at available checkpoints
    prow = []
    for f, (pdir, whichs) in PROBES.items():
        for s in SEEDS:
            cfg = json.load(open(os.path.join(R_, "checkpoints", RUNS[f].format(s), "config.json")))
            ep_of = {"best": cfg["best_epoch"], "final": len(logs[f][s]), "cwes": cfg.get("cwes_epoch")}
            for w in whichs:
                fp = os.path.join(R_, pdir, f"{RUNS[f].format(s)}_{w}", "probes.json")
                if not os.path.exists(fp):
                    continue
                for x in json.load(open(fp)):
                    if (x.get("readout") or "enc") != "enc":
                        continue
                    prow.append(dict(run=f, seed=s, which=w, epoch=ep_of[w], lam=x["lam"], rep=x["rep"], factor=x["factor"], k=x["k"],
                                     draw=x["draw"], heldout=x["heldout"] * 100, test=x["test"] * 100))
    P = pd.DataFrame(prow)
    L += ["## 2. Probes vs epoch at the checkpoints that exist (encoder h; mean over seeds and draws; held-out | small test)", "",
          "| run | checkpoint | mean epoch | R@R all | R@R k=1 | U1@U1 all | U1@C all | U2@U2 all | U2@C all |", "|---|---|---|---|---|---|---|---|---|"]
    def pv(q, lam, f, k, col):
        rep, ff = ENC[f]
        z = q[(q.lam == K[lam] if lam != "C" else q.lam == lam_key(PREFS["C"])) & (q.rep == rep) & (q.factor == ff) & (q.k == k)]
        return np.nan if len(z) == 0 else z.groupby("seed")[col].mean().mean()
    for f in RUNS:
        for w in PROBES[f][1]:
            q = P[(P.run == f) & (P.which == w)]
            if len(q) == 0:
                continue
            cells = [f"{pv(q, l_, f_, k_, 'heldout'):.1f} \\| {pv(q, l_, f_, k_, 'test'):.1f}" for l_, f_, k_ in
                     (("R", "R", 0), ("R", "R", 1), ("U1", "U1", 0), ("C", "U1", 0), ("U2", "U2", 0), ("C", "U2", 0))]
            L.append(f"| {f} | {w} | {q.groupby('seed').epoch.first().mean():.0f} | " + " | ".join(cells) + " |")
    L.append("")
    # 3. R geometry from saved held-out features (200 ep: best vs cwes)
    held = json.load(open(os.path.join("icml_outputs/exp07_final_benchmark_ssl/dataset/trifeature_v2_A_C", "metadata_heldout.json")))
    Rl = np.array([r["R"] for r in held])
    L += ["## 3. R geometry at λ = R (held-out M1 features, 200 epochs): best (ep ≈ 50-72) vs cwes (ep ≈ 190-198)", "",
          "| run | checkpoint | within-R cos | between-R cos | R margin | between-class variance share (Fisher) |", "|---|---|---|---|---|---|"]
    for f in ("B_late_200", "B_all_200"):
        for w in ("best", "cwes"):
            vals = []
            for s in SEEDS:
                fp = os.path.join(R_, PROBES[f][0], f"{RUNS[f].format(s)}_{w}", "feats", f"{K['R']}.npz")
                if not os.path.exists(fp):
                    continue
                X = np.load(fp)["m1"].astype(np.float32); X = X / np.linalg.norm(X, axis=1, keepdims=True)
                rng = np.random.default_rng(0); i = rng.choice(len(X), 1500, replace=False)
                Z, r = X[i], Rl[i]; S = Z @ Z.T; iu = np.triu_indices(len(Z), 1); same = (r[:, None] == r[None])[iu]
                mu = np.stack([X[Rl == c].mean(0) for c in np.unique(Rl)]); g = X.mean(0)
                sb = sum((Rl == c).sum() * ((mu[j] - g) ** 2).sum() for j, c in enumerate(np.unique(Rl))); st = ((X - g) ** 2).sum()
                vals.append((S[iu][same].mean(), S[iu][~same].mean(), S[iu][same].mean() - S[iu][~same].mean(), sb / st))
            if vals:
                m = np.mean(vals, 0)
                L.append(f"| {f} | {w} | {m[0]:.3f} | {m[1]:.3f} | {m[2]:+.3f} | {m[3]:.3f} |")
    L.append("")
    # 4. checkpoint rules
    L += ["## 4. Checkpoint rules from validation losses only (one checkpoint per model, shared by every preference)", "",
          "Normalised regret of component k at epoch e = (V_k(e) − min V_k) / (V_k(start) − min V_k), trailing 5-epoch means; 0 = at its best, 1 = no progress.", "",
          "| run | rule | selected epoch (s42, s43, s44) | regret R | regret U1 | regret U2 |", "|---|---|---|---|---|---|"]
    for f in RUNS:
        sel = {}
        for s in SEEDS:
            ru, reg, _ = rules(logs[f][s])
            for nm, e in ru.items():
                sel.setdefault(nm, []).append((e, {c: reg[c][e] for c in reg}))
        for nm, lst in sel.items():
            L.append(f"| {f} | {nm} | {', '.join(str(e + 1) for e, _ in lst)} | " + " | ".join(f"{np.mean([r[c] for _, r in lst]):.2f}" for c in K) + " |")
    L += ["", "Loss scales at the 200-epoch component minima (why the aggregate is dominated by R): " + ", ".join(
          f"{c} {np.mean([ma(curves(logs['B_all_200'][s], 'val')[c]).min() for s in SEEDS]):.2f}" for c in K), ""]
    # 5. U1 per seed and preference
    L += ["## 5. U1 per seed (encoder h, full supervision): 200 ep (cwes) vs 100 ep (final), held-out | small test", "",
          "| run | seed | U1@R | U1@U1 | U1@U2 | U1@C | U1@U1 − U1@C |", "|---|---|---|---|---|---|---|"]
    for f200, f100, w200 in (("B_late_200", "B_late_100", "cwes"), ("B_all_200", "B_all_100", "cwes")):
        for f_, w in ((f100, "final"), (f200, w200)):
            for s in SEEDS:
                q = P[(P.run == f_) & (P.which == w) & (P.seed == s)]
                g = lambda lam, col: pv(q, lam, "U1", 0, col)                    # noqa: E731
                L.append(f"| {f_} {w} | {s} | " + " | ".join(f"{g(l_, 'heldout'):.1f} \\| {g(l_, 'test'):.1f}" for l_ in ("R", "U1", "U2", "C"))
                         + f" | {g('U1', 'heldout') - g('C', 'heldout'):+.1f} \\| {g('U1', 'test') - g('C', 'test'):+.1f} |")
    open(out / "EXP11_dynamics_tables.md", "w").write("\n".join(L) + "\n")
    print("\n".join(L)); print("->", out)


if __name__ == "__main__":
    main()

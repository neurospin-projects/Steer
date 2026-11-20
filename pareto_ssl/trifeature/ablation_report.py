#!/usr/bin/env python3
"""Aggregate the multi-shot STEER ablation into the paper table + one figure.

Input: the directory written by ablation_multishot.py.

WHAT IT REPORTS, per arm, at each shot setting (averaged over probe-subsampling
seeds first, then mean +- sd over pretrained seeds):

  R / U1 / U2     mean-over-grid AND best-over-grid accuracy.
                  BOTH are given on purpose. best-over-grid is a max over 15
                  noisy points, so it is upward-biased by exactly the amount of
                  noise in the curve -- at 1-shot the arm with the noisiest
                  curve wins the max for no modelling reason. mean-over-grid is
                  unbiased. Where the two disagree, believe the mean.
  front diameter  max pairwise distance between the 15 operating points in
                  (R, U1, U2) accuracy space. Measures how far the family of
                  representations spreads. Sensitive to the read-out, hence not
                  reported alone.
  cross-lambda    accuracy range across PINNED encoder preferences at fixed
  range           read-out. 0 by construction for the lambda-blind arms, so a
                  non-zero value is representation steering that the read-out
                  cannot manufacture.
  argmax lambda   the operating point each task selects.

THE FIVE CONTRASTS are computed paired per pretrained seed:
  Q1 loss_only - neither     what preference-weighting the loss adds alone
  Q2 lora_only - neither     what conditioning the encoder adds alone
  Q3 full - loss_only        encoder conditioning, given a weighted loss
  Q4 full - lora_only        loss weighting, given a conditioned encoder
  Q5 full - neither          the complete mechanism

Usage:
    python3 pareto_ssl/trifeature/ablation_report.py <reprobe_dir>
"""
import argparse
import glob
import itertools
import json
import os
import statistics as st

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

ARMS = ["neither", "loss_only", "lora_only", "full"]
NICE = {"neither": "Neither", "loss_only": "Loss-only",
        "lora_only": "LoRA-only", "full": "Full STEER"}
COLOR = {"neither": "#9e9e9e", "loss_only": "#4e79a7",
         "lora_only": "#e8883a", "full": "#2e7d32"}
TASKS = [("R", "share"), ("U1", "unique1"), ("U2", "unique2")]
QS = [("Q1", "loss_only", "neither"), ("Q2", "lora_only", "neither"),
      ("Q3", "full", "loss_only"), ("Q4", "full", "lora_only"),
      ("Q5", "full", "neither")]


def _ms(v):
    return (st.mean(v), st.stdev(v) if len(v) > 1 else 0.0)


def _front_diameter(curves):
    """Max pairwise distance between the 15 points in (R, U1, U2) space."""
    pts = list(zip(curves["share"], curves["unique1"], curves["unique2"]))
    return max(sum((a - b) ** 2 for a, b in zip(p, q)) ** 0.5
               for p, q in itertools.combinations(pts, 2))


def load(d):
    runs = {a: {} for a in ARMS}
    for f in sorted(glob.glob(os.path.join(d, "*_s*.json"))):
        r = json.load(open(f))
        if r.get("arm") in runs:
            runs[r["arm"]][r["seed"]] = r
    return runs


def per_seed_metrics(rec, shot):
    """Average over probe-subsampling seeds for one pretrained seed."""
    multi = rec["matched"]["multi"]
    keys = [k for k in multi if k.startswith(f"k{shot}_")]
    if not keys:
        return None
    prefs = rec["matched"]["preferences"]
    out = {}
    for name, col in TASKS:
        per = [multi[k][col] for k in keys]                 # [n_pseeds][15]
        avg = [st.mean(p[i] for p in per) for i in range(len(prefs))]
        out[f"{name}_mean"] = st.mean(avg)
        out[f"{name}_best"] = max(avg)
        out[f"{name}_argmax"] = tuple(round(x, 2) for x in prefs[avg.index(max(avg))])
        out[f"{name}_curve"] = avg
        out[f"{name}_noise"] = st.mean(
            [st.stdev([p[i] for p in per]) for i in range(len(prefs))]) if len(per) > 1 else 0.0
    out["front_diameter"] = _front_diameter(
        {c: out[f"{n}_curve"] for n, c in TASKS})
    # cross-lambda range: spread across pinned encoder preferences, fixed read-out
    rows = rec.get("cross", {})
    if rows:
        rng = []
        for name, col in TASKS:
            per_row = []
            for lbl, cur in rows.items():
                mk = [k for k in cur["multi"]]
                per_row.append([st.mean(cur["multi"][k][col][i] for k in mk)
                                for i in range(len(prefs))])
            rng.append(st.mean(max(r[i] for r in per_row) - min(r[i] for r in per_row)
                               for i in range(len(prefs))))
        out["cross_lambda_range"] = st.mean(rng)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root")
    ap.add_argument("--shots", nargs="+", type=int, default=[1, 5, 10, 0])
    ap.add_argument("--table_shot", type=int, default=10,
                    help="shot setting used for the headline table")
    args = ap.parse_args()
    runs = load(args.root)
    present = {a: sorted(runs[a]) for a in ARMS if runs[a]}
    if not present:
        print(f"no runs found under {args.root}")
        return
    print(f"root: {args.root}")
    for a in ARMS:
        print(f"  {NICE[a]:<12} pretrained seeds: {sorted(runs[a]) or '--'}")

    # M[shot][arm][metric] = list over pretrained seeds
    M = {}
    for shot in args.shots:
        M[shot] = {}
        for a in ARMS:
            rows = [per_seed_metrics(runs[a][s], shot) for s in sorted(runs[a])]
            rows = [r for r in rows if r]
            if rows:
                M[shot][a] = rows

    shot_name = {0: "full"}
    print("\n" + "=" * 100)
    print("A+B. PER-ARM METRICS (mean +- sd over pretrained seeds; probe seeds averaged first)")
    print("=" * 100)
    for shot in args.shots:
        if not M[shot]:
            continue
        print(f"\n--- {shot_name.get(shot, str(shot)+'-shot')} ---")
        print(f"  {'arm':<12}" + "".join(f"{n+' mean':>15}" for n, _ in TASKS)
              + f"{'front diam':>14}{'cross-λ rng':>14}{'probe noise':>13}")
        for a in ARMS:
            if a not in M[shot]:
                continue
            r = M[shot][a]
            cells = "".join(f"{_ms([x[f'{n}_mean'] for x in r])[0]:>9.4f}"
                            f"±{_ms([x[f'{n}_mean'] for x in r])[1]:<5.3f}" for n, _ in TASKS)
            fd = _ms([x["front_diameter"] for x in r])
            cl = _ms([x.get("cross_lambda_range", 0.0) for x in r])
            nz = _ms([st.mean([x[f"{n}_noise"] for n, _ in TASKS]) for x in r])
            print(f"  {NICE[a]:<12}{cells}{fd[0]:>8.4f}±{fd[1]:<5.3f}"
                  f"{cl[0]:>8.4f}±{cl[1]:<5.3f}{nz[0]:>13.4f}")
        # PAPER FORMAT. The main Trifeature table reports, for each task, the
        # accuracy at the preference that task SELECTS (the argmax over the grid),
        # with that preference printed underneath -- e.g. STEER's U1 cell is
        # "29.16 +- 2.66 / (0,1,0)". The ablation must use the identical rule or
        # its rows are not comparable to the reported row. Percentages, as in the
        # paper. The lambda shown is the modal argmax over pretrained seeds; a
        # "*" marks a task where the seeds did not all agree.
        print(f"  {'':<12}" + "".join(f"{n+' @ selected λ':>24}" for n, _ in TASKS))
        for a in ARMS:
            if a not in M[shot]:
                continue
            r = M[shot][a]
            cells = []
            for n, _ in TASKS:
                m, sd = _ms([x[f"{n}_best"] for x in r])
                lams = [x[f"{n}_argmax"] for x in r]
                modal = max(set(lams), key=lams.count)
                star = "" if lams.count(modal) == len(lams) else "*"
                cells.append(f"{100*m:>8.2f}±{100*sd:<5.2f} {str(modal)}{star:>2}")
            print(f"  {NICE[a]:<12}" + "".join(f"{c:>24}" for c in cells))

    print("\n" + "=" * 100)
    print("C. THE FIVE CONTRASTS — paired per pretrained seed, mean ± sd (n/N seeds > 0)")
    print("=" * 100)
    QTXT = {"Q1": "loss weighting alone", "Q2": "encoder conditioning alone",
            "Q3": "+encoder, given weighted loss", "Q4": "+loss weights, given encoder",
            "Q5": "complete mechanism"}
    for shot in args.shots:
        if not M[shot]:
            continue
        print(f"\n--- {shot_name.get(shot, str(shot)+'-shot')} ---")
        for q, hi, lo in QS:
            if hi not in M[shot] or lo not in M[shot]:
                continue
            n = min(len(M[shot][hi]), len(M[shot][lo]))
            cells = []
            for name, _ in TASKS:
                d = [M[shot][hi][i][f"{name}_mean"] - M[shot][lo][i][f"{name}_mean"]
                     for i in range(n)]
                m, sd = _ms(d)
                cells.append(f"{name}={m:+.4f}±{sd:.4f}({sum(x>0 for x in d)}/{n})")
            print(f"  {q} {NICE[hi]:>11} − {NICE[lo]:<11} {QTXT[q]:<32} "
                  + "  ".join(cells))

    # ---------------- LaTeX in the paper's own cell format ----------------
    ts_tab = args.table_shot if M.get(args.table_shot) else args.shots[0]
    lines = []
    for a in ARMS:
        if a not in M[ts_tab]:
            continue
        r = M[ts_tab][a]
        cells = []
        for n, _ in TASKS:
            m, sd = _ms([x[f"{n}_best"] for x in r])
            lams = [x[f"{n}_argmax"] for x in r]
            modal = max(set(lams), key=lams.count)
            lam = "(" + ",".join(f"{v:g}" for v in modal) + ")"
            cells.append("\\begin{tabular}{c}\n%.2f \\tiny{$\\pm$%.2f}\\\\\n$%s$\n\\end{tabular}"
                         % (100 * m, 100 * sd, lam))
        bold = "\\textbf{%s}" % NICE[a] if a == "full" else NICE[a]
        lines.append(bold + "\n&\n" + "\n&\n".join(cells) + "\n\\\\")
    tex = "\n".join(lines)
    tex_path = os.path.join(args.root, "ablation_table.tex")
    open(tex_path, "w").write(tex + "\n")
    print(f"\n=== LaTeX rows (paper cell format, {shot_name.get(ts_tab, str(ts_tab)+'-shot')}) ===")
    print(tex)

    # ---------------- figure ----------------
    ts = args.table_shot if args.table_shot in M and M[args.table_shot] else args.shots[0]
    fig, axes = plt.subplots(2, 3, figsize=(15.5, 8.4))
    # Each panel is ordered by that task's OWN lambda component, not by the raw
    # grid index -- against the index the 15 simplex points zig-zag and the trend
    # is unreadable. Several grid points share a lambda value, so the curve is
    # plotted as points plus the per-lambda mean.
    _prefs = next(iter(M[ts].values()))[0]
    _grid = json.load(open(glob.glob(os.path.join(args.root, "*_s*.json"))[0]
                           ))["matched"]["preferences"]
    for j, (name, _) in enumerate(TASKS):
        ax = axes[0][j]
        lam_j = [p[j] for p in _grid]
        order = sorted(range(len(lam_j)), key=lambda i: lam_j[i])
        for a in ARMS:
            if a not in M[ts]:
                continue
            cur = [x[f"{name}_curve"] for x in M[ts][a]]
            mu = [st.mean(c[i] for c in cur) for i in range(len(cur[0]))]
            sd = [st.stdev([c[i] for c in cur]) if len(cur) > 1 else 0.0
                  for i in range(len(cur[0]))]
            xs = [lam_j[i] for i in order]
            ax.plot(xs, [mu[i] for i in order], "o", ms=4, color=COLOR[a], alpha=.5)
            uniq = sorted(set(lam_j))
            mean_at = [st.mean([mu[i] for i in range(len(mu)) if lam_j[i] == u])
                       for u in uniq]
            sd_at = [st.mean([sd[i] for i in range(len(mu)) if lam_j[i] == u])
                     for u in uniq]
            ax.plot(uniq, mean_at, "-", color=COLOR[a], label=NICE[a], lw=1.8)
            ax.fill_between(uniq, [m - e for m, e in zip(mean_at, sd_at)],
                            [m + e for m, e in zip(mean_at, sd_at)],
                            color=COLOR[a], alpha=.13)
        ax.set_title(f"{name} vs its own preference weight", fontsize=10)
        ax.set_xlabel(f"λ_{name}"); ax.set_ylabel("probe accuracy")
        ax.grid(alpha=.3, lw=.5)
        if j == 0:
            ax.legend(fontsize=8)

    ax = axes[1][0]
    xs = [s for s in args.shots if M[s]]
    for a in ARMS:
        y = [_ms([st.mean([x[f"{n}_noise"] for n, _ in TASKS]) for x in M[s][a]])[0]
             for s in xs if a in M[s]]
        ax.plot(range(len(y)), y, "-o", color=COLOR[a], label=NICE[a])
    ax.set_xticks(range(len(xs)))
    ax.set_xticklabels([shot_name.get(s, f"{s}-shot") for s in xs])
    ax.set_ylabel("sd across probe subsampling seeds")
    ax.set_title("measurement noise vs probe size", fontsize=10)
    ax.grid(alpha=.3, lw=.5); ax.legend(fontsize=7.5)

    ax = axes[1][1]
    w = 0.35
    for j, (key, lab) in enumerate([("front_diameter", "front diameter"),
                                    ("cross_lambda_range", "cross-λ range")]):
        m = [_ms([x.get(key, 0.0) for x in M[ts][a]])[0] for a in ARMS if a in M[ts]]
        e = [_ms([x.get(key, 0.0) for x in M[ts][a]])[1] for a in ARMS if a in M[ts]]
        ax.bar([i + (j - .5) * w for i in range(len(m))], m, w, yerr=e, capsize=3,
               label=lab, color=["#777", "#c44"][j])
    ax.set_xticks(range(len([a for a in ARMS if a in M[ts]])))
    ax.set_xticklabels([NICE[a] for a in ARMS if a in M[ts]], rotation=15, fontsize=8)
    ax.set_title(f"spread metrics ({shot_name.get(ts, str(ts)+'-shot')})", fontsize=10)
    ax.grid(axis="y", alpha=.3, lw=.5); ax.legend(fontsize=8)

    ax = axes[1][2]
    w = 0.26
    for j, (name, _) in enumerate(TASKS):
        mus, sds = [], []
        for q, hi, lo in QS:
            n = min(len(M[ts].get(hi, [])), len(M[ts].get(lo, [])))
            d = [M[ts][hi][i][f"{name}_mean"] - M[ts][lo][i][f"{name}_mean"]
                 for i in range(n)] if n else [0.0]
            m, sd = _ms(d); mus.append(m); sds.append(sd)
        ax.bar([i + (j - 1) * w for i in range(len(QS))], mus, w, yerr=sds,
               capsize=2.5, label=name)
    ax.axhline(0, color="k", lw=1)
    ax.set_xticks(range(len(QS))); ax.set_xticklabels([q for q, _, _ in QS])
    ax.set_ylabel("Δ accuracy (paired)")
    ax.set_title("the five contrasts\n(bars crossing 0 = no effect)", fontsize=10)
    ax.grid(axis="y", alpha=.3, lw=.5); ax.legend(fontsize=8)

    fig.suptitle("STEER mechanism ablation on Trifeature — 4 arms, "
                 f"{len(M[ts].get('full', []))} pretrained seeds, probe-seed averaged",
                 fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(args.root, f"ablation_figure.{ext}"), dpi=200)
    json.dump({str(s): {a: M[s][a] for a in M[s]} for s in M},
              open(os.path.join(args.root, "ablation_table.json"), "w"), indent=2)
    print(f"\nwrote {args.root}/ablation_figure.png|pdf")
    print(f"wrote {args.root}/ablation_table.json")


if __name__ == "__main__":
    main()

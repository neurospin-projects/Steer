#!/usr/bin/env python3
"""Rank-based agreement analysis for the task-vs-lambda probe.

WHY THIS EXISTS: the probe's headline statistic counts how many seeds share the
same argmax lambda. That is fragile — the argmax is taken over 15 preferences on
a small validation split, so a fraction of a point reshuffles it. On the MOSEI
single-label sweep the argmax moved across 5 seeds while the preference
(0.00,0.25,0.75) was ranked 1st or 2nd in EVERY seed; judged by argmax that looks
unstable, judged by rank it is perfectly stable.

These measures use the whole 15-point curve instead of its peak:

  consensus lambda   the preference with the best MEAN RANK across seeds
  worst rank         how far down that preference ever falls (1 = always best)
  top-3 hit rate     fraction of seeds ranking it in the top 3
  regret             AUC lost by every seed if it used the consensus instead of
                     its OWN argmax. This is the measure that matters: "3/5 seeds
                     agreed" is misleading when the other 2 picked a NEIGHBOURING
                     preference that scores within noise -- exact-match counting
                     calls that total disagreement.
  eps-optimal        eps = mean across preferences of the seed-to-seed SD, i.e. the
                     noise floor of this measurement. A seed "accepts" the consensus
                     if it is within eps of that seed's own best. Also reports the
                     INTERSECTION of all seeds' eps-optimal sets: preferences every
                     seed considers as good as its own optimum.
  dispersion         mean simplex distance of the 5 argmaxes to their centroid,
                     divided by the same quantity under argmaxes drawn uniformly
                     from the grid. <1 = clustered, ~1 = no better than random.
  within-task rho    mean seed-pair Spearman of the 15-point curve for one task
                     -> do different seeds agree on the SHAPE of the curve?
  between-task rho   mean Spearman between different tasks' seed-averaged curves
                     -> do different tasks actually want different things?

The signal-to-noise statistic is (1 - between_rho) / (1 - within_rho): tasks must
differ from each other by more than seeds differ within a task. Around 1 means the
task structure is no stronger than seed noise, regardless of what the argmax count
says.

Usage:
    python task_lambda_agreement.py <results.json> [--tasks disgust happy]
"""
import argparse, itertools, json, statistics as st
from scipy import stats as S


def load(path):
    r = json.load(open(path))
    curves, grid = {}, None
    for key, c in r["curves"].items():
        seed, task = key.split("/", 1)
        grid = [tuple(g) for g in c["grid"]]
        curves[(task, seed)] = list(c["auc"])
    tasks = sorted({t for t, _ in curves})
    seeds = sorted({s for _, s in curves})
    return r, curves, grid, tasks, seeds


def ranks(vals):
    order = sorted(range(len(vals)), key=lambda i: -vals[i])
    rk = [0] * len(vals)
    for pos, i in enumerate(order):
        rk[i] = pos + 1
    return rk


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("json")
    ap.add_argument("--tasks", nargs="+", default=None,
                    help="print the full per-seed curve for these tasks")
    a = ap.parse_args()
    r, curves, grid, tasks, seeds = load(a.json)

    print(f"\n  {a.json}")
    print(f"  {len(tasks)} tasks x {len(seeds)} seeds x {len(grid)} preferences")
    print(f"  probe's own verdict: p={r.get('blocked_perm_p'):.4f}  "
          f"ratio={r['stats']['ratio']:.3f}  R2={r['stats']['r2']:.4f}")

    print(f"\n  {'task':11s}{'consensus λ':>22s}{'mean rk':>9s}{'worst':>7s}"
          f"{'top3':>7s}{'within ρ':>10s}{'AUC@cons':>10s}")
    print("  " + "-" * 78)
    meancurve, cons = {}, {}
    for t in tasks:
        ss = [s for s in seeds if (t, s) in curves]
        rk = {i: st.mean(ranks(curves[(t, s)])[i] for s in ss) for i in range(len(grid))}
        ci = min(rk, key=lambda i: rk[i]); cons[t] = ci
        worst = max(ranks(curves[(t, s)])[ci] for s in ss)
        top3 = sum(ranks(curves[(t, s)])[ci] <= 3 for s in ss) / len(ss)
        wr = [S.spearmanr(curves[(t, x)], curves[(t, y)])[0]
              for x, y in itertools.combinations(ss, 2)]
        meancurve[t] = [st.mean(curves[(t, s)][i] for s in ss) for i in range(len(grid))]
        g = grid[ci]
        print(f"  {t:11s}{f'({g[0]:.2f},{g[1]:.2f},{g[2]:.2f})':>22s}{rk[ci]:9.1f}"
              f"{worst:7d}{top3:7.0%}{st.mean(wr) if wr else float('nan'):+10.3f}"
              f"{meancurve[t][ci]:10.2f}")

    # ── tolerance-based agreement ───────────────────────────────────────────
    import math, random
    def dist(a, b):
        return math.sqrt(sum((p - q) ** 2 for p, q in zip(a, b)))
    print(f"\n  {'task':11s}{'eps':>7s}{'mean regret':>13s}{'max regret':>12s}"
          f"{'accept':>8s}{'|∩ eps-opt|':>13s}{'dispersion':>12s}")
    print("  " + "-" * 78)
    for t in tasks:
        ss = [s for s in seeds if (t, s) in curves]
        eps = st.mean(st.stdev([curves[(t, s)][i] for s in ss]) for i in range(len(grid)))               if len(ss) > 1 else 0.0
        ci = cons[t]
        reg = [max(curves[(t, s)]) - curves[(t, s)][ci] for s in ss]
        accept = sum(r <= eps for r in reg) / len(ss)
        opt = [{i for i in range(len(grid))
                if max(curves[(t, s)]) - curves[(t, s)][i] <= eps} for s in ss]
        inter = set.intersection(*opt) if opt else set()
        ams = [grid[max(range(len(grid)), key=lambda i: curves[(t, s)][i])] for s in ss]
        cen = tuple(st.mean(a[k] for a in ams) for k in range(3))
        obs = st.mean(dist(a, cen) for a in ams)
        rnd = []
        rng = random.Random(0)
        for _ in range(2000):
            pick = [grid[rng.randrange(len(grid))] for _ in ss]
            c2 = tuple(st.mean(a[k] for a in pick) for k in range(3))
            rnd.append(st.mean(dist(a, c2) for a in pick))
        disp = obs / st.mean(rnd) if st.mean(rnd) > 0 else float("nan")
        print(f"  {t:11s}{eps:7.2f}{st.mean(reg):13.2f}{max(reg):12.2f}"
              f"{accept:8.0%}{len(inter):>8d}/15{disp:12.2f}")

    br = [S.spearmanr(meancurve[x], meancurve[y])[0] for x, y in itertools.combinations(tasks, 2)]
    wr_all = []
    for t in tasks:
        ss = [s for s in seeds if (t, s) in curves]
        wr_all += [S.spearmanr(curves[(t, x)], curves[(t, y)])[0]
                   for x, y in itertools.combinations(ss, 2)]
    B, W = st.mean(br), st.mean(wr_all)
    print(f"\n  within-task  curve agreement (seed vs seed) : ρ = {W:+.3f}")
    print(f"  between-task curve agreement (task vs task) : ρ = {B:+.3f}")
    if W < 1:
        snr = (1 - B) / (1 - W)
        print(f"  signal-to-noise (1-between)/(1-within)      : {snr:.2f}"
              f"   {'tasks differ MORE than seeds do' if snr > 1.2 else 'no stronger than seed noise'}")
    print(f"\n  distinct consensus λ across tasks: "
          f"{len({cons[t] for t in tasks})}/{len(tasks)}")

    for t in (a.tasks or []):
        if t not in tasks:
            print(f"\n  [!] no task '{t}' in this file (have: {', '.join(tasks)})")
            continue
        ss = [s for s in seeds if (t, s) in curves]
        print(f"\n  ── {t}: validation AUC at every preference ──")
        print(f"  {'λ = (R, U_vis, U_txt)':24s}" + "".join(f"{'s'+s:>8s}" for s in ss)
              + f"{'mean':>8s}{'mean rk':>9s}")
        rk = {i: st.mean(ranks(curves[(t, s)])[i] for s in ss) for i in range(len(grid))}
        for i in sorted(range(len(grid)), key=lambda i: rk[i]):
            g = grid[i]
            star = " *" if i == cons[t] else ""
            print(f"  ({g[0]:.2f}, {g[1]:.2f}, {g[2]:.2f})       "
                  + "".join(f"{curves[(t, s)][i]:8.2f}" for s in ss)
                  + f"{meancurve[t][i]:8.2f}{rk[i]:9.1f}{star}")


if __name__ == "__main__":
    main()

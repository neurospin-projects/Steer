"""Experiment 39 -- MECHANISM report (does the preference steer the representation?), from the existing evaluations only.
Real data has no factor labels, so the information components are measured by the label-free objectives they define
(L_R cross-modal, L_U1 / L_U2 unimodal) and by representation geometry; downstream tasks are used to ask whether different
tasks want different preferences, never as the primary score.

  1 objective-response matrix  Spearman(lambda_g, -L_f) over the 16 evaluation preferences (encoder_diag objectives, held-out
                               views), per seed; diagonal = 'raising lambda_f improves its own objective', off-diagonal should be <= 0.
                               Also the own-vertex vs centroid change relative to the objective's seed SD at the centroid.
  2 encoder steering           1 - linear CKA between the representations at the R / U1 / U2 vertices (encoder output of each
                               modality, the fused fixed head), and the adapter contribution ||dW(lambda)|| / ||W|| range.
  3 span                       per task: max - min over the 16 preferences of the test accuracy of the FIXED fused head, the raw
                               encoder concatenation h1+h2, and the ADAPTIVE read-out; noise floor = binomial SE of the test set x 2.
  4 task optima                validation-argmax preference of the fixed fused head per task and seed; reproducible if the 3 seeds'
                               optima are within L1 <= 0.5; distinct if the task-mean optima differ by L1 > 0.5.
  5 specialist recovery        own objective at the own vertex vs the fixed-preference specialist (B2_matched_k) and the matched centroid
  6 intended mechanism         per arm, the quantity the modification was meant to change, measured.
    python3 steer_v2/exp39_club_steering/mech39.py --root <exp39 dir> --ckpt <exp39 checkpoints dir>
"""
import argparse
import collections
import glob
import json
import os

import numpy as np
from scipy.stats import spearmanr

ARMS = ["A", "B", "G", "P", "NB", "E", "E0", "F01", "F05", "K", "FK", "X"]
M = {a: f"V2_e39{a}" for a in ARMS}
K = lambda l: tuple(round(float(x), 3) for x in l)                                         # noqa: E731
V = {"R": K((1, 0, 0)), "U1": K((0, 1, 0)), "U2": K((0, 0, 1))}
CEN = K((1 / 3, 1 / 3, 1 / 3))
OBJ = {"R": "L_R", "U1": "L_U1", "U2": "L_U2"}
IDX = {"R": 0, "U1": 1, "U2": 2}


def mean(x):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return float(np.mean(x)) if x else float("nan")


def f(x, d=2, s=False):
    return "—" if x is None or not np.isfinite(x) else (f"{x:+.{d}f}" if s else f"{x:.{d}f}")


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--ckpt", required=True); a = ap.parse_args()
    ENC = collections.defaultdict(dict)
    for fp in glob.glob(os.path.join(a.root, "encoder", "*.json")):
        r = json.load(open(fp))
        if "@" not in r["model"]:
            ENC[(r["dataset"], r["model"])][r["seed"]] = r
    DS = collections.defaultdict(lambda: collections.defaultdict(dict))         # DS[(ds, model)][task][seed] = cells dict
    for fp in glob.glob(os.path.join(a.root, "downstream", "*.json")):
        r = json.load(open(fp))
        cells = collections.defaultdict(dict)
        for c in r.get("cells", []):
            cells[(c["block"], c["rep"])][K(c["lam"])] = (c["val_acc"], c["test_acc"])
        DS[(r["dataset"], r["model"])][r["task"]][r["seed"]] = dict(cells=cells, n=r.get("n"))
    L = ["# Experiment 39 -- mechanism report (preference steering of the representation; existing checkpoints only)", ""]
    for d in ("mosei_multitask", "humor"):
        L += [f"# {d}", ""]
        # ---- 1 objective-response matrix
        L += ["## 1. Objective-response matrix: Spearman(lambda_g, -L_f) over 16 preferences (mean over seeds; diagonal should be > 0, off-diagonal <= 0)",
              "", "| arm | L_R vs λR / λU1 / λU2 | L_U1 vs λR / λU1 / λU2 | L_U2 vs λR / λU1 / λU2 | own vertex - centroid in seed-SD units: R / U1 / U2 | diagonal OK (>= 0.5, 3/3 seeds) |",
              "|---|---|---|---|---|---|"]
        diag_ok = {}
        for arm in ARMS:
            S = ENC.get((d, M[arm]), {})
            if not S or arm == "X":
                continue
            rho = {fo: {g: [] for g in IDX} for fo in OBJ}; zs = {fo: [] for fo in OBJ}
            for r in S.values():
                O = {K(o["lam"]): o for o in r["objectives"]}
                lams = list(O)
                for fo, key in OBJ.items():
                    y = [-O[l][key] for l in lams]
                    for g, i in IDX.items():
                        rho[fo][g].append(spearmanr([l[i] for l in lams], y)[0])
                    sd = O[CEN].get(f"{key}_sd") or np.nan
                    zs[fo].append((O[CEN][key] - O[V[fo]][key]) / sd if sd else np.nan)
            ok = {fo: sum(x >= 0.5 for x in rho[fo][fo]) == len(rho[fo][fo]) for fo in OBJ}
            diag_ok[arm] = ok
            L.append(f"| {arm} | " + " | ".join(" / ".join(f(mean(rho[fo][g]), 2, True) for g in IDX) for fo in OBJ) +
                     f" | {f(mean(zs['R']), 1, True)} / {f(mean(zs['U1']), 1, True)} / {f(mean(zs['U2']), 1, True)} | "
                     f"{'R' if ok['R'] else '-'}{' U1' if ok['U1'] else ' -'}{' U2' if ok['U2'] else ' -'} |")
        # ---- 2 encoder steering
        L += ["", "## 2. Encoder steering: 1 - CKA between vertex representations (0 = identical; mean over seeds) and adapter weight change",
              "", "| arm | M1 enc: R-U1 / R-U2 / U1-U2 | M2 enc: R-U1 / R-U2 / U1-U2 | fused fixed: R-U1 / R-U2 / U1-U2 | ||ΔW_R|| / ||ΔW_U|| relative (mean over layers, M1) |",
              "|---|---|---|---|---|"]
        for arm in ARMS:
            S = ENC.get((d, M[arm]), {})
            if not S:
                continue
            pts = [K(p) for p in next(iter(S.values()))["rep_points"]]
            if not all(v in pts for v in V.values()):
                L.append(f"| {arm} | pinned (one preference) | | | |"); continue
            ix = {k: pts.index(v) for k, v in V.items()}
            def dcka(name, p, q):
                out = []
                for r in S.values():
                    M_ = r["rep_pairs"][name]; e = M_[ix[p]][ix[q]] or M_[ix[q]][ix[p]]
                    out.append(1 - e["cka"] if e else np.nan)
                return mean(out)
            row = []
            for name in ("M1_final", "M2_final", "fused_fixed"):
                row.append(" / ".join(f(dcka(name, p, q), 3) for p, q in (("R", "U1"), ("R", "U2"), ("U1", "U2"))))
            w = mean([np.mean([x["ratio_R"] for x in r["weights"]["M1"]]) for r in S.values()]), mean([np.mean([x["ratio_U"] for x in r["weights"]["M1"]]) for r in S.values()])
            L.append(f"| {arm} | " + " | ".join(row) + f" | {f(w[0])} / {f(w[1])} |")
        # ---- 3 spans and 4 task optima
        tasks = sorted({t for (dd, m) in DS for t in DS[(dd, m)] if dd == d})
        L += ["", "## 3. Preference span (test accuracy, max - min over 16 preferences, mean of per-seed spans; floor = 2 x binomial SE of the test set)",
              "", "| arm | " + " | ".join(f"{t}: fixed / h1+h2 / adaptive" for t in tasks) + " | floor | tasks with fixed span > floor |", "|---|" + "---|" * (len(tasks) + 2)]
        opt_rows = []
        for arm in ARMS:
            T = DS.get((d, M[arm]), {})
            if not T or arm == "X":
                continue
            row, nbig, floor = [], 0, np.nan
            opts = {}
            for t in tasks:
                S = T.get(t, {})
                if not S:
                    row.append("—"); continue
                sp = {}
                for rep in (("landscape", "fixed"), ("components", "h1+h2"), ("landscape", "adaptive")):
                    sp[rep[1]] = mean([max(x[1] for x in s["cells"][rep].values()) - min(x[1] for x in s["cells"][rep].values()) for s in S.values() if rep in s["cells"]])
                acc = mean([np.mean([x[1] for x in s["cells"][("landscape", "fixed")].values()]) for s in S.values()]) / 100
                n = next(iter(S.values()))["n"]; n_test = (n.get("test") if isinstance(n, dict) else None) or 4000
                floor = 2 * 100 * np.sqrt(acc * (1 - acc) / n_test)
                nbig += sp["fixed"] > floor
                row.append(f"{f(sp['fixed'])} / {f(sp['h1+h2'])} / {f(sp['adaptive'])}")
                opts[t] = [max(s["cells"][("landscape", "fixed")], key=lambda l: s["cells"][("landscape", "fixed")][l][0]) for s in S.values()]
            L.append(f"| {arm} | " + " | ".join(row) + f" | {f(floor)} | {nbig}/{len(tasks)} |")
            opt_rows.append((arm, opts))
        if len(tasks) > 1:
            L += ["", "## 4. Task-optimal preferences (validation argmax of the fixed fused head; per seed) -- reproducibility and task distinctness",
                  "", "| arm | " + " | ".join(tasks) + " | reproducible tasks (seeds within L1 <= 0.5) | distinct task pairs (mean optima L1 > 0.5) |", "|---|" + "---|" * (len(tasks) + 2)]
            for arm, opts in opt_rows:
                rep, cells, means = 0, [], {}
                for t in tasks:
                    o = opts.get(t, [])
                    if not o:
                        cells.append("—"); continue
                    sp_ = max((sum(abs(x - y) for x, y in zip(p, q)) for p in o for q in o), default=0)
                    rep += sp_ <= 0.5; means[t] = np.mean(o, 0)
                    cells.append(" ".join("(" + ",".join(f"{x:.2f}".rstrip("0").rstrip(".") for x in p) + ")" for p in o))
                pairs = [(t1, t2) for i, t1 in enumerate(means) for t2 in list(means)[i + 1:]]
                dist = sum(np.abs(means[t1] - means[t2]).sum() > 0.5 for t1, t2 in pairs)
                L.append(f"| {arm} | " + " | ".join(cells) + f" | {rep}/{len(tasks)} | {dist}/{len(pairs)} |")
        # ---- 4b G_t = A_test(lambda_t*) - A_test(centroid), lambda_t* = validation argmax (fixed head), per seed
        L += ["", "## 4b. Benefit of task-specific preference selection G_t = A_test(λ*_t) - A_test(λ_C) (fixed fused head; mean ± SD over seeds, seeds with G > 0)",
              "", "| arm | " + " | ".join(tasks) + " | mean G over tasks |", "|---|" + "---|" * (len(tasks) + 1)]
        for arm in ARMS:
            T = DS.get((d, M[arm]), {})
            if not T or arm == "X":
                continue
            cells, allg = [], []
            for t in tasks:
                S = T.get(t, {})
                g = []
                for s_ in S.values():
                    fx = s_["cells"].get(("landscape", "fixed"), {})
                    if fx and CEN in fx:
                        ls = max(fx, key=lambda l: fx[l][0]); g.append(fx[ls][1] - fx[CEN][1])
                allg += g
                cells.append(f"{np.mean(g):+.2f} ± {np.std(g, ddof=1):.2f} ({sum(x > 0 for x in g)}/{len(g)})" if len(g) > 1 else "—")
            L.append(f"| {arm} | " + " | ".join(cells) + f" | {f(mean(allg), 2, True)} |")
        # ---- 5 specialist recovery (label-free objectives)
        L += ["", "## 5. Specialist recovery (own objective; lower is better): conditional at its own vertex vs fixed-preference specialist and matched centroid",
              "", "| arm | L_R @R (spec / matched C) | L_U1 @U1 (spec / matched C) | L_U2 @U2 (spec / matched C) | fraction of the specialist gain recovered R / U1 / U2 |", "|---|---|---|---|---|"]
        spec = {fo: mean([next(iter({K(o['lam']): o for o in r['objectives']}.values()))[OBJ[fo]] for r in ENC.get((d, f'B2_matched_{fo}'), {}).values()]) for fo in OBJ}
        mc = {fo: mean([next(iter({K(o['lam']): o for o in r['objectives']}.values()))[OBJ[fo]] for r in ENC.get((d, 'V2_matched'), {}).values()]) for fo in OBJ}
        for arm in ARMS:
            S = ENC.get((d, M[arm]), {})
            if not S or arm == "X":
                continue
            own = {fo: mean([{K(o['lam']): o for o in r['objectives']}[V[fo]][OBJ[fo]] for r in S.values()]) for fo in OBJ}
            rec = {fo: (mc[fo] - own[fo]) / (mc[fo] - spec[fo]) if np.isfinite(spec[fo]) and abs(mc[fo] - spec[fo]) > 1e-9 else np.nan for fo in OBJ}
            L.append(f"| {arm} | " + " | ".join(f"{f(own[fo], 3)} ({f(spec[fo], 3)} / {f(mc[fo], 3)})" for fo in OBJ) +
                     f" | {f(rec['R'], 2, True)} / {f(rec['U1'], 2, True)} / {f(rec['U2'], 2, True)} |")
        L.append("")
    os.makedirs(os.path.join(a.root, "summary"), exist_ok=True)
    fp = os.path.join(a.root, "summary", "EXP39_mechanism_tables.md"); open(fp, "w").write("\n".join(L) + "\n"); print("->", fp)


if __name__ == "__main__":
    main()

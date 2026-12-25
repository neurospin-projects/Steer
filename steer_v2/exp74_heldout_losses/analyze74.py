"""Exp74: tables and figure from icml_outputs/exp74.   python3 analyze74.py      -> tables/*.md, figures/*.png|pdf, tables/exp74.json"""
import json
import os
import sys

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); X = os.path.join(H, "..", "..", "icml_outputs", "exp74"); sys.path.insert(0, os.path.join(H, "..", "exp69_unified_heads")); import lib69 as K      # noqa: E402,E702
OB = ("R", "U1", "U2"); VX = (K.R, K.U1, K.U2); S = K.S; T = os.path.join(H, "tables"); FG = os.path.join(H, "figures"); [os.makedirs(d, exist_ok=True) for d in (T, FG)]
SRC = [("tri", "TriFeature", "tri"), ("mm", "MM-IMDb", "mm"), ("own_mosei_multitask", "MOSEI, own pipeline", "own:mosei"), ("C_mosei_multitask", "MOSEI, CoMM pipeline", "C:mosei"), ("F_mosei_multitask", "MOSEI, FactorCL pipeline", "F:mosei"), ("own_humor", "UR-FUNNY, own pipeline", "own:humor"), ("C_humor", "UR-FUNNY, CoMM pipeline", "C:humor"), ("F_humor", "UR-FUNNY, FactorCL pipeline", "F:humor"), ("C_mosi", "MOSI, CoMM pipeline", "C:mosi"), ("F_mosi", "MOSI, FactorCL pipeline", "F:mosi"), ("C_sarcasm", "MUsTARD, CoMM pipeline", "C:sarcasm"), ("F_sarcasm", "MUsTARD, FactorCL pipeline", "F:sarcasm"), ("av", "AV-MNIST", "av")]
sg = lambda v: f"{np.mean(v):+.2f} ({', '.join(f'{x:+.2f}' for x in v)})"; rk = lambda v: np.argsort(np.argsort(v)).astype(float); sp = lambda a, b: float(np.corrcoef(rk(a), rk(b))[0, 1])      # noqa: E731
tab = lambda h, r: "\n".join(["| " + " | ".join(h) + " |", "|" + "---|" * len(h)] + ["| " + " | ".join(map(str, q)) + " |" for q in r])      # noqa: E731


def get(src, m): return [np.load(f) for d in S if os.path.exists(f := os.path.join(X, src, f"{m}@{d}.npz"))]


def ci(d, n=1000):
    """d (repetition, batch): resampling of batches inside a repetition, bounds averaged over the repetitions (conservative)"""
    g = np.random.default_rng(74); return np.mean([np.quantile(q[g.integers(0, len(q), (n, len(q)))].mean(1), [.025, .975]) for q in d], 0)


R, J = [], {}
for src, name, k69 in SRC:
    P = get(src, "P")
    for m in ("54E", "A1"):
        Q = get(src, m)
        if len(Q) < 3 or len(P) < 3: continue      # noqa: E701
        B = int(Q[0]["batch"]); r = dict(source=src, name=name, model=m, batch=B, batches=int(Q[0]["test"].shape[1]), chance=[float(np.log(B)), float(np.log(2 * B - 1)), float(np.log(2 * B - 1))])
        for i, o in enumerate(OB):
            for s in ("test", "train"):
                L = [q[s][..., i, 0] for q in Q]; oth = [j for j in range(3) if j != i]; r[f"own {s} {o}"] = [float((l_[..., K.CEN] - l_[..., VX[i]]).mean()) for l_ in L]; r[f"other {s} {o}"] = [float(np.mean([(q[s][..., VX[i], j, 0] - q[s][..., K.CEN, j, 0]).mean() for j in oth])) for q in Q]; r[f"level {s} {o}"] = float(np.mean([l_[..., K.CEN].mean() for l_ in L]))
            r[f"ci {o}"] = np.mean([ci(q["test"][..., K.CEN, i, 0] - q["test"][..., VX[i], i, 0]) for q in Q], 0).tolist(); r[f"rho {o}"] = [sp(-q["test"].mean((0, 1))[:, i, 0], K.PF[:, i]) for q in Q]
            v = 0 if o == "R" else 1; r[f"vsP {o}"] = [float(p["test"][..., 0, i, v].mean() - q["test"][..., VX[i], i, v].mean()) for p, q in zip(P, Q)]; r[f"cenP {o}"] = [float(p["test"][..., 0, i, v].mean() - q["test"][..., K.CEN, i, v].mean()) for p, q in zip(P, Q)]
            a, b, c = (np.array(r[f"{x} {o}"]) for x in ("own test", "other test", "own train")); r[f"reading {o}"] = ("specializes" + (", damages the others" if (b > 0).all() else "")) if (a > 0).all() else "suppression without specialization" if (b > 0).all() and not (c > 0).all() else "specializes on training pairs only" if (c > 0).all() else "no consistent effect"
        if k69 != "av":
            for b in ("all",):
                kp = K.keep(k69, b); te = K.L(k69, m, "heads", b)[1][..., kp]; r["link"] = {str(np.array(K.tasks(k69))[t]): [float(np.mean([sp(-Q[d]["test"].mean((0, 1))[:, i, 0], te[d, :, j]) for d in range(3)])) for i in range(3)] for j, t in enumerate(kp)}
        R.append(r); J[f"{src} {m}"] = r
json.dump(J, open(os.path.join(T, "exp74.json"), "w"), indent=1)
h = ["Dataset", "Model", "Vertex", "Loss at the centroid (chance)", "Own gain, held-out", "95 %", "Own gain, training pairs", "Damage to the others, held-out", "Damage / gain", "Rank corr. weight and -loss", "Own gain against P", "Reading"]; rows = []
for r in R:
    for i, o in enumerate(OB):
        a, b = np.mean(r[f"own test {o}"]), np.mean(r[f"other test {o}"]); rows.append([r["name"], r["model"], o, f"{r[f'level test {o}']:.2f} ({r['chance'][i]:.2f})", sg(r[f"own test {o}"]), f"[{r[f'ci {o}'][0]:+.2f}, {r[f'ci {o}'][1]:+.2f}]", sg(r[f"own train {o}"]), sg(r[f"other test {o}"]), f"{b / a:.0f}" if a > .005 and b > 0 else "–", f"{np.mean(r[f'rho {o}']):.2f}", sg(r[f"vsP {o}"]), r[f"reading {o}"]])
open(os.path.join(T, "EXP74_table_own_gain_and_damage.md"), "w").write("# Exp74: what each vertex does to the three objectives\n\nNats; positive own gain = the objective is better at its vertex than at the centroid; positive damage = the two other objectives are worse. Parentheses: seeds 42, 43, 44. Against P: unweighted losses.\n\n" + tab(h, rows) + "\n")
lk = [[r["name"], r["model"], t, *[f"{x:+.2f}" for x in v]] for r in R for t, v in r.get("link", {}).items()]; open(os.path.join(T, "EXP74_table_link_with_downstream.md"), "w").write("# Exp74: over the 16 preferences, does a lower loss go with a better task score?\n\nRank correlation between -loss and the test score, four heads, 100 % of the labels, mean of three seeds.\n\n" + tab(["Dataset", "Model", "Task", "L_R", "L_U1", "L_U2"], lk) + "\n")
for q in rows: print(" | ".join(str(q[i]) for i in (0, 1, 2, 3, 4, 6, 7, 10, 11)))      # noqa: E701

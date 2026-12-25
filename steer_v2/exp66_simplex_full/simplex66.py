"""Exp66 (Stage 3): the 16 preferences on every task and pipeline, V1 consensus (consensus_pick.py unchanged), leave-one-seed-out spans, transfer between tasks. TriFeature = positive control.
    python3 simplex66.py --source trifeature (3000 held-out) | trifeature_small (200 test) | own:humor | own:mosei_multitask | C:mosi | F:mosi ...     -> tables/<source>.md and .json
Rules as in EXP60_PROTOCOL.md: C, representation and preference are chosen on the validation split at 100 % of the labels, by 5-fold cross-validation inside the labelled rows below. One representation per task (best mean selection score over seeds and preferences), so all preferences of a task are compared on the same representation. Test data only enter the columns named oracle or raw."""
import argparse, glob, itertools, json, os, sys      # noqa: E401

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); O = os.path.join(H, "..", "..", "icml_outputs"); sys.path[:0] = [os.path.join(H, "..", "..", "pareto_ssl", "multibench")]
from consensus_pick import consensus                                # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--source", required=True); a = ap.parse_args(); SRC = a.source; SD = (42, 43, 44); V = {"C": (1 / 3,) * 3, "R": (1., 0., 0.), "U1": (0., 1., 0.), "U2": (0., 0., 1.)}
lam = lambda p: V.get(p) or tuple(float(v) for v in p[1:].split("_")); C = V["C"]; f_ = lambda p: {C: "centroid", V["R"]: "R", V["U1"]: "U1", V["U2"]: "U2"}.get(p) or "(" + ", ".join(f"{v:.2f}" for v in p) + ")"      # noqa: E731


def load(model, seed):
    """-> {(rep, preference, fraction, subset, task): (selection score, test score)}, tasks"""
    d = {}
    if SRC.startswith("trifeature"):
        root = os.path.join(O, "exp55_downstream") if seed == 42 else os.path.join(O, "jeanzay", "exp56", f"{model}_s{seed}"); tag = model if seed == 42 else f"{model}_s{seed}"; best = {}
        for k in ("cvlow", "labels", "full"):
            f = os.path.join(root, "cells", f"{k}_{tag}.npz")
            for r in json.loads(str(np.load(f, allow_pickle=True)["rows"])) if os.path.exists(f) else []:
                if r.get("probe", "linear") != "linear" or r.get("norm", "unit") != "unit" or r["task"] not in ("shape", "deformation", "texture") or r["frac"] < 1 and "cv" not in r:
                    continue
                q = (r["rep"], lam(r["pref"]), r["frac"], r.get("subset", 0), r["task"]); s = (r["cv"], -r["cv_loss"]) if r["frac"] < 1 else (r["val"], -r["val_loss"])
                if q not in best or s > best[q][0]:
                    best[q] = (s, 100 * r["test" if SRC.endswith("_small") else "heldout"])
        return {k: (100 * v[0][0], v[1]) for k, v in best.items()}, ["shape", "deformation", "texture"]
    fam, ds = SRC.split(":"); D = os.path.join(O, *(() if fam == "own" else ("exp64", fam)), "exp58", "cells", ds); f = next((x for x in [os.path.join(D, f"exp58__{model}@{seed}.npz"), os.path.join(D, f"official__{model}@{seed}.npz"), os.path.join(D, f"exp58__{model}.npz") if seed == 42 else ""] if os.path.exists(x)), None)
    if not f:
        return None, None
    q = np.load(f, allow_pickle=True); tasks = [str(t) for t in q["tasks"]]; c = np.argmax(q["cv_bal"].round(6) - 1e-6 * q["cv_ce"], 2); S = {k: q[k] for k in ("valid_bal", "cv_bal", "test_bal")}
    for i, r in enumerate(json.loads(str(q["rows"]))):
        for t, n in enumerate(tasks):
            d[r["rep"], lam(r["pref"]), r["frac"], r["subset"], n] = (100 * float(S["valid_bal" if r["frac"] == 1 else "cv_bal"][i, t, c[i, t]]), 100 * float(S["test_bal"][i, t, c[i, t]]))
    return d, tasks


class M:
    def __init__(s, name):
        s.name = name; q = [load(name, sd) for sd in SD]; s.seeds = [sd for sd, x in zip(SD, q) if x[0]]; s.d = [x[0] for x in q if x[0]]; s.tasks = next((x[1] for x in q if x[0]), None)
        if s.d:
            s.prefs = sorted({k[1] for k in s.d[0]}); s.reps = sorted({k[0] for k in s.d[0]}); s.fr = sorted({k[2] for k in s.d[0]}); s.J = range(len(s.d))
    def subs(s, fr): return sorted({k[3] for k in s.d[0] if k[2] == fr})
    def rep(s, fr, sub, t): return max([r for r in s.reps if (r, s.prefs[0], fr, sub, t) in s.d[0]], key=lambda r: np.mean([s.d[j][r, p, fr, sub, t][0] for j in s.J for p in s.prefs]))
    def curves(s, fr, sub, t, r=None): r = r or s.rep(fr, sub, t); return r, *[np.array([[s.d[j][r, p, fr, sub, t][k] for p in s.prefs] for j in s.J]) for k in (0, 1)]


MD = {k: M(k) for k in ("SimCLR", "FactorCL", "CoMM", "P", "A1", "54E")}; MD = {k: m for k, m in MD.items() if m.d}; E = MD["54E"]; PR = E.prefs; T = E.tasks; CI = PR.index(C); VX = [PR.index(V[v]) for v in ("R", "U1", "U2")]; n = len(E.d); out, J = [], dict(source=SRC, tasks=T, prefs=PR, seeds=E.seeds); X = np.array(PR); DIST = np.linalg.norm(X[:, None] - X[None], axis=-1) / np.sqrt(2); CH = DIST[~np.eye(len(PR), dtype=bool)].mean()
P_ = lambda *l: out.extend(l); row = lambda *c: P_("| " + " | ".join(map(str, c)) + " |"); head = lambda *c: (row(*c), P_("|" + "---|" * len(c)))      # noqa: E731
pick = lambda S, js: PR.index(consensus({j: dict(zip(PR, S[j])) for j in js}, PR, list(js))[0]); eps_ = lambda S: float(S.std(0).mean())      # noqa: E731
others = lambda j: [k for k in range(n) if k != j]; sg = lambda v: f"{np.mean(v):+.1f} (" + ", ".join(f"{x:+.1f}" for x in v) + ")"      # noqa: E731
FR = [f for f in E.fr if f in (.05, .1, .25, 1.)]; REG = {"100 % of the labels": (1.,), "5 and 10 % (strict budget)": (.05, .1)}; REG = {k: v for k, v in REG.items() if all(f in FR for f in v)}


def strategies(m, frs):
    """-> {strategy: [task][seed]}, plus oracle"""
    R = {k: np.zeros((len(T), n)) for k in ("A centroid", "B R", "C U1", "D U2", "E common consensus", "F own seed", "G consensus", "G' consensus of the other seeds", "H oracle on test")}; cells = [(f, s) for f in frs for s in m.subs(f)]
    for f, s in cells:
        Q = [m.curves(f, s, t) for t in T]; mean = np.mean([q[1] for q in Q], 0); g = pick(mean, range(n))
        for i, (_, S, Z) in enumerate(Q):
            c = pick(S, range(n))
            for j in range(n):
                for k, p in (("A centroid", CI), ("B R", VX[0]), ("C U1", VX[1]), ("D U2", VX[2]), ("E common consensus", g), ("F own seed", int(S[j].argmax())), ("G consensus", c), ("G' consensus of the other seeds", pick(S, others(j)) if n > 1 else CI), ("H oracle on test", int(Z[j].argmax()))):
                    R[k][i, j] += Z[j, p] / len(cells)
    return R


def base(m, frs): cells = [(f, s) for f in frs for s in m.subs(f)]; return np.array([[np.mean([m.curves(f, s, t)[2][j, m.prefs.index(C) if C in m.prefs else 0] for f, s in cells]) for j in m.J] for t in T])


for lab, frs in REG.items():
    B = {k: base(MD[k], frs) for k in ("SimCLR", "FactorCL", "CoMM", "P") if k in MD and all(f in MD[k].fr for f in frs)}; P_(f"\n## Strategies, {lab}: balanced accuracy on test, mean of {n} seeds\n"); ks = None
    for k in ("A1", "54E"):
        R = strategies(MD[k], frs)
        if ks is None:
            ks = list(R); head("model", "task", *ks, "I P, best representation", *[b for b in B if b != "P"], "G - A, per seed", "G' - A, per seed", "G - P, per seed", "G - E, per seed")
        for i, t in enumerate(T + ["**mean**"] if len(T) > 1 else T):
            z = (lambda M_: M_[i] if i < len(T) else M_.mean(0)); d = lambda x, y: sg(z(x) - z(y)) if x.shape == y.shape else "–"      # noqa: E731
            row(k, t, *[f"{z(R[q]).mean():.1f}" for q in ks], f"{z(B['P']).mean():.1f}", *[f"{z(B[b]).mean():.1f}" for b in B if b != "P"], d(R["G consensus"], R["A centroid"]), d(R["G' consensus of the other seeds"], R["A centroid"]), d(R["G consensus"], B["P"]), d(R["G consensus"], R["E common consensus"]))
        J[f"{k}|{lab}"] = {q: v.tolist() for q, v in R.items()}
    J[f"baselines|{lab}"] = {b: v.tolist() for b, v in B.items()}

for lab, frs in REG.items():
    P_(f"\n## Span over the simplex, {lab}, test points\n\nReproducible: best and worst preference chosen on the selection scores of the other seeds, difference measured on the remaining seed (signed: it can be negative).\n"); head("model", "task", "raw span", "raw best - centroid", "centroid - raw worst", "reproducible span, per seed", "reproducible best - centroid", "centroid - reproducible worst")
    for k in ("A1", "54E"):
        m = MD[k]; A = np.zeros((len(T), 6, n)); cells = [(f, s) for f in frs for s in m.subs(f)]
        for f, s in cells:
            for i, t in enumerate(T):
                _, S, Z = m.curves(f, s, t); mz = Z.mean(0)
                for j in range(n):
                    o = S[others(j)].mean(0) if n > 1 else S[0]; hi, lo = int(o.argmax()), int(o.argmin()); A[i, :, j] += np.array([np.ptp(mz), mz.max() - mz[CI], mz[CI] - mz.min(), Z[j, hi] - Z[j, lo], Z[j, hi] - Z[j, CI], Z[j, CI] - Z[j, lo]]) / len(cells)
        for i, t in enumerate(T + ["**mean**"] if len(T) > 1 else T):
            z = A[i] if i < len(T) else A.mean(0); row(k, t, *[f"{z[q].mean():.1f}" for q in range(3)], sg(z[3]), sg(z[4]), sg(z[5]))
        J[f"span|{k}|{lab}"] = A.tolist()

P_(f"\n## Stability of the chosen preference, 100 % of the labels unless stated\n\nDistance: 0 = same preference, 1 = two different vertices; two random preferences are at {CH:.2f} on average. Regret: loss of selection score of the consensus against the best of each seed. Region = preferences within eps of the best.\n"); head("model", "task", "representation", *[f"best, seed {s}" for s in E.seeds], "consensus", "accepted by", "eps", "regret", "distance between seeds", "overlap of regions", "rank correlation of seeds", "distance between labelled subsets (10 %)")
fr1 = 1. if 1. in FR else max(FR)
for k in ("A1", "54E"):
    m = MD[k]; J[f"curves|{k}"] = {}
    for t in T:
        r, S, Z = m.curves(fr1, m.subs(fr1)[0], t); e = eps_(S); c = pick(S, range(n)); b = S.argmax(1); reg = S.max(1, keepdims=True) - S; G = reg <= e; pa = list(itertools.combinations(range(n), 2)); rk = np.argsort(np.argsort(S, 1), 1); sub = []
        if .1 in FR:
            for j in range(n):
                w = [int(m.curves(.1, s, t)[1][j].argmax()) for s in m.subs(.1)]; sub += [DIST[x, y] for x, y in itertools.combinations(w, 2)]
        row(k, t, r, *[f_(PR[x]) for x in b], f_(PR[c]), f"{int(G[:, c].sum())}/{n}", f"{e:.1f}", f"{reg[:, c].mean():.1f}", f"{np.mean([DIST[b[x], b[y]] for x, y in pa]):.2f}" if pa else "–", f"{np.mean([(G[x] & G[y]).sum() / max(1, (G[x] | G[y]).sum()) for x, y in pa]):.2f}" if pa else "–", f"{np.mean([np.corrcoef(rk[x], rk[y])[0, 1] for x, y in pa]):+.2f}" if pa else "–", f"{np.mean(sub):.2f}" if sub else "–"); J[f"curves|{k}"][t] = dict(rep=r, sel=S.tolist(), test=Z.tolist(), consensus=PR[c], best=[PR[x] for x in b])

if len(T) > 1:
    for k in ("A1", "54E"):
        m = MD[k]; W = np.zeros((len(T), len(T), n)); Q = [m.curves(fr1, m.subs(fr1)[0], t) for t in T]
        for j in range(n):
            for i in range(len(T)):
                p = pick(Q[i][1], others(j)) if n > 1 else pick(Q[i][1], [0])
                for q in range(len(T)): W[i, q, j] = Q[q][2][j, p] - Q[q][2][j, CI]      # noqa: E701
        A = W.mean(2); P_(f"\n## Transfer between tasks, {k}, {100 * fr1:g} % of the labels\n\nRow: task that chose the preference (consensus of the other seeds). Column: task evaluated. Points against the centroid.\n"); head("chosen for", *T); [row(t, *[f"{'**' if i == q else ''}{A[i, q]:+.1f}{'**' if i == q else ''}" for q in range(len(T))]) for i, t in enumerate(T)]; dg = np.mean([np.diag(W[..., j]).mean() for j in range(n)]); D = [np.diag(W[..., j]).mean() - W[..., j][~np.eye(len(T), dtype=bool)].mean() for j in range(n)]; P_(f"\nOwn task {dg:+.2f}; own minus other task, per seed {sg(D)}."); J[f"transfer|{k}"] = W.tolist()
os.makedirs(os.path.join(H, "tables"), exist_ok=True); g = os.path.join(H, "tables", SRC.replace(":", "_")); open(g + ".md", "w").write(f"# {SRC}, seeds {E.seeds}\n" + "\n".join(out) + "\n"); json.dump(J, open(g + ".json", "w"), default=float); print(g + ".md")

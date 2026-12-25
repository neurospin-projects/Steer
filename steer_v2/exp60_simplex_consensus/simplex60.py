"""Exp60 (EXP60_PROTOCOL.md): all 16 preferences, V1 consensus.   python3 simplex60.py --dataset mosei_multitask"""
import argparse, itertools, json, os, sys      # noqa: E401
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "..", "exp58_realdata_steer"), os.path.join(HERE, "..", "..", "pareto_ssl", "multibench")]
from analyze58 import Cells; from consensus_pick import consensus; from scipy.stats import spearmanr      # noqa: E401,E402
ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); a = ap.parse_args(); S = Cells(a.dataset); SD = (42, 43, 44); T = range(len(S.tasks)); NT = len(S.tasks); rng = np.random.default_rng(60)
def lam(p): return {"C": (1 / 3,) * 3, "R": (1., 0., 0.), "U1": (0., 1., 0.), "U2": (0., 0., 1.)}.get(p) or tuple(float(v) for v in p[1:].split("_"))
E_ = S.d.get("54E") or S.d["54E@42"]; TAG = os.environ.get("SIMPLEX_TAG", ""); OUTD = os.environ.get("SIMPLEX_OUT") or os.path.join(HERE, "tables"); PR = [lam(p) for p in sorted({r["pref"] for r in E_["rows"]})]; C = lam("C"); VX = [lam(v) for v in ("R", "U1", "U2")]; MID = [p for p in PR if p not in VX and p != C]; REPS = ("h1", "h2", "r1", "r2", "u1", "u2", "m1", "m2", "cat", "enc", "heads"); f_ = lambda p: "centroid" if p == C else "(" + ", ".join(f"{v:.2f}" for v in p) + ")"      # noqa: E731
class M:
    """selection score, test score and test correctness of one model: [seed][representation, preference, fraction, subset] -> per task"""
    def __init__(s, name):
        s.name, s.q, s.ix, s.c = name, [], [], []
        for sd in SD:
            q = S.d[f"{name}@{sd}" if sd != 42 or f"{name}@42" in S.d else name]; s.q.append(q); s.ix.append({(r["rep"], lam(r["pref"]), r["frac"], r["subset"]): i for i, r in enumerate(q["rows"])}); s.c.append(np.argmax(q["cv_bal"].round(6) - 1e-6 * q["cv_ce"], 2))
        s.reps = [r for r in REPS if any(k[0] == r for k in s.ix[0])]; s.prefs = [p for p in PR if any(k[1] == p for k in s.ix[0])]
    def v(s, key, j, rep, p, fr, sub, t): i = s.ix[j][rep, p, fr, sub]; return 100 * float(s.q[j][key][i, t, s.c[j][i, t]])
    def sel(s, j, rep, p, fr, sub, t): return s.v("valid_bal" if fr == 1 else "cv_bal", j, rep, p, fr, sub, t)
    def ok(s, j, rep, p, fr, sub, t): i = s.ix[j][rep, p, fr, sub]; return (np.unpackbits(s.q[j]["bits"][i, t, s.c[j][i, t]])[:S.n].astype(bool) == S.y[t]).astype(np.float32)
    def rep(s, fr, sub, t): return max(s.reps, key=lambda r: np.mean([s.sel(j, r, p, fr, sub, t) for j in range(3) for p in s.prefs]))
def pick(cur, cand, js=(0, 1, 2)): return consensus({j: {p: cur[j][p] for p in cand} for j in js}, list(cand), list(js))
def subs(fr): return range(5 if fr < 1 else 1)
def run(m, fr, sub, rep=None):
    """-> policy -> [task][seed] = (representation, preference)"""
    R = [rep or m.rep(fr, sub, t) for t in T]; cur = [{j: {p: m.sel(j, R[t], p, fr, sub, t) for p in m.prefs} for j in range(3)} for t in T]; mean = {j: {p: np.mean([cur[t][j][p] for t in T]) for p in m.prefs} for j in range(3)}; best = lambda c: max(c, key=c.get); con = [pick(cur[t], m.prefs) for t in T]; g = pick(mean, m.prefs)[0]; L = {}      # noqa: E731
    L["centroid"] = [[(R[t], C)] * 3 for t in T]; L["global"] = [[(R[t], g)] * 3 for t in T]; L["per seed"] = [[(R[t], best(cur[t][j])) for j in range(3)] for t in T]; L["consensus"] = [[(R[t], con[t][0])] * 3 for t in T]; L["vertex"] = [[(R[t], pick(cur[t], VX)[0])] * 3 for t in T]; L["vertex per seed"] = [[(R[t], max(VX, key=lambda p: cur[t][j][p])) for j in range(3)] for t in T]; L["two seeds to third"] = [[(R[t], pick(cur[t], m.prefs, [k for k in range(3) if k != j])[0]) for j in range(3)] for t in T]
    return L, R, cur, con, g
def okv(m, L, t, frs, subsel=None):      # [seed] -> correctness averaged over subsets and fractions
    return [np.mean([np.mean([m.ok(j, *L[fr, s][t][j], fr, s, t) for s in subs(fr)], 0) for fr in frs], 0) for j in range(3)]
def cmp(x, y, ts):      # x, y: [task][seed] vectors -> mean, interval, per seed
    d = np.array([[S.bal(x[t][j], t) - S.bal(y[t][j], t) for j in range(3)] for t in ts]).mean(0) * 100; b = 100 * np.mean([S.bal(np.mean(x[t], 0), t, S.W) - S.bal(np.mean(y[t], 0), t, S.W) for t in ts], 0); lo, hi = np.quantile(b, [.025, .975]); return d.mean(), lo, hi, d
def txt(r): return f"{r[0]:+.1f} ({r[1]:+.1f}, {r[2]:+.1f})" + (" *" if r[0] >= 1 and r[1] > 0 and min(r[3]) > 0 else "")
sc = lambda x, ts: 100 * np.mean([[S.bal(v, t) for v in x[t]] for t in ts]); out, J = [], {}      # noqa: E731
P_ = lambda *l: out.extend(l); row = lambda *c: P_("| " + " | ".join(map(str, c)) + " |")      # noqa: E731
def head(*c): row(*c); P_("|" + "---|" * len(c))
MD = {k: M(k) for k in ("SimCLR", "CoMM", "FactorCL", "P", "A1", "54E") if k in S.d or k + "@42" in S.d}; E = MD["54E"]; name = lambda t: S.tasks[t]      # noqa: E731
REG = {"100 % (validation split)": (1.,), "strict 5 and 10 %": (.05, .1)}; F = tuple(sorted({r["frac"] for r in E_["rows"]}))
RUN = {(k, fr, s): run(MD[k], fr, s) for k in ("A1", "54E") for fr in F for s in subs(fr)}; L_ = lambda k, pol: {(fr, s): RUN[k, fr, s][0][pol] for fr in F for s in subs(fr)}      # noqa: E731
BASE = {k: {(fr, s): [[(MD[k].rep(fr, s, t), C)] * 3 for t in T] for fr in F for s in subs(fr)} for k in ("SimCLR", "CoMM", "FactorCL", "P") if k in MD}
V = {}
def vec(k, pol, frs):
    if (k, pol, frs) not in V: L = BASE[k] if pol is None else L_(k, pol); V[k, pol, frs] = [okv(MD[k], L, t, frs) for t in T]      # noqa: E701
    return V[k, pol, frs]
METH = [("SimCLR", None), ("CoMM", None), ("FactorCL", None), ("P", None), ("A1", "centroid"), ("A1", "consensus"), ("54E", "centroid"), ("54E", "consensus")]; METH = [m for m in METH if m[0] in MD]
for lab, frs in REG.items():
    P_(f"\n## Table 1. Benchmark, {lab}, balanced accuracy, mean of 3 seeds\n"); head("method", *S.tasks, *(["mean"] if NT > 1 else []))
    for k, pol in METH: x = vec(k, pol, frs); row(k + (f", {pol}" if pol else ""), *[f"{sc(x, [t]):.1f}" for t in T], *([f"{sc(x, T):.1f}"] if NT > 1 else []))      # noqa: E701
P_("\n## Table 2. 54E at the 16 preferences, 100 % labels, representation of the task: validation / test, mean of 3 seeds\n"); L0, R0, cur0, con0, g0 = RUN["54E", 1., 0]; head("preference (R, U1, U2)", *[f"{name(t)} [{R0[t]}]" for t in T])
te0 = [{j: {p: E.v("test_bal", j, R0[t], p, 1., 0, t) for p in PR} for j in range(3)} for t in T]; m3 = lambda c, p: np.mean([c[j][p] for j in range(3)])      # noqa: E731
for p in PR: row(f_(p), *[f"{m3(cur0[t], p):.1f} / {m3(te0[t], p):.1f}" + (" ★" if con0[t][0] == p else "") for t in T])      # noqa: E701
P_(f"\n★ = consensus. Global consensus: {f_(g0)}.")
for k in ("A1", "54E"):
    L, R, cur, con, g = RUN[k, 1., 0]; te = [{j: {p: MD[k].v("test_bal", j, R[t], p, 1., 0, t) for p in PR} for j in range(3)} for t in T]; P_(f"\n## Table 3. Consensus, {k}, 100 % labels, selection on validation\n"); head("task", "representation", "own best, seeds 42 / 43 / 44", "consensus", "eps", "accepted by", "worst rank of 16", "rank correlation between seeds", "leave one seed out", "validation range", "test at consensus", "two seeds to third - centroid")
    for t in T:
        pk, eps, acc, wr, mr = con[t]; rho = np.mean([spearmanr([cur[t][i][p] for p in PR], [cur[t][j][p] for p in PR])[0] for i, j in itertools.combinations(range(3), 2)]); loo = [L["two seeds to third"][t][j][1] for j in range(3)]; rg = np.ptp([m3(cur[t], p) for p in PR]); x = np.mean([te[t][j][loo[j]] - te[t][j][C] for j in range(3)]); row(name(t), R[t], " / ".join(f_(L["per seed"][t][j][1]) for j in range(3)), f_(pk), f"{eps:.1f}", f"{acc}/3", wr, f"{rho:+.2f}", "stable" if all(q == pk for q in loo) else f"changes ({sum(q != pk for q in loo)}/3)", f"{rg:.1f}", f"{m3(te[t], pk):.1f}", f"{x:+.1f}")
    J[k] = dict(tasks=S.tasks, prefs=PR, rep=R, val=[[[cur[t][j][p] for p in PR] for j in range(3)] for t in T], test=[[[te[t][j][p] for p in PR] for j in range(3)] for t in T], consensus=[c[0] for c in con], globalp=g)
    if NT > 1:
        from task_lambda_probe import _blocked_perm_p, _stats; pts = np.array([L["per seed"][t][j][1] for t in T for j in range(3)]); gr = np.array([t for t in T for _ in range(3)]); bl = np.array([j for _ in T for j in range(3)]); st = _stats(pts, gr); r2 = st["r2"] if isinstance(st, dict) else st[0]; pv = _blocked_perm_p(pts, gr, bl, r2); P_(f"\nV1 test of task dependence (preference explained by the task, permutation within seeds): R2 = {r2:.2f}, p = {pv if isinstance(pv, float) else pv[0]:.3f}. By chance R2 is about {(NT - 1) / (3 * NT - 1):.2f}.")
POL = ("centroid", "global", "per seed", "consensus", "vertex", "vertex per seed", "two seeds to third")
for lab, frs in REG.items():
    for k in ("A1", "54E"):
        P_(f"\n## Table 4. Steering utility, {k}, {lab}, test\n"); X = {p: vec(k, p, frs) for p in POL}; Pp = vec("P", None, frs); head("task", "P", *POL, "consensus - centroid", "consensus - P", "consensus - global", "interpolation: consensus - vertex", "per seed: simplex - vertices")
        for ts, n in [([t], name(t)) for t in T] + ([(list(T), "**mean**")] if NT > 1 else []): row(n, f"{sc(Pp, ts):.1f}", *[f"{sc(X[p], ts):.1f}" for p in POL], *[txt(cmp(a_, b_, ts)) for a_, b_ in ((X["consensus"], X["centroid"]), (X["consensus"], Pp), (X["consensus"], X["global"]), (X["consensus"], X["vertex"]), (X["per seed"], X["vertex per seed"]))])      # noqa: E701
        # controls
        own, oth, tri, ver = [], [], [], []
        for fr in frs:
            for s in subs(fr):
                L, R, cur, con, g = RUN[k, fr, s]; m = MD[k]; tb = lambda t, p: np.mean([m.v("test_bal", j, R[t], p, fr, s, t) for j in range(3)])      # noqa: E731
                TB = [{p: tb(t, p) for p in PR} for t in T]
                if NT > 1: own.append(np.mean([TB[t][con[t][0]] for t in T])); oth.append(np.mean([TB[t][con[u][0]] for t in T for u in T if u != t]))      # noqa: E701
                ver.append(np.mean([TB[t][pick(cur[t], VX)[0]] for t in T])); tri.append(np.mean([TB[t][pick(cur[t], [MID[i] for i in rng.choice(len(MID), 3, replace=False)])[0]] for t in T for _ in range(100)]))
        if NT > 1: P_(f"\nSame supervision: own consensus {np.mean(own):.2f}, consensus of another task {np.mean(oth):.2f}, difference {np.mean(own) - np.mean(oth):+.2f}.")      # noqa: E701
        P_(f"\nSame number of candidates (3): vertices {np.mean(ver):.2f}, random non-vertex triples {np.mean(tri):.2f}.")
        c = [con_[0] for fr in frs for s in subs(fr) for con_ in RUN[k, fr, s][3]]; P_(f"\nConsensus choices: {sum(p in VX for p in c)} vertices, {sum(p == C for p in c)} centroid, {sum(p in MID for p in c)} intermediate, of {len(c)} (by chance 3, 1 and 12 of 16).")
P_("\n## Table 5. Label efficiency, mean over tasks, strict budget (100 %: selection on the validation split)\n"); head("method", *[f"{100 * f:g} %" for f in F]); J["eff"] = {}
for k, pol in METH + [("54E", "global")]: z = [sc(vec(k, pol, (f,)), T) for f in F]; J["eff"][k + (f", {pol}" if pol else "")] = z; row(k + (f", {pol}" if pol else ""), *[f"{v:.1f}" for v in z])      # noqa: E701
row("54E consensus - P", *[txt(cmp(vec("54E", "consensus", (f,)), vec("P", None, (f,)), T)) for f in F]); row("54E consensus - 54E centroid", *[txt(cmp(vec("54E", "consensus", (f,)), vec("54E", "centroid", (f,)), T)) for f in F])
P_("\n## Table 6. Span over the 16 preferences, 100 % labels, mean over tasks. Reproducible: best and worst by validation on two seeds, test on the third\n"); head("model", "representation", "raw span", "reproducible span", "each rotation", "best - centroid", "centroid - worst")
for k in ("A1", "54E"):
    m = MD[k]; J[k]["span"] = {}
    for r in ("h1", "h2", "r1", "r2", "u1", "u2", "enc", "heads"):
        va = np.array([[[m.sel(j, r, p, 1., 0, t) for p in PR] for t in T] for j in range(3)]); tt = np.array([[[m.v("test_bal", j, r, p, 1., 0, t) for p in PR] for t in T] for j in range(3)]); ci = PR.index(C); D = []
        for j in range(3): o = np.delete(va, j, 0).mean(0); hi, lo = o.argmax(1), o.argmin(1); D.append([[tt[j, t, hi[t]] - tt[j, t, lo[t]], tt[j, t, hi[t]] - tt[j, t, ci], tt[j, t, ci] - tt[j, t, lo[t]]] for t in T])      # noqa: E701
        D = np.array(D).mean(1); row(k, r, f"{np.ptp(tt, axis=2).mean():.1f}", f"{D[:, 0].mean():+.1f}", " / ".join(f"{v:+.1f}" for v in D[:, 0]), f"{D[:, 1].mean():+.1f}", f"{D[:, 2].mean():+.1f}"); J[k]["span"][r] = [float(np.ptp(tt, axis=2).mean()), *map(float, D.mean(0))]
o = "\n".join(out).strip(); print(o); open(os.path.join(OUTD, f"simplex_{TAG}{a.dataset}.md"), "w").write(o + "\n"); json.dump(J, open(os.path.join(OUTD, f"simplex_{TAG}{a.dataset}.json"), "w"), default=float)

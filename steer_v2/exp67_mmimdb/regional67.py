"""Exp67 choice of a preference from validation curves. V1 consensus = pareto_ssl/multibench/consensus_pick.py, unchanged. Regional consensus: prespecified in EXP67_PROTOCOL.md before any MM-IMDb test score was computed.
curves: {seed: {preference: validation score}}, higher is better"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(os.environ.get("STEER_V1_ROOT") or os.path.join(HERE, "..", ".."), "pareto_ssl", "multibench")); from consensus_pick import consensus      # noqa: E402,E702
STEP, FLAT, SLACK = 0.25, 0.75, 0.25; C = (1 / 3, 1 / 3, 1 / 3)
dist = lambda a, b: .5 * float(np.abs(np.asarray(a) - np.asarray(b)).sum())      # noqa: E731


def matrix(curves, prefs, seeds):
    return np.array([[curves[s][p] for p in prefs] for s in seeds])


def tolerance(A):
    """V1: mean over preferences of the SD between seeds (consensus_pick.py)"""
    return float(A.std(0, ddof=A.shape[0] > 1).mean())


def regional(curves, prefs, seeds, tau=None):
    """-> (preference or the centroid, information). Steps: near-optimal set of each seed (regret <= tau); support = seeds with a near-optimal preference within one grid step; among the most supported candidates smallest worst regret, then smallest mean regret, both up to SLACK x tau; among the equivalent ones the point closest on average to the near-optimal sets.
    No consensus is declared, and the centroid is used, when most seeds are flat (>= 75 % of the grid near-optimal) or when the chosen point is itself not near-optimal in two thirds of the seeds or loses more than 2 tau in one"""
    A = matrix(curves, prefs, seeds); tau = tolerance(A) if tau is None else tau; r = A.max(1, keepdims=True) - A; ok = r <= tau + 1e-12; N = np.array([[dist(a, b) <= STEP + 1e-9 for b in prefs] for a in prefs]); Dm = np.array([[dist(a, b) for b in prefs] for a in prefs]); sup = np.array([[bool((ok[s] & N[j]).any()) for s in range(len(A))] for j in range(len(prefs))]).sum(1)
    c = np.flatnonzero(sup == sup.max()); c = c[r[:, c].max(0) <= r[:, c].max(0).min() + SLACK * tau + 1e-12]; c = c[r[:, c].mean(0) <= r[:, c].mean(0).min() + SLACK * tau + 1e-12]; near = np.array([np.mean([Dm[j, ok[s]].mean() for s in range(len(A))]) for j in c]); j = int(c[np.lexsort((r[:, c].mean(0), near.round(9)))[0]])
    need = int(np.ceil(2 * len(A) / 3)); flat = ok.mean(1) >= FLAT; top = [int(a.argmax()) for a in A]; pair = [(a, b) for a in range(len(A)) for b in range(a)]
    if flat.sum() >= need:
        state = "flat"
    elif not ((r[:, j] <= tau + 1e-12).sum() >= need and r[:, j].max() <= 2 * tau + 1e-12):
        state = "disagreement"
    else:
        state = "exact" if len(set(top)) == 1 else "neighbourhood" if all(N[top[a], top[b]] for a, b in pair) else "region"
    return prefs[j] if state in ("exact", "neighbourhood", "region") else min(prefs, key=lambda p: dist(p, C)), dict(state=state, point=prefs[j], tau=tau, support=int(sup[j]), near_optimal=ok.sum(1).tolist(), worst_regret=float(r[:, j].max()), mean_regret=float(r[:, j].mean()), picks=[prefs[t] for t in top], pick_distance=float(np.mean([dist(prefs[top[a]], prefs[top[b]]) for a, b in pair])) if pair else 0.0, overlap=float(np.mean([(ok[a] & ok[b]).sum() / max(1, (ok[a] | ok[b]).sum()) for a, b in pair])) if pair else 1.0)


def strategies(curves, prefs, seeds, tau=None):
    """preference of every selection method from the given seeds"""
    A = matrix(curves, prefs, seeds); r = A.max(1, keepdims=True) - A; return dict(centroid=min(prefs, key=lambda p: dist(p, C)), v1=consensus({s: curves[s] for s in seeds}, prefs, list(seeds))[0], regional=regional(curves, prefs, seeds, tau)[0], mean_regret=prefs[int(r.mean(0).argmin())], worst_regret=prefs[int(np.lexsort((r.mean(0), r.max(0)))[0])])


if __name__ == "__main__":                                           # development on data already examined: TriFeature, MOSEI, UR-FUNNY (tables of Exp66)
    import json
    for src in ("trifeature", "own_mosei_multitask", "own_humor"):
        J = json.load(open(os.path.join(HERE, "..", "exp66_simplex_full", "tables", src + ".json"))); PF = [tuple(p) for p in J["prefs"]]; print("\n" + src)
        for t in J["tasks"]:
            q = J["curves|54E"][t]; S = [0, 1, 2]; V, T = ({s: dict(zip(PF, np.asarray(q[k])[s])) for s in S} for k in ("sel", "test")); c = min(PF, key=lambda p: dist(p, C)); g = {}
            for h in S:
                for k, p in strategies(V, PF, [s for s in S if s != h]).items():
                    g.setdefault(k, []).append(T[h][p] - T[h][c])
            p, i = regional(V, PF, S); f = lambda x: "(" + ", ".join(f"{v:.2f}" for v in x) + ")"; print(f"  {t:12s} V1 {f(consensus(V, PF, S)[0])} regional {f(p)} {i['state']:13s} point {f(i['point'])} support {i['support']} near-optimal {i['near_optimal']} | gain over centroid on the left-out seed:", {k: round(float(np.mean(v)), 1) for k, v in g.items()})      # noqa: E731

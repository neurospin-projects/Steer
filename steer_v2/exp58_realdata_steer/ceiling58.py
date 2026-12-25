"""Exp58: is the choice of the preference the bottleneck? (exploratory, written after the results)
A. single representation or joined modalities (enc = h1+h2, heads = r1+u1+r2+u2), choice inside the labelled rows.
B. representation and preference per task chosen on the TEST scores of the two other seeds, scored on the third: not a usable procedure, it shows what a nearly noise-free choice would give. python3 ceiling58.py --dataset humor"""
import argparse, os, sys      # noqa: E401
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); from analyze58 import PV, SINGLE, Cells      # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); a = ap.parse_args(); S = Cells(a.dataset); nm = lambda m, s: m if s == 42 else f"{m}@{s}"; J = ("enc", "heads", "cat"); SD = (42, 43, 44); o = []; print("representations in the cells:", {m: sorted({r["rep"] for r in S.d[m]["rows"]}) for m in ("P", "54E", "CoMM", "FactorCL", "SimCLR")})      # noqa: E731
o += ["## A. Choice inside the labelled rows, seeds 42 / 43 / 44 (mean)", "| labels | model | single representation | joined modalities |", "|---|---|---|---|"]; f3 = lambda v: " / ".join(f"{x:.1f}" for x in v) + f" ({np.mean(v):.1f})"      # noqa: E731
for lab, fr in (("5, 10 %", (.05, .1)), ("100 %", (1.,))):
    for m in ("SimCLR", "CoMM", "FactorCL", "P", "A1", "54E"):
        c = []
        for reps in (("h1", "h2", "r1", "r2", "u1", "u2", "m1", "m2"), J):
            try: c.append(f3([S.value(S.end(nm(m, s), fr, reps=reps)) for s in SD]))      # noqa: E701
            except Exception as e: c.append("-")      # noqa: E701,F841
        o.append(f"| {lab} | {m} | {c[0]} | {c[1]} |")
def cube(m, fr, reps, prefs):
    R = []
    for s in SD:
        q = S.d[nm(m, s)]; c = np.argmax(q["cv_bal"].round(6) - 1e-6 * q["cv_ce"], 2); t = 100 * np.take_along_axis(q["test_bal"], c[..., None], 2)[..., 0]; R.append([np.mean([t[i] for i, r in enumerate(q["rows"]) if r["rep"] == k and r["pref"] == p and r["frac"] in fr], 0) for k in reps for p in prefs])
    return np.array(R)      # seed x candidate x task
def lo(X):      # per task / one for all
    z, w = [], []
    for s in range(3):
        M = np.delete(X, s, 0).mean(0); z.append(np.mean([X[s, M[:, t].argmax(), t] for t in range(X.shape[2])])); w.append(X[s, M.mean(1).argmax()].mean())
    return z, w
o += ["", "## B. Choice made on the other two seeds (diagnostic only)", "| labels | model | representations | per task | one for all tasks |", "|---|---|---|---|---|"]
for lab, fr in (("5, 10 %", (.05, .1)), ("100 %", (1.,))):
    for tag, reps in (("single", ("h1", "h2", "u1", "u2")), ("joined", ("enc",))):
        z, w = lo(cube("SimCLR", fr, reps, ("C",))); o.append(f"| {lab} | SimCLR | {tag} | {f3(z)} | {f3(w)} |")
    for tag, reps in (("single", ("h1", "h2", "r1", "r2", "u1", "u2")), ("joined", ("enc", "heads"))):
        for m, pr in (("P", ("C",)), ("A1", PV), ("54E", ("C",)), ("54E", PV)):
            z, w = lo(cube(m, fr, reps, pr)); o.append(f"| {lab} | {m}{' centroid' if pr == ('C',) and m != 'P' else ''} | {tag} | {f3(z)} | {f3(w)} |")
t = "\n".join(o); print(t); open(os.path.join(HERE, "tables", f"ceiling_{a.dataset}.md"), "w").write(t + "\n")

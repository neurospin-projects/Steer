"""Exp56, secondary: how much of the gain needs the preference (54E restricted to the centroid), and the centroid condition of the Exp54 rule.   python3 pref56.py"""
import json, os, sys      # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from analyze56 import J, S, md, seeds, fd      # noqa: E402
R, Q = [], []
for s in seeds:
    T, n = S[s]; P = T.endpoint(n["P"]); A = T.endpoint(n["A1"]); e = {k: T.endpoint(n["54E"], prefs=v) for k, v in (("C", ("C",)), ("all", ("C", "R", "U1", "U2")))}
    for t in ("texture", "deformation", "mean"): R.append([s, t, fd(T.diff(e["C"][t], P[t])), fd(T.diff(e["all"][t], P[t])), fd(T.diff(e["all"][t], e["C"][t]))])      # noqa: E701
    E = {c: json.load(open(os.path.join(J, "steer_exp50", "eval", f"steer_exp50_{c}_s{s}.json")))["refit"]["C"] for c in ("A1", "54E")}
    Q.append([s] + ["/".join(f"{100 * (E['54E'][f'{h}|{q}|{k}']['heldout'] - E['A1'][f'{h}|{q}|{k}']['heldout']):+.1f}" for k in ("linear", "mlp")) for h, q in (("h1", "R"), ("h1", "U1"), ("h2", "R"), ("h2", "U2"))])
o = md(["seed", "task", "54E at the centroid only - P", "54E, 4 preferences - P", "gain from the preference"], R) + "\n\n" + md(["seed", "h1 shape", "h1 deformation", "h2 shape", "h2 texture"], Q); print("=====\n" + o); open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables", "gain_from_preference.md"), "w").write(o + "\n")

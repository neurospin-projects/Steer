"""Exp56, secondary: more labels, and the same comparison at fixed preferences.   python3 more56.py"""
import os, sys      # noqa: E401
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); from analyze56 import S, md, seeds, fa, fd      # noqa: E402
R = []
for s in seeds:
    T, n = S[s]
    for f in (.05, .1, .25, 1.):
        try: E = {c: T.endpoint(n[c], (f,)) for c in n}      # noqa: E701
        except Exception as e: print("no", s, f, type(e).__name__, e); continue      # noqa: E701
        for t in ("texture", "mean"): R.append([s, f"{100 * f:g} %", t] + [fa(T.acc(E[c][t])) for c in n] + [fd(T.diff(E["54E"][t], E[b][t])) for b in ("P", "A1")])      # noqa: E701
o = md(["seed", "labels", "task", "P", "A1", "54E", "54E - P", "54E - A1"], R); print("=====\n" + o); open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tables", "by_label_fraction.md"), "w").write(o + "\n")

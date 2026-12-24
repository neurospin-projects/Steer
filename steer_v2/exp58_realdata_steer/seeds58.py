"""Exp58 over seeds: strict-budget endpoint per seed, the rule for seeds 43 and 44, seed SD against subset SD, chosen preferences, one global preference.   python3 seeds58.py --dataset humor"""
import argparse, collections, os, sys      # noqa: E401
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); from analyze58 import PV, Cells      # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); a = ap.parse_args(); S = Cells(a.dataset); nm = lambda m, s: m if s == 42 else f"{m}@{s}"; seeds = [s for s in (42, 43, 44) if all(nm(m, s) in S.d for m in ("P", "A1", "54E"))]; LOW = (.05, .1); out = []; e = lambda m, s, f=LOW, **k: S.end(nm(m, s), f, **k)      # noqa: E731
md = lambda H, R: "\n".join(["| " + " | ".join(H) + " |", "|" + "---|" * len(H)] + ["| " + " | ".join(map(str, r)) + " |" for r in R])      # noqa: E731
sub = lambda m, s: np.std(np.mean([[S.pick(nm(m, s), f)[3][t] for t in range(len(S.tasks))] for f in LOW], (0, 1)), ddof=1) * 100      # noqa: E731
R = []
for m in ("SimCLR", "CoMM", "FactorCL", "P", "A1", "54E"):
    v = {s: S.value(e(m, s)) for s in seeds if nm(m, s) in S.d}; w = [S.value(e(m, s, (1.,))) for s in v]; sd = lambda x: f"{np.std(x, ddof=1):.1f}" if len(x) > 1 else "-"; R.append([m] + [f"{v[s]:.1f}" if s in v else "-" for s in seeds] + [f"{np.mean(list(v.values())):.1f}", sd(list(v.values())), f"{np.mean([sub(m, s) for s in v]):.1f}", f"{np.mean(w):.1f}", sd(w)])
out += ["## Balanced accuracy, strict budget, 5 and 10 % labels", md(["model"] + [f"seed {s}" for s in seeds] + ["mean", "SD seeds", "SD labelled subsets", "100 %: mean", "SD seeds"], R)]
R = []
for x, y in (("54E", "P"), ("54E", "A1"), ("A1", "P"), ("54E", "FactorCL"), ("54E", "CoMM"), ("P", "SimCLR"), ("P", "raw"), ("54E", "raw")):
    d = {s: S.diff(e(x, s), S.end(y, LOW) if y == "raw" else e(y, s)) for s in seeds}; n = sum(d[s].endswith("*") for s in (43, 44) if s in d); f = [S.value(e(x, s, (1.,))) - S.value(S.end(y, (1.,)) if y == "raw" else e(y, s, (1.,))) for s in seeds]
    R.append([f"{x} - {y}"] + [d[s] for s in seeds] + ["incomplete" if not {43, 44} <= set(seeds) else ("not confirmed", "not settled", "confirmed")[n], " / ".join(f"{v:+.1f}" for v in f)])
out += ["## Differences, 5 and 10 % labels (95 % interval; * = present)", md(["difference"] + [f"seed {s}" for s in seeds] + ["rule on 43 and 44", "100 % labels, each seed"], R)]
R = []
for m in ("A1", "54E"):
    for s in seeds:
        g = max(PV, key=lambda p: 0 if p != "C" else 1); own = e(m, s); one = [np.mean(x, 0) for x in zip(*[S.pick(nm(m, s), f, joint=True)[0] for f in LOW])]; cen = e(m, s, prefs=("C",)); R.append([m, s, f"{S.value(cen):.1f}", f"{S.value(one):.1f}", f"{S.value(own):.1f}", S.diff(own, cen), S.diff(own, one)])
out += ["## Does the preference help?", md(["model", "seed", "centroid only", "one preference and representation for all tasks", "chosen per task", "per task - centroid", "per task - one for all"], R)]
R = []
for m in ("A1", "54E"):
    for i, t in enumerate(S.tasks):
        for s in seeds:
            c = collections.Counter(k.split("@")[1] for f in LOW for k in S.pick(nm(m, s), f)[1][i]); r = collections.Counter(k for f in LOW for k in S.pick(nm(m, s), f)[1][i]).most_common(1)[0]; R.append([m, t, s] + [c.get(p, 0) for p in PV] + [f"{r[0]} ({r[1]}/10)"])
out += ["## Preference chosen (10 draws: 5 and 10 % labels, 5 subsets)", md(["model", "task", "seed", *PV, "most frequent choice"], R)]
if len(S.tasks) > 1:
    out += ["## Per task, mean over seeds, 5 and 10 % labels (100 %)", md(["model", *S.tasks], [[m] + [f"{np.mean([100 * S.bal(e(m, s)[i], i) for s in seeds]):.1f} ({np.mean([100 * S.bal(e(m, s, (1.,))[i], i) for s in seeds]):.1f})" for i in range(len(S.tasks))] for m in ("SimCLR", "CoMM", "FactorCL", "P", "A1", "54E") if all(nm(m, s) in S.d for s in seeds)])]
o = "\n\n".join(out); print(o); os.makedirs(os.path.join(HERE, "tables"), exist_ok=True); open(os.path.join(HERE, "tables", f"seeds_{a.dataset}.md"), "w").write(o + "\n")

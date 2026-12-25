"""Tables T1-T4 of the second protocol from tables/json/criteria.   python3 criteria_tables69.py"""
import json
import os
import sys

import numpy as np

import lib69 as K

D = os.path.join(K.H, "tables", "json", "criteria"); ORDER = ["tri", "mm:general", "mm:f1", "mm", "own:nn", "F:nn", "C:nn", "av", "own:mosei", "F:mosei", "C:mosei", "own:sent", "F:sent", "C:sent", "own:humor", "F:humor", "C:humor", "F:mosi", "C:mosi", "F:sarcasm", "C:sarcasm"]; J = {s: json.load(open(p)) for s in ORDER if os.path.exists(p := os.path.join(D, s.replace(":", "_") + ".json"))}; BN = dict(few="5-10 %", all="100 %"); M = lambda v: float(np.mean(v)); W = lambda n, t, *b: open(os.path.join(K.H, "tables", n + ".md"), "w").write(f"# {t}\n\n" + "\n\n".join(b) + "\n")      # noqa: E731
tab = lambda h, r: "\n".join(["| " + " | ".join(h) + " |", "|" + "---|" * len(h)] + ["| " + " | ".join(map(str, q)) + " |" for q in r]); col = lambda q, k, t: "–" if k not in q else f"{q[k]['test'][t]:.1f}"; sd = lambda v: f"{M(v):+.1f} ({', '.join(f'{x:+.1f}' for x in v)})"; ci = lambda v: f"[{v[0]:+.1f}, {v[1]:+.1f}]"      # noqa: E731
BC = ("P, four heads", "P", "SimCLR", "CLIP-style", "FactorCL", "CoMM", "input features"); PN = K.nm
NOTE = "Preferences are written R/U1/U2. 54E and A1 use the four heads; the selected score is measured on the seed left out, with the preference chosen on the selection scores of the two other seeds. Baselines use their own best representation by the selection score. Values in brackets: 95 % interval over test units; in parentheses: the three seeds."
T1, T2, T3, T4 = ({b: [] for b in BN} for _ in range(4))
for s, j in J.items():
    for b, q in j["budgets"].items():
        for t in q["kept"]:
            for m in ("54E", "A1"):
                z = q["models"][m]; n = j["tasks"][t]; g = lambda h: M([r[t] for r in z["score"][h]]); st = q["strongest"][t]; a = z["against"][st]; v = z["verdict"][t]; mean = np.array(z["test"]).mean(0)[:, t]; bp = z["best"][t]      # noqa: E731
                if m == "54E":
                    c1 = q["models"]["A1"]["score"]["v1"]; T1[b].append([j["title"], n, *[col(q["baselines"], k, t) for k in BC], f"{M([r[t] for r in c1]):.1f}", f"{g('cen'):.1f}", f"**{g('v1'):.1f}**", f"{sd(a['seeds'][t])} {ci(a['interval'][t])} vs {st}", f"{sd(z['against_A1']['seeds'][t])} {ci(z['against_A1']['interval'][t])}"])
                    T3[b].append([j["title"], n, *[PN(p) for p in bp], PN(z["v1"][t]), PN(z["regional"][t]) if z["state"][t] in ("exact", "neighbourhood", "region") else "none (centroid)", z["state"][t], f"{z['rho'][t]:.2f}", " / ".join(str(x) for x in z["near"][t]), f"{sd(z['gain']['seeds'][t])}"])
                    T2[b].append([j["title"], n, *[f"{mean[p]:.1f}" for p in (K.R, K.U1, K.U2, K.CEN)], f"{g('v1'):.1f}", f"{z['span']['raw'][t]:.1f}", f"{sd(z['span']['seeds'][t])} {ci(z['span']['interval'][t])}", f"{M(z['span']['up'][t]):+.1f} / {M(z['span']['down'][t]):+.1f}"])
                y = [v[0] == "yes", v[1] == "yes", v[2] == "outperforming"]; T4[b].append([j["title"], n, m, *v, "**all three**" if all(y) else f"{sum(y)} of 3"])
H1 = ["Dataset", "Task", *["P four heads", "P best", "SimCLR", "CLIP-style", "FactorCL", "CoMM", "Input features"], "A1 selected", "54E centroid", "54E selected", "54E against the strongest baseline", "54E against A1"]
for n, t, h, T in (("criteria_T1_performance", "Exp69, table 1: performance", H1, T1), ("criteria_T2_steering", "Exp69, table 2: steering, 54E", ["Dataset", "Task", "R", "U1", "U2", "Centroid", "Selected", "Raw span", "Reproducible span", "Above / below the centroid"], T2), ("criteria_T3_reproducibility", "Exp69, table 3: reproducibility of the preference, 54E", ["Dataset", "Task", "Seed 42", "Seed 43", "Seed 44", "V1 consensus", "Regional consensus", "Agreement", "Rank correlation", "Acceptable preferences of 16, per seed", "Selected - centroid"], T3), ("criteria_T4_verdict", "Exp69, table 4: the three criteria", ["Dataset", "Task", "Model", "1 Steering exists", "2 Reproducible preference", "3 Against the strongest baseline", "Criteria met"], T4)):
    W(n, t, NOTE + (" Agreement *flat*: most of the grid is acceptable, so equal picks mean nothing." if "T3" in n else ""), *[f"## {BN[b]} of the labels\n\n{tab(h, r)}" for b, r in T.items() if r])
rows = []
for s in ("tri", "mm", "own:mosei", "F:mosei", "C:mosei"):
    for b, q in (J[s]["budgets"].items() if s in J else ()):
        for m in ("54E", "A1"):
            z = q["models"][m]["mean_own"]; k = max((k for k in z["base"] if k != "P, four heads"), key=lambda k: z["base"][k]); a = z["against"][k]; rows.append([J[s]["title"], BN[b], m, f"{z['centroid']:.1f}", f"{M(z['selected']):.1f}", f"{k} {z['base'][k]:.1f}", f"{sd(a['seeds'])} {ci(a['interval'])}", "outperforming" if a["interval"][0] > 0 and min(a["seeds"]) > 0 else "underperforming" if a["interval"][1] < 0 and max(a["seeds"]) < 0 else "inconclusive"])
W("criteria_T5_means", "Exp69: mean over tasks, every task with its own preference", NOTE, tab(["Dataset", "Labels", "Model", "Centroid", "Selected", "Strongest baseline", "Difference", "Verdict"], rows))
if __name__ == "__main__":
    print(open(os.path.join(K.H, "tables", "criteria_T5_means.md")).read()[-2600:]); [print(b, r) for b in BN for r in T4[b] if r[2] == "54E" and "all" in r[-1]]

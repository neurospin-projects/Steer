"""Exp85 tables from tables/json (an85.py) and the training configurations.   python3 tab85.py"""
import collections, glob, json, os      # noqa: E401

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); J = os.path.join(H, "tables", "json"); T = os.path.join(H, "tables"); O = os.path.join(H, "..", "..", "icml_outputs"); M = np.mean; PAIR = (("A1m5", "A1"), ("54Em5", "54E")); ALL = ("A1", "A1m5", "54E", "54Em5")
SRC = ["tri", "mm", "mm_general", "av"] + [f"{p}_{d}" for d in ("mosei", "nn", "humor", "mosi", "sarcasm") for p in ("own", "F", "C")]; DS = dict(tri="TriFeature", mm="MM-IMDb", mm_general="MM-IMDb", av="AV-MNIST", mosei="MOSEI", nn="MOSEI non-neutral", humor="UR-FUNNY", mosi="MOSI", sarcasm="MUsTARD"); PP = dict(own="own", F="FactorCL", C="CoMM"); BN = {"all": "100 %", "few": "5-10 %"}
name = lambda s: DS[s] if s in DS else f"{DS[s.split('_', 1)[1]]}, {PP[s.split('_')[0]]}"      # noqa: E731
D = {s: json.load(open(os.path.join(J, s + ".json"))) for s in SRC if os.path.exists(os.path.join(J, s + ".json"))}
tab = lambda h, r: "\n".join(["| " + " | ".join(h) + " |", "|" + "---|" * len(h)] + ["| " + " | ".join(map(str, q)) + " |" for q in r]) + "\n"      # noqa: E731
sg = lambda v, i: f"{v:+.1f} [{i[0]:+.1f}, {i[1]:+.1f}]"      # noqa: E731
PF = [(i / 4, j / 4, (4 - i - j) / 4) for i in range(5) for j in range(5 - i)] + [(1 / 3,) * 3]; nm = lambda p: "centroid" if p == 15 else {(1, 0, 0): "R", (0, 1, 0): "U1", (0, 0, 1): "U2"}.get(PF[p]) or "/".join(f"{100 * v:.0f}" for v in PF[p])      # noqa: E731
bad = n = 0      # the 15-preference values must be those of Exp78
for s, d in D.items():
    f = os.path.join(H, "..", "exp78_consolidation", "tables", "json", s + ".json"); o = json.load(open(f))
    for b in d["budgets"]:
        for m in ("A1", "54E"):
            if m in d["budgets"][b]["models"]: n += 1; bad += not np.allclose(d["budgets"][b]["models"][m]["test"], o["budgets"][b]["models"][m]["test"])      # noqa: E701,E702
print("containers equal to Exp78:", n - bad, "of", n); assert not bad
R1, R2, R3, W, V, DC, SP, BA = [], [], [], collections.Counter(), collections.Counter(), collections.defaultdict(list), collections.defaultdict(list), collections.Counter()
for s, d in D.items():
    for b in ("all", "few"):
        if b not in d["budgets"]: continue      # noqa: E701
        q = d["budgets"][b]; m = q["models"]
        for t in q["kept"]:
            head = [name(s), d["tasks"][t], BN[b]]; sc = {k: {h: M(m[k]["score"][h], 0)[t] for h in ("cen", "v1")} for k in ALL}; r1 = head + [f"{sc[k]['cen']:.1f} / {sc[k]['v1']:.1f}" for k in ALL]; r2 = list(head)
            for a, o in PAIR:
                for w, key, nn in (("centroid", "centroid_against", o + " centroid"), ("selected", "against", o)):
                    x = m[a][key][nn]; r1.append(sg(x["mean"][t], x["ci"][t]) + " " + x["word"][t]); W[b, a, w, x["word"][t]] += 1; DC[b, a, w].append(x["mean"][t])
                for k in (o, a): r2 += [f"{M(m[k]['span'][t]):.1f} {m[k]['verdict'][t][0]}", f"{m[k]['rho'][t]:.2f} {m[k]['verdict'][t][1]}", nm(m[k]["v1"][t])]; V[b, k, "steering", m[k]["verdict"][t][0]] += 1; V[b, k, "reproducible", m[k]["verdict"][t][1]] += 1; V[b, k, "both", m[k]["verdict"][t] == ["yes", "yes"]] += 1; SP[b, k].append((M(m[k]["span"][t]), m[k]["rho"][t]))      # noqa: E701,E702
            R1.append(r1); R2.append(r2)
            for k in ALL:
                for c, x in m[k]["against"].items():
                    if c.split()[0] in ("P", "P,", "SimCLR", "CoMM", "FactorCL", "GMC", "CLIP-style", "CLIP"): BA[b, k, c, x["word"][t]] += 1; R3.append(head + [k, c, sg(x["mean"][t], x["ci"][t]), x["word"][t]])      # noqa: E701,E702
w = lambda f, *x: open(os.path.join(T, f), "w").write("\n".join(x))      # noqa: E731
w("EXP85_table_1_level.md", "# Exp85, table 1: level with 5 and 15 preferences per update\n", "Test score, mean of three seeds: centroid / selected preference (chosen on the two other seeds). A1m5, 54Em5: 5 preferences per update. Differences: 5 minus 15, paired bootstrap 95 % interval; better or worse only if the interval excludes 0 and the three seeds agree.\n", tab(["Dataset, pipeline", "Task", "Labels", *ALL, "A1: 5 − 15, centroid", "A1: 5 − 15, selected", "54E: 5 − 15, centroid", "54E: 5 − 15, selected"], R1))
w("EXP85_table_2_steering.md", "# Exp85, table 2: steering and reproducibility\n", "Span: best minus worst preference, both chosen on the two other seeds, scored on the test of the third. Rank correlation between seeds, 16 preferences. V1: consensus preference.\n", tab(["Dataset, pipeline", "Task", "Labels"] + [f"{k} {x}" for o in ("A1", "54E") for k in (o, o + "m5") for x in ("span", "rank corr.", "V1")], R2))
w("EXP85_table_3_baselines.md", "# Exp85, table 3: against P and the baselines\n", "Selected preference on the four heads minus the baseline on its own best representation.\n", tab(["Dataset, pipeline", "Task", "Labels", "Model", "Baseline", "Difference", "Verdict"], R3))
h = json.load(open(os.path.join(J, "tri_heads.json"))); w("EXP85_table_4_trifeature_heads.md", "# Exp85, table 4: TriFeature, what the heads contain\n", "Linear probe, 100 % of the labels, held-out 3,000 / test 200, mean of three seeds. Chance: shape 6.7, deformation and texture 10.\n", tab(["Head", "Factor", "Model", "C", "R", "U1", "U2"], [[r, f, k] + [" / ".join(f"{M(h[k][r][e][p], 0)[i]:.0f}" for e in ("heldout", "test200")) if p in h[k][r]["heldout"] else "–" for p in ("C", "R", "U1", "U2")] for r in ("u1", "u2", "r1", "r2", "heads") for i, f in enumerate(("shape", "deformation", "texture")) for k in ("P",) + ALL if k in h and r in h[k]]))
C, tm = [], [0, 0]
for p in ["exp85/logs/checkpoints/steer_exp50_*_s42", "exp85/logs/exp58/runs/*/*_s42", "exp85/logs/exp64/*/exp58/runs/*/*_s42", "exp85/logs/exp67/exp58/runs/*/*_s42", "exp85/logs/exp72/exp58/runs/*/*_s42"]:
    for f in sorted(glob.glob(os.path.join(O, p))):
        if "_lr_" in f: continue      # noqa: E701
        g = [[json.load(open(q)).get("minutes") for q in glob.glob(x[:-2] + "4[234]/config.json")] for x in (f, f.replace("exp85/logs/", "") if glob.glob(f.replace("exp85/logs/", "") + "/config.json") else f.replace("exp85/logs/", "exp85/logs15/"))]; C.append([f.split("logs/")[1][:-4].replace("exp58/runs/", "").replace("checkpoints/steer_exp50_", "TriFeature/")] + [f"{M(v):.0f} (n = {len(v)})" if v else "–" for v in g])
w("EXP85_table_5_training_time.md", "# Exp85, table 5: training minutes on one H100, mean per seed\n", "From the configuration files of the runs. Seeds 42, 43, 44.\n", tab(["Run", "5 preferences", "15 preferences"], C))
json.dump({"|".join(map(str, k)): v for c in (W, V, BA) for k, v in c.items()}, open(os.path.join(T, "EXP85_counts.json"), "w"), indent=0)
for b in ("all", "few"):
    print("==", BN[b]); [print(" ", a, wh, {x: W[b, a, wh, x] for x in ("better", "level", "worse")}, f"mean diff {M(DC[b, a, wh]):+.2f} min {min(DC[b, a, wh]):+.1f} max {max(DC[b, a, wh]):+.1f}") for a, _ in PAIR for wh in ("centroid", "selected")]
    [print(" ", k, "steering", {x: V[b, k, "steering", x] for x in ("yes", "inconclusive", "no")}, "reproducible", {x: V[b, k, "reproducible", x] for x in ("yes", "inconclusive", "no")}, "both", V[b, k, "both", True], "mean span, rho", np.round(M(SP[b, k], 0), 2)) for k in ALL]
    [print("  against", c, {k: "/".join(str(BA[b, k, c, x]) for x in ("better", "level", "worse")) for k in ALL}) for c in sorted({k[2] for k in BA if k[0] == b})]

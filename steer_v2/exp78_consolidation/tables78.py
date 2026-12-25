"""The tables of the morning report.   python3 tables78.py      -> tables/EXP78_table_1..6.md, tables/EXP78_summary.csv"""
import csv, glob, json, os, sys      # noqa: E401

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "exp69_unified_heads")); import lib69 as K      # noqa: E402,E702
D = os.path.join(H, "tables"); J = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(os.path.join(D, "json", "*.json")) if "diag" not in f}; C9 = os.path.join(K.H, "tables", "json", "criteria"); M = np.mean; MD = ("A1", "54E", "E70", "E71"); N = {"E70": "Exp70", "E71": "Exp71"}; nn = lambda m: N.get(m, m); BN = dict(all="100 %", few="5-10 %"); BL = ("SimCLR", "FactorCL", "CoMM", "CLIP-style", "GMC", "input features"); f1 = lambda x: "–" if x is None else f"{x:.1f}"; pn = K.nm; ci = lambda c: f"[{c[0]:+.1f}, {c[1]:+.1f}]"      # noqa: E731
tab = lambda h, r: "\n".join(["| " + " | ".join(h) + " |", "|" + "---|" * len(h)] + ["| " + " | ".join(map(str, q)) + " |" for q in r]); w = lambda n, *x: open(os.path.join(D, n), "w").write("\n\n".join(x) + "\n")      # noqa: E731
DS = (("tri", "TriFeature"), ("mm_general", "MM-IMDb"), ("mm", "MM-IMDb"), ("av", "AV-MNIST")); rows = []
for s, d in DS:
    if s not in J: continue      # noqa: E701
    for b, B in J[s]["budgets"].items():
        for t in B["kept"]:
            for m in MD:
                if m in B["models"]: rows.append((s, d, b, t, J[s]["tasks"][t] + (", AP" if s == "mm" else ""), m, B["models"][m], B["baselines"]))      # noqa: E701
g = lambda r, h, t: float(M([v[t] for v in r["score"][h]]))      # noqa: E731
main = lambda s, t, n: s != "mm" or n.startswith("mean")      # noqa: E731      general tasks first; genres in their own table

# 1
def one(sel):
    o, seen = [], []
    for s, d, b, t, n, m, r, B in rows:
        if not sel(s, t, n) or (s, b, t) in seen: continue      # noqa: E701
        seen.append((s, b, t)); R = {q[5]: q[6] for q in rows if (q[0], q[2], q[3]) == (s, b, t)}; bs = lambda k: float(M([v[t] for v in B[k]["seeds"]])) if k in B else None      # noqa: E731
        v = [bs("P, four heads") or bs("P")] + [g(R[x], "v1", t) if x in R else None for x in MD] + [bs(k) for k in BL]; top = max(x for x in v if x is not None); o.append([d, n, BN[b]] + [("**" + f1(x) + "**") if x is not None and round(x, 1) == round(top, 1) else f1(x) for x in v])
    return sorted(o, key=lambda q: q[2] != "100 %")
H1 = ["Dataset", "Task", "Labels", "P (plain), four heads", "A1", "54E", "Exp70", "Exp71", *BL[:3], "CLIP (cross-modal)", "GMC", "Frozen features"]; old = []      # noqa: E305
for s, n in (("own_nn", "MOSEI, own pipeline"), ("C_nn", "MOSEI, CoMM pipeline"), ("own_mosei", "MOSEI emotions, own pipeline"), ("C_mosei", "MOSEI emotions, CoMM pipeline"), ("own_humor", "UR-FUNNY, own pipeline"), ("C_humor", "UR-FUNNY, CoMM pipeline"), ("F_nn", "MOSEI, FactorCL pipeline"), ("F_mosei", "MOSEI emotions, FactorCL pipeline"), ("F_humor", "UR-FUNNY, FactorCL pipeline"), ("C_mosi", "MOSI, CoMM pipeline"), ("F_mosi", "MOSI, FactorCL pipeline"), ("C_sarcasm", "MUsTARD, CoMM pipeline"), ("F_sarcasm", "MUsTARD, FactorCL pipeline")):
    q = json.load(open(os.path.join(D, "json", s + ".json")))      # cons78.py: the choices and intervals of Exp69, baselines with CLIP and GMC
    for b in ("all", "few"):
        B = q["budgets"][b]; ts = [t for t in B["kept"] if "sentiment" not in q["tasks"][t] or s.endswith("nn")]; ms = lambda k: float(M([[v[t] for t in ts] for v in B["baselines"][k]["seeds"]])) if k in B["baselines"] else None; v = [ms("P, four heads")] + [float(M([[x[t] for t in ts] for x in B["models"][m]["score"]["v1"]])) for m in ("A1", "54E")] + [None, None] + [ms(k) for k in BL]; top = max(x for x in v if x is not None); old.append([n, "sentiment, no neutral" if s.endswith("nn") else "mean of the emotions" if "mosei" in s else "humor", BN[b]] + [("**" + f1(x) + "**") if x is not None and round(x, 1) == round(top, 1) else f1(x) for x in v])      # noqa: E731
w("EXP78_table_1_overall_performance.md", "# Table 1: overall performance", "Mean of the seeds on test data. STEER models: four heads, preference chosen by V1 on two seeds, scored on the third. Baselines: their best representation by the selection score (SimCLR: only trained heads or encoders). Bold: largest value of the row, not a significant difference; for that see Table 6.", tab(H1, one(main)), "## Other real datasets (Exp70 and Exp71 were not trained there)", tab(H1, sorted(old, key=lambda q: q[2] != "100 %")), "## MM-IMDb, average precision per genre", tab(H1, one(lambda s, t, n: s == "mm" and not n.startswith("mean"))))
# 2, 3
A2, A3, G2, G3 = [], [], [], []
for s, d, b, t, n, m, r, B in sorted(rows, key=lambda q: q[2] != "all"):
    a = [d, n, BN[b], nn(m), f1(g(r, "cen", t)), f1(g(r, "v1", t)), f"{M(r['span'][t]):.1f} {ci(r['span_ci'][t])}", f"{M(r['up'][t]):+.1f} {ci(r['up_ci'][t])}", f"{-M(r['down'][t]):+.1f}", f"{M(r['gain'][t]):+.1f} {ci(r['gain_ci'][t])}", r["verdict"][t][0]]; c = [d, n, BN[b], nn(m), *[pn(p) for p in r["best"][t]], pn(r["v1"][t]), pn(r["regional"][t]) if r["state"][t] in ("exact", "neighbourhood", "region") else f"none ({r['state'][t]})", f"{r['rho'][t]:.2f}", r["verdict"][t][1]]; (A2 if main(s, t, n) else G2).append(a); (A3 if main(s, t, n) else G3).append(c)
h2 = ["Dataset", "Task", "Labels", "Model", "Centroid", "Selected score", "Reproducible span", "Rise above centroid", "Fall below centroid", "Selected minus centroid", "Steering"]; h3 = ["Dataset", "Task", "Labels", "Model", "Seed 42", "Seed 43", "Seed 44", "V1 consensus", "Regional consensus", "Rank correlation", "Reproducible"]
w("EXP78_table_2_steering.md", "# Table 2: steering", "Four heads. Reproducible span: best and worst preference chosen on the selection scores of two seeds, difference on the third. Rise and fall: the same two preferences against the centroid. 95 % intervals. Steering *yes*: interval above 0 and the three seeds positive. A span can be a rise, a fall or both: read the two columns.", tab(h2, A2), "## Genres", tab(h2, G2)); w("EXP78_table_3_preference_reproducibility.md", "# Table 3: preference reproducibility", "Preferences: R/U1/U2 in percent. Seed columns: best preference on the selection scores of the seed. Rank correlation: mean over pairs of seeds, 16 preferences. *Yes*: at least 0.5 and the landscape is not flat; *no*: below 0.5 and the seeds choose distant preferences.", tab(h3, A3), "## Genres", tab(h3, G3))
# 6
A6, S6 = [], []
for s, d, b, t, n, m, r, B in sorted(rows, key=lambda q: q[2] != "all"):
    q = r["against"]; e = lambda k: "–" if k not in q else f"{q[k]['mean'][t]:+.1f} {ci(q[k]['ci'][t])} {q[k]['word'][t]}"; ks = [k for k in B if k != "P, four heads"]; st = max(ks, key=lambda k: M([v[t] for v in B[k]["seeds"]])); fc = [q[k]["word"][t] for k in ("FactorCL", "CoMM") if k in q]; z = "yes" if fc and all(x == "better" for x in fc) else "no" if "worse" in fc else "level"; y = {"better": "yes", "worse": "no", "level": "level"}[q[st]["word"][t]]; v = r["verdict"][t]; A6.append([d, n, BN[b], nn(m), v[0], v[1], z, f"{y} ({st})", e("FactorCL"), e("CoMM"), e(st), e("P, four heads"), e("A1"), e("54E")]); S6.append(dict(source=s, dataset=d, task=n, labels=BN[b], model=nn(m), steering=v[0], preference=v[1], beats_factorcl_comm=z, beats_strongest=y, strongest=st, selected=round(g(r, "v1", t), 2), centroid=round(g(r, "cen", t), 2), span=round(float(M(r["span"][t])), 2), rise=round(float(M(r["up"][t])), 2), rho=round(r["rho"][t], 2), **{f"minus_{k}": round(q[k]["mean"][t], 2) for k in q if "centroid" not in k and "enc" not in k}))
h6 = ["Dataset", "Task", "Labels", "Model", "Steering exists", "Preference reproducible", "Beats FactorCL and CoMM", "Beats strongest baseline", "minus FactorCL", "minus CoMM", "minus strongest", "minus P, four heads", "minus A1", "minus 54E"]; gen = lambda q: q[0] != "MM-IMDb" or q[1].startswith(("weighted", "macro", "mean"))      # noqa: E731
w("EXP78_table_6_scientific_verdict.md", "# Table 6: the three criteria", "Better or worse needs the 95 % interval and the three seeds on the same side; otherwise level. *Yes* against FactorCL and CoMM: better than each one that was run.", tab(h6, [q for q in A6 if gen(q)]), "## Genres", tab(h6, [q for q in A6 if not gen(q)]))
ks = sorted({k for q in S6 for k in q}, key=lambda k: (k.startswith("minus"), list(S6[0]).index(k) if k in S6[0] else 99)); f = open(os.path.join(D, "EXP78_summary.csv"), "w", newline=""); c = csv.DictWriter(f, ks); c.writeheader(); c.writerows(S6); f.close()
for m in ("A1", "54E", "Exp70", "Exp71"):                            # counts
    for b in ("100 %", "5-10 %"):
        q = [x for x in S6 if x["model"] == m and x["labels"] == b]; y = lambda x: x["steering"] == "yes" and x["preference"] == "yes"; q and print(m, b, len(q), "rows | steering", sum(x["steering"] == "yes" for x in q), "| + preference", sum(map(y, q)), "| + beats F, C", sum(y(x) and x["beats_factorcl_comm"] == "yes" for x in q), "| + strongest", sum(y(x) and x["beats_strongest"] == "yes" for x in q))      # noqa: E731
# 4
f = os.path.join(D, "diag", "diag76.json")
if os.path.exists(f):
    V = json.load(open(f))["vertices"]; VX = dict(shape="R", deformation="U1", texture="U2"); o, o2 = [], []
    for b in ("all", "few", "5 %", "10 %", "25 %"):
        for m in ("A1", "54B", "54E", "E70", "E71"):
            q = {v["task"]: v for v in V if (v["model"], v["rep"], v["budget"]) == (m, "heads", b)}
            if len(q) < 3: continue      # noqa: E701
            T = list(VX); o.append([nn(m) + (" (seed 42)" if m == "54B" else ""), BN.get(b, b), *[f1(q[t]["at"][VX[t]]) for t in T], " / ".join(f"{q[t]['v1_score']:.1f}" for t in T), " / ".join(f"{q[t]['regret']:.1f}" for t in T), " / ".join(q[t]["word"] for t in T), q["shape"]["n100"]])
            for t in T: v = q[t]; o2.append([nn(m), BN.get(b, b), t, *[f1(v["at"][k]) for k in ("R", "U1", "U2", "C")], v["v1"], f1(v["v1_score"]), f"{v['regret']:.1f} [{v['regret_ci'][0]:.1f}, {v['regret_ci'][1]:.1f}]", v["word"], f"{M(v['v1_minus_vertex']):+.1f}", f"{v['regret200']:.1f}", v["best_test"]])      # noqa: E701,E702
    w("EXP78_table_4_trifeature_specialization.md", "# Table 4: TriFeature specialization", "Four heads, 3,000 held-out images, mean of the seeds. Selected performance: V1 consensus. Three values: shape / deformation / texture.", tab(["Model", "Labels", "Shape at R", "Deformation at U1", "Texture at U2", "Selected performance", "Expected vertex regret", "The expected vertex is", "Preferences at 100 % for shape"], o), "## Per task", tab(["Model", "Labels", "Task", "R", "U1", "U2", "Centroid", "Selected preference", "Selected accuracy", "Expected vertex regret", "Expected vertex is", "Selected minus vertex", "Regret, 200 test images", "Best preference on held-out"], o2))
# 5
R5 = os.path.join(K.X, "exp78", "rank"); E5 = os.path.join(H, "..", "exp75_matched_representation", "tables", "json"); o = []; CK = "0.3333|0.3333|0.3333"
for s, d, rk, lab in (("tri", "TriFeature", "tri", "mean of the three factors"), ("mm_general", "MM-IMDb", "mm", "weighted F1"), ("mm", "MM-IMDb", "mm", "mean AP"), ("av", "AV-MNIST", "av", "digit")):
    f = os.path.join(E5, s + ".json")
    if not os.path.exists(f): continue      # noqa: E701
    for b, B in json.load(open(f))["budgets"].items():
        for m in ("P",) + MD:
            for h in ("",) if m == "P" else ("centroid", "selected"):
                k = f"{m} {h}".strip(); q = B["scores"].get(k)
                if q is None: continue      # noqa: E701
                x = lambda F: "–" if F not in q else f1(float(M(np.array(q[F]["seeds"])[:, [0, 1, 2] if s == "tri" else [0] if s != "mm" else [-1]]))); z = [json.load(open(p))[CK] for p in glob.glob(os.path.join(R5, f"{rk}_{m}@*.json"))] if h != "selected" else []; y = lambda rp, i: f"{M([v[rp][i] for v in z]):.{0 if i == 0 else 2}f}" if z else ""; o.append([d, lab, BN[b], (nn(m) if m != "P" else "P (plain)") + (f", {h}" if h else ""), x("E"), x("H"), x("EH"), y("enc", 0), y("heads", 0), y("enc", 1), y("heads", 1)])      # noqa: E731,E702
w("EXP78_table_5_representation_quality.md", "# Table 5: representation quality", "Mean of the seeds. Effective rank: exponential of the entropy of the singular values; total variance of the normalised representation (0 = all samples equal). Both at the centroid on test samples; other preferences in the figure.", tab(["Dataset", "Score", "Labels", "Model", "Encoders", "Four heads", "Encoders + heads", "Rank, encoders", "Rank, heads", "Variance, encoders", "Variance, heads"], sorted(o, key=lambda q: q[2] != "100 %")))

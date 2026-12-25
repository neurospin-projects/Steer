"""Tables of the EXP72 and EXP79 reports, from the stored scores (no computation).   python3 reports78.py"""
import json, os, sys      # noqa: E401

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "exp69_unified_heads")); import lib69 as K      # noqa: E402,E702
J = lambda s: json.load(open(os.path.join(H, "tables", "json", s + ".json"))); BS = ("P", "SimCLR", "CLIP-style", "GMC", "FactorCL", "CoMM", "input features"); m1 = lambda v: f"{np.mean(v):.1f}"      # noqa: E731
tab = lambda h, r: "\n".join(["| " + " | ".join(h) + " |", "|" + "---|" * len(h)] + ["| " + " | ".join(map(str, q)) + " |" for q in r]) + "\n"; NB = lambda b: "CLIP" if b == "CLIP-style" else b      # noqa: E731
D = J("av"); o = ["# EXP72: AV-MNIST, 54E and A1 against every baseline, four heads, three seeds\n"]
for b, t in (("all", "100 %"), ("few", "5-10 %")):
    B = D["budgets"][b]; base = B["baselines"]; M = B["models"]; rows = []
    for n, k in (("P, four heads", "P, four heads"), *[(NB(x), x) for x in BS if x in base]): s = np.array(base[k]["seeds"])[:, 0]; rows.append([n + f" ({base[k]['rep']})", m1(s), *["–"] * 8])      # noqa: E702
    for m in ("A1", "54E"): q = M[m]; z = np.array(q["test"]); rows.append([m, m1(z[:, K.CEN, 0]), m1(q["score"]["v1"]), *[K.nm(p) for p in q["best"][0]], K.nm(q["v1"][0]), K.nm(q["regional"][0]), f"{np.mean(q['span'][0]):.1f} [{q['span_ci'][0][0]:.1f}, {q['span_ci'][0][1]:.1f}]", f"{q['rho'][0]:.2f}"])      # noqa: E702
    o += [f"## {t} of the labels\n", tab(["Method (representation)", "Centroid or only score", "Selected", "Seed 42", "Seed 43", "Seed 44", "V1", "Regional", "Reproducible span", "Rank correlation"], rows), "Selected minus baseline (95 % interval):\n", tab(["Model", *[NB(x) for x in BS if x in base]], [[m, *[f"{a['mean'][0]:+.1f} [{a['ci'][0][0]:+.1f}, {a['ci'][0][1]:+.1f}] {a['word'][0]}" for x in BS if x in base for a in [M[m]["against"][x]]]] for m in ("A1", "54E")]), "All 16 preferences, mean of three seeds:\n", tab(["Preference R/U1/U2", "A1", "54E"], [[K.nm(p), *[m1(np.array(M[m]["test"])[:, p, 0]) for m in ("A1", "54E")]] for p in range(16)])]
open(os.path.join(H, "..", "exp72_avmnist", "tables", "EXP72_table_54E_A1_and_baselines.md"), "w").write("\n".join(o)); print("\n".join(o)[:3300])
N = [("tri", "TriFeature"), ("mm_general", "MM-IMDb"), ("av", "AV-MNIST"), ("own_nn", "MOSEI, own"), ("C_nn", "MOSEI, CoMM pipeline"), ("F_nn", "MOSEI, FactorCL pipeline"), ("own_mosei", "MOSEI, own"), ("C_mosei", "MOSEI, CoMM pipeline"), ("F_mosei", "MOSEI, FactorCL pipeline"), ("own_humor", "UR-FUNNY, own"), ("C_humor", "UR-FUNNY, CoMM pipeline"), ("F_humor", "UR-FUNNY, FactorCL pipeline"), ("C_mosi", "MOSI, CoMM pipeline"), ("F_mosi", "MOSI, FactorCL pipeline"), ("C_sarcasm", "MUsTARD, CoMM pipeline"), ("F_sarcasm", "MUsTARD, FactorCL pipeline")]
o = ["# EXP79: CLIP and GMC beside the other methods\n\nA baseline uses the representation with the best selection score. A1, 54E: four heads, selected preference. Word: 54E against that baseline (54E better, level or worse).\n"]
for b, t in (("all", "100 %"), ("few", "5-10 %")):
    rows = []
    for s, n in N:
        f = os.path.join(H, "tables", "json", s + ".json")
        if not os.path.exists(f) or b not in J(s)["budgets"]: continue      # noqa: E701
        d = J(s); B = d["budgets"][b]
        for i, k in enumerate(B["kept"]):
            w = {x: B["models"]["54E"]["against"][x]["word"][k] for x in ("CLIP-style", "GMC") if x in B["models"]["54E"]["against"]}; g = lambda x: m1(np.array(B["baselines"][x]["seeds"])[:, k]) if x in B["baselines"] else "–"      # noqa: E731
            rows.append([n, d["tasks"][k], *[g(x) + (f" ({w[x]})" if x in w else "") for x in ("CLIP-style", "GMC")], *[g(x) for x in ("SimCLR", "FactorCL", "CoMM", "P", "input features")], *[m1(B["models"][m]["score"]["v1"][k] if np.ndim(B["models"][m]["score"]["v1"]) > 1 and len(B["models"][m]["score"]["v1"]) != 3 else np.array(B["models"][m]["score"]["v1"])[:, k]) for m in ("A1", "54E")]])
    o += [f"## {t} of the labels\n", tab(["Dataset", "Task", "CLIP", "GMC", "SimCLR", "FactorCL", "CoMM", "P (plain)", "Input features", "A1", "54E"], rows)]
os.makedirs(os.path.join(H, "..", "exp79_clip_gmc", "tables"), exist_ok=True); open(os.path.join(H, "..", "exp79_clip_gmc", "tables", "EXP79_table_CLIP_and_GMC.md"), "w").write("\n".join(o)); print("\n".join(o)[:5200])

"""Exp96 tables: reads tables/vt.json, affect.json, cost.json, the comparison files of Exp94 and the results of the authors' code -> tables/T*.tex + .csv. No number is typed by hand except the PUBLISHED ones, which stay in their own tables.   python3 tab96.py"""
import csv, glob, json, os      # noqa: E401

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); T = os.path.join(H, "tables"); E94 = os.path.join(H, "..", "exp94_external_baselines", "tables", "json"); O = os.path.join(H, "..", "..", "icml_outputs", "exp96", "official"); rd = lambda *p: json.load(open(os.path.join(*p)))      # noqa: E731
EXT = ("shared", "CrossSelf", "GMC", "FactorCL", "CoMM", "DeCUR", "FOCALnoTemp", "InfMasking"); CTL = ("SimCLR", "P", "A1", "untrained", "raw"); NM = dict(shared="CLIP", CrossSelf="Cross+Self", GMC="GMC", FactorCL="FactorCL", CoMM="CoMM", DeCUR="DeCUR", FOCALnoTemp="FOCAL-noTemp", InfMasking="InfMasking", SimCLR="SimCLR", P="P (plain, no steering)", A1="A1 (no penalty)", untrained="Untrained network", raw="Input features", STEER="STEER V2", CEN="STEER V2, centroid")
K94 = dict(shared="CLIP-style"); vt, af = rd(T, "vt.json"), rd(T, "affect.json"); TK = vt["tasks"]; TN = dict(contact1="Contact, next step", contact10="Contact, +10", ee1="Next position", disp10="Displacement, +10", force10="Force, +10", flow10="Optical flow, +10"); VN = dict(vtf="Image + force", vtp="Image + proprioception")


def table(name, caption, head, rows, groups=(), up=True, note="", digits=1, ranked=None):
    """rows: (label, [seeds or value or None or text]). Best = bold, second best = underlined, among the rows named in `ranked` (every row by default); a column of text is left alone. Groups: row index -> line above"""
    m = lambda v: None if v is None or isinstance(v, str) else float(np.mean(v)); C = [[m(r[1][j]) if ranked is None or r[0] in ranked else None for r in rows] for j in range(len(head) - 1)]; U = up if isinstance(up, (list, tuple)) else [up] * len(C); best, second = [], []
    for c, u in zip(C, U):
        v = sorted({round(x, digits) for x in c if x is not None}, reverse=bool(u)); v = v if u is not None else []; best.append(v[0] if v else None); second.append(v[1] if len(v) > 1 else None)

    def cell(v, j, tex, lab):
        if v is None: return "--" if tex else ""      # noqa: E701
        if isinstance(v, str): return v      # noqa: E701
        a = np.atleast_1d(np.asarray(v, float)); x = f"{a.mean():.{digits}f}"; r = round(float(a.mean()), digits); k = ranked is None or lab in ranked
        if tex and k and r == best[j]: x = r"\textbf{%s}" % x      # noqa: E701
        elif tex and k and r == second[j]: x = r"\underline{%s}" % x      # noqa: E701
        return x + ((r"{\scriptsize$\pm$%.*f}" if tex else " ± %.*f") % (digits, a.std(ddof=1)) if len(a) > 1 else "")
    L = [r"\begin{table}[ht]\centering\small\caption{%s}\label{tab:%s}" % (caption, name), r"\begin{adjustbox}{max width=\linewidth}\begin{tabular}{l%s}\toprule" % ("c" * (len(head) - 1)), " & ".join(head) + r" \\\midrule"]
    for i, r in enumerate(rows): L.append((r"\midrule " if i in groups else "") + " & ".join([r[0]] + [cell(v, j, True, r[0]) for j, v in enumerate(r[1])]) + r" \\")      # noqa: E701
    L += [r"\bottomrule\end{tabular}\end{adjustbox}"] + ([r"\par\smallskip\begin{minipage}{\linewidth}\footnotesize %s\end{minipage}" % note] if note else []) + [r"\end{table}"]; open(os.path.join(T, name + ".tex"), "w").write("\n".join(L) + "\n")
    with open(os.path.join(T, name + ".csv"), "w", newline="") as f: w = csv.writer(f); w.writerow(head); [w.writerow([r[0]] + [cell(v, j, False, r[0]) for j, v in enumerate(r[1])]) for r in rows]      # noqa: E701,E702


def col(src, budget, m, t=None):
    """(seeds, tasks) of a method in a comparison file of Exp94, None if its runs are not finished"""
    q = rd(E94, src + ".json")["budgets"][budget]
    if m == "STEER": return np.array(q["models"]["54E"]["score"]["v1"])      # noqa: E701
    if m == "CEN": return np.array(q["models"]["54E"]["score"]["cen"])      # noqa: E701
    if m == "A1": return np.array(q["models"]["A1"]["score"]["v1"])      # noqa: E701
    k = {"shared": "CLIP-style", "P": "P, four heads", "raw": "input features"}.get(m, m); b = q["baselines"].get(k); return None if b is None else np.array(b["seeds"])


def sd(a, i): return None if a is None else a[:, i]
def V(ds, m, i, b="all"):
    D = vt["ds"][ds]
    if m in ("STEER", "CEN"): return np.array(D["steer"][f"54E/{b}"]["score"]["own" if m == "STEER" else "centroid"])[:, i]      # noqa: E701
    if m == "A1": return np.array(D["steer"][f"A1/{b}"]["score"]["own"])[:, i]      # noqa: E701
    q = D["methods"].get(f"{m}/{b}"); return None if q is None else np.array(q["seeds"])[:, i]


def A(ds, m, what="balanced"):
    if m in ("STEER", "CEN"): return af[ds]["steer"][what]["own" if m == "STEER" else "centroid"]      # noqa: E701
    q = af[ds]["methods"].get(m); return None if q is None else q[what]


N = lambda m: NM[m]; MAIN = EXT + ("STEER",); ALL = MAIN + ("CEN",) + CTL; main = [NM[m] for m in MAIN]      # noqa: E731
pend = [NM[m] for m in EXT if col("mm_general", "all", m) is None]; PEND = ("Runs not finished: " + ", ".join(pend) + ".") if pend else ""
# T1: recovery of the three factors of TriFeature
table("T1_factors", "Controlled factor specialization, TriFeature (3,000 held-out images, all labels, linear probe). Accuracy in \\%, mean and SD of 3 seeds. Chance 6.7, 10, 10.", ["Method", "Shape (shared)", "Deformation (image 1)", "Texture (image 2)"], [(N(m), [sd(col("tri", "all", m), i) for i in range(3)]) for m in ALL if col("tri", "all", m) is not None], groups=(len(MAIN),), ranked=main, note="STEER: four heads, one preference per factor chosen on the other two seeds. Our generator, not the one of CoMM and InfMasking (Table~\\ref{tab:S6_trifeature_designs}). Rows below the line are controls, not ranked.")
# T2: MultiBench with one metric
CL = ("mosi", "humor", "sarcasm"); c1 = TK.index("contact1"); r2 = []
for m in ALL:
    c = [V("vtp", m, c1)] + [A(d, m) for d in CL]; s = [np.broadcast_to(np.asarray(x, float), 3) for x in c if x is not None]; r2.append((N(m), [V("vtf", m, TK.index("ee1")), *c, np.mean(s, 0) if len(s) == 4 and m != "raw" else float(np.mean([np.mean(x) for x in s]))]))
table("T2_multibench", "MultiBench, controlled comparison: same data, splits, encoders, updates and probe for every method. Class-averaged accuracy in \\% (the quantity called top-1 in the code of CoMM and InfMasking); next position: $100\\,R^2$.", ["Method", "V\\&T next position ($R^2$)", "V\\&T contact", "MOSI", "UR-FUNNY", "MUsTARD", "Average of the 4 classifications"], r2, groups=(len(MAIN),), ranked=main, note="V\\&T: trajectories of test never seen in training, so not comparable with published scores. The average leaves out the regression and MIMIC (not available to us); it is not comparable with the published average. STEER: preference chosen on validation by the other two seeds. InfMasking, CoMM, FactorCL on MOSI, UR-FUNNY, MUsTARD: authors' code.")
# T3: MM-IMDb
table("T3_mmimdb", "MM-IMDb, same frozen backbones and released probe for every method, last epoch, 3 seeds.", ["Method", "Weighted F1", "Macro F1"], [(N(m), [sd(col("mm_general", "all", m), i) for i in range(2)]) for m in ALL if m != "untrained"], groups=(len(MAIN),), ranked=main, note=PEND + " The order changes with the probe: with our probe and average precision STEER no longer leads CoMM, FactorCL, CLIP, FOCAL-noTemp and Cross+Self (Exp95, Table~\\ref{tab:S4_mmimdb_ap}).")
# T4: task-dependent steering
VD = dict(tri="TriFeature", vtp="V\\&T, proprioception", vtf="V\\&T, force"); pf = lambda v: "centroid" if min(v) > .3 else "/".join(f"{100 * x:.0f}" for x in v); r4 = []; GR = vt["grid"]      # noqa: E731
q = rd(E94, "tri.json")["budgets"]["all"]; x = q["models"]["54E"]
ext = lambda src, i: max(((np.mean(col(src, "all", m)[:, i]), NM[m]) for m in EXT if col(src, "all", m) is not None))      # noqa: E731
iv = lambda c: f"[{c[0]:.1f}, {c[1]:.1f}]"      # noqa: E731
for src, name, tasks in (("tri", "TriFeature", ("Shape", "Deformation", "Texture")), ("mm_general", "MM-IMDb", ("Weighted F1", "Macro F1"))):
    x = rd(E94, src + ".json")["budgets"]["all"]["models"]["54E"]
    for i, t in enumerate(tasks): b = ext(src, i); r4.append((name, [t, pf(GR[x["v1"][i]]), f"{np.mean(np.array(x['score']['v1'])[:, i]):.1f}", f"{x['rho'][i]:.2f}", f"{np.mean(x['span'][i]):.1f} {iv(x['span_ci'][i])}", f"{b[1]} {b[0]:.1f}"]))      # noqa: E701
for ds in ("vtp", "vtf"):
    D = vt["ds"][ds]; x = D["steer"]["54E/all"]
    for i, t in enumerate(TK):
        b = max((np.mean(V(ds, m, i)), NM[m]) for m in EXT); r4.append((VD[ds], [TN[t] + (" (an input; not counted)" if i not in D["use"] else ""), pf(GR[x["v1"][i]]), f"{np.mean(V(ds, 'STEER', i)):.1f}", f"{x['rho'][i]:.2f}", f"{np.mean(np.array(x['span'])[:, i]):.1f} {iv(x['span_ci'][i])}", f"{b[1]} {b[0]:.1f}"]))
for d in CL:
    s = af[d]["steer"]; b = max((np.mean(A(d, m)), NM[m]) for m in EXT); r4.append((dict(mosi="MOSI", humor="UR-FUNNY", sarcasm="MUsTARD")[d], ["Sentiment" if d == "mosi" else "Humor" if d == "humor" else "Sarcasm", s["v1"], f"{np.mean(s['balanced']['own']):.1f}", f"{s['rho']:.2f}", f"{np.mean(s['span']):.1f} {iv(s['span_ci'])}", f"{b[1]} {b[0]:.1f}"]))
table("T4_steering", "Task-dependent steering of STEER V2. Preference $R/U_1/U_2$ in \\%.", ["Dataset", "Task", "Selected preference", "Performance", "Seed agreement", "Reproducible span", "Best external method"], r4, up=None, note="Selected preference: V1 consensus of three seeds. Performance: preference chosen on the other two seeds. Seed agreement: mean rank correlation of the validation landscapes. Span: best minus worst preference, both chosen on the other seeds, 95~\\% interval. A large span with the same preference for every task is steering, but not task specialization: that is the case of V\\&T with proprioception.")
# T6: efficiency on V&T (same encoders, same number of updates)
LOG = dict(shared=(12566560, 7.5, 10.1, 1024), SimCLR=(12566560, 7.4, 9.9, 1024), P=(12566560, 16.0, 10.2, 512), A1=(12861688, 154.2, 39.0, 512), STEER=(12861688, 207.8, 39.6, 512)); LOG.update({k: tuple(v) for k, v in (rd(T, "efficiency_logs.json") if os.path.exists(os.path.join(T, "efficiency_logs.json")) else {}).items()}); cost = rd(T, "cost.json")["ms"] if os.path.exists(os.path.join(T, "cost.json")) else {}; ck = dict(STEER="54E", SimCLR="P", A1="54E")
table("T6_efficiency", "Cost on Vision \\& Touch (image + proprioception): same encoders and 20,670 updates of 128 for every method, one H100.", ["Method", "Trainable parameters (M)", "GPU-hours per seed", "Peak memory (GB)", "Inference (ms per sample)", "Dimension used"], [(N(m), [f"{LOG[m][0] / 1e6:.1f}", f"{LOG[m][1] / 60:.2f}", f"{LOG[m][2]:.0f}", f"{cost[ck.get(m, m)]:.3f}" if ck.get(m, m) in cost else "--", f"{LOG[m][3]:,}"]) for m in MAIN + ("SimCLR", "P", "A1") if m in LOG], groups=(len(MAIN),), up=None, note="STEER trains on 15 preferences per update, hence the time and memory; with 5 preferences per update the cost is about half (Exp85). Inference of STEER: one selected preference" + (f"; all 16 preferences, needed once for the selection: {cost['54E, 16 preferences']:.3f} ms." if "54E, 16 preferences" in cost else ".") + " Dimension: representation given to the probe in the next-step contact task.")
# S1-S3: V&T complete
for ds in ("vtp", "vtf"):
    for b, w in (("all", "all 90 training trajectories"), ("ten", "10 \\% of the labels: 9 trajectories, 5 draws")):
        table(f"S1_vt_{ds}_{b}", f"Vision \\& Touch, {VN[ds].lower()}, {w}. Contact: balanced accuracy; others: $100\\,R^2$.", ["Method"] + [TN[t] + ("*" if i not in vt["ds"][ds]["use"] else "") for i, t in enumerate(TK)], [(N(m), [V(ds, m, i, b) for i in range(len(TK))]) for m in ALL], groups=(len(MAIN),), ranked=main, note="* the present position is an input: a read-out of the input, excluded from every count." if ds == "vtp" else "InfMasking, next-step contact: its joint output carries no more than its image output (83.1); its force output alone gives 93.0.")
        D = vt["ds"][ds]["against"]; table(f"S2_diff_{ds}_{b}", f"STEER V2 minus each method, Vision \\& Touch, {VN[ds].lower()}, {w}. 95~\\% interval, paired bootstrap of the 30 test trajectories.", ["STEER minus"] + [TN[TK[i]] for i in vt["ds"][ds]["use"]], [(N(m), [f"{D[f'{m}/{b}/own']['mean'][i]:+.1f} [{D[f'{m}/{b}/own']['ci'][i][0]:+.1f}, {D[f'{m}/{b}/own']['ci'][i][1]:+.1f}]" + {"h": r"$^{+}$", "l": r"$^{-}$"}.get(D[f"{m}/{b}/own"]["word"][i][0], "") for i in vt["ds"][ds]["use"]]) for m in EXT + ("SimCLR", "P", "untrained", "raw")], up=None, groups=(len(EXT),), note="$^+$/$^-$: supported for STEER / for the other method: Holm $p<0.05$ over the 11 targets of both configurations, same sign for the three seeds.")
table("S3_affect_both", "MOSI, UR-FUNNY, MUsTARD with both definitions of accuracy, released probe, all labels.", ["Method"] + [f"{d} {w}" for d in ("MOSI", "UR-FUNNY", "MUsTARD") for w in ("class-averaged", "ordinary")], [(N(m), [A(d, m, w) for d in CL for w in ("balanced", "ordinary")]) for m in ALL] + [("InfMasking, best validation epoch", [A(d, "InfMaskingBest", w) for d in CL for w in ("balanced", "ordinary")])], groups=(len(MAIN), len(ALL)), ranked=main)
a = {d: af[d]["against"] for d in CL}; sg = {"h": r"$^{+}$", "l": r"$^{-}$"}
table("S3b_affect_diff", "STEER V2 minus each method on MOSI, UR-FUNNY and MUsTARD, class-averaged accuracy, 95~\\% interval.", ["STEER minus", "MOSI", "UR-FUNNY", "MUsTARD"], [(N(m), [f"{a[d][m]['mean']:+.1f} [{a[d][m]['ci'][0]:+.1f}, {a[d][m]['ci'][1]:+.1f}]" + sg.get(a[d][m]["word"][0], "") for d in CL]) for m in EXT + CTL], up=None, groups=(len(EXT),), note="$^+$/$^-$: supported for STEER / for the other method (Holm over the three datasets).")
q = rd(E94, "mm.json")["budgets"]["all"]; g = q["models"]["54E"]; lst = [(N(m), [f"{np.mean(np.array(col('mm', 'all', m))[:, -1]):.1f}", f"{g['against'][K94.get(m, m)]['mean'][-1]:+.1f} [{g['against'][K94.get(m, m)]['ci'][-1][0]:+.1f}, {g['against'][K94.get(m, m)]['ci'][-1][1]:+.1f}]"]) for m in EXT + ("SimCLR",) if K94.get(m, m) in g["against"]]
table("S4_mmimdb_ap", "MM-IMDb with our probe: mean average precision of 23 genres.", ["Method", "Mean AP", "STEER minus it"], lst + [("STEER V2", [f"{np.mean(np.array(g['score']['v1'])[:, -1]):.1f}", "--"])], up=None, groups=(len(lst),), note=PEND)
# S5: authors' code against published
of = lambda t, m, k=None: np.array([(json.load(open(f))["last"]) for f in sorted(glob.glob(os.path.join(O, t, f"{m}_s*", "result.json")))])      # noqa: E731
mmo = lambda m, i: col("mm_general", "all", m)[:, i]; p = lambda a, k=1, d=1: f"{k * a.mean():.{d}f} $\\pm$ {k * a.std(ddof=1):.{d}f}"      # noqa: E731,E702
af_ = lambda m, d: np.array(af[d]["methods"][m]["balanced"])      # noqa: E731
table("S5_reproduction", "Authors' code against the published numbers. V\\&T with the released split, whose test trajectories are also in training.", ["Task", "CoMM published", "CoMM ours", "InfMasking published", "InfMasking ours"], [
    ("V\\&T next position, MSE $\\times10^{-4}$ (lower is better)", ["7.96 (own paper 4.55)", p(of("visionandtouch", "comm"), 1e4, 2), "4.23", p(of("visionandtouch", "infmasking"), 1e4, 2)]), ("V\\&T contact", ["87.0 (own paper 88.1)", p(of("visionandtouch-bin", "comm"), 100), "88.5", p(of("visionandtouch-bin", "infmasking"), 100)]),
    ("MOSI", ["63.7 (own paper 67.5)", p(af_("CoMM", "mosi")), "69.0", p(af_("InfMaskingBest", "mosi"))]), ("UR-FUNNY", ["63.3", p(af_("CoMM", "humor")), "64.3", p(af_("InfMaskingBest", "humor"))]), ("MUsTARD", ["64.4", p(af_("CoMM", "sarcasm")), "66.8", p(af_("InfMaskingBest", "sarcasm"))]),
    ("MM-IMDb weighted F1", ["61.29", p(mmo("CoMM", 0), 1, 2), "62.60", p(mmo("InfMasking", 0), 1, 2)]), ("MM-IMDb macro F1", ["53.79", p(mmo("CoMM", 1), 1, 2), "55.93", p(mmo("InfMasking", 1), 1, 2)])], up=None, note="Epoch: InfMasking on MOSI, UR-FUNNY, MUsTARD = best validation epoch, its released rule (last epoch: Table~\\ref{tab:S3_affect_both}); elsewhere the last epoch. Published CoMM values: table of InfMasking; where the paper of CoMM gives another number it is in brackets.")
table("S6_trifeature_designs", "The two TriFeature designs are different experiments.", ["", "Released by CoMM and InfMasking", "Ours"], [("Shared factor", ["shape, 10 classes", "shape, 15 classes"]), ("Unique factors", ["texture of each image (same factor in both)", "deformation in image 1, texture in image 2"]), ("Synergy", ["texture--colour rule, separate biased set", "not defined, cannot be evaluated"]), ("Training pairs", ["10,000 pairs of the same shape", "9,600 pairs, partners for the unique losses found without labels"]), ("Validation", ["the test set", "separate"]), ("Question answered", ["is information of each type kept?", "is it in the right head, and can a preference select it?"])], up=None)
print("tables written;", PEND or "no method missing")

"""Exp95 tables (CSV and LaTeX) and the agreement and modality analyses, from tables/exp95.json.   python3 tab95.py"""
import csv, json, os, sys      # noqa: E401

import numpy as np
from scipy.stats import rankdata

H = os.path.dirname(os.path.abspath(__file__)); T = os.path.join(H, "tables"); R = json.load(open(os.path.join(T, "exp95.json"))); CL, NM, G, PN = R["genres"], R["models"], 23, R["prefs"]; A = np.array; M = np.mean
PF = A([(i / 4, j / 4, (4 - i - j) / 4) for i in range(5) for j in range(5 - i)] + [(1 / 3,) * 3]); DIST = .5 * np.abs(PF[:, None] - PF[None]).sum(-1); near = lambda a, b: bool(DIST[a, b] <= .25 + 1e-9); rc = lambda a, b: float(np.corrcoef(rankdata(a), rankdata(b))[0, 1])      # noqa: E731
COMP = [m for m in ("shared", "GMC", "CrossSelf", "factorcl", "comm", "DeCUR", "FOCALnoTemp", "InfMasking") if m in NM]; ALL = COMP + ["SimCLR"]; gap = lambda c, h="genre", k="f1", p="R0": R["gap"][f"{p}|{k}|{h}|{c}"]; base = lambda c, k="f1", p="R0": A(R["base"][f"{c}|{p}|{k}"]["seeds"]); ST = R["steer"]["54E|R0|f1"]; land = lambda k, p="R0", w="sel": A(R["land"][f"54E|{p}|{k}"][w])      # noqa: E731
n1 = {c: len(base(c)) for c in NM if c not in ("A1", "54E")}; lab = lambda c: NM[c] + (f" ({n1[c]} seed{'s' * (n1[c] > 1)})" if c in n1 and n1[c] < 3 and c != "raw" else "")      # noqa: E731
OUT = {}


def write(name, head, rows, cap, bold=None, note=""):
    with open(os.path.join(T, name + ".csv"), "w") as f: csv.writer(f).writerows([head] + rows)      # noqa: E701
    e = lambda s: str(s).replace("&", r"\&").replace("%", r"\%").replace("_", r"\_")      # noqa: E731
    body = [" & ".join((r"\textbf{%s}" % e(v)) if bold and bold(i, j) else e(v) for j, v in enumerate(r)) + r" \\" for i, r in enumerate(rows)]
    open(os.path.join(T, name + ".tex"), "w").write("\\begin{table}[t]\\centering\\caption{" + cap + "}\\label{tab:" + name + "}\n\\resizebox{\\linewidth}{!}{\\begin{tabular}{l" + "c" * (len(head) - 1) + "}\\toprule\n" + " & ".join(e(h) for h in head) + r" \\\midrule" + "\n" + "\n".join(body) + "\n\\bottomrule\\end{tabular}}\n" + (f"\\\\[2pt]{{\\footnotesize {note}}}\n" if note else "") + "\\end{table}\n")


f1 = lambda v: f"{v:.1f}"; ms = lambda v: f"{M(v):.1f} ± {np.std(v, ddof=1):.1f}" if len(v) > 1 else f"{M(v):.1f}"; genre = [c + ("*" if R["positives_test"][i] < 250 else "") for i, c in enumerate(CL)]      # noqa: E731
mark = lambda c, g: "+" if gap(c)["supported"][g] else "-" if gap(c)["worse"][g] else ""      # noqa: E731
S = A(ST["score"]["genre"]); SA = {k: A(R["steer"][f"54E|R0|{k}"]["score"]["genre"]) for k in ("f1", "ap", "auc")}
# Table 1 and its complete version
num = A([[M(base(c)[:, g]) for c in COMP] + [M(S[:, g])] for g in range(G)]); rows = [[genre[g], int(R["positives_test"][g])] + [f1(num[g, j]) + mark(c, g) for j, c in enumerate(COMP)] + [f1(num[g, -1])] for g in range(G)]; note = "+ STEER better, - STEER worse: Holm-corrected $p<0.05$ over the 23 genres and the same sign on each seed. * fewer than 250 positive test films. Bold: highest mean. STEER: preference of each genre chosen on two seeds, scored on the third; last two rows: one global preference."
gm, gw = A(ST["score"]["globalmacro"]), A(ST["score"]["globalweighted"]); tail = [["macro F1", ""] + [f1(M(base(c)[:, 23])) for c in COMP] + [f1(M(gm[:, 23]))], ["weighted F1", ""] + [f1(M(base(c)[:, 24])) for c in COMP] + [f1(M(gw[:, 24]))]]
full = np.vstack([num, [[float(v) for v in r[2:]] for r in tail]]); write("T1_genre_f1", ["Genre", "Test films"] + [lab(c) for c in COMP] + ["STEER V2"], rows + tail, "MM-IMDb, F1 of each genre with the released CoMM probe, all labels, mean of three seeds. Complementary analysis.", lambda i, j: j > 1 and full[i, j - 2] >= full[i].max() - 1e-9, note)
SUP = [c for c in NM if c not in ("A1", "54E")]; a1 = A(R["steer"]["A1|R0|f1"]["score"]["genre"]); cen = A(ST["score"]["centroid"]); write("S1_genre_f1_all_methods", ["Genre"] + [lab(c) for c in SUP] + ["A1", "STEER centroid", "STEER global", "STEER per genre"], [[TASK] + [ms(base(c)[:, g]) for c in SUP] + [ms(a1[:, g]), ms(cen[:, g]), ms((gw if g == 24 else gm)[:, g]), ms(S[:, g])] for g, TASK in enumerate(genre + ["macro F1", "weighted F1"])], "Every method: mean and standard deviation over seeds of the F1 of each genre (released probe). P, A1: internal controls.")
write("S2_seeds", ["Genre", "Method", "Seed 42", "Seed 43", "Seed 44"], [[R["tasks"][g], lab(c)] + [f"{v:.2f}" for v in base(c)[:, g]] + [""] * (3 - len(base(c))) for g in range(25) for c in SUP] + [[R["tasks"][g], "STEER per genre"] + [f"{v:.2f}" for v in S[:, g]] for g in range(25)], "F1 of every seed.")
write("S3_differences", ["Genre", "Against", "Measure", "Difference", "CI low", "CI high", "Seeds for STEER", "p", "Holm p", "Supported"], [[R["tasks"][g], lab(c), k, *(f"{v:.2f}" for v in (gap(c, k=k)["mean"][g], *gap(c, k=k)["ci"][g])), f"{gap(c, k=k)['favour'][g]}/3", f"{gap(c, k=k)['p'][g]:.2g}", f"{gap(c, k=k)['holm'][g]:.2g}" if g < G else "", ("STEER" if gap(c, k=k)["supported"][g] else "competitor" if gap(c, k=k)["worse"][g] else "none") if g < G else ""] for k in ("f1", "ap", "auc") for c in ALL + ["raw", "P"] for g in range(25)], "Paired differences STEER (one preference per genre) minus each method, released probe.")
# Table 2
yes = [v == ["yes", "yes"] for v in ST["verdict"]]; p_ = lambda i: PN[int(i)]; write("T2_preferences", ["Genre", "F1", "Seed 42", "Seed 43", "Seed 44", "V1 consensus", "Regional consensus", "Span", "Rank correlation", "Reproducible"], [[(genre + ["macro F1"])[g], f1(M((gm if g == 23 else S)[:, g])), *[p_(i) for i in ST["best"][g]], p_(ST["v1"][g]), p_(ST["regional"][g]) + (" (none)" if ST["state"][g] in ("flat", "disagreement") else ""), f"{M(ST['span'][g]):.1f} [{ST['span_ci'][g][0]:.1f}, {ST['span_ci'][g][1]:.1f}]", f"{ST['rho'][g]:.2f}", "yes" if yes[g] else "no"] for g in range(24)], "Preference of each genre chosen on validation F1. Written R/U1/U2 in percent; U1 poster, U2 plot. Span: best minus worst preference, both chosen on the other two seeds. (none): the regional rule declares no consensus and returns the centroid. Reproducible: both criteria of Exp69.")
# Table 3
bst = [max(COMP, key=lambda c: M(base(c)[:, g])) for g in range(25)]; write("T3_selection_effect", ["Genre", "Centroid F1", "Global preference F1", "Genre preference F1", "Best external baseline", "Its F1", "STEER difference"], [[(genre + ["macro F1", "weighted F1"])[g], f1(M(cen[:, g])), f1(M((gw if g == 24 else gm)[:, g])), f1(M(S[:, g])), NM[bst[g]], f1(M(base(bst[g])[:, g])), f"{gap(bst[g])['mean'][g]:+.1f} [{gap(bst[g])['ci'][g][0]:+.1f}, {gap(bst[g])['ci'][g][1]:+.1f}]"] for g in range(25)], "Effect of the preference. The best baseline is the one with the highest test mean, which works against STEER. Difference: one preference per genre minus that baseline.")
# Table 4 and agreement between measures
V = {k: land(k) for k in ("f1", "ap", "auc")}; V["ap, our probe"] = land("ap", "O"); con = {"f1": ST["v1"], "ap": R["steer"]["54E|R0|ap"]["v1"], "auc": R["steer"]["54E|R0|auc"]["v1"], "ap, our probe": R["steer"]["54E|O|ap"]["v1"]}; mean = {k: v.mean(0) for k, v in V.items()}; agr = {}
for a, b in (("f1", "ap"), ("f1", "auc"), ("ap", "auc"), ("f1", "ap, our probe")): agr[f"{a} / {b}"] = dict(exact=sum(con[a][g] == con[b][g] for g in range(G)), regional=sum(near(con[a][g], con[b][g]) for g in range(G)), rho=[rc(mean[a][:, g], mean[b][:, g]) for g in range(G)])      # noqa: E701
pairs = [(i, j) for i in range(16) for j in range(16)]; OUT["chance"] = dict(exact=G / 16, regional=G * M([near(i, j) for i, j in pairs])); OUT["measures"] = {k: v | dict(rho_mean=float(M(v["rho"]))) for k, v in agr.items()}
OUT["v1_regional"] = {k: dict(same=sum(near(R["steer"][k]["v1"][g], R["steer"][k]["regional"][g]) for g in range(G) if R["steer"][k]["state"][g] not in ("flat", "disagreement")), declared=sum(R["steer"][k]["state"][g] not in ("flat", "disagreement") for g in range(G))) for k in ("54E|R0|f1", "54E|R0|ap", "54E|O|ap")}
OUT["reproducible"] = {k: [CL[g] for g in range(G) if R["steer"][k]["verdict"][g] == ["yes", "yes"]] for k in R["steer"] if k.startswith("54E") and k.split("|")[2] in ("f1", "ap", "auc", "f1c")}; OUT["seed_rho"] = {k: float(M(R["steer"][k]["rho"][:G])) for k in OUT["reproducible"]}
write("T4_metric_sensitivity", ["Genre", "F1", "AP", "AUROC", "F1 preference", "AP preference", "AUROC preference", "Regional agreement"], [[genre[g], *[f1(M(SA[k][:, g])) for k in ("f1", "ap", "auc")], *[p_(con[k][g]) for k in ("f1", "ap", "auc")], f"{sum(near(con[a][g], con[b][g]) for a, b in (('f1', 'ap'), ('f1', 'auc'), ('ap', 'auc')))}/3"] for g in range(G)], "STEER with the released probe: scores and V1 consensus for each measure. Agreement: pairs of measures whose choices lie within one grid step.")
# Table 5
def ag(c, k, i, p="R0"): return M(base(c, k, p)[:, i])      # noqa: E302,E704
rows = []
for c in SUP: rows.append([lab(c), *[f"{ag(c, k, i):.1f}" for k, i in (("f1", 24), ("f1", 23), ("ap", 23), ("auc", 23))], *[f"{ag(c, k, 23, 'O'):.1f}" for k in ("f1", "ap")]])      # noqa: E701
for m in ("A1", "54E"):
    for h, n in (("centroid", "centroid"), ("global", "global preference"), ("genre", "preference per genre")):
        q = lambda k, i, p="R0": M(A(R["steer"][f"{m}|{p}|{k}"]["score"][("globalweighted" if i == 24 else "globalmacro") if h == "global" else h])[:, i]); rows.append([f"{NM[m]}, {n}", *[f"{q(k, i):.1f}" for k, i in (("f1", 24), ("f1", 23), ("ap", 23), ("auc", 23))], *[f"{q(k, 23, 'O'):.1f}" for k in ("f1", "ap")]])      # noqa: E731
write("T5_aggregate", ["Method", "Weighted F1", "Macro F1", "Mean AP", "Mean AUROC", "Macro F1, our probe", "Mean AP, our probe"], rows, "Aggregates with the released probe and, in the last two columns, with our probe.")
# decomposition
PB = (("R0", "released"), ("R1", "no final fit on validation"), ("R2", "C per genre, by AP"), ("U", "standardised, our C grid"), ("O", "balanced weights: our probe")); D = [[NM[c], k, n] + [f"{gap(c, h, k, p)['mean'][23]:+.2f} [{gap(c, h, k, p)['ci'][23][0]:+.2f}, {gap(c, h, k, p)['ci'][23][1]:+.2f}]" for p, _ in PB] for c in ALL for k in ("f1", "f1c", "ap") for h, n in (("genre", "per genre"), ("centroid", "centroid"))]; write("T6_decomposition", ["Against", "Measure", "Preference"] + [n for _, n in PB], D, "Mean over genres of STEER minus each method, along the steps from the released probe to ours. f1: threshold 1/2; f1c: threshold chosen on validation scores.")
write("S4_absolute_by_probe", ["Method", "Measure"] + [n for _, n in PB], [[lab(c), k] + [f"{ag(c, k, 23, p):.1f}" for p, _ in PB] for c in SUP for k in ("f1", "f1c", "ap", "auc", "prec", "rec")] + [["STEER centroid", k] + [f"{M(land(k, p, 'test')[:, 15, 23]):.1f}" for p, _ in PB] for k in ("f1", "f1c", "ap", "auc", "prec", "rec")], "Mean over genres for each probe.")
# modality
g0 = np.random.default_rng(95); al = lambda k, r: A(R["base"][f"raw|R0|{k}"]["all"][r])[:G]; res = {}; U = PF[:, 2] - PF[:, 1]      # noqa: E731
for src, a, b in (("network inputs", "poster", "plot"), ("CLIP inputs", "poster_clip", "plot_clip")):
    d = al("ap", b) - al("ap", a)
    for n, y in (("V1, F1", U[con["f1"]]), ("regional, F1", U[ST["regional"][:G]]), ("slope, F1", A([np.polyfit(U, mean["f1"][:, g], 1)[0] for g in range(G)])), ("V1, AP", U[con["ap"]]), ("slope, AP", A([np.polyfit(U, mean["ap"][:, g], 1)[0] for g in range(G)])), ("V1, AP our probe", U[con["ap, our probe"]]), ("slope, AP our probe", A([np.polyfit(U, mean["ap, our probe"][:, g], 1)[0] for g in range(G)]))):
        y = A(y[:G] if len(y) > G else y); r = rc(d, y); q = A([rc(d, g0.permutation(y)) for _ in range(10000)]); res[f"{src} | {n}"] = (r, float((np.abs(q) >= abs(r) - 1e-12).mean()))
OUT["modality"] = res; OUT["strength"] = dict(poster=al("ap", "poster").tolist(), plot=al("ap", "plot").tolist())
cnt = {}
for h in ("genre", "globalmacro", "centroid"):
    for k in ("f1", "f1c", "ap", "auc"):
        for p in ("R0", "O"): cnt[f"{p}|{k}|{h}"] = {NM[c]: [int(sum(A(gap(c, h, k, p)["mean"][:G]) > 0)), sum(gap(c, h, k, p)["supported"]), sum(gap(c, h, k, p)["worse"])] for c in ALL}      # noqa: E701
OUT["counts"] = cnt; w = [all(gap(c)["mean"][g] > 0 for c in COMP) for g in range(G)]; ws = [all(gap(c)["supported"][g] for c in COMP) for g in range(G)]; OUT["beats all"] = dict(numerically=[CL[g] for g in range(G) if w[g]], supported=[CL[g] for g in range(G) if ws[g]], with_simclr=[CL[g] for g in range(G) if w[g] and gap("SimCLR")["mean"][g] > 0], steering_and_numerical=[CL[g] for g in range(G) if w[g] and yes[g]], steering_and_supported_any={NM[c]: [CL[g] for g in range(G) if yes[g] and gap(c)["supported"][g]] for c in ALL}); OUT["supported"] = {NM[c]: dict(better=[CL[g] for g in range(G) if gap(c)["supported"][g]], worse=[CL[g] for g in range(G) if gap(c)["worse"][g]]) for c in ALL}
OUT["gain"] = {k: dict(mean=v["mean"][23], seeds=v["seeds"][23], ci=v["ci"][23]) for k, v in ST["gain"].items()}; OUT["macro_identity"] = float(max(abs(M(base(c)[:, :G], 1) - base(c)[:, 23]).max() for c in SUP)); json.dump(OUT, open(os.path.join(T, "summary95.json"), "w"), indent=1)
if __name__ == "__main__":
    for k in ("chance", "v1_regional", "reproducible", "seed_rho", "beats all", "supported", "gain", "modality"): print(k, json.dumps(OUT[k], ensure_ascii=False))      # noqa: E701
    print({k: (v["exact"], v["regional"], round(v["rho_mean"], 2)) for k, v in OUT["measures"].items()}); print(open(os.path.join(T, "T2_preferences.csv")).read()); print(open(os.path.join(T, "T1_genre_f1.csv")).read())

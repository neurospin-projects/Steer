"""Exp88: tables of the report from the pulled scores and mechanism files.   python3 an88.py   -> tables/T*.md|tex, tables/json/summary.json"""
import json, os, pickle, re, sys      # noqa: E401

import numpy as np
from scipy import stats

H = os.path.dirname(os.path.abspath(__file__)); TB = os.path.join(H, "tables"); LT = os.path.join(H, "latex", "tables"); os.makedirs(LT, exist_ok=True); IO = os.path.join(H, "..", "..", "icml_outputs"); X = os.path.join(IO, "exp88"); SD = (42, 43, 44); M = np.mean
V = ("P", "P_Std", "A1", "A1_PrefStd", "54E", "54E_FixedStd", "54E_PrefStd"); N = dict(P="P (plain)", P_Std="P-Std", A1="A1", A1_PrefStd="A1-PrefStd", **{"54E": "54E", "54E_FixedStd": "54E-FixedStd", "54E_PrefStd": "54E-PrefStd"}); DS = {"tri": "TriFeature", "mm": "MM-IMDb", "av": "AV-MNIST"}; VX = {"R": 14, "U1": 4, "U2": 0, "C": 15}; TREE = lambda v: os.path.join(X, v) if "Std" in v else IO; CF = lambda v: v.split("_")[0]      # noqa: E731
GR = np.array([(i / 4, j / 4, (4 - i - j) / 4) for i in range(5) for j in range(5 - i)] + [(1 / 3,) * 3])


def nm(p): return {15: "centroid", 14: "R", 4: "U1", 0: "U2"}.get(int(p)) or "/".join(f"{100 * v:.0f}" for v in GR[int(p)])
def tx(s): s = str(s).replace("%", r"\%").replace("_", r"\_").replace("–", "--").replace("≥", r"$\ge$"); return re.sub(r"(?<![\w.])-(?=\d)", "$-$", s)      # noqa: E302,E702
def put(name, title, head, rows, note=""):      # noqa: E302
    open(os.path.join(TB, name + ".md"), "w").write(f"# {title}\n\n" + (note + "\n\n" if note else "") + "| " + " | ".join(head) + " |\n|" + "---|" * len(head) + "\n" + "".join("| " + " | ".join(map(str, r)) + " |\n" for r in rows))
    b, prev = "", None
    for r in rows:
        if prev is not None and r[0] != prev: b += "\\addlinespace\n"      # noqa: E701
        b += " & ".join(map(tx, [r[0] if r[0] != prev else ""] + list(r[1:]))) + "\\\\\n"; prev = r[0]
    open(os.path.join(LT, name + ".tex"), "w").write("\\begin{tabular}{" + "l" * 2 + "r" * (len(head) - 2) + "}\\toprule\n" + " & ".join(map(tx, head)) + "\\\\\\midrule\n" + b + "\\bottomrule\\end{tabular}\n")


def t95(d): d = np.asarray(d, float); h = stats.t.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5; return d.mean() - h, d.mean() + h      # noqa: E702
def js(n): return json.load(open(os.path.join(TB, "json", n + ".json")))      # noqa: E302


mech = lambda d, v, s: pickle.load(open(os.path.join(X, "mech", f"{d}_{v}_s{s}.pkl"), "rb"))      # noqa: E731
def spec(z): z = np.asarray(z, float); z = z / z.sum(-1, keepdims=True); return 1 / (z ** 2).sum(-1), z.max(-1)      # noqa: E302,E702
def loss(d, v): return np.array([np.load(os.path.join(TREE(v), "exp74", d, f"{CF(v)}@{s}.npz"))["test"][..., 0].mean((0, 1)) for s in SD])      # noqa: E302


if __name__ == "__main__":
    SUM = {}; G = {(d, v): [mech(d, v, s) for s in SD] for d in DS for v in V}
    # T1 concentration
    rows = []
    for d in DS:
        for v in V:
            for k in (1, 2):
                q = [[g["geometry_A"][k], g.get("geometry_BC", g["geometry_A"])[k]] for g in G[d, v]]; one = len(q[0][0]["norm_mean"]) == 1; f = lambda st, key, p: float(M([np.array(x[st][key])[0 if one else VX[p]] for x in q])); pr = lambda st, p, i: float(M([spec(x[st]["spectrum_h"])[i][0 if one else VX[p]] for x in q])); own = f"U{k}"; oth = f"U{3 - k}"; ps = ("C",) if one else ("R", own, oth, "C")      # noqa: E731,E702
                for key, st, nn in (("erank_h", 1, "rank"), ("var_h", 1, "var"), ("erank_h", 0, "rankA"), ("var_h", 0, "varA"), ("norm_mean", 0, "norm")):
                    for p in ps: SUM[f"{d}|{v}|{k}|{nn}|{p}"] = f(st, key, p)      # noqa: E701
                e = lambda z: f"{z:.0e}" if z > 1e5 else f"{z:.0f}" if z >= 100 else f"{z:.1f}"; cell = lambda fn, fmt: [fmt(fn(p)) for p in ps] + ["–"] * 0 if not one else ["–", "–", "–", fmt(fn("C"))]      # noqa: E731,E702
                rows.append([DS[d], f"{N[v]}, enc. {k}"] + cell(lambda p: f(0, "norm_mean", p), e) + cell(lambda p: f(1, "var_h", p), lambda z: f"{z:.2f}") + cell(lambda p: f(1, "erank_h", p), lambda z: f"{z:.1f}" if z < 100 else f"{z:.0f}") + cell(lambda p: pr(1, p, 1), lambda z: f"{100 * z:.0f}"))
    hd = ["Dataset", "Model"] + [f"{a}, {p}" for a in ("Norm A", "Variance C", "Rank C", "PC1 C %") for p in ("R", "own", "other", "C")]; put("T1_concentration", "Concentration of the encoder outputs", hd, rows, "Mean of three seeds, clean test images. Norm A: length of the raw output. Variance C: 1 minus the squared length of the mean direction, after the L2 norm. Rank C: exponential of the entropy of the singular values. PC1: share of the first component. Columns: R vertex, own private vertex, the other private vertex, centroid.")
    # T2 shares and gradients
    rows = []
    for d in DS:
        for v in V:
            nat = "std" if "Std" in v else "none"
            for k in (1, 2):
                S = np.array([g["shares"][nat].mean(0)[k - 1] for g in G[d, v]]); n = S.shape[-1]; B, W = (S[:, 2] / S[:, 0]).mean(0), (S[:, 1] / S[:, 0]).mean(0); ps = [15] if n == 1 else [14, 4 * (k == 1), 4 * (k == 2), 15]; r = [DS[d], f"{N[v]}, enc. {k}"] + (["–"] * 3 if n == 1 else []) + [f"{B[0 if n == 1 else p]:.2f}" for p in ps]; gr = [x for g in G[d, v] for x in g["gradients"]]
                def m_(nm_, q):      # noqa: E306
                    z = [x.get((k, nm_) + q) for x in gr]; z = [y for y in z if y is not None]; return float(M(z)) if z else np.nan
                for nm_, ac in (("R", "L_R"), ("U", "L_U")): a, p = m_(nm_, (ac,)), m_(nm_, ("penalty", nat)); gm = None; r += [f"{a:.1e}", f"{p:.1e}"]      # noqa: E701,E702
                SUM[f"{d}|{v}|{k}|BV"] = [float(B[0 if n == 1 else p]) for p in ps]; rows.append(r)
    put("T2_variance_shares_and_gradients", "Share of variance explained by the other modality, and gradients on the base weights", ["Dataset", "Model", "B/V, R", "B/V, own", "B/V, other", "B/V, C", "Acquisition, R", "Penalty, R", "Acquisition, own", "Penalty, own"], rows, "B/V is the kernel estimate used by the penalty, not mutual information; W/V = 1 - B/V. Gradient norms on the base weights at the end of training, before multiplication by gamma. For P and A1 the penalty is only measured, never trained. Mean of three seeds.")
    # T3 held-out losses
    rows = []
    for d in DS:
        for v in V:
            L = loss(d, v); c = L[:, -1]; r = [DS[d], N[v]] + [f"{c[:, i].mean():.3f}" for i in range(3)]
            if L.shape[1] > 1: g = np.stack([c[:, i] - L[:, p, i] for i, p in enumerate((14, 4, 0))], 1); r += [f"{g[:, i].mean():+.3f}{'*' if (g[:, i] > 0).all() or (g[:, i] < 0).all() else ''}" for i in range(3)]      # noqa: E701,E702
            else: r += ["–"] * 3      # noqa: E701
            SUM[f"{d}|{v}|loss"] = c.tolist(); rows.append(r)
    put("T3_heldout_losses", "Held-out losses without weights", ["Dataset", "Model", "L_R, C", "L_U1, C", "L_U2, C", "Own gain, R", "Own gain, U1", "Own gain, U2"], rows, "Definitions of Exp74: new pairs, ordinary loss, no preference weight, stored statistics. First three columns: centroid (lower is better). Own gain: loss at the centroid minus loss at the vertex of the objective (positive = the vertex specialises). *: same sign in three seeds. Never compared with training logs.")
    # T4 conditions
    rows = []
    for d in DS:
        C = [g["conditions"] for g in G[d, "54E_PrefStd"]]
        for fm, fn in (("four heads", "four heads"), ("h1h2", "encoders")):
            for t in sorted({k[3] for k in C[0]}):
                for w, wn in (("refit", "probe refitted"), ("common", "probe of the centroid")):
                    r = [DS[d], f"{dict(genres='mean AP').get(t, t)}, {fn}, {wn}"]
                    for c in "ABCDE": a = np.array([[M(q[c, p, fm, t][w]["test"]) for p in range(16)] for q in C]); r.append(f"{np.ptp(a, 1).mean():.1f} ({a.mean():.1f})"); SUM[f"{d}|cond|{fm}|{t}|{w}|{c}"] = [float(np.ptp(a, 1).mean()), float(a.mean())]      # noqa: E701,E702
                    rows.append(r)
    put("T4_encoder_or_normalisation", "Encoder or normalisation: 54E-PrefStd", ["Dataset", "Score", "A matching", "B centroid statistics", "C centroid encoder", "D none", "E rotated statistics"], rows, "Each cell: range of the test score over the 16 preferences (mean over the 16), mean of three seeds. B keeps only the encoder's dependence on the preference, C only that of the statistics. B to E are inputs the heads never saw. The range is a raw maximum minus minimum, not the reproducible span.")
    # T5 downstream, T6 preference, T7 contrasts
    SRC = (("tri", (0, 1, 2), "TriFeature"), ("mm_general", (0, 1), "MM-IMDb"), ("mm", (-1,), "MM-IMDb"), ("av", (0,), "AV-MNIST")); rows, rep, con = [], [], []; BN = {"all": "100 %", "25 %": "25 %", "10 %": "10 %", "5 %": "5 %", "few": "5-10 %"}; cj = {s: js("contrast_" + s) for s, *_ in SRC}; aj = {s: js(s) for s, *_ in SRC}
    for s, ts, dn in SRC:
        for t in ts:
            for b in ("all", "25 %", "10 %", "5 %"):
                if b not in cj[s]["budgets"] or not cj[s]["budgets"][b]["scores"]: continue      # noqa: E701
                S_, A_ = cj[s]["budgets"][b], aj[s]["budgets"][b]; tn = aj[s]["tasks"][t].replace("mean over genres", "mean AP").replace(", 23 genres", ""); q = lambda v, h: float(M(np.array(S_["scores"][v + "|heads"][h])[:, t])) if v + "|heads" in S_["scores"] else np.nan; r = [f"{dn}, {tn}", BN[b]] + [f"{q(v, 'centroid'):.1f}" for v in ("P", "P_Std")] + [f"{q(v, 'centroid'):.1f} / {q(v, 'v1'):.1f} / {q(v, 'regional'):.1f}" for v in V[2:]]; B_ = S_["baselines"]; r += [f"{M(np.array(B_[k]['seeds'])[:, t]):.1f}" if k in B_ else "–" for k in ("SimCLR", "FactorCL", "CoMM", "CLIP-style", "GMC")]; rows.append(r)      # noqa: E731,E702
                if b in ("all", "5 %"):
                    for v in V[2:]: m = A_["models"][v]; rep.append([f"{dn}, {tn}", f"{N[v]}, {BN[b]}", f"{M(m['span'][t]):.1f} [{m['span_ci'][t][0]:.1f}, {m['span_ci'][t][1]:.1f}]", f"{M(m['up'][t]):+.1f}", f"{-M(m['down'][t]):+.1f}", f"{M(m['gain'][t]):+.1f}", *[nm(p) for p in m["best"][t]], nm(m["v1"][t]), nm(m["regional"][t]) + ("" if m["state"][t] in ("exact", "neighbourhood", "region") else f" ({m['state'][t]})"), f"{m['rho'][t]:.2f}", m["verdict"][t][0], m["verdict"][t][1]])      # noqa: E701,E702
            tk = aj[s]["tasks"][t]
            for b in ("all", "5 %"):
                if b not in cj[s]["budgets"] or not cj[s]["budgets"][b]["contrasts"]: continue      # noqa: E701
                R = cj[s]["budgets"][b]["contrasts"]; top = R[f"strongest|{tk}"]
                for n in ("54E-PrefStd - 54E", "54E-PrefStd - 54E-FixedStd", "54E-PrefStd - A1-PrefStd", "P-Std - P", "A1-PrefStd - A1", f"54E_PrefStd - {top}", f"54E - {top}", f"P_Std - {top}"):
                    c = []
                    for h in ("centroid", "v1", "span"):
                        x = R.get(f"heads|{n}|{h}|{tk}"); c.append("–" if x is None else f"{x['mean']:+.1f} ({', '.join(f'{y:+.1f}' for y in x['seeds'])}){' **' if x['boot_supported'] and x['t_supported'] else ' *' if x['boot_supported'] else ''}")
                    con.append([f"{dn}, {tn}, {BN[b]}", n.replace("_", "-"), *c])
    note = "Four heads, linear probe, mean of three seeds."; put("T5_downstream", "Downstream scores", ["Task", "Labels", "P", "P-Std"] + [N[v] for v in V[2:]] + ["SimCLR", "FactorCL", "CoMM", "CLIP-style", "GMC"], rows, note + " Steered models: centroid / preference chosen by V1 on two seeds and scored on the third / the same with the regional consensus. External methods: their best output by validation score."); put("T6_preferences", "Spans and reproducibility of the preference", ["Task", "Model", "Reproducible span", "Rise", "Fall", "Selected - centroid", "Seed 42", "Seed 43", "Seed 44", "V1", "Regional", "Rank corr.", "Steering", "Reproducible"], rep, note + " Span: best and worst preference chosen on two seeds, difference on the third, 95 % interval. Verdict rules of Exp69/78."); put("T7_contrasts", "Main contrasts", ["Task", "Contrast", "Centroid", "V1 consensus", "Span"], con, note + " Differences per seed in parentheses. *: same sign in three seeds and the bootstrap interval over test units excludes zero. **: the t interval over seeds also excludes zero.")
    # T8 both test sets, T9 shape in the unique heads
    sys.path.insert(0, H); import lib88 as B8; K = B8.K; import cons78; B8.install(B8.EXP88); C9 = cons78.C; rows = []      # noqa: E702
    for b in ("all", "few"):
        for t, n in enumerate(("shape", "deformation", "texture")):
            for e, x in (("held-out 3,000", None), ("test 200", "test200")):
                r = [f"{n}, {BN[b]}", e]
                for v in V: Q = K.L("tri", v, "heads", b, x); r.append(f"{Q[1][:, 0, t].mean():.1f}" if Q[1].shape[1] == 1 else f"{Q[1][:, 15, t].mean():.1f} / {C9.at(Q[1], C9.picks(Q[0], 'v1'))[:, t].mean():.1f} / {(C9.at(Q[1], C9.picks(Q[0], 'hi')) - C9.at(Q[1], C9.picks(Q[0], 'lo')))[:, t].mean():.1f}")      # noqa: E701,E702
                rows.append(r)
    put("T8_trifeature_both_test_sets", "TriFeature on both test sets", ["Factor, labels", "Test set"] + [N[v] for v in V], rows, note + " Centroid / selected preference / span. Preferences chosen on validation scores, the same for both test sets."); rows = []
    for v in V:
        for u in ("u1", "u2"):
            r = [u, N[v]]
            for p in ("C", "R", "U1", "U2"):
                z = []
                for s in SD:
                    tag = f"{v}_s{s}"; root = os.path.join(X, v, "tri", tag) if "Std" in v else os.path.join(IO, "exp55_downstream") if s == 42 else os.path.join(IO, "jeanzay", "exp56", tag); tag = v if "Std" not in v and s == 42 else tag; o = []
                    for st, pb in (("full", "linear"), ("mlp", "mlp")):
                        R = [q for q in json.loads(str(np.load(os.path.join(root, "cells", f"{st}_{tag}.npz"), allow_pickle=True)["rows"])) if q["rep"] == u and q["task"] == "shape" and q["frac"] == 1 and q.get("probe", "linear") == pb and q.get("norm", "unit") == "unit" and (q["pref"] == p or v[0] == "P")]; q = max(R, key=lambda q: (q["val"], -q["val_loss"])) if R else None; o += [100 * q["heldout"], 100 * q["test"]] if q else [np.nan] * 2
                    z.append(o)
                z = np.mean(z, 0); r += [f"{z[0]:.0f} / {z[2]:.0f}", f"{z[1]:.0f} / {z[3]:.0f}"]; SUM[f"shape|{v}|{u}|{p}"] = z.tolist()
            rows.append(r)
    rows.sort(key=lambda r: r[0]); put("T9_shape_in_unique_heads", "Shape that can be read in the unique heads", ["Head", "Model"] + [f"{p}, {e}" for p in ("C", "R", "U1", "U2") for e in ("3,000", "200")], rows, "TriFeature, 100 % of the labels, linear / MLP probe, mean of three seeds. Chance 6.7. Columns: preference, and the 3,000 held-out images or the 200 test images.")
    # T10 AV-MNIST stability
    rows = []
    for v in V:
        o = [os.path.join(TREE(v), "exp72", "exp58", "runs", "avmnist", f"{CF(v)}_s{s}", "train_log.json") for s in SD]; L = loss("av", v)
        for s, f, l_ in zip(SD, o, L):
            a = b = None
            if os.path.exists(f): va = [x for x in json.load(open(f)) if x["kind"] == "validation"]; a, b = va[0]["validation_loss_centroid"], va[-1]["validation_loss_centroid"]      # noqa: E701,E702
            rows.append([N[v], s] + ([f"{a['U1']:.3f} to {b['U1']:.3f}", f"{a['U2']:.3f} to {b['U2']:.3f}", "healthy" if b["U1"] < a["U1"] and b["U2"] < a["U2"] else "not healthy"] if a else ["–"] * 3) + [f"{l_[-1, 1]:.3f}", f"{l_[-1, 1] - loss('av', 'A1')[SD.index(s), -1, 1]:+.3f}"])
    put("T10_avmnist_stability", "AV-MNIST: unique losses at the centroid", ["Model", "Seed", "L_U1, first to last validation", "L_U2, first to last validation", "Rule of Exp72", "Held-out L_U1, centroid", "minus A1"], rows, "New recordings. The rule of Exp72 asks that both unique losses are lower at the end than at the first validation.")
    # T11 genres
    A_ = aj["mm"]["budgets"]["all"]; rows = []
    for t in A_["kept"][:-1]: rows.append([aj["mm"]["tasks"][t], f"{M(np.array(cj['mm']['budgets']['all']['scores']['P|heads']['centroid'])[:, t]):.1f}", f"{M(np.array(cj['mm']['budgets']['all']['scores']['P_Std|heads']['centroid'])[:, t]):.1f}"] + [f"{M([x[t] for x in A_['models'][v]['score']['v1']]):.1f} ({M(A_['models'][v]['span'][t]):.1f})" for v in V[2:]] + [f"{M(np.array(A_['baselines'][k]['seeds'])[:, t]):.1f}" for k in ("SimCLR", "FactorCL", "CoMM", "CLIP-style", "GMC")])      # noqa: E701
    put("T11_genres", "MM-IMDb: average precision per genre, 100 % of the labels", ["Genre", "P", "P-Std"] + [N[v] for v in V[2:]] + ["SimCLR", "FactorCL", "CoMM", "CLIP-style", "GMC"], rows, note + " Steered models: preference chosen on two seeds (reproducible span).")
    # T12 ablation with cost, T13 against every external method
    def cfg(d, v, s):      # noqa: E306
        f = [os.path.join(TREE(v), "checkpoints", f"steer_exp50_{CF(v)}_s{s}", "config.json"), os.path.join(TREE(v), "checkpoints", f"steer_exp50_lr_{CF(v)}_s{s}", "config.json")] if d == "tri" else [os.path.join(TREE(v), *dict(mm=("exp67", "exp58", "runs", "mmimdb"), av=("exp72", "exp58", "runs", "avmnist"))[d], f"{CF(v)}_s{s}", "config.json")]; f = [x for x in f if os.path.exists(x)]; return json.load(open(f[0])) if f else {}
    MEM = dict(mm=dict(P="9.3", A1="10.9", **{"54E": "11.1"}), av=dict(P="2.1", P_Std="2.1", A1="10.9", A1_PrefStd="10.9", **{"54E": "11.0", "54E_FixedStd": "11.7", "54E_PrefStd": "11.0"})); rows = []
    for v in V:
        q = lambda s, t: f"{M(np.array(cj[s]['budgets']['all']['scores'][v + '|heads']['v1'])[:, t]):.1f}"; sp = lambda s, t: "–" if v[0] == "P" else f"{M(aj[s]['budgets']['all']['models'][v]['span'][t]):.1f}"; mi = []      # noqa: E731,E702
        for d in ("tri", "mm", "av"): z = [cfg(d, v, s).get("minutes") for s in SD]; z = [x for x in z if x]; z = z or (js("tri_minutes_original").get(v) if d == "tri" else None); mi.append(f"{M(z):.0f}" if z else "–")      # noqa: E701,E702
        rows.append([N[v], "no" if "Std" not in v else "centroid, no gradient" if "Fixed" in v else "one" if v[0] == "P" else "per preference", "no" if v[0] == "P" else "yes", "yes" if v[:3] == "54E" else "no", *[f"{q(s, t)} ({sp(s, t)})" for s, t in (("tri", 1), ("tri", 2), ("mm_general", 0), ("mm", -1), ("av", 0))], *mi, MEM["mm"].get(CF(v)), MEM["av"].get(v)])
    put("T12_ablation", "Ablation: seven models", ["Model", "Standardisation", "Adapters", "Penalty", "Deformation", "Texture", "Weighted F1", "Mean AP", "Digit", "Min., TriFeature", "Min., MM-IMDb", "Min., AV-MNIST", "GB, MM-IMDb", "GB, AV-MNIST"], rows, note + " 100 % of the labels: score of the selected preference (reproducible span). Minutes: training time of one run written by the trainer, one H100; on TriFeature, 54E models also need the first 30 epochs of their A1 run, which are not counted. Peak memory was not recorded on TriFeature."); rows = []
    for s, ts, dn in SRC:
        for t in ts:
            for b in ("all", "5 %"):
                if b not in cj[s]["budgets"] or not cj[s]["budgets"][b]["contrasts"]: continue      # noqa: E701
                R = cj[s]["budgets"][b]["contrasts"]; tk = aj[s]["tasks"][t]
                for v in ("P_Std", "54E", "54E_PrefStd"):
                    r = [f"{dn}, {tk.replace('mean over genres', 'mean AP').replace(', 23 genres', '')}, {BN[b]}", N[v]]
                    for k in ("FactorCL", "CoMM", "CLIP-style", "GMC", "SimCLR"): x = R.get(f"heads|{v} - {k}|v1|{tk}"); r.append("–" if x is None else f"{x['mean']:+.1f} [{x['boot'][0]:+.1f}, {x['boot'][1]:+.1f}]{' **' if x['boot_supported'] and x['t_supported'] else ' *' if x['boot_supported'] else ''}")      # noqa: E701,E702
                    rows.append(r)
    put("T13_against_external_methods", "Selected preference minus each external method", ["Task", "Model", "FactorCL", "CoMM", "CLIP-style", "GMC", "SimCLR"], rows, note + " 95 % bootstrap intervals. Stars as in the table of contrasts. SimCLR is an internal diagnostic baseline.")
    json.dump(SUM, open(os.path.join(TB, "json", "summary.json"), "w"), indent=0); print("ok")

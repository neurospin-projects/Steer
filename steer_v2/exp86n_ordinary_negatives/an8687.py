"""Exp86-N and Exp87-D: tables from the scores of lib88.py and contrast88.py.   python an8687.py 86|87   -> <experiment>/tables/T*.md, latex/tables/T*.tex, tables/json/summary.json"""
import json, os, sys      # noqa: E401

import numpy as np

W = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "exp88_standardisation")); import an88 as A      # noqa: E402,E702
import lib88 as B8      # noqa: E402

H = HERE if W == "86" else os.path.join(HERE, "..", "exp87d_delayed_steering"); A.TB = os.path.join(H, "tables"); A.LT = os.path.join(H, "latex", "tables"); os.makedirs(A.LT, exist_ok=True); IO, SD, M, put, t95 = A.IO, A.SD, np.mean, A.put, A.t95
NEW = B8.EXP86 if W == "86" else B8.EXP87; MD = ("A1std", "A1", "54Estd", "54E") if W == "86" else ("A1", "A1delayed", "54E", "54Edelayed"); N = {"P": "P (plain)", "A1": "A1", "54E": "54E", "A1std": "A1-standard", "54Estd": "54E-standard", "A1delayed": "A1-delayed", "54Edelayed": "54E-delayed"}
DS = {"tri": "TriFeature", "mm": "MM-IMDb", "av": "AV-MNIST"} if W == "86" else {"tri": "TriFeature", "mm": "MM-IMDb"}; SRC = [("tri", 0), ("tri", 1), ("tri", 2), ("mm_general", 0), ("mm_general", 1), ("mm", -1)] + ([("av", 0)] if W == "86" else []); TN = {"shape": "TriFeature, shape", "deformation": "TriFeature, deformation", "texture": "TriFeature, texture", "weighted F1, 23 genres": "MM-IMDb, weighted F1", "macro F1, 23 genres": "MM-IMDb, macro F1", "mean over genres": "MM-IMDb, mean AP", "digit": "AV-MNIST, digit"}
EFF = {"without penalty": {"A1": 1, "A1std": -1}, "with penalty": {"54E": 1, "54Estd": -1}, "interaction": {"54E": 1, "54Estd": -1, "A1": -1, "A1std": 1}} if W == "86" else {"A1-delayed - A1": {"A1delayed": 1, "A1": -1}, "54E-delayed - 54E": {"54Edelayed": 1, "54E": -1}, "difference": {"54Edelayed": 1, "54E": -1, "A1delayed": -1, "A1": 1}}
PEN = {"penalty, conditional": {"54E": 1, "A1": -1}, "penalty, ordinary": {"54Estd": 1, "A1std": -1}} if W == "86" else {"penalty, from start": {"54E": 1, "A1": -1}, "penalty, delayed": {"54Edelayed": 1, "A1delayed": -1}}
POL = (("v1", "selected"), ("centroid", "centroid"), ("mean16", "mean of 16"), ("span", "span")); J = lambda n: json.load(open(os.path.join(H, "tables", "json", n + ".json"))); TREE = lambda v: NEW[v][0] if v in NEW else IO; CF = lambda v: v[:2] if v[0] == "A" else v[:3] if v[0] == "5" else v      # noqa: E731
SUP = "Three seeds. One star: same sign in the three seeds (consistent). Two stars: the 95 % t interval over seeds also excludes zero (supported, as defined in the protocol)."


def star(d): d = np.asarray(d, float); c = (d > 0).all() or (d < 0).all(); t = t95(d); return (" **" if t[0] * t[1] > 0 else " *") if c else ""      # noqa: E702
def eff(d, k=1): return f"{M(d):+.{k}f}{star(d)} ({', '.join(f'{x:+.{k}f}' for x in d)})"      # noqa: E302
def comb(F, c): return sum(w * np.asarray(F[v], float) for v, w in c.items())      # noqa: E302


def verdict(a, b):
    """a, b: conditional minus ordinary negatives, without and with the penalty, per seed; the rule of the protocol"""
    p = lambda d: (np.asarray(d) > 0).all(); n = lambda d: (np.asarray(d) < 0).all(); ca, cb = p(a) or n(a), p(b) or n(b)      # noqa: E731
    return "necessary" if p(a) and p(b) else "interference" if n(b) else "redundant" if not cb else "mixed"


def main():
    C = {s: J("contrast_" + s) for s, _ in SRC}; S = {s: J(s) for s, _ in SRC}; out = {}; sc, ef, vd, sp, ext = [], [], [], [], []
    for s, t in SRC:
        tk = S[s]["tasks"][t]; ti = S[s]["tasks"].index(tk)
        for b in ("all", "5 %"):
            if b not in C[s]["budgets"] or not C[s]["budgets"][b]["contrasts"]: continue      # noqa: E701
            Q = C[s]["budgets"][b]; L = "100 %" if b == "all" else b; get = lambda v, h: np.array(Q["scores"][v + "|heads"][h])[:, ti]      # noqa: E731
            g = lambda v, h: f"{M(get(v, h)):.1f}"; B = {k: f"{M(np.array(x['seeds'])[:, ti]):.1f}" for k, x in Q["baselines"].items()}      # noqa: E731
            sc.append([TN[tk], L, g("P", "centroid")] + [" / ".join(g(v, h) for h in ("centroid", "v1", "regional")) for v in MD] + [B.get(k, "–") for k in ("FactorCL", "CoMM", "CLIP-style", "GMC", "SimCLR")])
            for h, hn in POL:
                F = {v: get(v, h) for v in MD}; E = {n: comb(F, c) for n, c in {**EFF, **PEN}.items()}; out[f"{tk}|{L}|{h}"] = {n: dict(seeds=d.tolist(), t=t95(d), star=star(d).strip()) for n, d in E.items()}; ef.append([f"{TN[tk]}, {L}", hn] + [eff(E[n]) for n in EFF] + [f"{M(E[n]):+.1f}{star(E[n])}" for n in PEN])
            if W == "86": V = {h: verdict(out[f"{tk}|{L}|{h}"]["without penalty"]["seeds"], out[f"{tk}|{L}|{h}"]["with penalty"]["seeds"]) for h, _ in POL}; out[f"{tk}|{L}|verdict"] = V; vd.append([TN[tk], L] + [V[h] for h, _ in POL])      # noqa: E701,E702
            for v in MD: m = S[s]["budgets"][b]["models"][v]; sp.append([f"{TN[tk]}, {L}", N[v], f"{M(m['span'][ti]):.1f}", f"{m['rho'][ti]:.2f}"] + [A.nm(q) for q in m["best"][ti]] + [A.nm(m["v1"][ti]), A.nm(m["regional"][ti])])      # noqa: E701,E702
            for v in MD:
                r = [f"{TN[tk]}, {L}", N[v]]
                for k in ("FactorCL", "CoMM", "CLIP-style", "GMC", "SimCLR"): z = Q["contrasts"].get(f"heads|{v} - {k}|v1|{tk}"); r.append("–" if z is None else f"{z['mean']:+.1f} [{z['boot'][0]:+.1f}, {z['boot'][1]:+.1f}]" + (" **" if z["boot_supported"] and z["t_supported"] else " *" if z["boot_supported"] else ""))      # noqa: E701,E702
                ext.append(r)
    nt = "Four heads, linear probe, mean of three seeds."; SEL = " Selected: preference chosen by V1 on the validation scores of two seeds, scored on the third."
    put("T1_scores", "Downstream scores", ["Task", "Labels", "P (plain)"] + [N[v] for v in MD] + ["FactorCL", "CoMM", "CLIP-style", "GMC", "SimCLR"], sc, nt + " Steered models: centroid / preference chosen by V1 / by the regional consensus, both on two seeds and scored on the third. External methods: best output by validation score; SimCLR is an internal diagnostic baseline.")
    put("T2_effects", "Effects per seed", ["Task and labels", "At"] + list(EFF) + list(PEN), ef, (" Effect of conditional negatives: with minus without them. Interaction: effect with the penalty minus effect without it." if W == "86" else " Delayed minus from the start. Difference: effect in 54E minus effect in A1.") + SEL + " " + SUP)
    if W == "86": put("T3_verdicts", "Verdict of the rule fixed in the protocol", ["Task", "Labels"] + [n for _, n in POL], vd, "Necessary: conditional negatives better in all three seeds with and without the penalty. Interference: worse in all three seeds with the penalty. Redundant: no consistent effect with the penalty. Mixed: anything else.")      # noqa: E701
    put("T4_spans_and_preferences", "Spans and reproducibility", ["Task and labels", "Model", "Span", "Rank corr.", "Best, 42", "Best, 43", "Best, 44", "V1", "Regional"], sp, nt + " Span: best minus worst preference chosen on validation scores of two seeds, scored on the third. Rank correlation of the 16 preferences between seeds. Weights of R / U1 / U2 in per cent.")
    put("T5_external", "Selected preference minus each external method", ["Task and labels", "Model", "FactorCL", "CoMM", "CLIP-style", "GMC", "SimCLR"], ext, nt + SEL + " 95 % bootstrap interval over test units. One star: same sign in three seeds and bootstrap interval without zero; two: also the t interval.")
    rows = []
    for d in DS:
        for ver, vn in ((0, "as trained, weighted"), (1, "ordinary")):
            F = {v: np.array([np.load(os.path.join(TREE(v), "exp74", d, f"{CF(v)}@{s}.npz"))["test"][..., ver].mean((0, 1)) for s in SD]) for v in ("P",) + MD}
            for o, k in (("R", 0), ("U1", 1), ("U2", 2)):
                if o == "R" and ver: continue      # noqa: E701
                for p in ("centroid", "own vertex"): i = 15 if p == "centroid" else A.VX[o]; G = {v: x[:, i if x.shape[1] > 1 else 0, k] for v, x in F.items()}; E = {n: comb(G, c) for n, c in EFF.items()}; out[f"loss|{d}|{o}|{vn}|{p}"] = {**{v: x.tolist() for v, x in G.items()}, **{n: dict(seeds=e.tolist(), star=star(e).strip()) for n, e in E.items()}}; rows.append([f"{DS[d]}, L_{o}", ("" if o == "R" else vn + ", ") + p] + [f"{M(G[v]):.3f}" for v in ("P",) + MD] + [f"{M(E[n]):+.3f}{star(E[n])}" for n in EFF])      # noqa: E701,E702
    put("T6_heldout_losses", "Held-out losses without preference weights", ["Loss", "Negatives of the test loss, preference"] + [N[v] for v in ("P",) + MD] + list(EFF), rows, "Mean of three seeds; lower is better. The same two versions of the unique losses are measured for every model, whatever it was trained with. " + SUP)
    rows, P2 = [], [("held-out 3,000", None), ("test 200", "test200")]; K = B8.K; import cons78; B8.install(NEW); C9 = cons78.C      # noqa: E702
    for b, bn in (("all", "100 %"), ("few", "5 to 10 %")):
        for t, n in enumerate(("shape", "deformation", "texture")):
            for e, x in P2: Q = {v: K.L("tri", v, "heads", b, x) for v in MD}; rows.append([f"{n}, {bn}", e] + [f"{q[1][:, 15, t].mean():.1f} / {C9.at(q[1], C9.picks(q[0], 'v1'))[:, t].mean():.1f} / {(C9.at(q[1], C9.picks(q[0], 'hi')) - C9.at(q[1], C9.picks(q[0], 'lo')))[:, t].mean():.1f}" for q in Q.values()])      # noqa: E701,E702
    put("T7_trifeature_both_test_sets", "TriFeature on both test sets", ["Factor, labels", "Test set"] + [N[v] for v in MD], rows, nt + " Centroid / selected preference / span. The preferences are the same for both test sets."); rows = []
    for u in ("u1", "u2"):
        for p in ("C", "R", "U1", "U2"):
            for pb, st in (("linear", "full"), ("mlp", "mlp")):
                G = {}
                for v in ("P",) + MD:
                    z = []
                    for s in SD:
                        tag = f"{v}_s{s}"; root = os.path.join(TREE(v), "tri", tag) if v in NEW else os.path.join(IO, "exp55_downstream") if s == 42 else os.path.join(IO, "jeanzay", "exp56", tag); tag = v if v not in NEW and s == 42 else tag
                        R = [q for q in json.loads(str(np.load(os.path.join(root, "cells", f"{st}_{tag}.npz"), allow_pickle=True)["rows"])) if q["rep"] == u and q["task"] == "shape" and q["frac"] == 1 and q.get("probe", "linear") == pb and q.get("norm", "unit") == "unit" and (q["pref"] == p or v == "P")]; q = max(R, key=lambda q: (q["val"], -q["val_loss"])); z.append([100 * q["heldout"], 100 * q["test"]])
                    G[v] = np.array(z)
                E = {n: comb({v: x[:, 0] for v, x in G.items()}, c) for n, c in EFF.items()}; out[f"shape|{u}|{p}|{pb}"] = {**{v: x.tolist() for v, x in G.items()}, **{n: dict(seeds=e.tolist(), star=star(e).strip()) for n, e in E.items()}}; rows.append([f"{u}, {'centroid' if p == 'C' else p}", "MLP" if pb == "mlp" else pb] + [f"{M(G[v][:, 0]):.0f} / {M(G[v][:, 1]):.0f}" for v in ("P",) + MD] + [eff(E[n]) for n in EFF])
    put("T8_shape_in_unique_heads", "Shape that can be read in the unique heads", ["Head, preference", "Probe"] + [N[v] for v in ("P",) + MD] + list(EFF), rows, "TriFeature, 100 % of the labels, 3,000 held-out / 200 test images. Chance 6.7. Effects on the 3,000 images; a negative effect is less shape. " + SUP); rows = []
    T = json.load(open(os.path.join(HERE, "tables", "json", "trifeature_configs.json")))
    for d in DS:
        for v in MD:
            z = [T[f"{v}_s{s}"] for s in SD] if d == "tri" else [json.load(open(os.path.join(TREE(v), *(("exp72", "exp58", "runs", "avmnist") if d == "av" else ("exp67", "exp58", "runs", "mmimdb")), f"{CF(v)}_s{s}", "config.json"))) for s in SD]; gm = [x.get("last_gamma") for x in z]; mi = [x["minutes"] for x in z if x.get("minutes")]
            rows.append([DS[d], N[v]] + [", ".join(f"{(g[str(i)] if isinstance(g, dict) else g[i - 1]):.1f}" for g in gm) if gm[0] and v[0] == "5" else "–" for i in (1, 2)] + [f"{M(mi):.0f}" if mi else "–"]); out[f"cost|{d}|{v}"] = mi
    put("T9_gamma_and_cost", "Strength of the penalty and training time", ["Dataset", "Model", "Last gamma, encoder 1", "Last gamma, encoder 2", "Minutes"], rows, "gamma for seeds 42, 43, 44; its rule is the same for all models, its value depends on the gradients. Minutes of one training on one H100, mean of the seeds. On TriFeature, 54E models also need the first 30 epochs of their A1 run, not counted.")
    if W == "86":
        rows = []
        for v in MD:
            for s in SD: va = [x for x in json.load(open(os.path.join(TREE(v), "exp72", "exp58", "runs", "avmnist", f"{CF(v)}_s{s}", "train_log.json"))) if x["kind"] == "validation"]; a, b = va[0]["validation_loss_centroid"], va[-1]["validation_loss_centroid"]; rows.append([N[v], s] + [f"{a[k]:.3f} to {b[k]:.3f}" for k in ("U1", "U2")] + ["healthy" if b["U1"] < a["U1"] and b["U2"] < a["U2"] else "not healthy"])      # noqa: E701,E702
        put("T10_avmnist_stability", "AV-MNIST: unique losses at the centroid", ["Model", "Seed", "L_U1, first to last validation", "L_U2, first to last validation", "Rule of Exp72"], rows, "New recordings, centroid. The logged loss uses the negatives the model was trained with, so levels are comparable only between models with the same negatives; the rule compares each model with itself.")
    json.dump(out, open(os.path.join(H, "tables", "json", "summary.json"), "w")); print("ok", W)


if __name__ == "__main__": main()      # noqa: E701

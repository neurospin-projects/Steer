"""steer_exp50, variants A, B, C, D on Trifeature: tables and the prespecified reading (protocol STEER_EXP50_CD, section 5).    python3 steer_v2/steer_exp50/analyze50c.py      -> STEER_EXP50_CD_tables.md, STEER_EXP50_CD_reading.json"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser(); J = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "icml_outputs", "jeanzay"); ap.add_argument("--dir", default=os.path.join(J, "steer_exp50")); ap.add_argument("--ck", default=os.path.join(J, "checkpoints")); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--tag", default=""); ap.add_argument("--runs", nargs="+", default=list("ABCDE")); ap.add_argument("--name", default="CD", help="file names: STEER_EXP50_<name>_tables.md"); a = ap.parse_args()
D, cfg, log, PC = {}, {}, {}, {}; EV = lambda n: json.load(open(os.path.join(a.dir, "eval", n + ".json")))      # noqa: E731
for c in a.runs:
    n = f"steer_exp50{a.tag}_{c}_s{a.seed}"; p = os.path.join(a.dir, "eval", n + ".json")
    if os.path.exists(p):
        D[c] = json.load(open(p)); cfg[c] = json.load(open(os.path.join(a.ck, n, "config.json"))); log[c] = json.load(open(os.path.join(a.ck, n, "train_log.json")))
        if all(os.path.exists(os.path.join(a.dir, "eval", n + e + ".json")) for e in ("_pcafull", "_pca")):
            PC[c] = {w: EV(n + e) for w, e in (("before", "_pcafull"), ("after", "_pca"))}; PC[c]["cfg"] = json.load(open(os.path.join(a.ck, n + "_pca", "config.json")))["pca"]
assert D, "no evaluation found"
FAC = {"h1": "U1", "r1": "U1", "u1": "U1", "h2": "U2", "r2": "U2", "u2": "U2"}; NAME = {"R": "shape", "U1": "deformation", "U2": "texture"}; PT = list(next(iter(D.values()))["points"]); lam = next(iter(D.values()))["points"]; HE = ("r1", "r2", "u1", "u2"); OWN = {"r1": "R", "r2": "R", "u1": "U1", "u2": "U2"}
v = lambda c, kind, p, r, f, k, t="heldout": 100 * D[c][kind][p][f"{r}|{f}|{k}"][t]      # noqa: E731
cell = lambda c, kind, p, r, f: f"{v(c, kind, p, r, f, 'linear'):.1f}/{v(c, kind, p, r, f, 'mlp'):.1f} [{v(c, kind, p, r, f, 'linear', 'test'):.1f}/{v(c, kind, p, r, f, 'mlp', 'test'):.1f}]"      # noqa: E731
unw = lambda r: FAC[r] if r[0] == "r" else "R"; L = [f"# STEER_EXP50 {', '.join(D)} on Trifeature: seed {a.seed}, linear / MLP accuracy, held-out 3,000 [test 200]", "", "Chance: shape 6.7, deformation 10, texture 10. A = control without removal, B = removal with k-means groups, C = B with continuous conditioning, D = C with heads trained at equal weight over their active preferences, E = C with acquisition balance, AN and CN = A and C without exclusive routing, A1, N1 and C1 = A, AN and C with adapter learning rate x1, 54E and 54B = A1 and C1 with removal on the encoder output.", ""]


def table(title, head, rows):
    L.extend([f"## {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows] + [""])


def highest(c, p, r):
    """largest reading of the unwanted factor, per probe: whole head, main and tiny directions, as saved and in PCA coordinates"""
    return strongest([D[c]] + ([PC[c]["before"]] if c in PC else []), p, r)


def strongest(es, p, r, t="heldout"):
    return {k: max(x for e in es for q in [e["parts"].get(f"{p}|{r}", {})] for x in [100 * e["refit"][p][f"{r}|{unw(r)}|{k}"][t]] + [100 * q[f"{s}|{unw(r)}|{k}"][t] for s in ("main", "tiny") if f"{s}|{unw(r)}|{k}" in q]) for k in ("linear", "mlp")}


for c in D:
    table(f"{c}: encoders, a new probe at every preference", ["preference", "shape h1", "deformation h1", "shape h2", "texture h2"], [[p] + [cell(c, "refit", p, r, f) for r, f in (("h1", "R"), ("h1", "U1"), ("h2", "R"), ("h2", "U2"))] for p in PT])
    for kind in ("fixed_centroid", "fixed_pooled"):
        table(f"{c}: encoders, one probe for all preferences ({kind[6:]})", ["preference", "shape h1", "deformation h1", "shape h2", "texture h2"], [[p] + [cell(c, kind, p, r, f) for r, f in (("h1", "R"), ("h1", "U1"), ("h2", "R"), ("h2", "U2"))] for p in PT])
    table(f"{c}: wanted factor in the heads", ["preference"] + [f"{NAME[OWN[r]]} {r}" for r in HE], [[p] + [cell(c, "refit", p, r, OWN[r]) for r in HE] for p in PT])
    table(f"{c}: unwanted factor in the heads", ["preference"] + [f"{NAME[unw(r)]} {r}" for r in HE], [[p] + [cell(c, "refit", p, r, unw(r)) for r in HE] for p in PT])
    table(f"{c}: highest reading of the unwanted factor (whole head, main or tiny directions; held-out)", ["head", "centroid", "own vertex", "tiny directions at centroid"], [[r] + ["{linear:.1f}/{mlp:.1f}".format(**highest(c, p, r)) for p in ("C", OWN[r])] + [D[c]["parts"].get(f"C|{r}", {}).get("tiny_directions")] for r in HE])
    table(f"{c}: similarity of the encoder between preferences (linear CKA, held-out)", ["pair", "h1", "h2"], [[f"{p} - {q}"] + [f"{D[c]['cka'][r][p][q]:.3f}" for r in ("h1", "h2")] for i, p in enumerate(PT[:4]) for q in PT[i + 1:4]])
    table(f"{c}: fresh-critic AUC (0.5 = nothing found) and effective rank", ["preference"] + list(D[c]["dependence"]["C"]) + [f"rank {r}" for r in FAC], [[p] + [f"{x['auc']:.3f}" for x in D[c]["dependence"][p].values()] + [f"{D[c]['geometry'][p][r]['erank']:.1f}" for r in FAC] for p in D[c]["dependence"]])
    st = [e for e in log[c] if e["kind"] == "step"]; late = [e for e in st if e["step"] >= 0.8 * cfg[c]["updates"]]; md = lambda k: np.median([e[k] for e in late if k in e]) if any(k in e for e in late) else float("nan")      # noqa: E731
    keys = sorted({k for e in st for k in e if k.split("/")[0] in ("penalty", "coefficient", "coefficient_encoder", "coefficient_head", "neighbourhood", "penalty_centroid", "penalty_centroid_shuffled", "LOG_ONLY_weight_on_same_shape", "removal_over_acquisition_head", "removal_over_acquisition_encoder", "conflict_base", "conflict_adapters")}); table(f"{c}: gradients and penalties, median over the last 20 % of training", ["quantity", "value"], [[k, f"{md(k):+.3f}"] for k in keys])
    if c in PC:
        table(f"{c}: adaptive PCA", ["head", "components for 99.5 %", "preference", "strongest unwanted, before", "after", "wanted, before", "after"], [[r, PC[c]["cfg"][r]["k"], p] + [z for b_ in ("strongest", "wanted") for w in ("before", "after") for z in [("{linear:.1f}/{mlp:.1f}".format(**strongest([PC[c][w]], p, r)) if b_ == "strongest" else "/".join(f"{100 * PC[c][w]['refit'][p][f'{r}|{OWN[r]}|{k}']['heldout']:.1f}" for k in ("linear", "mlp")))]] for r in HE for p in ("C", OWN[r])])
    if c in "AB":
        continue
    pe = [e for e in log[c] if e["kind"] == "preference" and e["step"] >= 0.8 * cfg[c]["updates"]]; pn = list(dict.fromkeys(e["preference"] for e in pe)); mp = lambda h, q, k: (lambda x: f"{np.median(x):.3g}" if x else "-")([e[k] for e in pe if e["head"] == h and e["preference"] == q and k in e])      # noqa: E731
    table(f"{c}: strength of the removal at each active preference, median over the last 20 % of training: head removal / acquisition; encoder removal / acquisition; removal gradient applied to the head", ["grid preference"] + list(HE), [[q] + ["; ".join(mp(h, q, k) for k in ("head_ratio", "encoder_ratio", "head_removal_applied")) for h in HE] for q in pn])

read = {}
rank = lambda x: np.array([(np.sum(x < y) + (np.sum(x == y) - 1) / 2) for y in x]); rho = lambda x, y: float(np.corrcoef(rank(np.array(x)), rank(np.array(y)))[0, 1])      # noqa: E731
for c in D:
    s = {}
    for r, f in (("h1", "U1"), ("h2", "U2"), ("h1", "R"), ("h2", "R")):
        for kind in ("refit", "fixed_centroid", "fixed_pooled"):
            g = {k: {t: v(c, kind, f, r, f, k, t) - v(c, kind, "C", r, f, k, t) for t in ("heldout", "test")} for k in ("linear", "mlp")}; span = {k: max(v(c, kind, p, r, f, k) for p in PT) - min(v(c, kind, p, r, f, k) for p in PT) for k in ("linear", "mlp")}; j = "R U1 U2".split().index(f)
            s[f"{r}|{f}|{kind}"] = dict(own_vertex_minus_centroid=g, span=span, order=rho([lam[p][j] for p in PT], [v(c, kind, p, r, f, "linear") for p in PT]))
        q = s[f"{r}|{f}|refit"]; gl, gm = q["own_vertex_minus_centroid"]["linear"], q["own_vertex_minus_centroid"]["mlp"]; q["steers"] = bool(gl["heldout"] >= 5 and gm["heldout"] > 0 and gl["test"] > 0 and gm["test"] > 0)
    h = {}
    for r in HE:
        w = {p: highest(c, p, r) for p in ("C", OWN[r])}; near = all(x <= 20 for q in w.values() for x in q.values()); h[r] = dict(highest=w, near_chance=near)
    read[c] = dict(steering=s, heads=h)


def compare(x, y):
    """y against the reference x, head by head at the centroid and at the own vertex; and the encoder steering"""
    out = {}
    for r, own in OWN.items():
        for p in ("C", own):
            n_, o_ = read[y]["heads"][r]["highest"][p], read[x]["heads"][r]["highest"][p]; w = {k: v(y, "refit", p, r, OWN[r], k) - v(x, "refit", p, r, OWN[r], k) for k in ("linear", "mlp")}
            out[f"{r} at {p}"] = dict(unwanted={x: o_, y: n_}, clean="near chance" if max(n_.values()) <= 20 else "reduced" if n_["mlp"] <= o_["mlp"] - 10 and n_["linear"] <= o_["linear"] + 3 else "no", wanted_change=w, wanted_kept=min(w.values()) >= -3)
            if y in PC:
                out[f"{r} at {p}"]["unwanted_after_PCA"] = strongest([PC[y]["after"]], p, r)
    keep = {}
    for r, f in (("h1", "U1"), ("h2", "U2")):
        n_, o_ = read[y]["steering"][f"{r}|{f}|refit"], read[x]["steering"][f"{r}|{f}|refit"]; g_ = lambda q: q["own_vertex_minus_centroid"]["linear"]["heldout"]; keep[NAME[f]] = dict(gain={x: g_(o_), y: g_(n_)}, span={x: o_["span"]["linear"], y: n_["span"]["linear"]}, maintained=bool(g_(n_) >= g_(o_) - 3 and n_["span"]["linear"] >= .8 * o_["span"]["linear"]), steers={x: o_["steers"], y: n_["steers"]})      # noqa: E731
    good = lambda p: {r: out[f"{r} at {p or OWN[r]}"]["clean"] != "no" and out[f"{r} at {p or OWN[r]}"]["wanted_kept"] for r in HE}      # noqa: E731
    return dict(heads=out, selective_at_the_centroid=good("C"), selective_at_the_own_vertex=good(None), all_wanted_kept=all(q["wanted_kept"] for q in out.values()), encoder_steering=keep, encoder_steering_maintained=all(q["maintained"] for q in keep.values()))


for c in D:
    p = os.path.join(a.ck, f"steer_exp50{a.tag}_{c}_s{a.seed}", "reference.json"); read[c]["reference"] = json.load(open(p)) if os.path.exists(p) else None
table("Quality of the conditioning variable: weight given to images of the same shape (label used here only), same final heads, batches of 128 images", ["run", "heads of", "k-means groups (B)", "continuous (C, D)", "groups found, of 15"], [[c, k, f"{q['same_shape_weight_groups']:.3f}", f"{q['same_shape_weight_continuous']:.3f}", q["groups"]] for c in D if read[c]["reference"] for k, q in read[c]["reference"].items()])
F48 = {("h2", "U2"): (72.8, 69.9), ("u2", "U2"): (55.0, 65.8), ("h1", "U1"): (74.0, 82.9)}      # Exp48 F, held-out linear / MLP, seed 42
for x, y in (("A", "AN"), ("C", "CN")):                             # exclusive routing: protocol STEER_EXP50_NR
    if x not in D or y not in D:
        continue
    q = compare(x, y); LM = ("linear", "mlp"); d_ = lambda r, f, p, k: v(y, "refit", p, r, f, k) - v(x, "refit", p, r, f, k); st = q["encoder_steering"]      # noqa: E731
    q["texture_gain"] = {f"{r} at {p}": {k: d_(r, "U2", p, k) for k in LM} for r in ("h2", "u2") for p in ("C", "U2")}; q["share_of_gap_to_Exp48F_closed_h2_centroid"] = {k: d_("h2", "U2", "C", k) / (F48["h2", "U2"][j] - v(x, "refit", "C", "h2", "U2", k)) for j, k in enumerate(LM)}
    q["1_texture_recovered"] = all(d_("h2", "U2", p, k) >= 10 for p in ("C", "U2") for k in LM) and all(d_("u2", "U2", p, k) > 0 for p in ("C", "U2") for k in LM); q["1_mostly_to_Exp48F"] = min(q["share_of_gap_to_Exp48F_closed_h2_centroid"].values()) >= .5
    q["2_deformation_kept"] = all(d_(r, "U1", p, k) >= -3 for r in ("h1", "u1") for p in ("C", "U1") for k in LM); q["2_shape_kept"] = all(d_(r, "R", p, k) >= -3 for r in ("r1", "r2") for p in ("C", "R") for k in LM)
    q["3_steering_kept"] = {f: bool(z["maintained"] and (z["steers"][y] or not z["steers"][x])) for f, z in st.items()}; q["3_steers_now"] = {f: z["steers"][y] for f, z in st.items()}
    ch = {h: {k: z["unwanted"][y][k] - z["unwanted"][x][k] for k in LM} for h, z in q["heads"].items()}; q["4_unwanted_change"] = ch; q["4_selectivity_not_worse"] = all(z["mlp"] < 10 for z in ch.values()); q["4_improved"] = [h for h, z in q["heads"].items() if z["clean"] != "no" and z["wanted_kept"] and ch[h]["mlp"] <= -10]
    q["success"] = bool(q["1_texture_recovered"] and q["2_deformation_kept"] and q["2_shape_kept"] and all(q["3_steering_kept"].values()) and q["4_selectivity_not_worse"]); read[f"{x}_vs_{y}"] = q
    ks = sorted({k for e in log[y] for k in e if k.startswith("gradient_centroid_")}); g_ = [e for e in log[y] if e["kind"] == "step" and ks and ks[0] in e]
    table(f"{y}: acquisition gradients at the centroid, median per window of updates", ["quantity"] + [f"{b}-{t_}" for b, t_ in ((0, 540), (540, 720), (720, 1800), (1800, 3600))], [[k] + [(lambda w: f"{np.median(w):+.3f}" if w else "-")([e[k] for e in g_ if b <= e["step"] < t_]) for b, t_ in ((0, 540), (540, 720), (720, 1800), (1800, 3600))] for k in ks])
for x, y in (("A1", "C1"), ("C", "C1"), ("CN", "C1"), ("N1", "C1"), ("N1", "A1"), ("A1", "54E"), ("A1", "54B"), ("C1", "54B"), ("54E", "54B")):      # protocols STEER_EXP50_C1, STEER_EXP54
    if x in D and y in D:
        read[f"{x}_vs_{y}"] = compare(x, y)
curve = lambda c: [e for e in log[c] if e["kind"] == "validation"]      # noqa: E731
for c in D:
    if curve(c):
        table(f"{c}: probes during training, 200 validation pairs, linear/MLP (standard error about 3)", ["epoch"] + [f"{NAME[f]} {r} at {p}" for r, f in (("h2", "U2"), ("u2", "U2"), ("h1", "U1"), ("u1", "U1")) for p in ("C", f)] + ["shape u1 at C", "shape u2 at C"], [[e["epoch"]] + ["/".join(f"{e[f'validation/{r}_{NAME[f]}_{k}/{p}']:.0f}" for k in ("linear", "mlp")) for r, f, p in [(r, f, p) for r, f in (("h2", "U2"), ("u2", "U2"), ("h1", "U1"), ("u1", "U1")) for p in ("C", f)] + [("u1", "R", "C"), ("u2", "R", "C")]] for e in curve(c)])
if "C" in D and "E" in D:                                          # acquisition balance: protocol STEER_EXP50_ACQ
    q = compare("C", "E"); d_ = lambda r, f, p, k: v("E", "refit", p, r, f, k) - v("C", "refit", p, r, f, k); LM = ("linear", "mlp")      # noqa: E731
    q["texture_gain"] = {f"{r} at {p}": {k: d_(r, "U2", p, k) for k in LM} for r in ("h2", "u2") for p in ("C", "U2")}; q["texture_recovered"] = all(d_("h2", "U2", p, k) >= 10 for p in ("C", "U2") for k in LM) and all(d_("u2", "U2", p, k) > 0 for p in ("C", "U2") for k in LM)
    q["deformation_kept"] = all(d_(r, "U1", p, k) >= -3 for r in ("h1", "u1") for p in ("C", "U1") for k in LM); q["shape_kept_in_r"] = all(d_(r, "R", p, k) >= -3 for r in ("r1", "r2") for p in ("C", "R") for k in LM); q["no_head_dirtier"] = all(z["unwanted"]["E"]["mlp"] < z["unwanted"]["C"]["mlp"] + 10 for z in q["heads"].values())
    q["success"] = q["texture_recovered"] and q["deformation_kept"] and q["shape_kept_in_r"] and q["encoder_steering_maintained"] and q["no_head_dirtier"]; read["C_vs_E"] = q; ee = [e for e in log["E"] if e["kind"] == "step" and "eta/U1" in e]
    table("E: acquisition balance over training (median per window)", ["updates", "eta U1", "eta U2"] + [f"{n_} M{k}" for k in (1, 2) for n_ in ("norm L_R", "norm L_U", "cosine")], [[f"{x0}-{x1_}"] + [f"{np.median([e[k] for e in ee if x0 <= e['step'] < x1_]):.3f}" for k in ["eta/U1", "eta/U2"] + [f"base_gradient_centroid/{n_}_M{k}" for k in (1, 2) for n_ in ("LR", "LU", "cos")]] for x0, x1_ in ((0, 180), (180, 540), (540, 720), (720, 1800), (1800, 2700), (2700, 3601)) if any(x0 <= e["step"] < x1_ for e in ee)])
if "B" in D and "C" in D:                                          # question 1: conditioning
    q = compare("B", "C"); rb, rc = read["B"]["reference"], read["C"]["reference"]; q["reference_better"] = {k: rc[k]["same_shape_weight_continuous"] >= rb[k]["same_shape_weight_groups"] for k in rc} if rb and rc else None
    n1, n2 = ([r for r in HE if q[s_][r]] for s_ in ("selective_at_the_centroid", "selective_at_the_own_vertex")); better = [k for k, z in q["heads"].items() if z["unwanted"]["C"]["mlp"] <= z["unwanted"]["B"]["mlp"] - 10 and z["unwanted"]["C"]["linear"] <= z["unwanted"]["B"]["linear"] + 3]; worse = [k for k, z in q["heads"].items() if z["unwanted"]["C"]["mlp"] >= z["unwanted"]["B"]["mlp"] + 10]
    read["B_vs_C"] = q | dict(better=better, worse=worse, continuous_conditioning_helps=bool(better and not worse and q["all_wanted_kept"]), selective_heads=dict(centroid=n1, own_vertex=n2))
if "C" in D and "D" in D:                                          # question 2: head specialisation
    q = compare("C", "D"); read["C_vs_D"] = q | dict(success=bool(all(q["selective_at_the_centroid"].values()) and q["all_wanted_kept"] and q["encoder_steering_maintained"]))
rows = [[c, f"{NAME[f]} {r}", kind] + [f"{q['own_vertex_minus_centroid'][k]['heldout']:+.1f} [{q['own_vertex_minus_centroid'][k]['test']:+.1f}]" for k in ("linear", "mlp")] + [f"{q['span']['linear']:.1f}/{q['span']['mlp']:.1f}", f"{q['order']:+.2f}", q.get("steers", "")] for c in D for (r, f, kind), q in ((k.split("|"), q) for k, q in read[c]["steering"].items())]
table("Steering of the encoder: own vertex minus centroid", ["run", "factor", "probe", "linear", "MLP", "span over preferences", "rank correlation with its preference", "steers"], rows)
L += ["## Reading", "", "```", json.dumps({k: read[k] for k in read if k not in D}, indent=1), "```", ""]; L += [f"{c} heads: " + json.dumps(read[c]["heads"]) for c in D]
open(os.path.join(a.dir, f"STEER_EXP50_{a.name}_tables{a.tag}.md"), "w").write("\n".join(L) + "\n"); json.dump(read, open(os.path.join(a.dir, f"STEER_EXP50_{a.name}_reading{a.tag}.json"), "w"), indent=1); print("\n".join(L[-60:]))

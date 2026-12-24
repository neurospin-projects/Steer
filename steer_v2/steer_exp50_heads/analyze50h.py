"""steer_exp50_heads: tables and the prespecified reading (protocol, section 5).    python3 steer_v2/steer_exp50_heads/analyze50h.py      -> STEER_EXP50_HEADS_tables.md, STEER_EXP50_HEADS_reading.json"""
import argparse
import json
import os

import numpy as np

ap = argparse.ArgumentParser(); J = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "icml_outputs", "jeanzay"); ap.add_argument("--dir", default=os.path.join(J, "steer_exp50_heads")); ap.add_argument("--ck", default=os.path.join(J, "checkpoints")); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--tag", default=""); a = ap.parse_args()
D, cfg, log, PC = {}, {}, {}, {}; EV = lambda n: json.load(open(os.path.join(a.dir, "eval", n + ".json")))      # noqa: E731
for c in "AB":
    n = f"steer_exp50_heads{a.tag}_{c}_s{a.seed}"; p = os.path.join(a.dir, "eval", n + ".json")
    if os.path.exists(p):
        D[c] = json.load(open(p)); PC[c] = {w: EV(n + e) for w, e in (("before", "_pcafull"), ("after", "_pca"))}; PC[c]["cfg"] = json.load(open(os.path.join(a.ck, n + "_pca", "config.json")))["pca"]; cfg[c] = json.load(open(os.path.join(a.ck, n, "config.json"))); log[c] = json.load(open(os.path.join(a.ck, n, "train_log.json")))
assert D, "no evaluation found"
FAC = {"h1": "U1", "r1": "U1", "u1": "U1", "h2": "U2", "r2": "U2", "u2": "U2"}; NAME = {"R": "shape", "U1": "deformation", "U2": "texture"}; PT = list(next(iter(D.values()))["points"]); lam = next(iter(D.values()))["points"]; HE = ("r1", "r2", "u1", "u2"); OWN = {"r1": "R", "r2": "R", "u1": "U1", "u2": "U2"}
v = lambda c, kind, p, r, f, k, t="heldout": 100 * D[c][kind][p][f"{r}|{f}|{k}"][t]      # noqa: E731
cell = lambda c, kind, p, r, f: f"{v(c, kind, p, r, f, 'linear'):.1f}/{v(c, kind, p, r, f, 'mlp'):.1f} [{v(c, kind, p, r, f, 'linear', 'test'):.1f}/{v(c, kind, p, r, f, 'mlp', 'test'):.1f}]"      # noqa: E731
unw = lambda r: FAC[r] if r[0] == "r" else "R"; L = [f"# STEER_EXP50_HEADS tables: seed {a.seed}, linear / MLP accuracy, held-out 3,000 [test 200]", "", "Chance: shape 6.7, deformation 10, texture 10. Both have continuous conditioning and removal. A = original gradient routing, B = heads trained with equal weights over their active preferences and the centroid. A strongest reading includes the head in PCA coordinates.", ""]      # noqa: E731


def table(title, head, rows):
    L.extend([f"## {title}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows] + [""])


def highest(c, p, r):
    """largest reading of the unwanted factor, per probe: whole head, main and tiny directions, as saved and in PCA coordinates"""
    return strongest([D[c], PC[c]["before"]], p, r)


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
    keys = sorted({k for e in st for k in e if k.split("/")[0] in ("penalty", "coefficient", "removal_over_acquisition_head", "removal_over_acquisition_encoder", "conflict_base", "conflict_adapters")}); table(f"{c}: gradients and penalties, median over the last 20 % of training", ["quantity", "value"], [[k, f"{md(k):+.3f}"] for k in keys])
    pe = [e for e in log[c] if e["kind"] == "preference" and e["step"] >= 0.8 * cfg[c]["updates"]]; pn = list(dict.fromkeys(e["preference"] for e in pe)); mp = lambda h, q, k: (lambda x: f"{np.median(x):.3g}" if x else "-")([e[k] for e in pe if e["head"] == h and e["preference"] == q and k in e])      # noqa: E731
    table(f"{c}: strength of the removal at each active preference, median over the last 20 % of training: head removal / acquisition; encoder removal / acquisition; removal gradient applied to the head", ["grid preference"] + list(HE), [[q] + ["; ".join(mp(h, q, k) for k in ("head_ratio", "encoder_ratio", "head_removal_applied")) for h in HE] for q in pn])
    table(f"{c}: adaptive PCA", ["head", "components for 99.5 %", "preference", "strongest unwanted, before", "after", "wanted, before", "after"], [[r, PC[c]["cfg"][r]["k"], p] + [z for b_ in ("strongest", "wanted") for w in ("before", "after") for z in [("{linear:.1f}/{mlp:.1f}".format(**strongest([PC[c][w]], p, r)) if b_ == "strongest" else "/".join(f"{100 * PC[c][w]['refit'][p][f'{r}|{OWN[r]}|{k}']['heldout']:.1f}" for k in ("linear", "mlp")))]] for r in HE for p in ("C", OWN[r])])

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
        if "A" in D and c == "B":
            ra = {p: highest("A", p, r) for p in w}; h[r] |= dict(reduced=all(w[p]["mlp"] <= ra[p]["mlp"] - 10 and w[p]["linear"] <= ra[p]["linear"] + 3 for p in w), wanted_minus_A={p: {k: v("B", "refit", p, r, OWN[r], k) - v("A", "refit", p, r, OWN[r], k) for k in ("linear", "mlp")} for p in w}); h[r]["preserved"] = all(x >= -3 for q in h[r]["wanted_minus_A"].values() for x in q.values())
    read[c] = dict(steering=s, heads=h)
if len(D) == 2:
    S, H, SA, HA = read["B"]["steering"], read["B"]["heads"], read["A"]["steering"], read["A"]["heads"]; out = {}
    for r, own in OWN.items():                                       # head by head, at the centroid and at the own vertex
        a2 = {p: strongest([PC["B"]["after"]], p, r) for p in ("C", own)}
        for p in ("C", own):
            x, y = H[r]["highest"][p], HA[r]["highest"][p]; w = H[r]["wanted_minus_A"][p]; out[f"{r} at {p}"] = dict(clean="near chance" if max(x.values()) <= 20 else "reduced against A" if x["mlp"] <= y["mlp"] - 10 and x["linear"] <= y["linear"] + 3 else "no", clean_after_PCA=max(a2[p].values()) <= 20, wanted_kept=min(w.values()) >= -3)
    keep = {}
    for r, f in (("h1", "U1"), ("h2", "U2")):
        x, y = S[f"{r}|{f}|refit"], SA[f"{r}|{f}|refit"]; g_ = lambda q: q["own_vertex_minus_centroid"]["linear"]["heldout"]; keep[NAME[f]] = dict(gain_A=g_(y), gain_B=g_(x), span_A=y["span"]["linear"], span_B=x["span"]["linear"], maintained=bool(g_(x) >= g_(y) - 3 and x["span"]["linear"] >= .8 * y["span"]["linear"]), steers_A=y["steers"], steers_B=x["steers"])      # noqa: E731
    main_ = {r: out[f"{r} at C"]["clean"] != "no" and out[f"{r} at C"]["wanted_kept"] for r in HE}; ok = all(q["clean"] != "no" and q["wanted_kept"] for q in out.values()); st_ = all(q["maintained"] for q in keep.values())
    read["verdict"] = dict(heads=out, main_question_selective_at_the_centroid=main_, encoder_steering=keep, all_heads_selective=bool(ok), encoder_steering_maintained=bool(st_), success=bool(ok and st_))
rows = [[c, f"{NAME[f]} {r}", kind] + [f"{q['own_vertex_minus_centroid'][k]['heldout']:+.1f} [{q['own_vertex_minus_centroid'][k]['test']:+.1f}]" for k in ("linear", "mlp")] + [f"{q['span']['linear']:.1f}/{q['span']['mlp']:.1f}", f"{q['order']:+.2f}", q.get("steers", "")] for c in D for (r, f, kind), q in ((k.split("|"), q) for k, q in read[c]["steering"].items())]
table("Steering of the encoder: own vertex minus centroid", ["run", "factor", "probe", "linear", "MLP", "span over preferences", "rank correlation with its preference", "steers"], rows)
L += ["## Reading", "", "```", json.dumps({k: read[k] for k in read if k not in D}, indent=1), "```", ""]; L += [f"{c} heads: " + json.dumps(read[c]["heads"]) for c in D]
open(os.path.join(a.dir, f"STEER_EXP50_HEADS_tables{a.tag}.md"), "w").write("\n".join(L) + "\n"); json.dump(read, open(os.path.join(a.dir, f"STEER_EXP50_HEADS_reading{a.tag}.json"), "w"), indent=1); print("\n".join(L[-60:]))

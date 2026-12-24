"""steer_exp50_lr: tables and prespecified reading (protocol STEER_EXP50_LR).    python3 steer_v2/steer_exp50_lr/analyze50f.py [--epoch 30]"""
import argparse
import glob
import json
import os

import numpy as np

J = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "icml_outputs", "jeanzay"); ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=os.path.join(J, "steer_exp50_lr")); ap.add_argument("--ck", default=os.path.join(J, "checkpoints")); ap.add_argument("--epoch", type=int, default=30); a = ap.parse_args()
CF = ("A10", "N10", "A1", "N1", "P"); TXT = {"A10": "routing, LR x10", "N10": "no routing, LR x10", "A1": "routing, LR x1", "N1": "no routing, LR x1", "P": "plain encoder"}; KD = ("linear", "mlp"); NAME = {"R": "shape", "U1": "deformation", "U2": "texture"}; REP = {"h1": "U1", "h2": "U2", "r1": "U1", "r2": "U2", "u1": "U1", "u2": "U2"}
M, LOG = {}, {}
for f in glob.glob(os.path.join(a.dir, "measure", "steer_exp50_lr_*_s*_ep*.json")):
    d = json.load(open(f)); M[d["configuration"], d["seed"], d["epoch"]] = d
for c, s in {(c, s) for c, s, _ in M}:
    p = os.path.join(a.ck, f"steer_exp50_lr_{c}_s{s}", "train_log.json"); LOG[c, s] = json.load(open(p)) if os.path.exists(p) else []
assert M, "no measurement found"
SE = sorted({s for _, s, _ in M}); EPS = sorted({e for *_, e in M}); L = [f"# STEER_EXP50_LR: routing x adapter learning rate, seeds {', '.join(map(str, SE))}", "", "Logistic / MLP accuracy, held-out 3,000 [test 200]. Chance: shape 6.7, deformation 10, texture 10. " + "; ".join(f"{k} = {v}" for k, v in TXT.items()) + ". The plain encoder has no preference: its value at C is used at every point.", ""]


def table(t, h, rows):
    L.extend([f"## {t}", "", "| " + " | ".join(h) + " |", "|" + "---|" * len(h)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows] + [""])


def pr(c, s, e, p, r, f, k, t="heldout"):
    return M[c, s, e]["probes"].get(f"{'C' if c == 'P' else p}|{r}|{f}|{k}", {}).get(t, float("nan"))


num = lambda x: f"{x:.2g}" if abs(x) >= 1e4 or 0 < abs(x) < .01 else f"{x:.2f}"      # noqa: E731
cell = lambda c, s, e, p, r, f: "/".join(f"{pr(c, s, e, p, r, f, k):.1f}" for k in KD) + " [" + "/".join(f"{pr(c, s, e, p, r, f, k, 'test'):.1f}" for k in KD) + "]"      # noqa: E731
have = lambda s, e: [c for c in CF if (c, s, e) in M]; out = {}      # noqa: E731
for s in SE:
    e = a.epoch
    if not have(s, e):
        continue
    for ti, reps in (("encoders", ("h1", "h2")), ("heads", ("r1", "r2", "u1", "u2"))):
        table(f"Seed {s}, epoch {e}: {ti}, wanted and unwanted information", ["model", "preference"] + [f"{NAME[f]} {r}" for r in reps for f in ("R", REP[r])], [[c, p] + [cell(c, s, e, p, r, f) for r in reps for f in ("R", REP[r])] for c in have(s, e) for p in (("C",) if c == "P" else ("C", "R", "U1", "U2"))])
    table(f"Seed {s}: texture in h2 and deformation in h1 over training", ["model", "quantity"] + [f"epoch {x}" for x in EPS], [[c, f"{NAME[f]} {r} at {p}"] + ["/".join(f"{pr(c, s, x, p, r, f, k):.0f}" for k in KD) if (c, s, x) in M else "-" for x in EPS] for c in have(s, e) for r, f in (("h2", "U2"), ("h1", "U1")) for p in (("C",) if c == "P" else ("C", f))])
    ls = lambda c, x, p, q: M[c, s, x]["losses"]["C" if c == "P" else p][q]      # noqa: E731
    table(f"Seed {s}: standard losses on the fixed pairs (shape-only level: L_R {ls(have(s, e)[0], e, 'C', 'floor/L_R'):.2f}, L_U {ls(have(s, e)[0], e, 'C', 'floor/L_U2'):.2f})", ["model", "loss"] + [f"epoch {x}" for x in EPS], [[c, f"{q} at {p}"] + [f"{ls(c, x, p, q):.2f}" if (c, s, x) in M else "-" for x in EPS] for c in have(s, e) for q, p in (("L_R", "C"), ("L_R", "R"), ("L_U1", "C"), ("L_U1", "U1"), ("L_U2", "C"), ("L_U2", "U2")) if c != "P" or p == "C"])
    q_ = ["similarity/R_positive", "similarity/R_negative_same_shape", "similarity/R_negative_other_shape"] + [f"similarity/U{k}_{z}" for k in (1, 2) for z in ("positive", "negative_same_shape", "negative_other_shape")] + ["same_shape_choice/U1", "same_shape_choice/U2", "same_shape_choice_chance/U2"]
    table(f"Seed {s}, epoch {e}, centroid: similarities, and how often the positive beats all negatives of the same shape", ["quantity"] + have(s, e), [[q] + [f"{M[c, s, e]['losses']['C'][q]:.3f}" for c in have(s, e)] for q in q_])
    LY = [ly for ly in M[have(s, e)[0], s, e]["scale"]["C/M2"]]; sc = lambda c, x, p, k, ly, q: M[c, s, x]["scale"][f"{'C' if c == 'P' else p}/M{k}"][ly].get(q, float("nan"))      # noqa: E731
    table(f"Seed {s}: size of the encoder output before normalisation (median)", ["model", "encoder", "preference"] + [f"epoch {x}" for x in EPS], [[c, f"h{k}", p] + [num(sc(c, x, p, k, "final", "activation_norm")) if (c, s, x) in M else "-" for x in EPS] for c in have(s, e) for k in (1, 2) for p in (("C",) if c == "P" else ("C", "R", f"U{k}"))])
    table(f"Seed {s}, epoch {e}: layer by layer at the centroid (activation norm; maximum; adapter / base weight; combined weight norm)", ["model", "encoder"] + LY, [[c, f"h{k}"] + ["; ".join(num(sc(c, e, "C", k, ly, q)) for q in ("activation_norm", "activation_max", "adapter_over_base", "combined_weight")) for ly in LY] for c in have(s, e) for k in (1, 2)])
    first = {}
    if ("P", s, e) in M:                                             # first abnormal growth: more than 10 times the plain encoder, same layer and epoch
        for c in have(s, e):
            if c != "P":
                hit = [(x, LY.index(ly), ly, p, f"h{k}", sc(c, x, p, k, ly, "activation_norm") / sc("P", x, "C", k, ly, "activation_norm")) for x in EPS if (c, s, x) in M and ("P", s, x) in M and x <= e for ly in LY for p in ("C", "R", "U1", "U2") for k in (1, 2)]; hit = sorted(h for h in hit if h[-1] > 10); first[c] = [dict(epoch=h[0], layer=h[2], preference=h[3], encoder=h[4], times_plain=h[5]) for h in hit if h[:2] == hit[0][:2]] if hit else "none"
        table(f"Seed {s}: first layer and epoch with an activation more than 10 times that of the plain encoder", ["model", "where"], [[c, h if h == "none" else "; ".join(f"epoch {z['epoch']}, {z['layer']} of {z['encoder']} at {z['preference']} (x{z['times_plain']:.0f})" for z in h[:4])] for c, h in first.items()])
    geo = lambda c, r, q: num(M[c, s, e]["geometry"][f"C/{r}"][q]); table(f"Seed {s}, epoch {e}, centroid: effective rank; mean pairwise cosine; share of variance explained by shape", ["model"] + list(REP), [[c] + ["; ".join(geo(c, r, q) for q in ("effective_rank", "mean_pairwise_cosine", "variance_share_R")) for r in REP] for c in have(s, e)])      # noqa: E731
    fams = [f"M{k}/{f}/{q}" for k in (1, 2) for f in ("base", "R", "U") for q in ("L_R", f"L_U{k}", "cosine_LR_LU")]; gr = lambda c, q: (lambda z: "-" if z is None else f"{z:+.2f}" if isinstance(z, float) else f"{num(z['received'])}; {z['kept_after_summing']:.2f}; {z['lowest_cosine_between_preferences']:+.2f}")(M[c, s, e]["gradients"].get(q)); table(f"Seed {s}, epoch {e}: gradients over the preferences (received norm; share kept after summing; lowest cosine between preferences), and cosine of L_R with L_U", ["gradient"] + have(s, e), [[q] + [gr(c, q) for c in have(s, e)] for q in fams])      # noqa: E731
    st = {c: [x for x in LOG[c, s] if x["kind"] == "step"] for c in have(s, e)}; win = ((0, 20), (20, 180), (180, 360), (360, 541)); md = lambda c, k, w: (lambda z: num(float(np.median(z))) if z else "-")([x[k] for x in st[c] if k in x and w[0] <= x["step"] < w[1]])      # noqa: E731
    keys = [f"{q}/M{k}/{ly}/{f}" for k in (1, 2) for ly in ("conv0", "conv10", "final") for f in ("base", "R", "U") for q in ("grad", "update", "relative_update")] + [f"relative_change_effective_weight/M{k}/{ly}" for k in (1, 2) for ly in LY] + [f"{q}/{h}/head/base" for h in ("r1", "r2", "u1", "u2") for q in ("grad", "relative_update")]
    table(f"Seed {s}: real AdamW updates, median per window of updates {win} (no gradient clipping in any run)", ["quantity"] + have(s, e), [[k] + [" ; ".join(md(c, k, w) for w in win) for c in have(s, e)] for k in keys])
    table(f"Seed {s}: change of each fixed loss caused by one real update (sum of the logged ones up to epoch 30; negative = progress)", ["loss"] + have(s, e), [[f"{q} at {p}"] + [f"{sum(x[f'one_update_change/{q}/{p}'] for x in st[c] if f'one_update_change/{q}/{p}' in x and x['step'] < 540):+.3f}" if any(f"one_update_change/{q}/{p}" in x for x in st[c]) else "-" for c in have(s, e)] for q in ("L_R", "L_U1", "L_U2") for p in ("C", "R", "U1", "U2")])

    def leaves(c, p):                                                # first of two consecutive measurements (every 50 updates) at least 0.5 below the shape-only level
        p = "C" if c == "P" else p; z = [(x["step"], x[f"fixed/L_U2/{p}"] < x[f"fixed/floor/L_U2/{p}"] - .5) for x in st[c] if f"fixed/L_U2/{p}" in x]; return next((round(z[i][0] / 18, 1) for i in range(len(z) - 1) if z[i][1] and z[i + 1][1]), None)
    R = dict(first_growth=first, leaves_shape_only_level_epoch={c: {p: leaves(c, p) for p in ("C", "U2")} for c in have(s, e)}); old = os.path.join(a.ck, "steer_exp50_A_s42", "train_log.json")
    if s == 42 and "A10" in st and st["A10"] and os.path.exists(old):
        O = {x["step"]: x for x in json.load(open(old)) if "loss_weighted/L_U2" in x}; R["A10_against_old_A_largest_relative_loss_difference_before_removal"] = max(abs(x[k] / O[x["step"]][k] - 1) for x in st["A10"] if x["step"] in O and x["step"] < 740 for k in ("loss_weighted/L_R", "loss_weighted/L_U1", "loss_weighted/L_U2"))
    if all(c in have(s, e) for c in CF[:4]):
        F = {}
        for r, f in (("h2", "U2"), ("h1", "U1"), ("u2", "U2"), ("u1", "U1"), ("r1", "R"), ("r2", "R"), ("u1", "R"), ("u2", "R")):
            for p in dict.fromkeys(("C", f if f != "R" else "R" if r[0] == "r" else REP[r])):
                for k in KD:
                    g = {c: pr(c, s, e, p, r, f, k) for c in CF[:4]}; F[f"{NAME[f]} {r} at {p}, {k}"] = dict(no_routing=((g["N10"] - g["A10"]) + (g["N1"] - g["A1"])) / 2, lower_lr=((g["A1"] - g["A10"]) + (g["N1"] - g["N10"])) / 2, interaction=(g["N1"] - g["A1"]) - (g["N10"] - g["A10"]), simple=dict(no_routing=[g["N10"] - g["A10"], g["N1"] - g["A1"]], lower_lr=[g["A1"] - g["A10"], g["N1"] - g["N10"]]))
        R["effects"] = F; tx = [z for k, z in F.items() if k.startswith("texture h2")]; R["indication"] = {q: all(z[q] >= 10 and min(z["simple"][q]) >= 0 for z in tx) for q in ("no_routing", "lower_lr")}; R["interaction_in_texture"] = all(abs(z["interaction"]) >= 10 for z in tx) and len({z["interaction"] > 0 for z in tx}) == 1
        table(f"Seed {s}, epoch {e}: factorial effects, held-out points", ["quantity", "removing routing", "LR x10 to x1", "interaction", "removing routing at LR x10, x1", "lower LR with, without routing"], [[k] + [f"{z[q]:+.1f}" for q in ("no_routing", "lower_lr", "interaction")] + [", ".join(f"{x:+.1f}" for x in z["simple"][q]) for q in ("no_routing", "lower_lr")] for k, z in F.items()])
    if "P" in have(s, e):
        if e == 30:
            R["plain_reproduces_Exp48F_epoch_30"] = dict(texture_h2=[pr("P", s, e, "C", "h2", "U2", k) for k in KD], Exp48F_seed42=[52.0, 49.9], within_5_points=all(abs(pr("P", s, e, "C", "h2", "U2", k) - z) <= 5 for k, z in zip(KD, (52.0, 49.9))))
        R["growth_prevented"] = {c: all(sc(c, e, p, k, "final", "activation_norm") <= 10 * sc("P", e, "C", k, "final", "activation_norm") for p in ("C", "R", "U1", "U2") for k in (1, 2)) for c in have(s, e) if c != "P"}
    if "A10" in have(s, e):
        d = lambda c, p, r, f: min(pr(c, s, e, p, r, f, k) - pr("A10", s, e, p, r, f, k) for k in KD); R["continue_to_200"] = {c: dict(texture=min(d(c, "C", "h2", "U2"), d(c, "U2", "h2", "U2")) >= 10, deformation_kept=min(d(c, "C", "h1", "U1"), d(c, "U1", "h1", "U1")) >= -5, shape_kept=min(d(c, "C", r, "R") for r in ("r1", "r2")) >= -3, finite=M[c, s, e]["finite"]) for c in have(s, e) if c not in ("A10", "P")}; [z.update(recommended=all(z.values())) for z in R["continue_to_200"].values()]      # noqa: E702
    R["conditioning"] = {c: {f"{NAME[f]} {r}: own vertex minus C, minus R vertex": [[round(pr(c, s, e, f, r, f, k) - pr(c, s, e, p, r, f, k), 1) for k in KD] for p in ("C", "R")] for r, f in (("h1", "U1"), ("h2", "U2"))} for c in have(s, e) if c != "P"}; out[s] = R
full = [s for s in out if "effects" in out[s]]
if len(full) > 1:
    K = list(out[full[0]]["effects"]); W = {k: {q: [out[s]["effects"][k][q] for s in full] for q in ("no_routing", "lower_lr", "interaction")} for k in K}; tx = [k for k in K if k.startswith("texture h2")]
    table(f"Epoch {a.epoch}: factorial effects over seeds {full}, mean (each seed)", ["quantity", "removing routing", "LR x10 to x1", "interaction"], [[k] + [f"{np.mean(W[k][q]):+.1f} ({', '.join(f'{x:+.1f}' for x in W[k][q])})" for q in ("no_routing", "lower_lr", "interaction")] for k in K]); out["all seeds"] = {q: dict(established=len(full) >= 3 and all(np.mean(W[k][q]) >= 10 and min(W[k][q]) > 0 for k in tx)) for q in ("no_routing", "lower_lr")}
L += ["## Reading", "", "```", json.dumps(out, indent=1), "```"]; b = os.path.join(a.dir, f"STEER_EXP50_LR_%s_ep{a.epoch:03d}"); open(b % "tables" + ".md", "w").write("\n".join(L) + "\n"); json.dump(out, open(b % "reading" + ".json", "w"), indent=1); print(json.dumps({s: {k: v for k, v in q.items() if k != "effects"} for s, q in out.items()}, indent=1))

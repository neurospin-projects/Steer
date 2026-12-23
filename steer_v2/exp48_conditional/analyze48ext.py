"""Exp48 extension: E - D (head capacity 64 -> 128) and F - E (U1 mining). Rules: EXP48EXT_protocol_*.md.   python3 steer_v2/exp48_conditional/analyze48ext.py [--dir <eval dir>]"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); JZ = os.path.join(P, "icml_outputs", "jeanzay")
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=os.path.join(JZ, "exp48_conditional", "eval")); a = ap.parse_args()
CFG = {"B": "orig_cond", "C": "red_std", "D": "red_cond", "E0": "red128_stageA", "E": "red128_cond", "F": "red128_condmine"}; DIM = {"B": (512, 256), "C": (256, 64), "D": (256, 64)}
FAC = {"h1": "U1", "r1": "U1", "u1": "U1", "h2": "U2", "r2": "U2", "u2": "U2"}; NAME = {"R": "shape", "U1": "deformation", "U2": "texture"}; K = ("linear", "mlp"); DELTA = 3.0
E = {k: json.load(open(f))["points"]["C"]["0"] for k, n in CFG.items() for f in [os.path.join(a.dir, f"exp48_{n}_s42.json")] if os.path.exists(f)}
g = lambda c, r, f, k, t="heldout": 100 * E[c]["probes"][f"{r}|{f}|{k}"][t]      # noqa: E731
cs = list(E); COL = [(r, f) for r in FAC for f in ("R", FAC[r])]; head = lambda r, f: f"{NAME[f]} <- {r}"      # noqa: E731
L = ["# EXP48 extension tables: 128-d heads (E) and U1 mining (F), encoder 256, seed 42", "", "Held-out 3,000 [test 200], %. Linear probe = primary; MLP = secondary diagnostic. Chance: shape 6.7, deformation and texture 10.",
     "B = 512/256 conditional, C = 256/64 SimCLR, D = 256/64 conditional (all from Exp48); E0 = stage A of E and F; E = 256/128 conditional; F = E + mined U1 positives."]
for k, t in zip(K, ("Linear probe (primary)", "MLP probe (secondary)")):
    L += ["", f"## {t}", "", "| probe | " + " | ".join(cs) + " |", "|---" * (1 + len(cs)) + "|"] + [f"| {head(r, f)} | " + " | ".join(f"{g(c, r, f, k):.1f} [{g(c, r, f, k, 'test'):.1f}]" for c in cs) + " |" for r, f in COL]
L += ["", "## Wanted information lost between encoder and unique head (head - encoder, points, linear / MLP)", "", "| pair | " + " | ".join(cs) + " |", "|---" * (1 + len(cs)) + "|"]
for u, h, f in (("u1", "h1", "U1"), ("u2", "h2", "U2")):
    L.append(f"| {NAME[f]}: {h} -> {u} | " + " | ".join(" / ".join(f"{g(c, u, f, k) - g(c, h, f, k):+.1f}" for k in K) + " [" + " / ".join(f"{g(c, u, f, k, 'test') - g(c, h, f, k, 'test'):+.1f}" for k in K) + "]" for c in cs) + " |")
L += ["", "## Geometry, retrieval, dependence (monitoring)", "", "| quantity | " + " | ".join(cs) + " |", "|---" * (1 + len(cs)) + "|"]
for r in FAC:
    L.append(f"| {r} effective rank (/ dim), mean cos | " + " | ".join(f"{E[c]['geometry'][r]['erank']:.0f} ({E[c]['geometry'][r]['erank'] / DIM.get(c, (256, 128))[r[0] != 'h']:.2f}), {E[c]['geometry'][r]['mean_cos']:.2f}" for c in cs) + " |")
for q in ("R1", "R10", "shapeP1"):
    L.append(f"| retrieval r1 -> r2 {q} | " + " | ".join(f"{100 * E[c]['retrieval']['1to2'][q]:.1f}" for c in cs) + " |")
for q in E[cs[0]]["dependence"]:
    L.append(f"| {q}: fresh-critic AUC, CKA | " + " | ".join(f"{E[c]['dependence'][q]['auc']:.3f}, {E[c]['dependence'][q]['cka']:.2f}" for c in cs) + " |")
R = {}
L += ["", "## Contrasts (points, linear / MLP, held-out [test])", "", "One seed: * = linear and MLP agree in sign and both reach 3 points on held-out.", "", "| probe | E - D (head 64 -> 128) | F - E (U1 mining) |", "|---|---|---|"]
for r, f in COL:
    row = []
    for x, y in (("E", "D"), ("F", "E")):
        if x not in E or y not in E:
            row.append("-"); continue
        v = {t: [g(x, r, f, k, t) - g(y, r, f, k, t) for k in K] for t in ("heldout", "test")}; h = v["heldout"]; star = min(map(abs, h)) >= DELTA and h[0] * h[1] > 0
        R[f"{x}-{y}|{r}|{f}"] = dict(**v, effect=bool(star)); row.append(f"{h[0]:+.1f} / {h[1]:+.1f}{'*' if star else ''} [{v['test'][0]:+.1f} / {v['test'][1]:+.1f}]")
    L.append(f"| {head(r, f)} | " + " | ".join(row) + " |")
ref = defaultdict(list)                                            # same source as analyze48
for f in glob.glob(os.path.join(JZ, "exp40_41", "20261221", "eval", "exp27_cond_d9600unifullexcl_s4?__final.json")) + glob.glob(os.path.join(JZ, "exp43_disentangle", "**", "*__final.json"), recursive=True):
    m = re.match(r"(exp27_cond_d9600unifullexcl|exp29_off_unifull_C|exp29_cond_v1steer_mined)_s(\d+)__final", os.path.basename(f)); c = "(0.333,0.333,0.333)"
    if m and "mon42" not in f:
        d = json.load(open(f))
        if "acc" in d.get("points", {}).get(c, {}):
            ref[m[1]].append((d["points"][c]["acc"], d["mlp"].get(c, {})))
L += ["", "## Reference models at the centroid (linear held-out [test], MLP held-out; mean over seeds)", "", "| probe | " + " | ".join(f"{n} ({len(v)})" for n, v in sorted(ref.items())) + " |", "|---" * (1 + len(ref)) + "|"]
for r, f in COL:
    L.append(f"| {head(r, f)} | " + " | ".join(f"{100 * np.mean([x[0][f'{r}|{f}']['heldout'] for x in v]):.1f} [{100 * np.mean([x[0][f'{r}|{f}']['test'] for x in v]):.1f}]" + (f", MLP {100 * np.mean([x[1][f'{r}|{f}'] for x in v]):.1f}" if f"{r}|{f}" in v[0][1] else "") for _, v in sorted(ref.items())) + " |")
if {"C", "D"} <= set(E) and ref:
    best = {f: max(100 * np.mean([x[0][f"{r}|{f}"]["heldout"] for x in v]) for v in ref.values()) for r, f in (("u1", "U1"), ("u2", "U2"))}
    cap = {u: (g("C", u, "R", "linear") + g("D", u, "R", "linear")) / 2 for u in ("u1", "u2")}
    L += ["", "## Prespecified reading", "", f"Leakage cap (half of the linear reduction C -> D kept): shape <- u1 <= {cap['u1']:.1f}, shape <- u2 <= {cap['u2']:.1f}. Strongest existing unique heads (linear): deformation {best['U1']:.1f}, texture {best['U2']:.1f}.", "",
          "| configuration | deformation recovered over its reference | texture recovered over D | leakage reduction kept (u1 / u2) | shape kept in r1, r2 (>= 90) | no collapse | ready for the CLUB test (within 3 of the strongest) |", "|---|---|---|---|---|---|---|"]
    for c, y in (("E", "D"), ("F", "E")):
        if c in E and y in E:
            v = dict(deformation=R[f"{c}-{y}|u1|U1"]["effect"] and R[f"{c}-{y}|u1|U1"]["heldout"][0] > 0, texture=all(g(c, "u2", "U2", k) - g("D", "u2", "U2", k) >= DELTA for k in K), leak_u1=g(c, "u1", "R", "linear") <= cap["u1"], leak_u2=g(c, "u2", "R", "linear") <= cap["u2"],
                     shape=min(g(c, r, "R", k) for r in ("r1", "r2") for k in K) >= 90, no_collapse=all(E[c]["geometry"][r]["erank"] >= 5 and E[c]["geometry"][r]["mean_cos"] < .9 for r in FAC),
                     ready=all(g(c, r, f, "linear") >= best[f] - 3 for r, f in (("u1", "U1"), ("u2", "U2"))))
            R[f"reading_{c}"] = v = {k: bool(x) for k, x in v.items()}; y_ = {k: "yes" if x else "no" for k, x in v.items()}
            L.append(f"| {c} (vs {y}) | {y_['deformation']} | {y_['texture']} | {y_['leak_u1']} / {y_['leak_u2']} | {y_['shape']} | {y_['no_collapse']} | {y_['ready']} |")
out = os.path.dirname(os.path.abspath(a.dir)); open(os.path.join(out, "EXP48EXT_tables.md"), "w").write("\n".join(L) + "\n"); json.dump(R, open(os.path.join(out, "EXP48EXT_contrasts.json"), "w"), indent=1); print("\n".join(L))

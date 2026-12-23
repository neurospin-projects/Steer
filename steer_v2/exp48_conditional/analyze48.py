"""Exp48 tables, factorial contrasts and prespecified readings (EXP48_protocol_*.md).   python3 steer_v2/exp48_conditional/analyze48.py [--dir <eval dir>]"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); JZ = os.path.join(P, "icml_outputs", "jeanzay")
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=os.path.join(JZ, "exp48_conditional", "eval")); a = ap.parse_args()
CFG = {"A": "orig_std", "B": "orig_cond", "C": "red_std", "D": "red_cond"}; ST = {"A0": "orig_stageA", "C0": "red_stageA"}
FAC = {"h1": "U1", "r1": "U1", "u1": "U1", "h2": "U2", "r2": "U2", "u2": "U2"}; NAME = {"R": "shape", "U1": "deformation", "U2": "texture"}; K = ("linear", "mlp"); DELTA = 3.0
WANT = {"r1": "R", "r2": "R", "u1": "U1", "u2": "U2"}; UNW = {"r1": "U1", "r2": "U2", "u1": "R", "u2": "R"}
E = {}
for k, n in {**ST, **CFG}.items():
    f = glob.glob(os.path.join(a.dir, f"exp48*_{n}_s42.json"))
    if f:
        E[k] = json.load(open(f[0]))["points"]["C"]["0"]
g = lambda c, r, f, k, t="heldout": 100 * E[c]["probes"][f"{r}|{f}|{k}"][t]      # noqa: E731
L = ["# EXP48 tables: shared-conditioned SimCLR x joint dimensional reduction (seed 42)", "", "Refitted probes on clean representations, held-out 3000 [test 200], %. Chance: shape 6.7, deformation and texture 10.",
     "A0 / C0 = stage A checkpoints (epoch 30). A = original + SimCLR, B = original + conditional, C = reduced + SimCLR, D = reduced + conditional.", "", "## Accessibility", ""]
cs = [c for c in ("A0", "A", "B", "C0", "C", "D") if c in E]; L += ["| rep | factor | role | probe | " + " | ".join(cs) + " |", "|---" * (4 + len(cs)) + "|"]
for r in FAC:
    for f in ("R", FAC[r]):
        role = "-" if r[0] == "h" else "wanted" if WANT[r] == f else "unwanted"
        for k in K:
            L.append(f"| {r} | {NAME[f]} | {role} | {k} | " + " | ".join(f"{g(c, r, f, k):.1f} [{g(c, r, f, k, 'test'):.1f}]" for c in cs) + " |")
L += ["", "## Geometry, retrieval, dependence (monitoring only)", "", "| quantity | " + " | ".join(cs) + " |", "|---" * (1 + len(cs)) + "|"]
dim = lambda c, r: (512 if r[0] == "h" else 256) if c[0] in "AB" else (256 if r[0] == "h" else 64)      # noqa: E731
for r in FAC:
    L.append(f"| {r} effective rank (/ dim), mean cos | " + " | ".join(f"{E[c]['geometry'][r]['erank']:.0f} ({E[c]['geometry'][r]['erank'] / dim(c, r):.2f}), {E[c]['geometry'][r]['mean_cos']:.2f}" for c in cs) + " |")
for q in ("R1", "R10", "shapeP1"):
    L.append(f"| retrieval r1 -> r2 {q} | " + " | ".join(f"{100 * E[c]['retrieval']['1to2'][q]:.1f}" for c in cs) + " |")
for q in next(iter(E.values()))["dependence"] if E else ():
    L.append(f"| {q}: critic AUC, CKA, HSIC / null | " + " | ".join(f"{E[c]['dependence'][q]['auc']:.3f}, {E[c]['dependence'][q]['cka']:.2f}, {E[c]['dependence'][q]['hsic_ratio']:.1f}" for c in cs) + " |")
R = {}
if all(c in E for c in "ABCD"):
    CON = {"B - A (conditional, original)": {"B": 1, "A": -1}, "C - A (reduction)": {"C": 1, "A": -1}, "D - C (conditional, reduced)": {"D": 1, "C": -1}, "D - B (reduction under conditional)": {"D": 1, "B": -1},
           "(D - C) - (B - A) interaction": {"D": 1, "C": -1, "B": -1, "A": 1}}
    L += ["", "## Factorial contrasts (points, linear / MLP, held-out [test])", "", "One seed: a contrast is read as an effect only when linear and MLP agree in sign and both reach 3 points on held-out (marked *).", "",
          "| contrast | " + " | ".join(f"{r}: {NAME[f]}{' (wanted)' if WANT.get(r) == f else ''}" for r in FAC for f in ("R", FAC[r])) + " |", "|---" * 13 + "|"]
    for n, w in CON.items():
        row = []
        for r in FAC:
            for f in ("R", FAC[r]):
                v = {t: [sum(s * g(c, r, f, k, t) for c, s in w.items()) for k in K] for t in ("heldout", "test")}; h = v["heldout"]; star = min(abs(x) for x in h) >= DELTA and h[0] * h[1] > 0
                R[f"{n}|{r}|{f}"] = dict(heldout=h, test=v["test"], effect=bool(star)); row.append(f"{h[0]:+.1f} / {h[1]:+.1f}{'*' if star else ''} [{v['test'][0]:+.1f} / {v['test'][1]:+.1f}]")
        L.append(f"| {n} | " + " | ".join(row) + " |")
ref = defaultdict(list)                                            # existing models at the centroid (evalfast: linear probe identical, MLP for h and u with internal early stopping)
for f in glob.glob(os.path.join(JZ, "exp40_41", "20261221", "eval", "exp27_cond_d9600unifullexcl_s4?__final.json")) + glob.glob(os.path.join(JZ, "exp43_disentangle", "**", "*__final.json"), recursive=True):
    m = re.match(r"(exp27_cond_d9600unifullexcl|exp29_off_unifull_C|exp29_cond_v1steer_mined|exp43\w*?)_s(\d+)__final", os.path.basename(f))
    if m and "mon42" not in f:
        d = json.load(open(f)); c = "(0.333,0.333,0.333)"
        if c in d.get("points", {}) and "acc" in d["points"][c]:
            ref[m[1]].append((d["points"][c]["acc"], d["mlp"].get(c, {})))
if ref:
    L += ["", "## Existing models at the centroid (held-out, linear [test]; MLP in brackets where available; mean over seeds)", "", "| model (seeds) | " + " | ".join(f"{r}: {NAME[f]}" for r in FAC for f in ("R", FAC[r])) + " |", "|---" * 13 + "|"]
    for n, v in sorted(ref.items()):
        L.append(f"| {n} ({len(v)}) | " + " | ".join(f"{100 * np.mean([x[0][f'{r}|{f}']['heldout'] for x in v]):.1f} [{100 * np.mean([x[0][f'{r}|{f}']['test'] for x in v]):.1f}]" + (f" (MLP {100 * np.mean([x[1][f'{r}|{f}'] for x in v]):.1f})" if f"{r}|{f}" in v[0][1] else "")
                                                     for r in FAC for f in ("R", FAC[r])) + " |")
    best = {f: max(100 * np.mean([x[0][f"{r}|{f}"]["heldout"] for x in v]) for v in ref.values()) for r, f in (("u1", "U1"), ("u2", "U2"))}
    L += ["", "## Prespecified reading per configuration", "", f"Strongest existing unique head (linear): deformation {best['U1']:.1f}, texture {best['U2']:.1f}.", "", "| configuration | shape kept (r1, r2 >= 90) | matches strongest deformation (within 3) | matches strongest texture (within 3) | no collapse | promising |", "|---|---|---|---|---|---|"]
    for c in [x for x in "ABCD" if x in E]:
        sh = min(g(c, r, "R", k) for r in ("r1", "r2") for k in K) >= 90; u = [g(c, r, f, "linear") >= best[f] - 3 for r, f in (("u1", "U1"), ("u2", "U2"))]; nc = all(E[c]["geometry"][r]["erank"] >= 5 and E[c]["geometry"][r]["mean_cos"] < .9 for r in FAC)
        R[f"promising_{c}"] = bool(sh and all(u) and nc); L.append(f"| {c} | " + " | ".join("yes" if x else "no" for x in (sh, *u, nc, R[f"promising_{c}"])) + " |")
out = os.path.dirname(os.path.abspath(a.dir)); open(os.path.join(out, "EXP48_tables.md"), "w").write("\n".join(L) + "\n"); json.dump(R, open(os.path.join(out, "EXP48_contrasts.json"), "w"), indent=1); print("\n".join(L))

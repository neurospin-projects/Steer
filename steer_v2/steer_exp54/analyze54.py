"""STEER_EXP54: verdicts (protocol, section 6). Run steer_exp50/analyze50c.py --runs A1 C1 54E 54B --name 54 first.     -> STEER_EXP54_verdict.md / .json"""
import argparse
import glob
import json
import os

import numpy as np

J = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "icml_outputs", "jeanzay"); ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=os.path.join(J, "steer_exp50")); ap.add_argument("--measure", default=os.path.join(J, "steer_exp50_lr", "measure")); a = ap.parse_args(); LM = ("linear", "mlp")
R = json.load(open(os.path.join(a.dir, "STEER_EXP50_54_reading.json"))); RUNS = [c for c in ("A1", "C1", "54E", "54B") if c in R]; rd = lambda d, c: json.load(open(os.path.join(a.dir, d, f"steer_exp50_{c}_s42.json"))); E = {c: rd("eval", c) for c in RUNS}; ED = {c: rd("eval_edges", c) for c in RUNS if os.path.exists(os.path.join(a.dir, "eval_edges", f"steer_exp50_{c}_s42.json"))}      # noqa: E731
FAC = {"h1": "U1", "r1": "U1", "u1": "U1", "h2": "U2", "r2": "U2", "u2": "U2"}; OWN = {"r1": "R", "r2": "R", "u1": "U1", "u2": "U2"}; NAME = {"R": "shape", "U1": "deformation", "U2": "texture"}; PT = ("R", "C", "U1", "U2"); L, V = ["# STEER_EXP54: verdict, seed 42", "", "Held-out 3,000 [test 200], linear/MLP. A1 no removal, C1 heads, 54E encoder, 54B both.", ""], {}
acc = lambda e, p, r, f, k, t="heldout", kind="refit": 100 * e[kind][p][f"{r}|{f}|{k}"][t]; cell = lambda e, p, r, f: "/".join(f"{acc(e, p, r, f, k):.1f}" for k in LM) + " [" + "/".join(f"{acc(e, p, r, f, k, 'test'):.1f}" for k in LM) + "]"      # noqa: E731


def table(t, head, rows):
    L.extend([f"## {t}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows] + [""])


sup = {}
for c in RUNS:
    e, v = E[c], {}
    for h, u in (("h1", "U1"), ("h2", "U2")):
        for p, off, on in (("R", u, "R"), (u, "R", u)):
            d = lambda f, t: {k: acc(e, "C", h, f, k, t) - acc(e, p, h, f, k, t) for k in LM}; s, w = d(off, "heldout"), d(on, "heldout"); alive = "A1" not in E or e["geometry"][p][h]["erank"] >= .5 * E["A1"]["geometry"][p][h]["erank"]      # noqa: E731
            sup[c, h, p] = s, d(off, "test"), w, off, on; v[f"{h} at {p}"] = bool(min(s.values()) >= 10 and min(d(off, "test").values()) > 0 and max(w.values()) <= 3 and alive)
    keep = {f"{NAME[f]} in {h}": "A1" in E and min(acc(e, "C", h, f, k) - acc(E["A1"], "C", h, f, k) for k in LM) >= -3 for h, u in (("h1", "U1"), ("h2", "U2")) for f in ("R", u)}; st = {NAME[f]: R[c]["steering"][f"{h}|{f}|refit"]["steers"] for h, f in (("h1", "U1"), ("h2", "U2"))}
    V[c] = dict(acquisition_steering=st, selective_at=v, centroid_kept_against_A1=keep, SELECTIVE_STEERING=all(v.values()) and all(keep.values()))
    if f"A1_vs_{c}" in R:
        q = R[f"A1_vs_{c}"]; V[c]["heads"] = {h: z["clean"] for h, z in q["heads"].items()}; V[c]["four clean heads"] = all(z["clean"] != "no" for z in q["heads"].values()); V[c]["wanted factors of the heads kept"] = q["all_wanted_kept"]
f2 = lambda d: "/".join(f"{d[k]:+.1f}" for k in LM)      # noqa: E731
table("Selective steering: points lost from the centroid to the vertex (unwanted: high is good; wanted: low is good)", ["encoder, vertex", "quantity"] + RUNS, [[f"{h} at {p}", f"{n} ({NAME[sup[RUNS[0], h, p][j]]})"] + [f2(sup[c, h, p][i]) + (f" [{f2(sup[c, h, p][1])}]" if i == 0 else "") for c in RUNS] for h, u in (("h1", "U1"), ("h2", "U2")) for p in ("R", u) for n, i, j in (("unwanted", 0, 3), ("wanted", 2, 4))])
if len(RUNS) == 4:
    table("Factorial effects on suppression of the unwanted factor (points, linear/MLP)", ["encoder, vertex", "encoder removal, without / with head removal", "head removal, without / with encoder removal", "interaction"], [[f"{h} at {p}"] + [(lambda s: " ; ".join(f2({k: s[x][k] - s[y][k] for k in LM}) for x, y in q))({c: sup[c, h, p][0] for c in RUNS}) for q in ((("54E", "A1"), ("54B", "C1")), (("C1", "A1"), ("54B", "54E")))] + [f2({k: sup["54B", h, p][0][k] - sup["54E", h, p][0][k] - sup["C1", h, p][0][k] + sup["A1", h, p][0][k] for k in LM})] for h, u in (("h1", "U1"), ("h2", "U2")) for p in ("R", u)])
rank = lambda x: np.array([np.sum(np.array(x) < y) + (np.sum(np.array(x) == y) - 1) / 2 for y in x]); rho = lambda x, y: float(np.corrcoef(rank(x), rank(y))[0, 1]) if np.ptp(y) > 0 else 0.0      # noqa: E731
for i, h, u in ((1, "h1", "U1"), (2, "h2", "U2")):
    rows = []
    for c, e in ED.items():
        path = ["R"] + sorted((p for p in e["points"] if p.startswith(f"E{i}_")), key=lambda p: e["points"][p][i]) + [u]; g = [e["points"][p][i] for p in path]
        for kind in ("refit", "fixed_centroid"):
            for f in ("R", u):
                y = {k: [acc(e, p, h, f, k, kind=kind) for p in path] for k in LM}; s = np.diff(y["linear"]); tot = y["linear"][-1] - y["linear"][0]; rows.append([c, NAME[f], kind] + ["/".join(f"{y[k][j]:.0f}" for k in LM) for j in range(len(path))] + [f"{rho(g, y['linear']):+.2f}/{rho(g, y['mlp']):+.2f}", f"{tot:+.1f}", f"{abs(s).max() / abs(tot):.2f}" if abs(tot) >= 5 else "-"])
    if rows:
        table(f"{h} along the edge R to {u} (columns: weight of {u})", ["run", "factor", "probe"] + [f"{x:g}" for x in g] + ["Spearman with the weight", "total change", "largest step / total (1 = switch)"], rows)
for r in ("h1", "h2", "r1", "r2", "u1", "u2"):
    table(f"{r}: every vertex", ["factor", "vertex"] + RUNS, [[NAME[f] + (" (wanted)" if r[0] == "h" or OWN[r] == f else " (unwanted)"), p] + [cell(E[c], p, r, f) for c in RUNS] for f in ("R", FAC[r]) for p in PT])
table("Strongest reading of the unwanted factor in the heads, held-out", ["head", "vertex"] + RUNS, [[h, p] + ["/".join(f"{x:.1f}" for x in R[c]["heads"][h]["highest"][p].values()) for c in RUNS] for h, o in OWN.items() for p in ("C", o)])
table("Similarity of the encoder between preferences (CKA)", ["pair"] + RUNS, [[f"{h} {p}-{q}"] + [f"{E[c]['cka'][h][p][q]:.2f}" for c in RUNS] for h in ("h1", "h2") for p, q in (("C", "R"), ("C", "U1"), ("C", "U2"), ("R", "U1"), ("R", "U2"))])
M = {}; NM = {"steer_exp50_lr_A1_s42": "A1"} | {f"steer_exp50_{c}_s42": c for c in RUNS[1:]}
for f in glob.glob(os.path.join(a.measure, "steer_exp50_*_ep*.json")):
    d = json.load(open(f))
    if d["run"] in NM and d["epoch"] >= 30:
        M[d["epoch"], NM[d["run"]]] = d
q_ = lambda d, r, f: " ; ".join("/".join(f"{d['probes'][f'{p}|{r}|{f}|{k}']['heldout']:.0f}" for k in LM) for p in PT)      # noqa: E731
table("Time course, at R, C, U1, U2 (held-out)", ["epoch", "run"] + [f"{NAME[f]} {r}" for r, f in (("h1", "R"), ("h1", "U1"), ("h2", "R"), ("h2", "U2"), ("u1", "R"), ("u2", "R"))] + ["size h1", "size h2", "rank h1", "rank h2"], [[e, c] + [q_(d, r, f) for r, f in (("h1", "R"), ("h1", "U1"), ("h2", "R"), ("h2", "U2"), ("u1", "R"), ("u2", "R"))] + [" ; ".join("%.3g" % d["scale"][f"{p}/M{k}"]["final"]["activation_norm"] for p in PT) for k in (1, 2)] + [" ; ".join(f"{d['geometry'][f'{p}/h{k}']['effective_rank']:.0f}" for p in PT) for k in (1, 2)] for (e, c), d in sorted(M.items())])
L[4:4] = ["## Verdict (prespecified)", "", "```", json.dumps(V, indent=1), "```", ""]; print(json.dumps(V, indent=1)); open(os.path.join(a.dir, "STEER_EXP54_verdict.md"), "w").write("\n".join(L) + "\n"); json.dump(V, open(os.path.join(a.dir, "STEER_EXP54_verdict.json"), "w"), indent=1)

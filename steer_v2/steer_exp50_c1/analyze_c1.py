"""STEER_EXP50 C1: verdict and time course (protocol STEER_EXP50_C1, section 4). Run steer_exp50/analyze50c.py --runs A1 C1 C CN N1 --name C1 first.
    python3 steer_v2/steer_exp50_c1/analyze_c1.py      -> STEER_EXP50_C1_verdict.md, STEER_EXP50_C1_verdict.json"""
import argparse
import glob
import json
import os

J = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "icml_outputs", "jeanzay"); ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=os.path.join(J, "steer_exp50")); ap.add_argument("--measure", default=os.path.join(J, "steer_exp50_lr", "measure")); a = ap.parse_args()
R = json.load(open(os.path.join(a.dir, "STEER_EXP50_C1_reading.json"))); RUNS = [c for c in ("A1", "C1", "C", "CN", "N1") if c in R]; E = {c: json.load(open(os.path.join(a.dir, "eval", f"steer_exp50_{c}_s42.json"))) for c in RUNS}
FAC = {"h1": "U1", "r1": "U1", "u1": "U1", "h2": "U2", "r2": "U2", "u2": "U2"}; OWN = {"r1": "R", "r2": "R", "u1": "U1", "u2": "U2"}; NAME = {"R": "shape", "U1": "deformation", "U2": "texture"}; LM = ("linear", "mlp"); PT = ("R", "C", "U1", "U2")
v = lambda c, p, r, f, k, t="heldout": 100 * E[c]["refit"][p][f"{r}|{f}|{k}"][t]; cell = lambda c, p, r, f: "/".join(f"{v(c, p, r, f, k):.1f}" for k in LM) + " [" + "/".join(f"{v(c, p, r, f, k, 'test'):.1f}" for k in LM) + "]"      # noqa: E731
L, V = ["# STEER_EXP50 C1: verdict and time course, seed 42", "", "Held-out 3,000 [test 200], linear/MLP. Matched: A1 (no removal), C (adapter rate x10). Contextual, two differences: CN, N1; Exp48 F: another architecture and other starting weights.", ""], {}


def table(t, head, rows):
    L.extend([f"## {t}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows] + [""])


if "C1" in R:
    st = {NAME[f]: R["C1"]["steering"][f"{r}|{f}|refit"]["steers"] for r, f in (("h1", "U1"), ("h2", "U2"))}; V["both factors steer in the encoder"] = all(st.values()); V["steers"] = st
    if "C" in R:
        d = lambda r, p, k: v("C1", p, r, "U2", k) - v("C", p, r, "U2", k); V["texture recovered against C"] = all(d("h2", p, k) >= 10 and d("u2", p, k) > 0 for p in ("C", "U2") for k in LM)      # noqa: E731
    if "A1_vs_C1" in R:
        q = R["A1_vs_C1"]; clean = {h: z["clean"] for h, z in q["heads"].items()}; V["heads"] = clean; V["four clean heads"] = all(z != "no" for z in clean.values()); V["four wanted factors kept"] = q["all_wanted_kept"]; V["steering of A1 maintained"] = q["encoder_steering_maintained"]
        V["SUCCESS"] = bool(V["both factors steer in the encoder"] and V["four clean heads"] and V["four wanted factors kept"])
    else:
        V["SUCCESS"] = "not decidable: A1 has no final evaluation yet"
M = {}
for f in glob.glob(os.path.join(a.measure, "steer_exp50_*_ep*.json")):
    d = json.load(open(f))
    if d["run"] in ("steer_exp50_C1_s42", "steer_exp50_lr_A1_s42"):
        M["C1" if "_C1_" in d["run"] else "A1", d["epoch"]] = d
ks = sorted(M, key=lambda x: (x[1], x[0])); big = lambda c, e: max(M[c, e]["scale"][f"{p}/M{k}"]["final"]["activation_norm"] for p in PT for k in (1, 2))      # noqa: E731
if ("C1", 30) in M:
    b = max(big(c, e) for c, e in M if c == "C1"); V["largest encoder output"] = b; V["stable (at most 10 x epoch 30)"] = b <= 10 * big("C1", 30) and all(z.get("finite", True) for (c, _), z in M.items() if c == "C1")
print(json.dumps(V, indent=1)); L += ["## Verdict (prespecified)", "", "```", json.dumps(V, indent=1), "```", ""]
for r in ("h1", "h2", "r1", "r2", "u1", "u2"):
    table(f"{r}: every vertex", ["factor", "vertex"] + RUNS, [[NAME[f] + (" (wanted)" if r[0] == "h" or OWN[r] == f else " (unwanted)"), p] + [cell(c, p, r, f) for c in RUNS] for f in ("R", FAC[r]) for p in PT])
hi = lambda c, h, p: "/".join(f"{x:.1f}" for x in R[c]["heads"][h]["highest"][p].values())      # noqa: E731
table("Strongest reading of the unwanted factor (whole head, main or tiny directions, PCA coordinates), held-out", ["head", "vertex"] + RUNS, [[h, p] + [hi(c, h, p) for c in RUNS] for h, o in OWN.items() for p in ("C", o)])
table("Encoder steering, linear held-out: own vertex minus centroid; span over 10 preferences", ["factor"] + RUNS, [[NAME[f]] + [(lambda z: f"{z['own_vertex_minus_centroid']['linear']['heldout']:+.1f}; {z['span']['linear']:.1f}")(R[c]["steering"][f"{r}|{f}|refit"]) for c in RUNS] for r, f in (("h1", "U1"), ("h2", "U2"))])
p_ = lambda d, q: "/".join(f"{d['probes'][q + '|' + k]['heldout']:.0f}" for k in LM) if q + "|linear" in d["probes"] else "-"      # noqa: E731
for t, r in (("wanted", (("h1", "U1"), ("h2", "U2"), ("h1", "R"), ("h2", "R"), ("r1", "R"), ("r2", "R"), ("u1", "U1"), ("u2", "U2"))), ("unwanted", (("r1", "U1"), ("r2", "U2"), ("u1", "R"), ("u2", "R")))):
    table(f"Time course, {t} information, at R, C, U1, U2 (held-out)", ["epoch", "run"] + [f"{NAME[f]} {h}" for h, f in r], [[e, c] + [" ; ".join(p_(M[c, e], f"{p}|{h}|{f}") for p in PT) for h, f in r] for c, e in ks if e >= 30])
g = lambda d, k: " ; ".join("%.3g" % d["scale"][f"{p}/M{k}"]["final"]["activation_norm"] for p in PT); lo = lambda d, o: " ; ".join(f"{d['losses'][p][o]:.2f}" for p in PT); rk = lambda d, h: " ; ".join(f"{d['geometry'][f'{p}/{h}']['effective_rank']:.0f}" for p in PT)      # noqa: E731
ar = lambda d, k: " ; ".join("%.2f" % max(z["adapter_over_base"] for z in d["scale"][f"{p}/M{k}"].values()) for p in PT)      # noqa: E731
table("Time course, stability and losses, at R, C, U1, U2", ["epoch", "run", "size h1", "size h2", "largest adapter/base M1", "M2", "L_R", "L_U1", "L_U2", "rank h1", "rank h2"], [[e, c, g(M[c, e], 1), g(M[c, e], 2), ar(M[c, e], 1), ar(M[c, e], 2)] + [lo(M[c, e], o) for o in ("L_R", "L_U1", "L_U2")] + [rk(M[c, e], h) for h in ("h1", "h2")] for c, e in ks if e >= 30])
open(os.path.join(a.dir, "STEER_EXP50_C1_verdict.md"), "w").write("\n".join(L) + "\n"); json.dump(V, open(os.path.join(a.dir, "STEER_EXP50_C1_verdict.json"), "w"), indent=1)

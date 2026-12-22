"""Exp47: verdict per head from the prespecified rules (EXP47_protocol_*.md).  python3 steer_v2/exp47_noise_sweep/analyze47.py"""
import glob
import json
import os
from collections import defaultdict

import numpy as np

P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
D = os.path.join(P, "icml_outputs", "jeanzay", "exp47_noise_sweep")
HEADS = {"r1": ("R", "U1"), "r2": ("R", "U2"), "u1": ("U1", "R"), "u2": ("U2", "R"),
         "h1": ("U1", "R"), "h2": ("U2", "R")}                      # (wanted, unwanted); h: no unwanted factor, read as unique vs shared
CH = {"R": 1 / 15, "U1": 0.1, "U2": 0.1}
KINDS = ("frozen_linear", "refit_linear", "frozen_mlp", "refit_mlp")
REFIT = ("refit_linear", "refit_mlp")
REF = ["exp40_41/20261221/eval", "exp43_disentangle/ckscan/eval"]
PT = {"R": "(1.000,0.000,0.000)", "U1": "(0.000,1.000,0.000)", "U2": "(0.000,0.000,1.000)", "C": "(0.333,0.333,0.333)", "fixed": "(0.333,0.333,0.333)"}


def verdict(acc, w, u, t):
    """acc[f][kind] = seeds x rhos accuracies."""
    clean = {f: np.mean([acc[f][k][:, 0].mean() for k in REFIT]) for f in (w, u)}
    if clean[w] < 2 * CH[w]:
        return "UNINFORMATIVE (wanted factor near chance when clean)", None
    if clean[u] < CH[u] + 0.10:
        return "ALREADY ABSENT (unwanted factor near chance when clean)", None
    ret = {f: {k: (acc[f][k] - CH[f]) / np.maximum(acc[f][k][:, :1] - CH[f], 1e-6) for k in REFIT} for f in (w, u)}
    n = acc[w][REFIT[0]].shape[1]
    ok = [i for i in range(1, n) if all((ret[u][k][:, i] <= 0.25).all() and (ret[w][k][:, i] >= 0.90).all() for k in REFIT)]
    if ok:
        return "UNWANTED LOST FIRST", ok[0]
    rev = [i for i in range(1, n) if all((ret[w][k][:, i] <= 0.25).all() and (ret[u][k][:, i] >= 0.90).all() for k in REFIT)]
    if rev:
        return "WANTED LOST FIRST", rev[0]
    gap = np.array([[ret[w][k][:, i] - ret[u][k][:, i] for k in REFIT] for i in range(1, n)])
    if (gap.min((1, 2)) >= 0.25).any():
        return "PARTIAL (unwanted decays faster, criterion not met)", int(gap.min((1, 2)).argmax()) + 1
    if (gap.max((1, 2)) <= -0.25).any():
        return "PARTIAL REVERSED (wanted decays faster)", int(gap.max((1, 2)).argmin()) + 1
    return "JOINT DECAY", None


def main():
    runs = defaultdict(list)
    for f in sorted(glob.glob(os.path.join(D, "eval", "*__noise.json"))):
        d = json.load(open(f)); runs[d["run"].rsplit("_s", 1)[0]].append(d)
    L = ["# EXP47 tables: noise sweep, wanted vs unwanted factors", "", "Mean over seeds, held-out 3000 [test 200]. rho = noise norm / representation norm.", ""]
    dev, V = [], {}
    for run, ds in runs.items():
        for d in ds:                                                # reproduction of the existing clean evaluation
            for r in REF:
                fp = os.path.join(P, "icml_outputs", "jeanzay", r, f"{d['run']}__final.json")
                if os.path.exists(fp):
                    e = json.load(open(fp))
                    for pt, q in d["points"].items():
                        for key, v in q["acc"].items():
                            rep, fac, k = key.split("|")
                            if k == "frozen_linear":
                                dev.append(abs(v[0]["heldout"] - e["points"][PT[pt]]["acc"][f"{rep}|{fac}"]["heldout"]))
                    break
        for pt in ds[0]["points"]:
            L += [f"## {run} at {pt} ({len(ds)} seeds)", ""]
            for h, (w, u) in HEADS.items():
                A = {t: {f: {k: np.array([[x[t] for x in d["points"][pt]["acc"][f"{h}|{f}|{k}"]] for d in ds]) for k in KINDS} for f in (w, u)} for t in ("heldout", "test")}
                v = {t: verdict(A[t], w, u, t) for t in A}; V[f"{run}|{pt}|{h}"] = v
                en = {f: np.mean([d["points"][pt]["energy"][f"{h}|{f}"]["between_share"] for d in ds]) for f in (w, u)}
                rh = ds[0]["rhos"]; say = lambda x: x[0] + (f" at rho {rh[x[1]]}" if x[1] else "")      # noqa: E731
                L += [f"**{h}**: wanted {w}, unwanted {u}. Held-out: {say(v['heldout'])}. Test: {say(v['test'])}. Between-class share: {w} {en[w]:.3f}, {u} {en[u]:.3f}.", "",
                      "| factor, probe | " + " | ".join(f"{r}" for r in rh) + " |", "|---" * (len(rh) + 1) + "|"]
                for f in (w, u):
                    for k in KINDS:
                        a, b = 100 * A["heldout"][f][k].mean(0), 100 * A["test"][f][k].mean(0)
                        L.append(f"| {f}, {k} | " + " | ".join(f"{x:.1f} [{y:.1f}]" for x, y in zip(a, b)) + " |")
                    bt = np.mean([[x["bits_heldout"] for x in d["points"][pt]["acc"][f"{h}|{f}|refit_linear"]] for d in ds], 0)
                    L.append(f"| {f}, bits (refit linear) | " + " | ".join(f"{x:.2f}" for x in bt) + " |")
                L.append("")
    if dev:
        L.insert(3, f"Clean frozen linear probe vs the existing evaluations: max |difference| {100 * max(dev):.2f} pp over {len(dev)} probes.\n")
    D27 = "exp27_cond_d9600unifullexcl|C|"
    if D27 + "r1" in V:
        ds = runs["exp27_cond_d9600unifullexcl"]; g, i = V[D27 + "r1"]["heldout"]; shape_dom = None
        if g == "UNWANTED LOST FIRST":
            q = lambda f, k: np.array([(d["points"]["C"]["acc"][f"u2|{f}|{k}"][i]["heldout"] - CH[f]) / (d["points"]["C"]["acc"][f"u2|{f}|{k}"][0]["heldout"] - CH[f]) for d in ds])  # noqa: E731
            shape_dom = bool(all((q("R", k) > q("U2", k)).all() for k in REFIT))
        L.insert(3, f"**Gate for Step B** (Exp27 D, centroid, held-out, {len(ds)} seeds): r1 = {g}; u2 shape-dominated at that rho = {shape_dom}. "
                    f"-> {'PASS' if shape_dom and len(ds) == 3 else 'NOT PASSED'}\n")
    open(os.path.join(D, "EXP47_tables_noise_sweep.md"), "w").write("\n".join(L)); json.dump(V, open(os.path.join(D, "EXP47_verdicts.json"), "w"), indent=1)
    print("\n".join(L[:8])); [print(k, "|", v["heldout"], "|", v["test"]) for k, v in V.items()]


if __name__ == "__main__":
    main()

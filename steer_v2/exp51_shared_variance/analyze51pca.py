"""Exp51 PCA extension: tables and prespecified reading (EXP51PCA_protocol_*.md).   python3 steer_v2/exp51_shared_variance/analyze51pca.py      (--tb: also write the probes into TensorBoard, done once by the job)"""
import argparse
import json
import os

import numpy as np

P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); JZ = os.path.join(P, "icml_outputs", "jeanzay"); S_ = "exp51_full_linear5_s42"
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=os.path.join(JZ, "exp51_shared_variance")); ap.add_argument("--ck", default=os.path.join(JZ, "checkpoints")); ap.add_argument("--tag", default=""); ap.add_argument("--start", default=S_); ap.add_argument("--mid", type=int, default=300); ap.add_argument("--tb", action="store_true"); a = ap.parse_args()
J = lambda *f: json.load(open(os.path.join(*f)))      # noqa: E731
FAC = {"r1": "U1", "r2": "U2", "u1": "U1", "u2": "U2", "h1": "U1", "h2": "U2"}; NAME = {"R": "shape", "U1": "deformation", "U2": "texture"}; KK = ("linear", "mlp"); TT = ("heldout", "test"); nm = lambda c: f"exp51_pca{a.tag}_{c}_s42"; pt = lambda *f: J(*f)["points"]["C"]["0"]      # noqa: E731
C = {c: J(a.ck, nm(c), "config.json") for c in ("cont128", "dim32", "dim16", "adaptive")}; H = {c: J(a.ck, nm(c), "train_log.json") for c in ("cont128", "dim32", "dim16")}; end, pca = C["dim16"]["steps_done"], C["dim16"]["pca"]; ks = pca["k"]
E = {("start", 0): pt(a.dir, "eval", a.start + ".json"), ("adaptive", 0): pt(a.dir, "eval", nm("adaptive") + ".json")}; X = J(a.dir, "eval", f"EXP51PCA_escape{a.tag}.json")["runs"]
for c in H:
    E |= {(c, 0): pt(a.dir, "eval", nm(c) + "_at0.json"), (c, a.mid): pt(a.dir, "eval", f"{nm(c)}_at{a.mid}.json"), (c, end): pt(a.dir, "eval", nm(c) + ".json")}
T = {("start", 0): "B-linear strong, 128, as saved", ("cont128", 0): "same model, PCA coordinates", ("dim32", 0): "PCA 32, no training", ("dim16", 0): "PCA 16, no training", ("adaptive", 0): f"**adaptive PCA, k = {ks}, no training**"} | {(c, s): f"{t}, {s} updates" for c, t in (("cont128", "continued 128"), ("dim32", "shared 32"), ("dim16", "shared 16")) for s in (a.mid, end)}
g = lambda e, r, f, k, t="heldout": 100 * E[e]["probes"][f"{r}|{f}|{k}"][t]; pr = lambda e, r, f: " / ".join(f"{g(e, r, f, k):.1f}" for k in KK) + " [" + " / ".join(f"{g(e, r, f, k, 'test'):.1f}" for k in KK) + "]"; R = {}      # noqa: E731
L = ["# EXP51 PCA extension tables: deterministic purification of the shared heads, seed 42", "", "Linear / MLP, held-out 3,000 [test 200], %. Linear = primary. Chance: shape 6.7, deformation and texture 10.", "", f"**Adaptive PCA:** k = {ks}; variance kept in r1 / r2: {100 * pca['retained']['r1']:.2f} / {100 * pca['retained']['r2']:.2f} % (clean training images), {100 * pca['retained_augmented']['r1']:.2f} / {100 * pca['retained_augmented']['r2']:.2f} % (augmented views). 16 components keep {100 * pca['retained_16']['r1']:.2f} / {100 * pca['retained_16']['r2']:.2f} %, 32 keep {100 * pca['retained_32']['r1']:.2f} / {100 * pca['retained_32']['r2']:.2f} %. k for other thresholds: " + ", ".join(f"{t}: {k}" for t, k in pca["k_at"].items()) + "."]
L += ["", "Leading eigenvalues of the common basis: " + ", ".join(f"{v:.1e}" for v in pca["eigenvalues"][:24]) + "."]
for ttl, rs in (("Shared heads", ("r1", "r2")), ("Unique heads (frozen)", ("u1", "u2")), ("Encoders (frozen)", ("h1", "h2"))):
    L += ["", f"## {ttl}", "", "| model | " + " | ".join(f"{NAME[f]} <- {r}" for r in rs for f in ("R", FAC[r])) + " |", "|---" * 5 + "|"] + [f"| {t} | " + " | ".join(pr(e, r, f) for r in rs for f in ("R", FAC[r])) + " |" for e, t in T.items()]
L += ["", "## Fresh critics (AUC), retrieval r1 -> r2, geometry (held-out)", "", "| model | AUC u1, r2 | AUC u2, r1 | AUC u1, r1 | AUC u2, r2 | matched R@1 / R@10 | same shape P@1 | effective rank r1 / r2 | mean cosine r1 / r2 |", "|---" * 9 + "|"]
for e, t in T.items():
    x = E[e]; q = x["retrieval"]["1to2"]; L.append(f"| {t} | " + " | ".join(f"{x['dependence'][d]['auc']:.3f}" for d in ("u1|r2", "u2|r1", "u1|r1", "u2|r2")) + f" | {100 * q['R1']:.1f} / {100 * q['R10']:.1f} | {100 * q['shapeP1']:.1f} | {x['geometry']['r1']['erank']:.0f} / {x['geometry']['r2']['erank']:.0f} | {x['geometry']['r1']['mean_cos']:.2f} / {x['geometry']['r2']['mean_cos']:.2f} |")
V = {c: {v["step"]: v for v in q["val"]} for c, q in C.items()}; L += ["", "## Losses, variances and spectra", "", "InfoNCE: 200 validation pairs. Variances: 38,400 augmented training views.", "", "| model | validation InfoNCE | within / total r1 / r2 | within-group variance r1 / r2 | directions below 1e-4 r1 / r2 | smallest eigenvalue r1 / r2 |", "|---" * 6 + "|"]
for e, t in T.items():
    if e[0] != "start":
        v = V[e[0]][e[1]]; L.append(f"| {t} | {v['val/L_R']:.3f} | " + " | ".join(" / ".join(f.format(v[f"{k}/{r}"]) for r in ("r1", "r2")) for k, f in (("pool_within_over_total", "{:.4f}"), ("pool_variance_within", "{:.4f}"), ("eig_directions_below_1e-4", "{:.0f}"), ("eig_min", "{:.1e}"))) + " |")
L += ["", "## Gradients (means over each period)", "", f"| run | head | cosine InfoNCE, penalty: 1-{a.mid} | after {a.mid} | norm InfoNCE / weighted penalty, after {a.mid} |", "|---" * 5 + "|"]
for c in H:
    for r in ("r1", "r2"):
        q = [[h for h in H[c] if lo < h["step"] <= hi] for lo, hi in ((0, a.mid), (a.mid, end))]; mean = lambda z, k: np.mean([h[f"{k}/{r}"] for h in z])      # noqa: E731
        L.append(f"| {c} | {r} | {mean(q[0], 'grad_cos_infonce_penalty'):.2f} | {mean(q[1], 'grad_cos_infonce_penalty'):.2f} | {mean(q[1], 'grad_infonce'):.3f} / {mean(q[1], 'grad_penalty_weighted'):.3f} |")
L += ["", "## Prespecified reading", "", "Highest reading = the highest accuracy of the unwanted factor over the whole head, its directions with variance of at least 1e-4 and those below, for each probe (held-out).", "", "| model | head | unwanted, whole head | variance >= 1e-4 | variance < 1e-4 (number) | highest reading, linear / MLP | shape (linear) | verdict |", "|---" * 8 + "|"]
best = {}
for e, run in ((("cont128", 0), nm("cont128") + "_at0"), (("cont128", end), nm("cont128")), (("dim32", 0), nm("dim32") + "_at0"), (("dim32", end), nm("dim32")), (("dim16", 0), nm("dim16") + "_at0"), (("dim16", end), nm("dim16")), (("adaptive", 0), nm("adaptive"))):
    for r in ("r1", "r2"):
        x, f = X[run][r], FAC[r]; part = {p: [100 * x["probes"][f"{p}|{f}|{k}"]["heldout"] for k in KK] for p in ("seen", "low") if f"{p}|{f}|linear" in x["probes"]}; w = [g(e, r, f, k) for k in KK]; hi = [max([w[i]] + [v[i] for v in part.values()]) for i in (0, 1)]; best[e, r] = hi; ref = best[("cont128", 0), r]; sh = g(e, r, "R", "linear"); ok = sh >= 97
        v = "reference" if e == ("cont128", 0) else ("at chance" if max(hi) <= 12.5 else "near chance" if max(hi) <= 20 else "partial" if hi[0] - ref[0] <= -15 and hi[1] - ref[1] <= -10 else "no sufficient reduction") + ("" if ok else ", shape lost"); ff = lambda z: " / ".join(f"{t:.1f}" for t in z) if z else "-"      # noqa: E731
        R[f"{e[0]}|{e[1]}|{r}"] = dict(whole=w, parts=part, highest=hi, shape=sh, verdict=v); L.append(f"| {T[e]} | {r} ({NAME[f]}) | {ff(w)} | {ff(part.get('seen'))} | {ff(part.get('low'))} ({x['directions_low']}) | **{ff(hi)}** | {sh:.1f} | {v} |")
L += ["", "Effect of the 1,000 updates on the highest reading (points, linear / MLP; positive = unique information comes back): " + "; ".join(f"{c} {r} " + " / ".join(f"{x - y:+.1f}" for x, y in zip(best[(c, end), r], best[(c, 0), r])) for c in H for r in ("r1", "r2")) + "."]
fr = max(abs(g(e, r, f, k, t) - g(("start", 0), r, f, k, t)) for e in T for r in ("h1", "h2", "u1", "u2") for f in ("R", FAC[r]) for k in KK for t in TT); R["frozen_max_probe_change"] = fr; R["pca"] = {k: v for k, v in pca.items() if k not in ("eigenvalues", "curve")}
L += ["", f"Largest probe change in the frozen encoders and unique heads: {fr:.2f} points. Largest change of a frozen parameter: {max(v['frozen_max_parameter_change'] for q in C.values() for v in q['val']):.1g}."]
if a.tb:
    from torch.utils.tensorboard import SummaryWriter
    for c in C:
        w = SummaryWriter(os.path.join(a.dir, "tb", nm(c)), filename_suffix=".probes")
        for e in E:
            if e[0] == c:
                for q in E[e]["probes"]:
                    r, f, k = q.split("|"); [w.add_scalar(f"probe_{k}_{t}/{NAME[f]}_from_{r}", g(e, r, f, k, t), e[1]) for t in TT]
        w.close()
open(os.path.join(a.dir, f"EXP51PCA_tables{a.tag}.md"), "w").write("\n".join(L) + "\n"); json.dump(R, open(os.path.join(a.dir, f"EXP51PCA_reading{a.tag}.json"), "w"), indent=1); print("\n".join(L))

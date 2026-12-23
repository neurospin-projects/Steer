"""Exp51 tables and prespecified reading (EXP51_protocol_*.md).   python3 steer_v2/exp51_shared_variance/analyze51.py [--dir <exp51 dir>] [--ck <checkpoints>] [--before <eval json of F>]"""
import argparse
import json
import os

import numpy as np

P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); JZ = os.path.join(P, "icml_outputs", "jeanzay")
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=os.path.join(JZ, "exp51_shared_variance")); ap.add_argument("--ck", default=os.path.join(JZ, "checkpoints")); ap.add_argument("--tag", default=""); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--mid", type=int, default=300)
ap.add_argument("--before", default=os.path.join(JZ, "exp48_conditional", "eval", "exp48_red128_condmine_s42.json")); ap.add_argument("--tb", action="store_true", help="also write the probes into TensorBoard (done once, by the job)"); a = ap.parse_args()
FAC = {"h1": "U1", "r1": "U1", "u1": "U1", "h2": "U2", "r2": "U2", "u2": "U2"}; NAME = {"R": "shape", "U1": "deformation", "U2": "texture"}; KK = ("linear", "mlp"); n = lambda arm: f"exp51{a.tag}_{arm}_s{a.seed}"      # noqa: E731
E = {"F": json.load(open(a.before))}; C = {}
for arm, s in (("control", "C"), ("linear", "L")):
    E[f"{s}{a.mid}"] = json.load(open(os.path.join(a.dir, "eval", f"{n(arm)}_at{a.mid}.json"))); E[s] = json.load(open(os.path.join(a.dir, "eval", n(arm) + ".json"))); C[s] = json.load(open(os.path.join(a.ck, n(arm), "config.json"))) | dict(hist=json.load(open(os.path.join(a.ck, n(arm), "train_log.json"))))
E = {k: v["points"]["C"]["0"] for k, v in E.items()}; cs = ["F", f"C{a.mid}", "C", f"L{a.mid}", "L"]; g = lambda c, r, f, k, t="heldout": 100 * E[c]["probes"][f"{r}|{f}|{k}"][t]      # noqa: E731
row = lambda x, f: f"| {x} | " + " | ".join(f(c) for c in cs) + " |"; head = ["| | " + " | ".join(cs) + " |", "|---" * (1 + len(cs)) + "|"]      # noqa: E731
L = [f"# EXP51 tables: within-group variance penalty on the shared heads (B-linear), from Exp48 F, seed {a.seed}", "", f"F = before (update 0). C = InfoNCE only, L = InfoNCE + variance penalty; {a.mid} = that update, no number = final ({C['L']['steps_done']} updates).", "Held-out 3,000 [test 200], %. Linear probe = primary, MLP = secondary. Chance: shape 6.7, deformation and texture 10.", "",
     "Groups (no labels): " + "; ".join(f"{k} uses {v['source']}, K = {v['K']}, sizes {min(v['sizes'])}-{max(v['sizes'])}" for k, v in C["L"]["groups"].items()) + "."]
for k, t in zip(KK, ("Linear probe (primary)", "MLP probe (secondary)")):
    L += ["", f"## {t}", ""] + head + [row(f"{NAME[f]} <- {r}", lambda c: f"{g(c, r, f, k):.1f} [{g(c, r, f, k, 'test'):.1f}]") for r in FAC for f in ("R", FAC[r])]
L += ["", "## Retrieval r1 -> r2 on held-out, geometry, fresh critics", ""] + head + [row(f"{t}", lambda c: f"{100 * E[c]['retrieval']['1to2'][q]:.1f}") for q, t in (("R1", "matched instance R@1"), ("R10", "matched instance R@10"), ("shapeP1", "same shape P@1"))]
L += [row(f"{r} effective rank, mean cosine", lambda c: f"{E[c]['geometry'][r]['erank']:.0f}, {E[c]['geometry'][r]['mean_cos']:.2f}") for r in ("r1", "r2")] + [row(f"AUC {q}", lambda c: f"{E[c]['dependence'][q]['auc']:.3f}") for q in E["F"]["dependence"]]
ks = ["val/L_InfoNCE", "val_within_over_total/r1", "val_within_over_total/r2", "val_variance_within/r1", "val_variance_between/r1", "val_variance_total/r1", "val_variance_within/r2", "val_variance_between/r2", "val_variance_total/r2", "retrieval_matched/R1", "retrieval_same_group/P1", "retrieval_matched/R1_among_same_group", "retrieval_matched/R1_among_same_group_chance"]
V = {s: {v["step"]: v for v in c["val"]} for s, c in C.items()}; st = [0, a.mid, C["L"]["steps_done"]]; L += ["", "## Label-free monitoring (200 validation pairs)", "", "| quantity | " + " | ".join(f"{s}, {t}" for s in "CL" for t in st) + " |", "|---" * 7 + "|"] + [f"| {k} | " + " | ".join(f"{V[s][t][k]:.3f}" for s in "CL" for t in st) + " |" for k in ks]
L += ["", "## Do InfoNCE and the penalty cooperate?", "", "Cosine between their gradients on each head (mean over the updates of each period); gradient norms InfoNCE / penalty. In C the penalty is measured, not applied.", "", "| arm | head | updates 1-50 | 51-300 | 301-end | norms, last period | fraction of updates with cosine < 0 |", "|---" * 7 + "|"]; R = {}
for s, c in C.items():
    for r in ("r1", "r2"):
        z = np.array([[h[f"grad_cos_infonce_penalty/{r}"], h[f"grad_infonce/{r}"], h[f"grad_penalty/{r}"]] for h in c["hist"]]); q = [x for x in (z[:50], z[50:300], z[300:]) if len(x)]; m = [x[:, 0].mean() for x in q]; R[f"cos|{s}|{r}"] = float(z[:, 0].mean())
        L.append(f"| {s} | {r} | " + " | ".join(f"{x:+.2f}" for x in m) + " | -" * (3 - len(m)) + f" | {q[-1][:, 1].mean():.3f} / {q[-1][:, 2].mean():.3f} | {(z[:, 0] < 0).mean():.2f} |")
L += ["", "## Prespecified reading", "", "Changes in points, linear / MLP, held-out [test linear].", "", "| head | unwanted factor vs F | vs control | shape, linear / MLP | verdict |", "|---|---|---|---|---|"]
for r in ("r1", "r2"):
    f = FAC[r]; d = {y: [g("L", r, f, k) - g(y, r, f, k) for k in KK] + [g("L", r, f, "linear", "test") - g(y, r, f, "linear", "test")] for y in ("F", "C")}; lin, mlp, shape = max(x[0] for x in d.values()) <= -15, max(x[1] for x in d.values()) <= -10, g("L", r, "R", "linear") >= 95
    geo = E["L"]["geometry"][r]; v = "SUCCESS" if lin and mlp and shape else "shape below 95" if lin and not shape else "hidden from the linear probe, still readable by the MLP" if lin else "no sufficient reduction"; R[r] = dict(vs_F=d["F"], vs_control=d["C"], linear=bool(lin), mlp=bool(mlp), shape=bool(shape), verdict=v)
    L.append(f"| {r} ({NAME[f]}) | " + " | ".join(f"{x[0]:+.1f} / {x[1]:+.1f} [{x[2]:+.1f}]" for x in (d["F"], d["C"])) + f" | {g('L', r, 'R', 'linear'):.1f} / {g('L', r, 'R', 'mlp'):.1f} | {v} |")
fr = max(abs(g(c, r, f, k, t) - g("F", r, f, k, t)) for c in cs for r in ("h1", "h2", "u1", "u2") for f in ("R", FAC[r]) for k in KK for t in ("heldout", "test")); R["frozen_max_probe_change"] = fr; L += ["", f"Largest probe change in the frozen representations (h1, h2, u1, u2) over all checkpoints: {fr:.2f} points (must be 0)."]
if a.tb:
    from torch.utils.tensorboard import SummaryWriter
    for arm, pts in (("control", ("F", f"C{a.mid}", "C")), ("linear", ("F", f"L{a.mid}", "L"))):
        w = SummaryWriter(os.path.join(a.dir, "tb", n(arm)), filename_suffix=".probes")
        for t, c in zip(st, pts):
            for q in E[c]["probes"]:
                r, f, k = q.split("|"); [w.add_scalar(f"probe_{k}_{s}/{NAME[f]}_from_{r}", g(c, r, f, k, s), t) for s in ("heldout", "test")]
        w.close()
open(os.path.join(a.dir, "EXP51_tables.md"), "w").write("\n".join(L) + "\n"); json.dump(R, open(os.path.join(a.dir, "EXP51_reading.json"), "w"), indent=1); print("\n".join(L))

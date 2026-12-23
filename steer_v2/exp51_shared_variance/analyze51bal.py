"""Exp51 balanced kernel extension: tables and prespecified reading (EXP51BAL_protocol_*.md).   python3 steer_v2/exp51_shared_variance/analyze51bal.py      (--tb: also write the probes into TensorBoard, done once by the job)
The control, linear5 and kernel5 runs come from Exp51KERNEL; the script checks that settings and first-step losses match."""
import argparse
import json
import os

import numpy as np

P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); JZ = os.path.join(P, "icml_outputs", "jeanzay"); S_ = "exp51_full_linear5_s42"
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=os.path.join(JZ, "exp51_shared_variance")); ap.add_argument("--ck", default=os.path.join(JZ, "checkpoints")); ap.add_argument("--tag", default=""); ap.add_argument("--start", default=S_); ap.add_argument("--mid", type=int, default=300); ap.add_argument("--tb", action="store_true"); a = ap.parse_args()
J = lambda *f: json.load(open(os.path.join(*f)))      # noqa: E731
FAC = {"r1": "U1", "r2": "U2", "u1": "U1", "u2": "U2", "h1": "U1", "h2": "U2"}; NAME = {"R": "shape", "U1": "deformation", "U2": "texture"}; KK = ("linear", "mlp"); TT = ("heldout", "test"); HEADS = ("r1", "r2", "u1", "u2"); NEW = ("gaussbal", "combobal"); CONF = ("control", "linear5", "kernel5", *NEW); T = {"start": "start (B-linear strong)", "control": "control (no penalty)", "linear5": "linear, weight 5", "kernel5": "Gaussian, weight 5", "gaussbal": "**A: Gaussian, balanced**", "combobal": "**B: Gaussian + polynomial, balanced**"}
nm = lambda c: f"exp51_{'bal' if c in NEW else 'kern'}{a.tag}_{c}_s42"; pt = lambda *f: J(*f)["points"]["C"]["0"]; want = lambda r: "R" if r[0] == "r" else FAC[r]; unw = lambda r: FAC[r] if r[0] == "r" else "R"      # noqa: E731
C = {c: J(a.ck, nm(c), "config.json") for c in CONF}; H = {c: J(a.ck, nm(c), "train_log.json") for c in CONF}; V = {c: {v["step"]: v for v in q["val"]} for c, q in C.items()}; end = C["combobal"]["steps_done"]; X = J(a.dir, "eval", f"EXP51KERNEL_escape{a.tag}.json")["runs"] | J(a.dir, "eval", f"EXP51BAL_escape{a.tag}.json")["runs"]; DG = J(a.dir, f"EXP51BAL_kernel_diagnostic{a.tag}.json")["result"]
o, n = C["kernel5"], C["combobal"]; same = {k: o["exp51kernel"][k] == n["exp51bal"][k] for k in ("start", "ref", "seed", "steps", "lr", "warmup", "per_group")}; dm = max(abs(o["median_squared_distance"][k] - n["median_squared_distance"][k]) for k in HEADS); dl = max(abs(H["kernel5"][0][f"loss/L_{k}"] - H[c][0][f"loss/L_{k}"]) for c in NEW for k in ("R", "U1", "U2")); match = all(same.values()) and dm < 1e-3 and dl < 5e-3
E = {("start", 0): pt(a.dir, "eval", a.start + ".json")}
for c in CONF:
    E |= {(c, a.mid): pt(a.dir, "eval", f"{nm(c)}_at{a.mid}.json"), (c, end): pt(a.dir, "eval", nm(c) + ".json")}
g = lambda e, r, f, k, t="heldout": 100 * E[e]["probes"][f"{r}|{f}|{k}"][t]; pr = lambda e, r, f: " / ".join(f"{g(e, r, f, k):.1f}" for k in KK) + " [" + " / ".join(f"{g(e, r, f, k, 'test'):.1f}" for k in KK) + "]"; R = {}      # noqa: E731
L = ["# EXP51 balanced kernel extension tables: four heads, from B-linear strong, seed 42", "", "Linear / MLP, held-out 3,000 [test 200], %. Linear = primary. Chance: shape 6.7, deformation and texture 10.", "", "Median squared distances (fixed bandwidth unit): " + ", ".join(f"{k} {v:.3f}" for k, v in C["combobal"]["median_squared_distance"].items()) + "; scales " + ", ".join(str(s) for s in C["kernel5"]["kernel_scales"]) + "."]
L += ["", f"**Match with the Exp51KERNEL runs: {'yes' if match else 'NO, comparisons with them are not matched'}.** Same settings: {all(same.values())}; largest bandwidth difference {dm:.1e}; largest first-step loss difference {dl:.1e}."]
L += ["", "## Kernel diagnostic on the start (head-parameter gradients, 20 batches)", "", "Norm and cosine of the batch-averaged gradient. Orthogonal = component orthogonal to the linear gradient, as a share of the norm; reproducibility = its cosine between two halves of the batches. Coefficient = the value that the balancing rule gives.", "", "| head | kernel | gradient norm | cosine with linear | orthogonal norm (share) | reproducibility | norm per batch, true / random groups | penalty, true / random groups (z) | coefficient |", "|---" * 9 + "|"]
L += [f"| {q.split('|')[0]} | {q.split('|')[1]} | {v['gradient_norm']:.2e} | {v['cos_linear']:.2f} | {v['orthogonal_norm']:.2e} ({v['orthogonal_share']:.2f}) | {'-' if q.endswith('linear') else format(v['orthogonal_reproducibility'], '.2f')} | {v['gradient_norm_per_batch']:.1e} / {v['gradient_norm_random_groups']:.1e} | {v['penalty']:.4f} / {v['penalty_random_groups']:.4f} ({v['z']:.0f}) | {v['implied_coefficient']:.1f} |" for q, v in DG.items()]
for ttl, rs in (("Unique heads", ("u1", "u2")), ("Shared heads", ("r1", "r2")), ("Encoders (frozen)", ("h1", "h2"))):
    L += ["", f"## {ttl}", "", "| configuration | update | " + " | ".join(f"{NAME[f]} <- {r}" for r in rs for f in ("R", FAC[r])) + " |", "|---" * 6 + "|"] + [f"| {T[c]} | {s} | " + " | ".join(pr((c, s), r, f) for r in rs for f in ("R", FAC[r])) + " |" for c, s in E]
L += ["", "## Fresh critics (AUC), retrieval r1 -> r2, geometry (held-out)", "", "| configuration | update | AUC u1, r2 | AUC u2, r1 | AUC u1, r1 | AUC u2, r2 | matched R@1 / R@10 | same shape P@1 | effective rank r1 / r2 / u1 / u2 | mean cosine r1 / r2 / u1 / u2 |", "|---" * 10 + "|"]
for e, x in E.items():
    q = x["retrieval"]["1to2"]; L.append(f"| {T[e[0]]} | {e[1]} | " + " | ".join(f"{x['dependence'][d]['auc']:.3f}" for d in ("u1|r2", "u2|r1", "u1|r1", "u2|r2")) + f" | {100 * q['R1']:.1f} / {100 * q['R10']:.1f} | {100 * q['shapeP1']:.1f} | " + " / ".join(f"{x['geometry'][r]['erank']:.0f}" for r in HEADS) + " | " + " / ".join(f"{x['geometry'][r]['mean_cos']:.2f}" for r in HEADS) + " |")
KN = ("g_1", "g_1/4", "g_1/16", "gauss", "poly2", "combo"); ex = lambda v, k, r: v[f"kernel_{k}_penalty/{r}"] - v[f"kernel_{k}_shuffled/{r}"]      # noqa: E731
L += ["", "## Kernel penalties (training views)", "", "Within / total for r, between / total for u, for every kernel; the kernel in use is in the V, W, B columns. Random groups: floor for u.", "", "| configuration | update | head | W_k | B_k | V_k | " + " | ".join(KN) + " | random groups, gauss / poly2 / combo | linear penalty |", "|---" * 14 + "|"]
for c in NEW:
    for s in (0, a.mid, end):
        v = V[c][s]; L += [f"| {T[c]} | {s} | {r} | {v[f'kernel_within/{r}']:.4f} | {v[f'kernel_between/{r}']:.4f} | {v[f'kernel_total/{r}']:.4f} | " + " | ".join(f"{v[f'kernel_{k}_penalty/{r}']:.4f}" for k in KN) + " | " + " / ".join(f"{v[f'kernel_{k}_shuffled/{r}']:.4f}" for k in ("gauss", "poly2", "combo")) + f" | {v[f'linear_penalty_monitor_sample/{r}']:.4f} |" for r in HEADS]
left = {}; USE = {"gaussbal": "gauss", "combobal": "combo"}; L += ["", "**Was the penalty minimised?** Share of the initial excess (r: penalty; u: penalty minus random groups) left at the end, for the kernel in use:", "", "| configuration | r1 | r2 | u1 | u2 |", "|---" * 5 + "|"]
for c in NEW:
    for r in HEADS:
        q = [V[c][s][f"kernel_{USE[c]}_penalty/{r}"] - (V[c][s][f"kernel_{USE[c]}_shuffled/{r}"] if r[0] == "u" else 0) for s in (0, end)]; left[c, r] = q[1] / q[0]
    L.append(f"| {T[c]} | " + " | ".join(f"{100 * left[c, r]:.0f} %" for r in HEADS) + " |")
L += ["", "## Gradients, coefficients and losses", "", "Ratio = median of applied removal gradient / acquisition gradient over training (target 0.50 for A and B).", "", "| configuration | head | ratio | coefficient: first, last (highest) | cosine acquisition, removal | cosine linear, removal | acquisition loss | validation InfoNCE |", "|---" * 8 + "|"]; ratio = {}
for c in CONF:
    kd = {"control": "kernel", "linear5": "linear", "kernel5": "kernel"}.get(c)
    for r in HEADS:
        lo = "R" if r[0] == "r" else r.upper(); m_ = lambda k: np.mean([h[k] for h in H[c]])      # noqa: E731
        if c in NEW:
            ratio[c, r] = float(np.median([h[f"ratio_removal_over_acquisition/{r}"] for h in H[c]])); q = [x[r] for x in C[c]["coefficients"]]; co, ca, cl = f"{q[0]:.1f}, {q[-1]:.1f} ({max(q):.1f})", m_(f"grad_cos_acquisition_removal/{r}"), m_(f"grad_cos_linear_kernel/{r}")
        else:
            ratio[c, r] = 0.0 if c == "control" else float(np.median([h[f"grad_{kd}_weighted/{r}"] / h[f"grad_acquisition/{r}"] for h in H[c]])); co, ca, cl = "-" if c == "control" else "5 (fixed)", m_(f"grad_cos_acquisition_{kd}/{r}"), 1.0 if c == "linear5" else m_(f"grad_cos_linear_kernel/{r}")
        L.append(f"| {T[c]} | {r} | {ratio[c, r]:.2f} | {co} | {ca:+.2f} | {cl:.2f} | {np.mean([h[f'loss/L_{lo}'] for h in H[c][-10:]]):.3f} | {V[c][end]['val/L_R']:.3f} |")
L += ["", f"## Prespecified reading (update {end})", "", "Highest reading = the highest accuracy of the unwanted factor over the whole head, its directions with variance of at least 1e-4 and those below, for each probe (held-out).", "", "| configuration | head | unwanted, whole head | variance >= 1e-4 | variance < 1e-4 (number) | highest reading | change vs start | vs control | wanted (linear), change vs start / control | verdict |", "|---" * 10 + "|"]
hi, rows = {}, [("start", a.start)] + [(c, nm(c)) for c in CONF]
for c, run in rows:
    for r in HEADS:
        e, x, f = (c, end if c != "start" else 0), X[run][r], unw(r); part = {p: [100 * x["probes"][f"{p}|{f}|{k}"]["heldout"] for k in KK] for p in ("seen", "low") if f"{p}|{f}|linear" in x["probes"]}; hi[c, r] = [max([g(e, r, f, k)] + [v[i] for v in part.values()]) for i, k in enumerate(KK)]; hi[c, r, "parts"] = part
ff = lambda z, s="": " / ".join(f"{t:{s}.1f}" for t in z) if z else "-"      # noqa: E731
for c, run in rows:
    for r in HEADS:
        e, y, s0 = (c, end if c != "start" else 0), ("control", end), ("start", 0); part = hi[c, r, "parts"]; h = hi[c, r]; dS, dC = [x - y_ for x, y_ in zip(h, hi["start", r])], [x - y_ for x, y_ in zip(h, hi["control", r])]; w = g(e, r, want(r), "linear"); wS, wC = w - g(s0, r, want(r), "linear"), w - g(y, r, want(r), "linear"); keep = w >= 97 if r[0] == "r" else min(wS, wC) >= -3; ge = E[e]["geometry"][r]
        v = "reference" if c in ("start", "control") else ("collapse" if ge["erank"] < 2 or ge["mean_cos"] > .95 else "near chance" if max(h) <= 20 else "reduced" if dS[1] <= -10 and dC[1] <= -10 and max(dS[0], dC[0]) <= 3 else "no sufficient reduction") + ("" if keep else ", wanted factor lost") + (f"; penalty not minimised ({100 * left[c, r]:.0f} % left)" if left.get((c, r), 0) > .5 else "")
        R[f"{c}|{r}"] = dict(whole=[g(e, r, unw(r), k) for k in KK], parts=part, highest=h, vs_start=dS, vs_control=dC, wanted=w, wanted_vs_start=wS, wanted_vs_control=wC, gradient_ratio=ratio.get((c, r)), verdict=v); L.append(f"| {T[c]} | {r} ({NAME[unw(r)]}) | {ff(R[f'{c}|{r}']['whole'])} | {ff(part.get('seen'))} | {ff(part.get('low'))} ({X[run][r]['directions_low']}) | **{ff(h)}** | {ff(dS, '+')} | {ff(dC, '+')} | {w:.1f}, {wS:+.1f} / {wC:+.1f} | {v} |")
L += ["", "**The two questions** (highest reading of the unwanted factor, linear / MLP; negative = better):", "", "| effect | r1 | r2 | u1 | u2 |", "|---" * 5 + "|"]
for t, x_, y_ in (("strength: A minus Gaussian weight 5", "gaussbal", "kernel5"), ("nonlinear sensitivity: B minus A", "combobal", "gaussbal"), ("both: B minus linear weight 5", "combobal", "linear5")):
    q = {r: [x - y for x, y in zip(hi[x_, r], hi[y_, r])] for r in HEADS}; R[f"effect|{t}"] = q; L.append(f"| {t} | " + " | ".join(ff(q[r], "+") for r in HEADS) + " |")
R["matched"] = bool(match)
fr = max(abs(g(e, r, f, k, t) - g(("start", 0), r, f, k, t)) for e in E for r in ("h1", "h2") for f in ("R", FAC[r]) for k in KK for t in TT); R["encoder_max_probe_change"] = fr; L += ["", f"Largest probe change in the frozen encoders: {fr:.2f} points. Largest change of a frozen parameter: {max(v['frozen_max_parameter_change'] for q in C.values() for v in q['val']):.1g}."]
if a.tb:
    from torch.utils.tensorboard import SummaryWriter
    for c in NEW:
        w = SummaryWriter(os.path.join(a.dir, "tb", nm(c)), filename_suffix=".probes")
        for e in (("start", 0), (c, a.mid), (c, end)):
            for q in E[e]["probes"]:
                r, f, k = q.split("|"); [w.add_scalar(f"probe_{k}_{t}/{NAME[f]}_from_{r}", g(e, r, f, k, t), e[1]) for t in TT]
            [w.add_scalar(f"probe_fresh_critic_auc/{q}", v["auc"], e[1]) for q, v in E[e]["dependence"].items()]
        w.close()
open(os.path.join(a.dir, f"EXP51BAL_tables{a.tag}.md"), "w").write("\n".join(L) + "\n"); json.dump(R, open(os.path.join(a.dir, f"EXP51BAL_reading{a.tag}.json"), "w"), indent=1); print("\n".join(L))

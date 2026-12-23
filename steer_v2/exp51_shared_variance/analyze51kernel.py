"""Exp51 kernel extension: tables and prespecified reading (EXP51KERNEL_protocol_*.md).   python3 steer_v2/exp51_shared_variance/analyze51kernel.py      (--tb: also write the probes into TensorBoard, done once by the job)"""
import argparse
import json
import os

import numpy as np

P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); JZ = os.path.join(P, "icml_outputs", "jeanzay"); S_ = "exp51_full_linear5_s42"
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=os.path.join(JZ, "exp51_shared_variance")); ap.add_argument("--ck", default=os.path.join(JZ, "checkpoints")); ap.add_argument("--tag", default=""); ap.add_argument("--start", default=S_); ap.add_argument("--mid", type=int, default=300); ap.add_argument("--tb", action="store_true"); a = ap.parse_args()
J = lambda *f: json.load(open(os.path.join(*f)))      # noqa: E731
FAC = {"r1": "U1", "r2": "U2", "u1": "U1", "u2": "U2", "h1": "U1", "h2": "U2"}; NAME = {"R": "shape", "U1": "deformation", "U2": "texture"}; KK = ("linear", "mlp"); TT = ("heldout", "test"); HEADS = ("r1", "r2", "u1", "u2"); CONF = ("control", "linear5", "kernel5"); T = {"start": "start (B-linear strong)", "control": "control", "linear5": "B-linear strong", "kernel5": "**B-nonlinear strong**"}
nm = lambda c: f"exp51_kern{a.tag}_{c}_s42"; pt = lambda *f: J(*f)["points"]["C"]["0"]; want = lambda r: "R" if r[0] == "r" else FAC[r]; unw = lambda r: FAC[r] if r[0] == "r" else "R"      # noqa: E731
C = {c: J(a.ck, nm(c), "config.json") for c in CONF}; H = {c: J(a.ck, nm(c), "train_log.json") for c in CONF}; V = {c: {v["step"]: v for v in q["val"]} for c, q in C.items()}; end = C["kernel5"]["steps_done"]; X = J(a.dir, "eval", f"EXP51KERNEL_escape{a.tag}.json")["runs"]
E = {("start", 0): pt(a.dir, "eval", a.start + ".json")}
for c in CONF:
    E |= {(c, a.mid): pt(a.dir, "eval", f"{nm(c)}_at{a.mid}.json"), (c, end): pt(a.dir, "eval", nm(c) + ".json")}
g = lambda e, r, f, k, t="heldout": 100 * E[e]["probes"][f"{r}|{f}|{k}"][t]; pr = lambda e, r, f: " / ".join(f"{g(e, r, f, k):.1f}" for k in KK) + " [" + " / ".join(f"{g(e, r, f, k, 'test'):.1f}" for k in KK) + "]"; R = {}      # noqa: E731
L = ["# EXP51 kernel extension tables: B-nonlinear on all four heads, from B-linear strong, seed 42", "", "Linear / MLP, held-out 3,000 [test 200], %. Linear = primary. Chance: shape 6.7, deformation and texture 10.", "", "Median squared distances (fixed bandwidth unit): " + ", ".join(f"{k} {v:.3f}" for k, v in C["kernel5"]["median_squared_distance"].items()) + "; scales " + ", ".join(str(s) for s in C["kernel5"]["kernel_scales"]) + "."]
for ttl, rs in (("Unique heads", ("u1", "u2")), ("Shared heads", ("r1", "r2")), ("Encoders (frozen)", ("h1", "h2"))):
    L += ["", f"## {ttl}", "", "| configuration | update | " + " | ".join(f"{NAME[f]} <- {r}" for r in rs for f in ("R", FAC[r])) + " |", "|---" * 6 + "|"] + [f"| {T[c]} | {s} | " + " | ".join(pr((c, s), r, f) for r in rs for f in ("R", FAC[r])) + " |" for c, s in E]
L += ["", "## Fresh critics (AUC), retrieval r1 -> r2, geometry (held-out)", "", "| configuration | update | AUC u1, r2 | AUC u2, r1 | AUC u1, r1 | AUC u2, r2 | matched R@1 / R@10 | same shape P@1 | effective rank r1 / r2 / u1 / u2 | mean cosine r1 / r2 / u1 / u2 |", "|---" * 10 + "|"]
for e, x in E.items():
    q = x["retrieval"]["1to2"]; L.append(f"| {T[e[0]]} | {e[1]} | " + " | ".join(f"{x['dependence'][d]['auc']:.3f}" for d in ("u1|r2", "u2|r1", "u1|r1", "u2|r2")) + f" | {100 * q['R1']:.1f} / {100 * q['R10']:.1f} | {100 * q['shapeP1']:.1f} | " + " / ".join(f"{x['geometry'][r]['erank']:.0f}" for r in HEADS) + " | " + " / ".join(f"{x['geometry'][r]['mean_cos']:.2f}" for r in HEADS) + " |")
sc = C["kernel5"]["kernel_scales"]; L += ["", "## Kernel and linear variances (training views)", "", "Penalty = within / total for r, between / total for u. Shuffled = the same quantity with random groups: the level reached when groups carry no information (a floor for u, a ceiling for r). z = distance from shuffled in standard deviations, per kernel scale.", "", "| configuration | update | head | W_k | B_k | V_k | kernel penalty | shuffled | z at scales " + " / ".join(str(s) for s in sc) + " | linear penalty | shuffled |", "|---" * 11 + "|"]
for c in CONF:
    for s in ((0, a.mid, end) if c == "control" else (a.mid, end)):
        v = V[c][s]; L += [f"| {T[c] if s else T['start']} | {s} | {r} | {v[f'kernel_within/{r}']:.4f} | {v[f'kernel_between/{r}']:.4f} | {v[f'kernel_total/{r}']:.4f} | {v[f'kernel_penalty/{r}']:.4f} | {v[f'kernel_penalty_shuffled/{r}']:.4f} | " + " / ".join(f"{v[f'kernel_z_scale_{x}/{r}']:.0f}" for x in sc) + f" | {v[f'linear_penalty_monitor_sample/{r}']:.4f} | {v[f'linear_penalty_shuffled/{r}']:.4f} |" for r in HEADS]
L += ["", "## Gradients and losses", "", "Ratio = median of applied removal gradient / acquisition gradient (control: kernel penalty measured, not applied). Losses: mean of the last 10 logged updates.", "", "| configuration | head | acquisition norm | ratio | cosine acquisition, removal | cosine linear, kernel penalty | acquisition loss | validation InfoNCE |", "|---" * 8 + "|"]; ratio = {}
for c in CONF:
    kd = {"control": "kernel", "linear5": "linear", "kernel5": "kernel"}[c]
    for r in HEADS:
        md = lambda k: np.median([h[k] for h in H[c]]); ratio[c, r] = float(np.median([h[f"grad_{kd}_weighted/{r}"] / h[f"grad_acquisition/{r}"] for h in H[c]])); lo = "R" if r[0] == "r" else r.upper()      # noqa: E731
        L.append(f"| {T[c]} | {r} | {md(f'grad_acquisition/{r}'):.3f} | {ratio[c, r]:.2f} | {np.mean([h[f'grad_cos_acquisition_{kd}/{r}'] for h in H[c]]):.2f} | {np.mean([h[f'grad_cos_linear_kernel/{r}'] for h in H[c]]):.2f} | {np.mean([h[f'loss/L_{lo}'] for h in H[c][-10:]]):.3f} | {V[c][end]['val/L_R']:.3f} |")
L += ["", f"## Prespecified reading (update {end})", "", "Highest reading = the highest accuracy of the unwanted factor over the whole head, its directions with variance of at least 1e-4 and those below, for each probe (held-out).", "", "| configuration | head | unwanted, whole head | variance >= 1e-4 | variance < 1e-4 (number) | highest reading | change vs start | vs control | wanted (linear), change vs start / control | verdict |", "|---" * 10 + "|"]
hi, rows = {}, [("start", a.start)] + [(c, nm(c)) for c in CONF]
for c, run in rows:
    for r in HEADS:
        e, x, f = (c, end if c != "start" else 0), X[run][r], unw(r); part = {p: [100 * x["probes"][f"{p}|{f}|{k}"]["heldout"] for k in KK] for p in ("seen", "low") if f"{p}|{f}|linear" in x["probes"]}; hi[c, r] = [max([g(e, r, f, k)] + [v[i] for v in part.values()]) for i, k in enumerate(KK)]; hi[c, r, "parts"] = part
ff = lambda z, s="": " / ".join(f"{t:{s}.1f}" for t in z) if z else "-"      # noqa: E731
for c, run in rows:
    for r in HEADS:
        e, y, s0 = (c, end if c != "start" else 0), ("control", end), ("start", 0); part = hi[c, r, "parts"]; h = hi[c, r]; dS, dC = [x - y_ for x, y_ in zip(h, hi["start", r])], [x - y_ for x, y_ in zip(h, hi["control", r])]; w = g(e, r, want(r), "linear"); wS, wC = w - g(s0, r, want(r), "linear"), w - g(y, r, want(r), "linear"); keep = w >= 97 if r[0] == "r" else min(wS, wC) >= -3; ge = E[e]["geometry"][r]
        v = "reference" if c in ("start", "control") else ("collapse" if ge["erank"] < 2 or ge["mean_cos"] > .95 else "near chance" if max(h) <= 20 else "reduced" if dS[1] <= -10 and dC[1] <= -10 and max(dS[0], dC[0]) <= 3 else "no sufficient reduction") + ("" if keep else ", wanted factor lost") + (f"; NOT TESTED (gradient ratio {100 * ratio[c, r]:.1f} %)" if ratio[c, r] < .05 else "")
        R[f"{c}|{r}"] = dict(whole=[g(e, r, unw(r), k) for k in KK], parts=part, highest=h, vs_start=dS, vs_control=dC, wanted=w, wanted_vs_start=wS, wanted_vs_control=wC, gradient_ratio=ratio.get((c, r)), verdict=v); L.append(f"| {T[c]} | {r} ({NAME[unw(r)]}) | {ff(R[f'{c}|{r}']['whole'])} | {ff(part.get('seen'))} | {ff(part.get('low'))} ({X[run][r]['directions_low']}) | **{ff(h)}** | {ff(dS, '+')} | {ff(dC, '+')} | {w:.1f}, {wS:+.1f} / {wC:+.1f} | {v} |")
L += ["", "**Kernel against linear penalty** (highest reading, B-nonlinear minus B-linear continuation, linear / MLP): " + "; ".join(f"{r} " + ff([x - y for x, y in zip(hi["kernel5", r], hi["linear5", r])], "+") for r in HEADS) + "."]
fr = max(abs(g(e, r, f, k, t) - g(("start", 0), r, f, k, t)) for e in E for r in ("h1", "h2") for f in ("R", FAC[r]) for k in KK for t in TT); R["encoder_max_probe_change"] = fr; L += ["", f"Largest probe change in the frozen encoders: {fr:.2f} points. Largest change of a frozen parameter: {max(v['frozen_max_parameter_change'] for q in C.values() for v in q['val']):.1g}."]
if a.tb:
    from torch.utils.tensorboard import SummaryWriter
    for c in CONF:
        w = SummaryWriter(os.path.join(a.dir, "tb", nm(c)), filename_suffix=".probes")
        for e in (("start", 0), (c, a.mid), (c, end)):
            for q in E[e]["probes"]:
                r, f, k = q.split("|"); [w.add_scalar(f"probe_{k}_{t}/{NAME[f]}_from_{r}", g(e, r, f, k, t), e[1]) for t in TT]
            [w.add_scalar(f"probe_fresh_critic_auc/{q}", v["auc"], e[1]) for q, v in E[e]["dependence"].items()]
        w.close()
open(os.path.join(a.dir, f"EXP51KERNEL_tables{a.tag}.md"), "w").write("\n".join(L) + "\n"); json.dump(R, open(os.path.join(a.dir, f"EXP51KERNEL_reading{a.tag}.json"), "w"), indent=1); print("\n".join(L))

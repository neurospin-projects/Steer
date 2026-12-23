"""Exp51 extension tables and prespecified reading (EXP51EXT_protocol_*.md).   python3 steer_v2/exp51_shared_variance/analyze51full.py      (--tb: also write the probes into TensorBoard, done once by the job)"""
import argparse
import json
import os

import numpy as np

P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); JZ = os.path.join(P, "icml_outputs", "jeanzay"); F_ = "exp48_red128_condmine_s42"
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=os.path.join(JZ, "exp51_shared_variance")); ap.add_argument("--ck", default=os.path.join(JZ, "checkpoints")); ap.add_argument("--tag", default=""); ap.add_argument("--start", default=F_)
ap.add_argument("--before", default=os.path.join(JZ, "exp48_conditional", "eval", F_ + ".json")); ap.add_argument("--mid", type=int, default=300); ap.add_argument("--tb", action="store_true"); a = ap.parse_args()
J = lambda *f: json.load(open(os.path.join(*f)))      # noqa: E731
FAC = {"r1": "U1", "r2": "U2", "u1": "U1", "u2": "U2", "h1": "U1", "h2": "U2"}; NAME = {"R": "shape", "U1": "deformation", "U2": "texture"}; KK = ("linear", "mlp"); CONF = ("control", "linear", "linear5", "white"); T = {"F": "F (start)", "control": "control", "linear": "B-linear", "linear5": "B-linear strong", "white": "B-whitened"}
HEADS = ("r1", "r2", "u1", "u2"); wanted = lambda r: "R" if r[0] == "r" else FAC[r]; unwanted = lambda r: FAC[r] if r[0] == "r" else "R"; nm = lambda c: f"exp51_full{a.tag}_{c}_s42"      # noqa: E731
pt = lambda d: d["points"]["C"]["0"]; E = {("F", 0): pt(J(a.before))}; C, H = {}, {}      # noqa: E731
for c in CONF:
    C[c] = J(a.ck, nm(c), "config.json"); H[c] = J(a.ck, nm(c), "train_log.json"); end = C[c]["steps_done"]; E[c, a.mid] = pt(J(a.dir, "eval", f"{nm(c)}_at{a.mid}.json")); E[c, end] = pt(J(a.dir, "eval", nm(c) + ".json"))
V = {c: {v["step"]: v for v in C[c]["val"]} for c in CONF}; X = J(a.dir, "eval", f"EXP51EXT_escape{a.tag}.json"); g = lambda e, r, f, k, t="heldout": 100 * E[e]["probes"][f"{r}|{f}|{k}"][t]; pr = lambda e, r, f: " / ".join(f"{g(e, r, f, k):.1f}" for k in KK) + " [" + " / ".join(f"{g(e, r, f, k, 'test'):.1f}" for k in KK) + "]"      # noqa: E731
order = [("F", 0)] + [(c, s) for c in CONF for s in (a.mid, end)]; R = {}
L = ["# EXP51 extension tables: variance-based removal on all four heads, from Exp48 F, seed 42", "", "Linear / MLP, held-out 3,000 [test 200], %. Linear = primary. Chance: shape 6.7, deformation and texture 10.", "", "Groups (no labels): " + "; ".join(f"{k} use {v['source']}, K = {v['K']}" for k, v in C["white"]["groups"].items()) + "."]
for ttl, rs in (("Shared heads", ("r1", "r2")), ("Unique heads", ("u1", "u2")), ("Encoders (frozen)", ("h1", "h2"))):
    L += ["", f"## {ttl}", "", "| configuration | update | " + " | ".join(f"{NAME[f]} <- {r}" for r in rs for f in ("R", FAC[r])) + " |", "|---" * 6 + "|"] + [f"| {T[c]} | {s} | " + " | ".join(pr((c, s), r, f) for r in rs for f in ("R", FAC[r])) + " |" for c, s in order]
L += ["", "## Fresh critics (AUC), retrieval, geometry (held-out)", "", "| configuration | update | AUC u1, r2 | AUC u2, r1 | AUC u1, r1 | AUC u2, r2 | matched R@1 / R@10 | same shape P@1 | effective rank r1 / r2 / u1 / u2 | mean cosine r1 / r2 / u1 / u2 |", "|---" * 10 + "|"]
for e in order:
    x = E[e]; L.append(f"| {T[e[0]]} | {e[1]} | " + " | ".join(f"{x['dependence'][q]['auc']:.3f}" for q in ("u1|r2", "u2|r1", "u1|r1", "u2|r2")) + f" | {100 * x['retrieval']['1to2']['R1']:.1f} / {100 * x['retrieval']['1to2']['R10']:.1f} | {100 * x['retrieval']['1to2']['shapeP1']:.1f} | " + " / ".join(f"{x['geometry'][r]['erank']:.0f}" for r in HEADS) + " | " + " / ".join(f"{x['geometry'][r]['mean_cos']:.2f}" for r in HEADS) + " |")
KD = {"r": "within", "u": "between"}; L += ["", "## Variances and penalties (38,400 augmented training views)", "", "Unwanted variance = within groups for r, between groups for u. V = total.", "", "| configuration | update | head | unwanted variance | V | linear penalty | whitened penalty | directions below eps | below 100 eps | smallest / median / largest eigenvalue |", "|---" * 10 + "|"]
for c in CONF:
    for s in ((0, a.mid, end) if c == "control" else (a.mid, end)):
        v = V[c][s]; L += [f"| {T[c] if s else 'F (start)'} | {s} | {r} | {v[f'pool_variance_{KD[r[0]]}/{r}']:.4f} | {v[f'pool_variance_total/{r}']:.4f} | {v[f'pool_penalty_linear/{r}']:.3f} | {v[f'pool_penalty_white/{r}']:.3f} | {v[f'escape_directions_below_eps/{r}']:.0f} | {v[f'escape_directions_below_100eps/{r}']:.0f} | {v[f'eig_min/{r}']:.1e} / {v[f'eig_median/{r}']:.1e} / {v[f'eig_max/{r}']:.1e} |" for r in HEADS]
L += ["", "## Do acquisition and removal cooperate?", "", "Cosine between the two gradients on each head (mean), and norm of the acquisition / weighted removal gradient over the last period. In the control, removal is measured with the linear penalty and not applied.", "", f"| configuration | head | cosine, updates 1-50 | 51-{a.mid} | after {a.mid} | norms |", "|---" * 6 + "|"]
for c in CONF:
    for r in HEADS:
        q = [[h for h in H[c] if lo < h["step"] <= hi] for lo, hi in ((0, 50), (50, a.mid), (a.mid, end))]; mean = lambda z, k: f"{np.mean([h[k] for h in z]):.2f}" if z else "-"; last = [z for z in q if z][-1]      # noqa: E731
        L.append(f"| {T[c]} | {r} | " + " | ".join(mean(z, f"grad_cos_acquisition_removal/{r}") for z in q) + f" | {np.mean([h[f'grad_acquisition/{r}'] for h in last]):.3f} / {np.mean([h[f'grad_removal_weighted/{r}'] for h in last]):.3f} |")
L += ["", "## Do low-variance directions escape? (final models)", "", f"Each head is split by variance: seen by the penalty (at least {X['cut']} eps) and low (below). The unwanted factor is then probed in each part, linear / MLP held-out.", "", "| configuration | head | low directions (below eps) | share of variance in low | unwanted, seen part | unwanted, low part | wanted, seen part | whitened penalty at eps 1e-4 / 1e-6 / 1e-8 |", "|---" * 8 + "|"]
for c, run in [("F", a.start)] + [(c, nm(c)) for c in CONF]:
    for r in HEADS:
        x = X["runs"][run][r]; v = V["control"][0] if c == "F" else V[c][end]; q = lambda part, f: " / ".join(f"{100 * x['probes'][f'{part}|{f}|{k}']['heldout']:.1f}" for k in KK) if f"{part}|{f}|linear" in x["probes"] else "-"      # noqa: E731
        R[f"escape|{c}|{r}"] = dict(directions_low=x["directions_low"], unwanted_seen=q("seen", unwanted(r)), unwanted_low=q("low", unwanted(r))); L.append(f"| {T[c]} | {r} | {x['directions_low']} ({x['directions_below_eps']}) | {x['variance_share_low']:.1e} | {q('seen', unwanted(r))} | {q('low', unwanted(r))} | {q('seen', wanted(r))} | {v[f'escape_white_at_eps_1e-04/{r}']:.3f} / {v[f'pool_penalty_white/{r}']:.3f} / {v[f'escape_white_at_eps_1e-08/{r}']:.3f} |")
L += ["", f"## Prespecified reading (update {end})", "", "Changes in points, linear / MLP held-out [linear test].", "", "| configuration | head | unwanted vs F | unwanted vs control | wanted vs F | wanted vs control | verdict |", "|---" * 7 + "|"]
ff = lambda v: f"{v[0]:+.1f} / {v[1]:+.1f} [{v[2]:+.1f}]"; d = lambda x, y, r, f: [g(x, r, f, k) - g(y, r, f, k) for k in KK] + [g(x, r, f, "linear", "test") - g(y, r, f, "linear", "test")]      # noqa: E731
for c in CONF[1:]:
    for r in HEADS:
        e, y, f0 = (c, end), ("control", end), ("F", 0); uF, uC, wF, wC = d(e, f0, r, unwanted(r)), d(e, y, r, unwanted(r)), d(e, f0, r, wanted(r)), d(e, y, r, wanted(r)); lin, mlp = max(uF[0], uC[0]) <= -15, max(uF[1], uC[1]) <= -10
        keep = g(e, r, "R", "linear") >= 95 if r[0] == "r" else min(wF[0], wC[0]) >= -3; ge = E[e]["geometry"][r]; col = ge["erank"] < 2 or ge["mean_cos"] > .95
        v = ("collapse" if col else "SUCCESS" if lin and mlp and keep else "removed, but wanted factor lost" if lin and mlp else "hidden from the linear probe only" if lin else "no sufficient reduction") + (", wanted factor lost" if not keep and not (lin and mlp) and not col else ""); ratio = float(np.median([h[f"grad_removal_weighted/{r}"] / h[f"grad_acquisition/{r}"] for h in H[c]])); v += f"; NOT TESTED (removal gradient {100 * ratio:.1f} % of acquisition)" if ratio < .05 and not v.startswith("SUCCESS") else ""; R[f"{c}|{r}"] = dict(gradient_ratio=ratio, unwanted_vs_F=uF, unwanted_vs_control=uC, wanted_vs_F=wF, wanted_vs_control=wC, verdict=v); L.append(f"| {T[c]} | {r} | {ff(uF)} | {ff(uC)} | {ff(wF)} | {ff(wC)} | {v} |")
fr = max(abs(g(e, r, f, k, t) - g(("F", 0), r, f, k, t)) for e in order for r in ("h1", "h2") for f in ("R", FAC[r]) for k in KK for t in ("heldout", "test")); R["encoder_max_probe_change"] = fr; L += ["", f"Largest probe change in the frozen encoders: {fr:.2f} points. Largest change of a frozen parameter: {max(v['frozen_max_parameter_change'] for c in CONF for v in C[c]['val']):.1g}."]
if a.tb:
    from torch.utils.tensorboard import SummaryWriter
    for c in CONF:
        w = SummaryWriter(os.path.join(a.dir, "tb", nm(c)), filename_suffix=".probes")
        for e in (("F", 0), (c, a.mid), (c, end)):
            for q in E[e]["probes"]:
                r, f, k = q.split("|"); [w.add_scalar(f"probe_{k}_{t}/{NAME[f]}_from_{r}", g(e, r, f, k, t), e[1]) for t in ("heldout", "test")]
            [w.add_scalar(f"probe_fresh_critic_auc/{q}", v["auc"], e[1]) for q, v in E[e]["dependence"].items()]
        w.close()
open(os.path.join(a.dir, f"EXP51EXT_tables{a.tag}.md"), "w").write("\n".join(L) + "\n"); json.dump(R, open(os.path.join(a.dir, f"EXP51EXT_reading{a.tag}.json"), "w"), indent=1); print("\n".join(L))

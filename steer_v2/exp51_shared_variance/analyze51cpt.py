"""Exp51 compactness extension: tables and prespecified reading (EXP51CPT_protocol_*.md).      python3 steer_v2/exp51_shared_variance/analyze51cpt.py"""
import argparse
import json
import os

import numpy as np

JZ = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "icml_outputs", "jeanzay"); ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=os.path.join(JZ, "exp51_shared_variance")); ap.add_argument("--ck", default=os.path.join(JZ, "checkpoints")); ap.add_argument("--tag", default=""); a = ap.parse_args()
J = lambda *f: json.load(open(os.path.join(*f))); KK, TT = ("linear", "mlp"), ("heldout", "test"); FAC = {"r1": "U1", "r2": "U2", "u1": "U1", "u2": "U2", "h1": "U1", "h2": "U2"}; NAME = {"R": "shape", "U1": "deformation", "U2": "texture"}      # noqa: E731
CC = ("start", "A", "B"); T = {"start": "start (Exp51BAL B)", "A": "A: continued unchanged", "B": "B: + compactness"}; SRC = {"start": "combobal", "A": "contA", "B": "contB"}; TG = {"start": "", "A": a.tag, "B": a.tag}
RUN = {(c, w): f"exp51_pca4{TG[c]}_{SRC[c]}_{x}_s42" for c in CC for w, x in (("before", "full"), ("after", "adaptive"))} | {("start", "saved"): "exp51_bal_combobal_s42", ("A", "saved"): f"exp51_cpt{a.tag}_control_s42", ("B", "saved"): f"exp51_cpt{a.tag}_compact_s42"}
E = {e: J(a.dir, "eval", n + ".json")["points"]["C"]["0"] for e, n in RUN.items()}; X = J(a.dir, "eval", f"EXP51CPT_escape{a.tag}.json")["runs"]; BD = J(a.dir, "eval", f"EXP51CPT_bands{a.tag}.json"); PC = {c: J(a.ck, RUN[c, "after"], "config.json")["pca"] for c in CC}; CF = {c: J(a.ck, RUN[c, "saved"], "config.json") for c in "AB"}; H = {c: J(a.ck, RUN[c, "saved"], "train_log.json") for c in "AB"}
g = lambda e, r, f, k, t="heldout": 100 * E[e]["probes"][f"{r}|{f}|{k}"][t]; ff = lambda z: " / ".join(f"{v:.1f}" for v in z); pr = lambda e, r, f: ff([g(e, r, f, k) for k in KK]) + " [" + ff([g(e, r, f, k, "test") for k in KK]) + "]"; row = lambda n: "|---" * n + "|"      # noqa: E731
R, V = {}, {}; L = ["# EXP51 compactness on the unique heads: tables, seed 42", "", "Linear / MLP, held-out 3,000 [test 200], %. Linear = primary. Chance: shape 6.7, deformation and texture 10. Encoders, r1 and r2 are frozen.", "", "**saved** = original coordinates; **before** = all 128 components in PCA coordinates (the same function); **after** = adaptive PCA, 99.5 %.", "", "## Components kept", "", "| model | r1, r2 | u1 | u2 | u1 at 90 / 95 / 99 % | u2 at 90 / 95 / 99 % |", row(6)]
L += [f"| {T[c]} | {p['k']} | **{p['u1']['k']}** | **{p['u2']['k']}** | " + " | ".join(" / ".join(str(p[u]["k_at"][t]) for t in ("0.9", "0.95", "0.99")) for u in ("u1", "u2")) + " |" for c, p in PC.items()]
for rs in (("u1", "u2"), ("r1", "r2")):
    L += ["", f"## {'Unique' if rs[0] == 'u1' else 'Shared'} heads", "", "| model | stage | " + " | ".join(f"{NAME[f]} <- {r}" for r in rs for f in ("R", FAC[r])) + " |", row(6)] + [f"| {T[c]} | {w} | " + " | ".join(pr((c, w), r, f) for r in rs for f in ("R", FAC[r])) + " |" for c in CC for w in ("saved", "before", "after")]
L += ["", "## Strongest leakage and verdicts", "", "Highest reading of the unwanted factor over the whole head, its directions with variance >= 1e-4 and those below.", "", "| model | stage | head | strongest leakage | wanted factor | verdict |", row(6)]
for c in CC:
    for w in ("before", "after"):
        for r in ("u1", "u2", "r1", "r2"):
            un = r[0] == "u"; f, want = ("R", FAC[r]) if un else (FAC[r], "R"); hi = {t: [max([g((c, w), r, f, k, t)] + [100 * X[RUN[c, w]][r]["probes"][q][t] for p in ("seen", "low") if (q := f"{p}|{f}|{k}") in X[RUN[c, w]][r]["probes"]]) for k in KK] for t in TT}; h = V[c, w, r] = hi["heldout"]; sh = [g((c, w), r, want, k) for k in KK]
            if un:
                s0, w0 = V["start", "before", r], g(("start", "before"), r, want, "linear"); v = "start" if (c, w) == ("start", "before") else ("near chance" if max(h) <= 20 else "reduced" if h[1] - s0[1] <= -10 and h[0] - s0[0] <= 3 else "no sufficient reduction") + ("" if sh[0] - w0 >= -3 else ", wanted factor lost")
            else:
                v = ("at chance" if max(h) <= 12.5 else "near chance" if max(h) <= 20 else "above") + ("" if sh[0] >= 97 else ", shape lost")
            R[f"{c}|{w}|{r}"] = dict(leakage=hi, wanted=sh, verdict=v); L.append(f"| {T[c]} | {w} | {r} | **{ff(h)}** [{ff(hi['test'])}] | {ff(sh)} | {v} |")
L += ["", "## Main question: is PCA effective on the unique heads?", "", "Effective: strongest shape leakage falls by at least 10 points with the MLP from before to after, does not rise by more than 3 with the linear probe, and the wanted factor loses at most 3 (linear). Supported: effective in B, not in A, and after PCA B is at least 10 points below A (MLP) with the wanted factor at most 3 below the start.", "", "| head | model | leakage, after - before | wanted, after - before | PCA effective |", row(5)]
for r in ("u1", "u2"):
    for c in CC:
        d, e = ([y - x for x, y in zip(*z)] for z in ((V[c, "before", r], V[c, "after", r]), (R[f"{c}|before|{r}"]["wanted"], R[f"{c}|after|{r}"]["wanted"]))); ok = R[f"{c}|effective|{r}"] = bool(d[1] <= -10 and d[0] <= 3 and e[0] >= -3); L.append(f"| {r} | {T[c]} | " + " | ".join(" / ".join(f"{v:+.1f}" for v in z) for z in (d, e)) + f" | {'yes' if ok else 'no'} |")
    gap = V["B", "after", r][1] - V["A", "after", r][1]; kept = "wanted factor lost" not in R[f"B|after|{r}"]["verdict"]; R[f"supported|{r}"] = bool(R[f"B|effective|{r}"] and not R[f"A|effective|{r}"] and gap <= -10 and kept); R[f"success|{r}"] = bool(max(V["B", "after", r]) <= 20 and kept)
L += ["", "| head | B - A after PCA: leakage (linear / MLP) | hypothesis supported | unique head clean (both probes <= 20, wanted kept) |", row(4)] + [f"| {r} | " + " / ".join(f"{y - x:+.1f}" for x, y in zip(V["A", "after", r], V["B", "after", r])) + f" | **{'yes' if R[f'supported|{r}'] else 'no'}** | {'yes' if R[f'success|{r}'] else 'no'} |" for r in ("u1", "u2")]
L += ["", "## Where the information is along the spectrum", "", "Dominant = components holding 90 % of the variance; middle = 90 to 99.5 %; discarded = what adaptive PCA removes.", "", "| head | model | band | components | shape | wanted factor |", row(6)]
for r in ("u1", "u2"):
    for c in CC:
        q = BD[RUN[c, "before"]][r]; n = {"dominant": q["k90"], "middle": q["k995"] - q["k90"], "discarded": 128 - q["k995"]}
        for b, m in n.items():
            if f"{b}|R|linear" in q["probes"]:
                L.append(f"| {r} | {T[c]} | {b} | {m} | " + " | ".join(ff([100 * q["probes"][f"{b}|{f}|{k}"]["heldout"] for k in KK]) + " [" + ff([100 * q["probes"][f"{b}|{f}|{k}"]["test"] for k in KK]) + "]" for f in ("R", FAC[r])) + " |")
L += ["", "## Mining (labels used only for these scores)", "", "| head | groups | partners per image | precision | shape differs | descriptor similarity | distinct partners | lowest class precision |", row(8)]
for u, q in CF["B"]["mining"].items():
    L.append(f"| {u} | {q['K']} | {q['partners']} | {100 * q['LOGGED_precision']:.1f} | {100 * q['LOGGED_shape_differs']:.1f} | {q['similarity']:.3f} | {q['distinct_partners']} | {100 * min(q['LOGGED_precision_by_class']):.1f} |")
L += ["", "## Gradients (medians over the logged updates; first 200 / last 200)", "", "In A the compactness is monitored, not applied.", "", "| head | model | removal / acquisition | compactness / acquisition | cos acquisition, compactness | cos removal, compactness | cos acquisition, removal | coefficients removal; compactness (last) |", row(8)]
for u in ("u1", "u2"):
    for c in "AB":
        z = lambda n: " / ".join(f"{np.median([h[f'{n}/{u}'] for h in part]):+.2f}" for part in ([h for h in H[c] if h["step"] <= 200], [h for h in H[c] if h["step"] > H[c][-1]["step"] - 200]))      # noqa: E731
        L.append(f"| {u} | {T[c]} | " + " | ".join(z(n) for n in ("ratio_removal", "ratio_compactness", "cos_acquisition_compactness", "cos_removal_compactness", "cos_acquisition_removal")) + f" | {H[c][-1][f'coefficient_removal/{u}']:.1f}; {H[c][-1][f'coefficient_compactness/{u}']:.3f} |")
L += ["", "## Training monitors (first -> last)", "", "| head | model | compactness (random partners) | kernel penalty (random groups) | effective rank | k at 99.5 % | L_U |", row(7)]
for u in ("u1", "u2"):
    for c in "AB":
        s, e = CF[c]["val"][0], CF[c]["val"][-1]; L.append(f"| {u} | {T[c]} | {s[f'compact/{u}']:.3f} -> {e[f'compact/{u}']:.3f} ({e[f'compact_random_partners/{u}']:.2f}) | {s[f'kernel_penalty/{u}']:.4f} -> {e[f'kernel_penalty/{u}']:.4f} ({e[f'kernel_penalty_shuffled/{u}']:.4f}) | {s[f'erank/{u}']:.0f} -> {e[f'erank/{u}']:.0f} | {s[f'k_99.5/{u}']:.0f} -> {e[f'k_99.5/{u}']:.0f} | {H[c][0][f'loss/L_{u.upper()}']:.3f} -> {H[c][-1][f'loss/L_{u.upper()}']:.3f} |")
L += ["", "## Fresh critics (held-out AUC)", "", "| model | stage | u1, r2 | u2, r1 |", row(4)] + [f"| {T[c]} | {w} | {E[c, w]['dependence']['u1|r2']['auc']:.3f} | {E[c, w]['dependence']['u2|r1']['auc']:.3f} |" for c in CC for w in ("before", "after")]
fr = max(abs(g((c, "saved"), r, f, k, t) - g(("start", "saved"), r, f, k, t)) for c in "AB" for r in ("h1", "h2", "r1", "r2") for f in ("R", FAC[r]) for k in KK for t in TT); R["frozen_max_probe_change"] = fr; L += ["", f"Largest probe change in the frozen encoders and shared heads: {fr:.2f} points."]
open(os.path.join(a.dir, f"EXP51CPT_tables{a.tag}.md"), "w").write("\n".join(L) + "\n"); json.dump(R, open(os.path.join(a.dir, f"EXP51CPT_reading{a.tag}.json"), "w"), indent=1); print("\n".join(L))

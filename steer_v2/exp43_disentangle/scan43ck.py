"""Exp43 follow-up: recover an informative checkpoint. Reads existing evalfast (+ mon42 when present) outputs of the
Exp27 / Exp29 / Exp42 checkpoints at the centroid with the exact Exp43 probing protocol (same evalfast probes, splits,
MLP; held-out and test), and ranks checkpoints by the accessibility of BOTH unique factors in their own unique heads.
    python3 scan43ck.py --jz <icml_outputs/jeanzay> [--extra-eval DIR ...]
Labels are read only from the evaluation outputs (held-out / test).
"""
import argparse
import glob
import json
import os
import re
from collections import defaultdict

import numpy as np

CEN = "(0.333,0.333,0.333)"
FAC = {"R": "shape", "U1": "deformation", "U2": "texture"}
STRONG = 50.0  # prespecified: a unique factor is "strongly accessible" if its own unique head reads it at >= 50 % held-out (chance 10)


def lin(e, rep, f, split):
    x = e["points"].get(CEN, {}).get("acc", {}).get(f"{rep}|{f}")
    return None if x is None else 100 * x[split]


def mlp(e, rep, f):
    x = e.get("mlp", {}).get(CEN, {}).get(f"{rep}|{f}")
    return None if x is None else 100 * x


def mon(m):
    if m is None:
        return {}
    p = m.get("points", {}); p = p.get("C") or p.get("pinned") or p.get(CEN) or {}
    acc, sd, er = p.get("accessibility", {}), p.get("ssl_dependence", {}), p.get("erank", {})
    return {"r1|U1": acc.get("r1|U1"), "r2|U2": acc.get("r2|U2"), "auc_u1r2": sd.get("u1|r2", {}).get("auc"),
            "auc_u2r1": sd.get("u2|r1", {}).get("auc"), "erank_u1": er.get("u1"), "erank_u2": er.get("u2")}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--jz", required=True); ap.add_argument("--extra-eval", nargs="*", default=[])
    ap.add_argument("--out", default=None); a = ap.parse_args()
    evs = glob.glob(os.path.join(a.jz, "exp40_41/**/exp2[79]*__final.json"), recursive=True) + \
        glob.glob(os.path.join(a.jz, "exp42_factorcl/**/eval/exp42*__final.json"), recursive=True) + \
        glob.glob(os.path.join(a.jz, "exp43_disentangle/*/eval/exp29_fixed_exp43A*__final.json")) + \
        glob.glob(os.path.join(a.jz, "exp43_disentangle/ckscan/eval/exp*__final.json"))
    for d in a.extra_eval:
        evs += glob.glob(os.path.join(d, "exp2[79]*__final.json")) + glob.glob(os.path.join(d, "exp42*__final.json"))
    mons = {os.path.basename(p)[6:].replace("__final.json", ""): p for p in glob.glob(os.path.join(a.jz, "**/mon42_exp*__final.json"), recursive=True)}
    for d in a.extra_eval:
        mons.update({os.path.basename(p)[6:].replace("__final.json", ""): p for p in glob.glob(os.path.join(d, "..", "mon42", "mon42_exp*__final.json"))})
    rows = {}
    for p in sorted(evs):
        run = os.path.basename(p).replace("__final.json", "")
        if "_eqA05_" in run or "_eqB_" in run:  # 10-epoch dry-run equivalence checks, not trained models
            continue
        e = json.load(open(p))
        r = dict(run=run, src=os.path.relpath(p, a.jz))
        for split in ("heldout", "test"):
            for rep, f in (("u1", "U1"), ("u2", "U2"), ("u1", "R"), ("u2", "R"), ("h1", "U1"), ("h2", "U2"), ("r1", "U1"), ("r2", "U2")):
                r[f"{split}:{rep}|{f}"] = lin(e, rep, f, split)
        for rep, f in (("u1", "U1"), ("u2", "U2"), ("u1", "R"), ("u2", "R"), ("h1", "U1"), ("h2", "U2")):
            r[f"mlp:{rep}|{f}"] = mlp(e, rep, f)
        mm = mon(json.load(open(mons[run]))) if run in mons else {}
        r.update({f"mon:{k}": v for k, v in mm.items()})
        rows[run] = r
    # group by config (strip seed)
    grp = defaultdict(list)
    for run, r in rows.items():
        grp[re.sub(r"_s4\d$", "", run)].append(r)

    def agg(rs, k):
        v = [x[k] for x in rs if x.get(k) is not None]
        return (np.mean(v), np.std(v), len(v)) if v else (None, None, 0)

    def ms(t, f="{:.1f}"):
        m, s, n = t
        return "—" if m is None else f.format(m) + (f" ± {f.format(s)}" if n > 1 else "")

    def score(rs):  # min over the two unique factors of the held-out seed-mean in their own unique head
        d, t = agg(rs, "heldout:u1|U1")[0], agg(rs, "heldout:u2|U2")[0]
        return -1 if None in (d, t) else min(d, t)

    order = sorted(grp, key=lambda g: -score(grp[g]))
    L = ["# Exp43 follow-up: checkpoint scan for both unique factors (centroid; Exp43 evalfast protocol; seed mean ± sd)\n",
         f"Strong accessibility (prespecified): own unique head ≥ {STRONG:.0f} % held-out linear for BOTH deformation ← u1 and texture ← u2. Chance 10 %.\n",
         "\n## Linear probes, held-out (3000)\n",
         "| config | n | deform←u1 | texture←u2 | shape←u1 | shape←u2 | deform←h1 | texture←h2 | deform←r1 | texture←r2 | both strong |\n|---|---|---|---|---|---|---|---|---|---|---|"]
    for g in order:
        rs = grp[g]; k = lambda x: agg(rs, "heldout:" + x)
        strong = all((x["heldout:u1|U1"] or 0) >= STRONG and (x["heldout:u2|U2"] or 0) >= STRONG for x in rs)
        L.append(f"| {g} | {len(rs)} | " + " | ".join(ms(k(x)) for x in ("u1|U1", "u2|U2", "u1|R", "u2|R", "h1|U1", "h2|U2", "r1|U1", "r2|U2")) +
                 f" | {'**yes (all seeds)**' if strong else 'no'} |")
    L.append("\n## Linear probes, test (200)\n")
    L.append("| config | deform←u1 | texture←u2 | shape←u1 | shape←u2 | deform←h1 | texture←h2 |\n|---|---|---|---|---|---|---|")
    for g in order:
        rs = grp[g]; L.append(f"| {g} | " + " | ".join(ms(agg(rs, "test:" + x)) for x in ("u1|U1", "u2|U2", "u1|R", "u2|R", "h1|U1", "h2|U2")) + " |")
    L.append("\n## Nonlinear (MLP) probes, held-out\n")
    L.append("| config | deform←u1 | texture←u2 | shape←u1 | shape←u2 | deform←h1 | texture←h2 |\n|---|---|---|---|---|---|---|")
    for g in order:
        rs = grp[g]; L.append(f"| {g} | " + " | ".join(ms(agg(rs, "mlp:" + x)) for x in ("u1|U1", "u2|U2", "u1|R", "u2|R", "h1|U1", "h2|U2")) + " |")
    L.append("\n## mon42 (where available): shared-head unique leakage, fresh-critic dependence, effective rank\n")
    L.append("| config | deform←r1 | texture←r2 | AUC u1·r2 | AUC u2·r1 | erank u1 | erank u2 |\n|---|---|---|---|---|---|---|")
    for g in order:
        rs = grp[g]
        if agg(rs, "mon:auc_u1r2")[2] == 0:
            continue
        L.append(f"| {g} | {ms(agg(rs, 'mon:r1|U1'))} | {ms(agg(rs, 'mon:r2|U2'))} | {ms(agg(rs, 'mon:auc_u1r2'), '{:.3f}')} | "
                 f"{ms(agg(rs, 'mon:auc_u2r1'), '{:.3f}')} | {ms(agg(rs, 'mon:erank_u1'), '{:.0f}')} | {ms(agg(rs, 'mon:erank_u2'), '{:.0f}')} |")
    L.append("\n## Per seed (held-out linear, own unique heads)\n")
    L.append("| run | deform←u1 | texture←u2 | min | source |\n|---|---|---|---|---|")
    for run in sorted(rows, key=lambda r: -min(rows[r]["heldout:u1|U1"] or 0, rows[r]["heldout:u2|U2"] or 0)):
        r = rows[run]; d, t = r["heldout:u1|U1"], r["heldout:u2|U2"]
        L.append(f"| {run} | {d:.1f} | {t:.1f} | {min(d, t):.1f} | {r['src'].split('/')[0]} |")
    out = a.out or os.path.join(a.jz, "exp43_disentangle", "ckscan")
    os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "EXP43_ckscan_tables.md"), "w").write("\n".join(L) + "\n")
    json.dump(rows, open(os.path.join(out, "EXP43_ckscan_rows.json"), "w"), indent=1)
    print("\n".join(L)); print("->", out)


if __name__ == "__main__":
    main()

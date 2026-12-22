"""Exp43 analysis: information-probing matrix, dependence, trajectory and the prespecified readings of
EXP43_protocol_frozen_stageA_then_head_only_constrained_HSIC.md (section 6). Labels are used only here, on held-out data.
    python3 analyze43.py --root <icml_outputs/.../exp43_disentangle/DATE> --ck <checkpoints dir>
"""
import argparse
import glob
import json
import os

import numpy as np

CEN = "(0.333,0.333,0.333)"
RUNS = {"Stage A": "exp29_fixed_exp43A_C_s42", "B control": "exp43_Bcontrol_s42", "B hsic": "exp43_Bhsic_s42"}
REPS = ("h1", "h2", "r1", "r2", "u1", "u2")
FAC = {"R": "shape", "U1": "deformation", "U2": "texture"}
SNAPS = ("ep000", "ep006", "ep018", "ep030", "final")


def jl(p):
    return json.load(open(p)) if os.path.exists(p) else None


def lin(e, rep, f, split="heldout"):
    x = (e or {}).get("points", {}).get(CEN, {}).get("acc", {}).get(f"{rep}|{f}")
    return None if x is None else 100 * x[split]


def mlp(e, rep, f):
    x = (e or {}).get("mlp", {}).get(CEN, {}).get(f"{rep}|{f}")
    return None if x is None else 100 * x


def fmt(x, f="{:.1f}"):
    return "—" if x is None else f.format(x)


def mpt(m):  # mon42 stores fixed-centroid models under "pinned"
    pts = (m or {}).get("points", {})
    return pts.get("C") or pts.get("pinned") or {}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--ck", required=True); a = ap.parse_args()
    E = {k: jl(os.path.join(a.root, "eval", f"{r}__final.json")) for k, r in RUNS.items()}
    M = {k: jl(os.path.join(a.root, "mon42", f"mon42_{r}__final.json")) for k, r in RUNS.items()}
    S = {k: {w: jl(os.path.join(a.root, "eval_snap", f"{r}__{w}.json")) for w in SNAPS} for k, r in RUNS.items() if k != "Stage A"}
    for k in S:
        S[k]["final"] = E[k]
    BL = {k: jl(os.path.join(a.ck, r, "stageB_log.json")) for k, r in RUNS.items() if k != "Stage A"}
    BC = {k: jl(os.path.join(a.ck, r, "config.json")) for k, r in RUNS.items()}
    L = ["# Exp43 tables (Trifeature V2, seed 42 pilot; probes at the centroid; factor labels on held-out data only)\n"]
    for split in ("heldout", "test"):
        L.append(f"\n## Information-probing matrix, linear probe ({split}; %; chance 10)\n")
        L.append("| representation | " + " | ".join(f"{FAC[f]} A / ctrl / hsic" for f in FAC) + " |\n|---|---|---|---|")
        for rep in REPS:
            L.append(f"| {rep} | " + " | ".join(" / ".join(fmt(lin(E[k], rep, f, split)) for k in RUNS) for f in FAC) + " |")
    L.append("\n## Nonlinear (MLP) probe (held-out %; MLP probes exist for h and u only)\n")
    L.append("| representation | " + " | ".join(f"{FAC[f]} A / ctrl / hsic" for f in FAC) + " |\n|---|---|---|---|")
    for rep in ("h1", "h2", "u1", "u2"):
        L.append(f"| {rep} | " + " | ".join(" / ".join(fmt(mlp(E[k], rep, f)) for k in RUNS) for f in FAC) + " |")
    # dependence
    L.append("\n## Independent dependence diagnostics (held-out)\n")
    L.append("| run | fresh-critic AUC u1·r2 | u2·r1 | u1·r1 | u2·r2 | erank u1 | erank u2 | evalfast CKA m1 / m2 | HSIC/null m1 / m2 |\n|---|---|---|---|---|---|---|---|---|")
    for k in RUNS:
        c = mpt(M[k])
        sd = c.get("ssl_dependence", {})
        sep = (E[k] or {}).get("separation", {}).get(CEN, {})
        L.append(f"| {k} | " + " | ".join(fmt(sd.get(p, {}).get("auc"), "{:.3f}") for p in ("u1|r2", "u2|r1", "u1|r1", "u2|r2")) +
                 f" | {fmt(c.get('erank', {}).get('u1'), '{:.0f}')} | {fmt(c.get('erank', {}).get('u2'), '{:.0f}')} | "
                 f"{fmt(sep.get('m1', {}).get('cka'), '{:.3f}')} / {fmt(sep.get('m2', {}).get('cka'), '{:.3f}')} | "
                 f"{fmt(sep.get('m1', {}).get('hsic', {}).get('ratio'), '{:.1f}')} / {fmt(sep.get('m2', {}).get('hsic', {}).get('ratio'), '{:.1f}')} |")
    L.append("\nValidation nHSIC (median-bandwidth, independent of the training kernels) at the last Stage B epoch, with the shuffled floor:\n")
    L.append("| run | u1·r2 | shuffled | u2·r1 | shuffled | linear CKA u1·r2 / u2·r1 | cross-modal retrieval r1→r2 | u1 a→b | u2 a→b |\n|---|---|---|---|---|---|---|---|---|")
    first = {}
    for k, lg in BL.items():
        if not lg:
            continue
        for tag, row in (("epoch 1", lg[0]), ("final", lg[-1])):
            first.setdefault(k, lg[0])
            L.append(f"| {k} ({tag}) | {fmt(row.get('dependence/nHSIC_u1_r2'), '{:.4f}')} | {fmt(row.get('dependence/nHSIC_shuffled_u1_r2'), '{:.4f}')} | "
                     f"{fmt(row.get('dependence/nHSIC_u2_r1'), '{:.4f}')} | {fmt(row.get('dependence/nHSIC_shuffled_u2_r1'), '{:.4f}')} | "
                     f"{fmt(row.get('dependence/linCKA_u1_r2'), '{:.3f}')} / {fmt(row.get('dependence/linCKA_u2_r1'), '{:.3f}')} | "
                     f"{fmt(row.get('retrieval/cross_modal_r1_to_r2'), '{:.3f}')} | {fmt(row.get('retrieval/unimodal_u1_a_to_b'), '{:.3f}')} | {fmt(row.get('retrieval/unimodal_u2_a_to_b'), '{:.3f}')} |")
    # trajectory
    L.append("\n## Trajectory (held-out linear %, Stage B checkpoints 0 / 10 / 30 / 50 / 100 %)\n")
    L.append("| arm | checkpoint | shape←u1 | deform←u1 | shape←u2 | texture←u2 |\n|---|---|---|---|---|---|")
    for k, ss in S.items():
        for w, e in ss.items():
            L.append(f"| {k} | {w} | {fmt(lin(e, 'u1', 'R'))} | {fmt(lin(e, 'u1', 'U1'))} | {fmt(lin(e, 'u2', 'R'))} | {fmt(lin(e, 'u2', 'U2'))} |")
    # constraint
    cb = (BC.get("B hsic") or {}).get("stage_b", {})
    lgh = BL.get("B hsic") or []
    L.append("\n## Constraint (hsic arm)\n")
    if cb:
        cal = cb["calibration"]
        L.append(f"- calibration: sigma {json.dumps({k: round(v, 3) for k, v in cal['sigma'].items()})}; observed D at Stage A "
                 f"{json.dumps({k: round(v, 4) for k, v in cal['observed_mean'].items()})}; shuffled null mean {json.dumps({k: round(v, 4) for k, v in cal['null_mean'].items()})}; "
                 f"eps = null q95 {json.dumps({k: round(v, 4) for k, v in cal['null_q95'].items()})}")
        L.append(f"- final beta {json.dumps({k: round(v, 3) for k, v in cb['final_beta'].items()})}; satisfaction over the last 10 % of updates "
                 f"{json.dumps({k: round(v, 3) for k, v in cb['satisfaction_last10pct'].items()})}")
    # verdicts
    V = {}
    for k, own in (("U1", "u1"), ("U2", "u2")):
        A_, C_, H_ = (lin(E[x], own, k) for x in RUNS)
        sA, sC, sH = (lin(E[x], own, "R") for x in RUNS)
        if None in (A_, C_, H_, sA, sC, sH):
            V[k] = "incomplete"; continue
        informative = A_ >= 30 and sA >= 30
        s1 = sH <= sA - 10 and sH <= sC - 10
        s2 = H_ >= A_ - 3 and H_ >= C_ - 3
        mh = mpt(M["B hsic"]); mc = mpt(M["B control"])
        oth = "r2" if k == "U1" else "r1"
        erh, erc = mh.get("erank", {}).get(own), mc.get("erank", {}).get(own)
        lh, lc = (BL["B hsic"] or [{}])[-1], (BL["B control"] or [{}])[-1]
        cos_h, dead_h = lh.get(f"health_{own}/mean_pairwise_cos"), lh.get(f"health_{own}/dead_frac")
        collapse = (H_ < C_ - 3) and ((erh is not None and erc is not None and erh < 0.5 * erc) or (cos_h or 0) > 0.9 or (dead_h or 0) > 0.5)
        auc_h, auc_c = mh.get("ssl_dependence", {}).get(f"{own}|{oth}", {}).get("auc"), mc.get("ssl_dependence", {}).get(f"{own}|{oth}", {}).get("auc")
        nh, nc, fl = lh.get(f"dependence/nHSIC_{own}_{oth}"), lc.get(f"dependence/nHSIC_{own}_{oth}"), lc.get(f"dependence/nHSIC_shuffled_{own}_{oth}")
        s4 = None not in (auc_h, auc_c, nh, nc, fl) and auc_h < auc_c and (nc - nh) >= 0.2 * (nc - fl)
        sat = cb.get("satisfaction_last10pct", {}).get(k)
        b_end = cb.get("final_beta", {}).get(k)
        b75 = lgh[int(0.75 * (len(lgh) - 1))]["beta"][k] if lgh else None
        met = sat is not None and sat >= 0.5
        runaway = None not in (b_end, b75) and b_end > 2 * b75 and not met
        cls = ("UNINFORMATIVE (gate)" if not informative else "SUCCESS" if (s1 and s2 and not collapse and s4)
               else "NEGATIVE" if ((nh is not None and nc is not None and nh < nc) and (not s2 or collapse)) else "INEFFECTIVE" if not s1 else "INCOMPLETE SUCCESS")
        V[k] = dict(informative=informative, S1_removes_shape=s1, S2_keeps_unique=s2, S3_no_collapse=not collapse, S4_independent_dep=s4,
                    constraint_met=met, beta_runaway=runaway, classification=cls,
                    numbers=dict(own_A=A_, own_ctrl=C_, own_hsic=H_, shape_A=sA, shape_ctrl=sC, shape_hsic=sH, auc_ctrl=auc_c, auc_hsic=auc_h,
                                 nhsic_ctrl=nc, nhsic_hsic=nh, nhsic_floor=fl, erank_ctrl=erc, erank_hsic=erh))
    sel = {f"{FAC[f]}<-{r}": lin(E["B hsic"], r, f) for r, f in (("r1", "U1"), ("r2", "U2"))}
    V["shared_selective"] = dict(values=sel, selective=all(v is not None and v <= 30 for v in sel.values()))
    drift = [r for r in BL.values() if r]
    V["S5_frozen"] = "aborts on any non-zero drift; run completed" if all(drift) else "incomplete"
    L.append("\n# Prespecified readings (protocol section 6)\n")
    for k, v in V.items():
        L.append(f"- **{k}**: {json.dumps(v)}")
    out = os.path.join(a.root, "summary"); os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "EXP43_tables.md"), "w").write("\n".join(L) + "\n")
    json.dump(V, open(os.path.join(out, "EXP43_verdicts.json"), "w"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    main()

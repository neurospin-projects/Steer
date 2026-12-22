"""Exp42 STEER-FactorCL-C1 -- analysis of the six final questions (Trifeature only).

Inputs: <root42>/eval/*.json, <root42>/eval_snap/*.json, <root42>/mon42/*.json (FCL runs + mon42 of references) and
<root40>/eval/*.json (references evaluated with the same evalfast: STEER V2.0, NoCLUB, Exp40 F05h, fixed specialists).
Writes <root42>/summary/EXP42_FCL_tables.md and EXP42_FCL_verdicts.json.

Conventions (from analyze38.py): primary split held-out 3000, test 200 reported next to it; final weights; factors shape (R),
deformation (U1), texture (U2); encoder level h1 -> U1, h2 -> U2, fusedR -> R; head level u1 -> U1, u2 -> U2.
"Seed-robust" = mean AND >= 2 of 3 seeds.

PRESPECIFIED READINGS (pilot thresholds set by the user in the Exp42 "Go A-C" decision, before any Exp42 training result):
  Q1 CRITIC_RELIABLE   online critic held-out AUC >= 0.75 AND cos(online grad, refit grad) >= 0.5 at the centroid on the final
                       checkpoint, both directions (C12, C21), seed-robust.   (B1 reference: AUC 0.58-0.64, cos ~ 0.00)
  Q2 REDUCES_SHARED    shape accessibility from u1 and u2 at the centroid lower than NoCLUB by >= 10 pp, seed-robust, AND
                       SSL-level dependence (fresh critic AUC on u_k vs r_other) lower than NoCLUB (no 'hiding' in the heads)
  Q3 PRESERVES_UNIQUE  centroid u1 -> deformation and u2 -> texture >= NoCLUB - 2 pp (no quality loss)
  Q4 SPECIALISES_f     ENCODER-level own vertex - centroid >= 3 pp, seed-robust (positive in >= 2/3 seeds)
  Q5 RECOVERS_f        own-vertex ENCODER accuracy >= fixed specialist - 2 pp (and reported as fraction of the specialist gap
                       over the centroid)
  Q6 CONSISTENT        each of the above holds in >= 2/3 seeds (reported per seed)
  NONCOLLAPSED         erank(u_k) >= 50 % of NoCLUB's at the centroid, both modalities, every seed
    python3 steer_v2/exp42_factorcl/analyze42fcl.py --root42 <exp42 dir> --root40 <exp40_41 dir>
"""
import argparse
import collections
import glob
import json
import os
import re

import numpy as np
from scipy.stats import spearmanr

GRID = [(i / 4, j / 4, (4 - i - j) / 4) for i in range(5) for j in range(5 - i)]
KEY = lambda l: "(" + ",".join(f"{x:.3f}" for x in l) + ")"                     # noqa: E731
V = {"R": (1.0, 0.0, 0.0), "U1": (0.0, 1.0, 0.0), "U2": (0.0, 0.0, 1.0)}; CEN = (1 / 3, 1 / 3, 1 / 3)
PTS = list(V.items()) + [("C", CEN)]
FCL = "exp42_cond_fclc1"
ARMS = {"STEER-FactorCL-C1": FCL, "STEER V2.0 (CLUB C0)": "exp27_cond_d9600unifullexcl", "NoCLUB": "exp29_cond_unifullexcl_club0",
        "Exp40 F05h (C0, beta 0.5, cap)": "exp40_cond_F05h"}
# routed adapter specialists (Exp29 S_*), the only specialists with evalfast outputs; Exp29 plain specialists P_* use another probe protocol
FIXED = {"R": "exp29_fixed_unifullexcl_R", "U1": "exp29_fixed_unifullexcl_U1", "U2": "exp29_fixed_unifullexcl_U2", "C": "exp29_fixed_unifullexcl_C"}
LEVELS = {"encoder": {"R": "fusedR", "U1": "h1", "U2": "h2"}, "head": {"R": "fusedR", "U1": "u1", "U2": "u2"}}
SNAPS = ["ep000", "ep020", "ep060", "ep100", "final"]


def ms(x, f="{:.1f}"):
    x = [v for v in x if v is not None and np.isfinite(v)]
    return "—" if not x else (f.format(np.mean(x)) + (" ± " + f.replace("+", "").format(np.std(x, ddof=1)) if len(x) > 1 else ""))


def robust(vals, ok):
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return bool(vals) and bool(ok(np.mean(vals))) and sum(bool(ok(v)) for v in vals) >= min(2, len(vals))


def acc(r, lam, rep, f, split="heldout"):
    p = r["points"].get(KEY(lam)) if lam is not None else next(iter(r["points"].values()))
    x = None if p is None else p["acc"].get(f"{rep}|{f}")
    return None if x is None else 100 * x[split]


def load(pattern):
    by = collections.defaultdict(list)
    for f in sorted(glob.glob(pattern)):
        r = json.load(open(f)); by[(re.sub(r"_s4[234]$", "", r["run"]), r["which"])].append(r)
    return by


def g(d, path):
    for k in path.split("/"):
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    return d


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root42", required=True); ap.add_argument("--root40", required=True); a = ap.parse_args()
    E = load(os.path.join(a.root42, "eval", "*.json")); E.update(load(os.path.join(a.root40, "eval", "*.json")))
    S = load(os.path.join(a.root42, "eval_snap", "*.json"))
    M = collections.defaultdict(dict)
    for f in sorted(glob.glob(os.path.join(a.root42, "mon42", "*.json"))):
        m = json.load(open(f)); M[(re.sub(r"_s4[234]$", "", m["run"]), m["which"])][m["run"][-3:]] = m
    L = ["# Exp42 STEER-FactorCL-C1 -- tables (Trifeature)\n", "Held-out 3000 is primary; the 200 test split is reported in the second table set. Mean ± sd over seeds 42/43/44.\n"]
    V_ = {}

    # Q1 online critic reliability over checkpoints
    L.append("\n## Q1. Online critic reliability (mon42, centroid unless stated; held-out pairs)\n")
    L.append("| checkpoint | dir | online AUC | refit AUC | online CLUB | refit CLUB | cos(online, refit grad) | ‖g_online‖/‖g_refit‖ |\n|---|---|---|---|---|---|---|---|")
    for w in SNAPS:
        ms_ = M.get((FCL, w), {})
        for d in ("C12", "C21"):
            col = lambda p: [g(m, f"points/C/{d}/{p}") for m in ms_.values()]   # noqa: E731
            L.append(f"| {w} | {d} | {ms(col('online/auc'), '{:.3f}')} | {ms(col('refit/auc'), '{:.3f}')} | {ms(col('online/club'), '{:.2f}')} | "
                     f"{ms(col('refit/club'), '{:.2f}')} | {ms(col('grad_cos'), '{:.2f}')} | {ms(col('grad_norm_ratio'), '{:.3f}')} |")
    L.append("\nFinal checkpoint, every monitored preference:\n\n| point | dir | online AUC | refit AUC | cos | seeds (AUC) |\n|---|---|---|---|---|---|")
    fin = M.get((FCL, "final"), {})
    for pt in ("R", "U1", "U2", "C"):
        for d in ("C12", "C21"):
            au = [g(m, f"points/{pt}/{d}/online/auc") for m in fin.values()]
            L.append(f"| {pt} | {d} | {ms(au, '{:.3f}')} | {ms([g(m, f'points/{pt}/{d}/refit/auc') for m in fin.values()], '{:.3f}')} | "
                     f"{ms([g(m, f'points/{pt}/{d}/grad_cos') for m in fin.values()], '{:.2f}')} | {' / '.join(f'{x:.2f}' for x in au if x is not None)} |")
    q1 = {d: robust([g(m, f"points/C/{d}/online/auc") for m in fin.values()], lambda x: x >= 0.75)
          and robust([g(m, f"points/C/{d}/grad_cos") for m in fin.values()], lambda x: x >= 0.5) for d in ("C12", "C21")}
    V_["Q1_CRITIC_RELIABLE"] = q1

    # Q2/Q3 redundancy + uniqueness at SSL level (mon42), all arms with mon42 final
    L.append("\n## Q2/Q3. SSL-level dependence and accessibility (mon42 final; fresh critic on the SSL representations, not the CLUB heads)\n")
    L.append("| arm | point | AUC u1·r2 | AUC u2·r1 | AUC u1·r1 | AUC u2·r2 | shape←u1 | shape←u2 | deform←u1 | texture←u2 | erank u1 | erank u2 |\n|---|---|---|---|---|---|---|---|---|---|---|---|")
    mfin = {arm: M.get((p, "final"), {}) for arm, p in ARMS.items()}
    for arm, mm in mfin.items():
        if not mm:
            continue
        for pt in ("C", "R", "U1", "U2"):
            c = lambda p: [g(m, f"points/{pt}/{p}") for m in mm.values()]   # noqa: E731
            L.append(f"| {arm} | {pt} | {ms(c('ssl_dependence/u1|r2/auc'), '{:.3f}')} | {ms(c('ssl_dependence/u2|r1/auc'), '{:.3f}')} | "
                     f"{ms(c('ssl_dependence/u1|r1/auc'), '{:.3f}')} | {ms(c('ssl_dependence/u2|r2/auc'), '{:.3f}')} | {ms(c('accessibility/u1|R'))} | "
                     f"{ms(c('accessibility/u2|R'))} | {ms(c('accessibility/u1|U1'))} | {ms(c('accessibility/u2|U2'))} | {ms(c('erank/u1'), '{:.0f}')} | {ms(c('erank/u2'), '{:.0f}')} |")
    L.append("\nHiding check (FCL only, centroid): dependence seen by a refit critic on the dedicated CLUB heads vs on the SSL representations.\n")
    L.append("| checkpoint | refit AUC on heads C12 | SSL AUC u1·r2 | refit AUC on heads C21 | SSL AUC u2·r1 | shape←u1 | shape←u2 | deform←u1 | texture←u2 |\n|---|---|---|---|---|---|---|---|---|")
    for w in SNAPS:
        mm = M.get((FCL, w), {})
        c = lambda p: [g(m, f"points/C/{p}") for m in mm.values()]   # noqa: E731
        L.append(f"| {w} | {ms(c('C12/refit/auc'), '{:.3f}')} | {ms(c('ssl_dependence/u1|r2/auc'), '{:.3f}')} | {ms(c('C21/refit/auc'), '{:.3f}')} | "
                 f"{ms(c('ssl_dependence/u2|r1/auc'), '{:.3f}')} | {ms(c('accessibility/u1|R'))} | {ms(c('accessibility/u2|R'))} | {ms(c('accessibility/u1|U1'))} | {ms(c('accessibility/u2|U2'))} |")

    # eval-based tables (both splits)
    for split in ("heldout", "test"):
        for lev, reps in LEVELS.items():
            L.append(f"\n## Q4. Preference x information, {lev} level ({split}; linear probe %, final weights)\n")
            L.append("| arm | info (rep) | @R | @U1 | @U2 | @C | own − C | own − best other | span (15) | Spearman | seeds own − C |\n|---|---|---|---|---|---|---|---|---|---|---|")
            for arm, pref in ARMS.items():
                rr = E.get((pref, "final"), [])
                if not rr:
                    continue
                for f, rep in reps.items():
                    vals = {pt: [acc(r, l, rep, f, split) for r in rr] for pt, l in PTS}
                    oc = [x - c for x, c in zip(vals[f], vals["C"]) if x is not None and c is not None]
                    oo = [vals[f][i] - max(vals[o][i] for o in V if o != f) for i in range(len(rr))]
                    sp, rh = [], []
                    for r in rr:
                        xs = [acc(r, l, rep, f, split) for l in GRID]
                        if all(x is not None for x in xs):
                            sp.append(max(xs) - min(xs)); rh.append(spearmanr(xs, [l[list(V).index(f)] for l in GRID])[0] if np.std(xs) > 0 else np.nan)
                    L.append(f"| {arm} | {f} ({rep}) | {ms(vals['R'])} | {ms(vals['U1'])} | {ms(vals['U2'])} | {ms(vals['C'])} | {ms(oc, '{:+.1f}')} | "
                             f"{ms(oo, '{:+.1f}')} | {ms(sp)} | {ms(rh, '{:.2f}')} | {' / '.join(f'{x:+.1f}' for x in oc)} |")
                    if split == "heldout":
                        V_.setdefault("eval", {}).setdefault(arm, {}).setdefault(lev, {})[f] = dict(oc=oc, own=vals[f], C=vals["C"], oo=oo, span=sp, rho=rh)
        # Q5 specialists
        L.append(f"\n## Q5. Fixed-preference specialists vs conditional own vertex (encoder level, {split})\n")
        L.append("| factor (rep) | specialist | fixed C | FCL own vertex | FCL centroid | STEER V2.0 own | NoCLUB own | FCL recovery (own−C)/(spec−fixedC) |\n|---|---|---|---|---|---|---|---|")
        for f, rep in LEVELS["encoder"].items():
            spec = [acc(r, V[f], rep, f, split) for r in E.get((FIXED[f], "final"), [])]   # routed specialists are read at their own training preference
            fc = [acc(r, CEN, rep, f, split) for r in E.get((FIXED["C"], "final"), [])]
            own = lambda p: [acc(r, V[f], rep, f, split) for r in E.get((p, "final"), [])]   # noqa: E731
            cen = [acc(r, CEN, rep, f, split) for r in E.get((FCL, "final"), [])]
            gap = np.mean(spec) - np.mean(fc) if spec and fc else np.nan
            rec = (np.mean(own(FCL)) - np.mean(cen)) / gap if own(FCL) and abs(gap) > 0.5 else np.nan
            L.append(f"| {f} ({rep}) | {ms(spec)} | {ms(fc)} | {ms(own(FCL))} | {ms(cen)} | {ms(own(ARMS['STEER V2.0 (CLUB C0)']))} | {ms(own(ARMS['NoCLUB']))} | {rec:.2f} |")
            if split == "heldout":
                V_.setdefault("Q5", {})[f] = dict(spec=np.mean(spec) if spec else None, fcl_own=own(FCL), recovers=robust([x - np.mean(spec) for x in own(FCL)], lambda x: x >= -2) if spec else None)
        # 1-shot R (the STEER V2.0 headline) at R vertex
        L.append(f"\n1-shot / 25-shot at own vertex ({split}): shape fusedR@R, deformation h1@U1, texture h2@U2\n\n| arm | R 1-shot | R 25-shot | U1 1 | U1 25 | U2 1 | U2 25 |\n|---|---|---|---|---|---|---|")
        for arm, pref in ARMS.items():
            rr = E.get((pref, "final"), [])
            if not rr:
                continue
            sh = lambda lam, k: [100 * r["shots"][KEY(lam)][k][split] for r in rr if KEY(lam) in r["shots"] and k in r["shots"][KEY(lam)]]   # noqa: E731
            L.append(f"| {arm} | {ms(sh(V['R'], 'fusedR|R|1'))} | {ms(sh(V['R'], 'fusedR|R|25'))} | {ms(sh(V['U1'], 'h1|U1|1'))} | {ms(sh(V['U1'], 'h1|U1|25'))} | "
                     f"{ms(sh(V['U2'], 'h2|U2|1'))} | {ms(sh(V['U2'], 'h2|U2|25'))} |")

    # trajectories of encoder-level steering over snapshots
    L.append("\n## Q4 trajectory: encoder-level own − C over training (held-out)\n\n| checkpoint | R (fusedR) | U1 (h1) | U2 (h2) | C: shape / deform / texture |\n|---|---|---|---|---|")
    for w in SNAPS:
        rr = S.get((FCL, w), []) or (E.get((FCL, w), []) if w == "final" else [])
        if not rr:
            continue
        cells = []
        for f, rep in LEVELS["encoder"].items():
            cells.append(ms([acc(r, V[f], rep, f) - acc(r, CEN, rep, f) for r in rr], "{:+.1f}"))
        cc = " / ".join(ms([acc(r, CEN, rep, f) for r in rr]) for f, rep in LEVELS["encoder"].items())
        L.append(f"| {w} | {' | '.join(cells)} | {cc} |")

    # verdicts
    ev = V_["eval"]; F, N = ev["STEER-FactorCL-C1"], ev["NoCLUB"]
    nm = M.get((ARMS["NoCLUB"], "final"), {}); fm = M.get((FCL, "final"), {})
    shapeC = {k: [g(m, f"points/C/accessibility/{k}|R") for m in fm.values()] for k in ("u1", "u2")}
    shapeN = {k: np.mean([g(m, f"points/C/accessibility/{k}|R") for m in nm.values()]) for k in ("u1", "u2")}
    depF = {k: [g(m, f"points/C/ssl_dependence/{k}/auc") for m in fm.values()] for k in ("u1|r2", "u2|r1")}
    depN = {k: np.mean([g(m, f"points/C/ssl_dependence/{k}/auc") for m in nm.values()]) for k in ("u1|r2", "u2|r1")}
    V_["Q2_REDUCES_SHARED"] = dict(shape=all(robust(shapeC[k], lambda x, k=k: x <= shapeN[k] - 10) for k in shapeC),
                                   ssl_dependence=all(robust(depF[k], lambda x, k=k: x < depN[k]) for k in depF))
    V_["Q3_PRESERVES_UNIQUE"] = {f: robust(F["head"][f]["C"], lambda x, f=f: x >= np.mean(N["head"][f]["C"]) - 2) for f in ("U1", "U2")}
    V_["Q4_SPECIALISES"] = {f: robust(F["encoder"][f]["oc"], lambda x: x >= 3) for f in ("R", "U1", "U2")}
    V_["Q4_BETTER_THAN_NoCLUB"] = {f: float(np.mean(F["encoder"][f]["oc"]) - np.mean(N["encoder"][f]["oc"])) for f in ("R", "U1", "U2")}
    V_["QUALITY_LOSS_vs_NoCLUB_centroid_encoder"] = {f: float(np.mean(F["encoder"][f]["C"]) - np.mean(N["encoder"][f]["C"])) for f in ("R", "U1", "U2")}
    er = {k: [g(m, f"points/C/erank/{k}") for m in fm.values()] for k in ("u1", "u2")}
    erN = {k: np.mean([g(m, f"points/C/erank/{k}") for m in nm.values()]) for k in ("u1", "u2")}
    V_["NONCOLLAPSED"] = all(x >= 0.5 * erN[k] for k in er for x in er[k])
    L.append("\n# Prespecified readings\n")
    for k, v in V_.items():
        if k != "eval":
            L.append(f"- **{k}**: {json.dumps(v, default=lambda o: None if o is None else float(o))}")
    out = os.path.join(a.root42, "summary"); os.makedirs(out, exist_ok=True)
    open(os.path.join(out, "EXP42_FCL_tables.md"), "w").write("\n".join(L) + "\n")
    json.dump(V_, open(os.path.join(out, "EXP42_FCL_verdicts.json"), "w"), indent=1, default=lambda o: None if o is None else float(o))
    print("\n".join(L[-12:]))


if __name__ == "__main__":
    main()

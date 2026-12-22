"""Exp45 tables (local, after pull_exp45.sh): removal45 + disp45 JSONs -> <date>/summary/{exp45_long.csv, EXP45_tables.md}.
Means +- sd over the 3 seeds, per model family x preference x modality x formulation x eps. Reproduction vs semgrad42 included.
    python3 steer_v2/exp45_removal_check/summarize45.py --date 20261222
"""
import argparse
import csv
import glob
import json
import os
import re

import numpy as np

ROOT = "/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/icml_outputs/jeanzay"
FAM = {"exp27_cond_d9600unifullexcl": "STEER V2.0", "exp29_cond_unifullexcl_club0": "NoCLUB", "exp29_fixed_unifullexcl_C": "pref-independent"}
FN = {"R": "shape", "U1": "deformation", "U2": "texture"}


def ms(v, scale=100, nd=1):
    v = [x for x in v if x is not None and not np.isnan(x)]
    if not v:
        return "—"
    return f"{scale * np.mean(v):.{nd}f} ± {scale * np.std(v):.{nd}f}" if len(v) > 1 else f"{scale * v[0]:.{nd}f}"


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--date", required=True); ap.add_argument("--semgrad", default=f"{ROOT}/exp42_factorcl/20261221/semgrad42"); a = ap.parse_args()
    base = f"{ROOT}/exp45_removal_check/{a.date}"; outd = f"{base}/summary"
    if os.path.exists(f"{outd}/EXP45_tables.md"):
        raise SystemExit(f"{outd}/EXP45_tables.md exists; not overwriting")
    rows, repro = [], []
    for fp in sorted(glob.glob(f"{base}/removal/removal45_*__final.json")):
        d = json.load(open(fp)); run = d["run"]; fam, seed = re.match(r"(.+)_s(\d+)$", run).groups()
        sg = f"{a.semgrad}/semgrad42_{run}__final.json"; sg = json.load(open(sg)) if os.path.exists(sg) else None
        for pn, P in d["points"].items():
            for mk in ("m1", "m2"):
                M = P[mk]
                for cn in ("C0", "C1", "C2", "C3"):
                    if cn not in M:
                        continue
                    C = M[cn]
                    for eps, E in C["eps"].items():
                        for f in ("R", "U1", "U2"):
                            rows.append(dict(family=FAM.get(fam, fam), seed=seed, pref=pn, mod=mk, form=cn, eps=float(eps), factor=f,
                                             before_linear=M["before"][f]["linear"], before_mlp=M["before"][f]["mlp"], frozen_linear=E["frozen_linear"][f],
                                             refit_linear=E.get("refit_linear", {}).get(f), refit_mlp=E.get("refit_mlp", {}).get(f),
                                             fresh_auc_before=C["fresh_before"]["auc"], fresh_auc_after=E.get("fresh_after", {}).get("auc"),
                                             fresh_club_before=C["fresh_before"]["club"], fresh_club_after=E.get("fresh_after", {}).get("club"),
                                             fresh_infonce_before=C["fresh_before"]["infonce"], fresh_infonce_after=E.get("fresh_after", {}).get("infonce"),
                                             own_club_before=C["perturbing_critic_club_before"], own_club_after=E["perturbing_critic_club_after"],
                                             angle_deg=E["angle_deg_mean"], l2_unit=E["l2_unit_mean"]))
                            if sg and pn in sg["points"] and cn in sg["points"][pn][mk]:
                                ref = sg["points"][pn][mk][cn]["perturbation"].get(str(eps)) or sg["points"][pn][mk][cn]["perturbation"].get(eps)
                                if ref is not None:
                                    repro.append(abs(E["frozen_delta_reprorows"][f] - ref[f]))
    if not rows:
        raise SystemExit(f"no removal45 JSONs under {base}/removal")
    os.makedirs(outd, exist_ok=True)
    with open(f"{outd}/exp45_long.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    sel = lambda **k: [r for r in rows if all(r[a_] == b_ for a_, b_ in k.items())]          # noqa: E731
    L = [f"# Exp45 tables ({a.date})", "", f"Runs: {len({(r['family'], r['seed']) for r in rows})}. Accuracy in %, held-out rows, mean ± sd over seeds.", ""]
    L += [f"**Reproduction of semgrad42** (frozen-probe change, same rows and seeds): max |diff| = {100 * max(repro):.2f} pp over {len(repro)} values." if repro
          else "**Reproduction of semgrad42:** no matching semgrad42 JSON found.", ""]
    for eps in sorted({r["eps"] for r in rows if r["refit_linear"] is not None}):
        for mk in ("m1", "m2"):
            uk = "u1" if mk == "m1" else "u2"
            L += [f"## C1 (cross-modal: {uk} | sg r_other), eps {eps}, {uk}", "",
                  "| model | pref | factor | before linear | after FROZEN linear | after REFIT linear | before MLP | after REFIT MLP |", "|---|---|---|---|---|---|---|---|"]
            for fam in FAM.values():
                for pn in dict.fromkeys(r["pref"] for r in rows if r["family"] == fam):
                    for f in ("R", "U1", "U2"):
                        s = sel(family=fam, pref=pn, mod=mk, form="C1", eps=eps, factor=f)
                        if s:
                            L.append(f"| {fam} | {pn} | {FN[f]} | " + " | ".join(ms([r[c] for r in s]) for c in ("before_linear", "frozen_linear", "refit_linear", "before_mlp", "refit_mlp")) + " |")
            L += ["", f"Dependence on held-out rows ({uk} vs sg target), fresh independent critic fitted on train, before vs after:", "",
                  "| model | pref | fresh AUC before | after | fresh CLUB before | after | fresh InfoNCE before | after | perturbing critic CLUB before | after |", "|---|---|---|---|---|---|---|---|---|---|"]
            for fam in FAM.values():
                for pn in dict.fromkeys(r["pref"] for r in rows if r["family"] == fam):
                    s = sel(family=fam, pref=pn, mod=mk, form="C1", eps=eps, factor="R")
                    if s:
                        L.append(f"| {fam} | {pn} | " + " | ".join(ms([r[c] for r in s], 1, 3 if "auc" in c else 2) for c in
                                                                     ("fresh_auc_before", "fresh_auc_after", "fresh_club_before", "fresh_club_after", "fresh_infonce_before",
                                                                      "fresh_infonce_after", "own_club_before", "own_club_after")) + " |")
            L.append("")
        L += [f"## All formulations, shape from u1, eps {eps} (pooled over preferences and seeds)", "",
              "| model | form | before linear | FROZEN | REFIT linear | before MLP | REFIT MLP | fresh AUC before → after |", "|---|---|---|---|---|---|---|---|"]
        for fam in FAM.values():
            for cn in ("C0", "C1", "C2", "C3"):
                s = sel(family=fam, mod="m1", form=cn, eps=eps, factor="R")
                if s:
                    L.append(f"| {fam} | {cn} | " + " | ".join(ms([r[c] for r in s]) for c in ("before_linear", "frozen_linear", "refit_linear", "before_mlp", "refit_mlp"))
                             + f" | {ms([r['fresh_auc_before'] for r in s], 1, 3)} → {ms([r['fresh_auc_after'] for r in s], 1, 3)} |")
        L.append("")
    dp = f"{base}/disp/disp45_exp44_vs_exp42.json"
    if os.path.exists(dp):
        D = json.load(open(dp))
        L += ["## Displacement from the Exp27 s42 start (centroid), unit vectors: angle (deg) and L2, mean [median, p90]", "",
              "| what | step | u1 held angle | u1 held L2 | u1 train angle | u2 held angle | u2 held L2 | u2 train angle |", "|---|---|---|---|---|---|---|---|"]
        q = lambda x: f"{x['mean']:.2f} [{x['median']:.2f}, {x['p90']:.2f}]"                     # noqa: E731
        for nm, v in D["exp44"].items():
            L.append(f"| Exp44 {nm} | {v['step']} | {q(v['u1']['held']['angle_deg'])} | {q(v['u1']['held']['l2_unit'])} | {q(v['u1']['train']['angle_deg'])} | "
                     f"{q(v['u2']['held']['angle_deg'])} | {q(v['u2']['held']['l2_unit'])} | {q(v['u2']['train']['angle_deg'])} |")
        for eps in ("0.05", "0.1", "0.2"):
            u1, u2 = D["exp42_c1"]["u1"][eps], D["exp42_c1"]["u2"][eps]
            L.append(f"| Exp42 C1 perturbation eps {eps} | one step | {q(u1['held']['angle_deg'])} | {q(u1['held']['l2_unit'])} | {q(u1['train']['angle_deg'])} | "
                     f"{q(u2['held']['angle_deg'])} | {q(u2['held']['l2_unit'])} | {q(u2['train']['angle_deg'])} |")
        L.append(""); L.append("Frozen-part check (max |r1 change|): " + ", ".join(f"{k} {max(v['frozen_check'].values()):.1e}" for k, v in D["exp44"].items()))
    open(f"{outd}/EXP45_tables.md", "w").write("\n".join(L) + "\n"); print("->", f"{outd}/EXP45_tables.md", f"{outd}/exp45_long.csv")


if __name__ == "__main__":
    main()

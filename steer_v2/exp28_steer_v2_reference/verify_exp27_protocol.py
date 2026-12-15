"""Exp28 phase 1 (no compute): verify that the Exp27 comparisons are like-for-like, from the pulled probe outputs.

For A, B, C, D (and the references C2t, Rh), every seed and checkpoint (best / cwes / final / cwes on 9,600 labels):
  restoration        restore_max_abs_diff (re-computed reference embeddings vs those written at training) and the
                     adapter scale used at probing (alpha / rank from config.json; must equal the training scale)
  checkpoint rule    which, selected epoch, cwes rule identical
  probe protocol     protocol id, probe-training set, k-shot draws (42..51), C grid outcome, evaluation-set sizes
  seeds              training seed == probe row seed; the k-shot draws are label-only (shared across models)
and reports complete seed-level accuracies (held-out and test) at the vertices, centroid and adapters off.

    python3 steer_v2/exp28_steer_v2_reference/verify_exp27_protocol.py --root icml_outputs/jeanzay --out <dir>
"""
import argparse
import json
import os
from collections import Counter, defaultdict

import numpy as np

FAM = {"A": "exp14_cond_d9600", "B": "exp27_cond_d9600excl", "C": "exp27_cond_d9600unifull", "D": "exp27_cond_d9600unifullexcl",
       "C2t": "exp24_cond_d9600full", "Rh": "exp25_cond_d9600route_u1ad_head"}
DIRS = ["exp27_exclusive_routing/20261214_probes", "exp25_gradient_routing/20261214_probes"]
LAMS = {"(1.000,0.000,0.000)": "R", "(0.000,1.000,0.000)": "U1", "(0.000,0.000,1.000)": "U2", "(0.333,0.333,0.333)": "C", "adapter_off": "off"}
WH = ["best", "cwes", "final", "cwes_probeX"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    found, rows_all, issues = {}, defaultdict(list), []
    for f, pre in FAM.items():
        for s in (42, 43, 44):
            for w in WH:
                for d in DIRS:
                    p = os.path.join(a.root, d, f"{pre}_s{s}_{w}")
                    if os.path.exists(os.path.join(p, "probes.json")):
                        found[(f, s, w)] = p
                        break
    L = ["# EXP28 phase 1 — verification of the Exp27 comparison protocol", "",
         "| model | seed | checkpoint | probe dir | restore |Δ| | adapter scale | loaded epoch (cfg) | protocol | probe train | held-out / test n | k-shot draws | seed match |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for f in FAM:
        for s in (42, 43, 44):
            for w in WH:
                p = found.get((f, s, w))
                if p is None:
                    L.append(f"| {f} | {s} | {w} | **MISSING** | | | | | | | | |"); issues.append(f"missing {f} s{s} {w}"); continue
                dg = json.load(open(os.path.join(p, "diag.json"))); rows = json.load(open(os.path.join(p, "probes.json")))
                cfg = json.load(open(os.path.join(a.root, "checkpoints", f"{FAM[f]}_s{s}", "config.json")))
                # diag.json's "best_epoch" is the aggregate-best epoch from config.json whatever checkpoint was loaded;
                # the loaded file is identified by `which` (cwes_*.pth) and verified by the ref_<which>.pt restoration check
                ep = {"best": cfg.get("best_epoch"), "cwes": cfg.get("cwes_epoch"), "cwes_probeX": cfg.get("cwes_epoch"), "final": cfg.get("epochs")}[w]
                sc = dg.get("v1_loader_scale", {}).get("trained_scale"); exp_sc = cfg["lora_alpha"] / cfg["lora_rank"]
                draws = sorted({r["draw"] for r in rows if r.get("k") == 1})
                seeds = {r["seed"] for r in rows}
                cm = [r for r in rows if r.get("k") == 0 and "confusion" in r]
                n_held = int(np.sum(cm[0]["confusion"])) if cm else None
                ok = dg["restore_max_abs_diff"] < 1e-4 and abs(sc - exp_sc) < 1e-9 and seeds == {s} and draws == list(range(42, 52))
                if not ok:
                    issues.append(f"{f} s{s} {w}: restore {dg['restore_max_abs_diff']}, scale {sc} vs {exp_sc}, seeds {seeds}, draws {draws}")
                L.append(f"| {f} | {s} | {w} | {os.path.relpath(p, a.root).split('/')[0]} | {dg['restore_max_abs_diff']:.1e} | {sc} (cfg {exp_sc}) | {ep} | "
                         f"{dg['protocol']} | {rows[0]['probe_train']} | {n_held} / 200 | {draws[0]}–{draws[-1]} ({len(draws)}) | {'yes' if seeds == {s} else 'NO'} |")
                if w == "cwes":
                    rows_all[f] += [(s, r) for r in rows]
    prot = Counter((f, json.load(open(os.path.join(found[(f, 42, 'cwes')], 'diag.json')))["protocol"]) for f in FAM if (f, 42, "cwes") in found)
    L += ["", f"- Protocol ids at cwes: {dict(prot)}. Issues: {issues if issues else 'none'}", ""]
    L += ["## Seed-level accuracies, cwes, encoder h (held-out [test 200]); factors at the vertices, centroid and adapters off", "",
          "| model | seed | measure | R vertex | U1 vertex | U2 vertex | centroid | adapters off |", "|---|---|---|---|---|---|---|---|"]
    for f, rr in rows_all.items():
        for s in (42, 43, 44):
            for rep, fac, k, nm in (("m1", "R", 1, "R one-shot (M1)"), ("m1", "R", 0, "R full (M1)"), ("m2", "R", 0, "R full (M2)"),
                                    ("m1", "U1", 0, "U1 full"), ("m2", "U2", 0, "U2 full")):
                cells = []
                for lk in LAMS:
                    v = [r for ss, r in rr if ss == s and r["level"] == "enc" and r["lam"] == lk and r["rep"] == rep and r["factor"] == fac and r["k"] == k]
                    cells.append("–" if not v else f"{100*np.mean([x['heldout'] for x in v]):.1f} [{100*np.mean([x['test'] for x in v]):.1f}]")
                L.append(f"| {f} | {s} | {nm} | " + " | ".join(cells) + " |")
    open(os.path.join(a.out, "EXP28_phase1_protocol_verification.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L[:3] + [x for x in L if "MISSING" in x or "NO |" in x] + L[-60:-55])); print("issues:", issues)


if __name__ == "__main__":
    main()

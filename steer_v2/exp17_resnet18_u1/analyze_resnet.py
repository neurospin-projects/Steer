"""Exp17 test 2 analysis: does a ResNet-18 trained with the CURRENT U1 objective (fixed U1 preference, no LoRA) lift the
Exp12 U1 plateau, or is the instance task still solved by shape?

Arms (seeds 42-44, best checkpoint by the training validation loss, plus final):
  lora_alexnet   Exp08 fixed U1 (the Exp12 reference, LoRA AlexNet at the U1 vertex)   probes: Exp09 re-probe
  alexnet        Exp17 plain AlexNet, fixed U1 (removes the LoRA difference)            probes: Exp17
  resnet18       Exp17 plain ResNet-18, fixed U1                                         probes: Exp17
  random_*       untrained AlexNet / ResNet-18 (diagnosis only; probe floors from test 1)
Encoder output h of M1, linear probes (Exp09 protocol): U1 and R at 1 / 25 shots (10 draws) and full labels, held-out
3000 AND test 200; Exp12 diagnosis (diagnose_u1.py): U1 on augmented views, instance retrieval, nearest-neighbour U1
purity, U1 / R clustering margins.

Decision rule (fixed before results; full-label U1, held-out, best checkpoint):
  plateau P = mean over seeds of the better AlexNet arm (lora_alexnet or alexnet).
  LIFT       resnet18 mean >= P + 8 AND every resnet18 seed > every seed of that AlexNet arm
             -> the architecture was the bottleneck; a full ResNet-18 STEER is justified
  NO LIFT    resnet18 mean < P + 4 -> the objective is the bottleneck; do not switch architecture
  PARTIAL    otherwise (report; decide with the shape-reliance diagnostics)
Shape reliance (reported alongside): R probe of the same h, and the R vs U1 clustering margins from the diagnosis.

    python3 steer_v2/exp17_resnet18_u1/analyze_resnet.py --probes <exp17 probes> --ref-probes <exp09 20261127_probes> \
        --diag <exp17 diagnosis> --random <exp17 random_probes dir> --out <dir>
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

ARMS = {"lora_alexnet": ("ref", "exp08_fixed_U1_s{}"), "alexnet": ("new", "exp17_fixed_alexnet_U1_s{}"),
        "resnet18": ("new", "exp17_fixed_resnet18_U1_s{}")}
DIAG = {"random AlexNet": "random_s{}", "random ResNet-18": "random_resnet18_s{}", "lora_alexnet": "fixed_U1_s{}",
        "alexnet": "alexnet_s{}", "resnet18": "resnet18_s{}"}
SEEDS = (42, 43, 44)


def probe_rows(d, tag, which):
    p = os.path.join(d, f"{tag}_{which}", "probes.json")
    return json.load(open(p)) if os.path.exists(p) else None


def acc(rows, factor, k, split):
    v = [r[split] for r in rows if r.get("level") == "enc" and r.get("rep") == "m1" and r["factor"] == factor and r["k"] == k
         and not r.get("control")]
    return float(np.mean(v)) * 100 if v else None


def ms(v):
    v = [x for x in v if x is not None]
    return "–" if not v else (f"{np.mean(v):.1f} ± {np.std(v, ddof=1):.1f}" if len(v) > 1 else f"{v[0]:.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", required=True); ap.add_argument("--ref-probes", required=True)
    ap.add_argument("--diag", required=True); ap.add_argument("--random", default=None); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    P = defaultdict(dict)
    for arm, (src, pat) in ARMS.items():
        d = a.ref_probes if src == "ref" else a.probes
        for which in ("best", "final"):
            for s in SEEDS:
                rows = probe_rows(d, pat.format(s), which)
                if rows:
                    P[(arm, which)][s] = rows
    L = ["# EXP17 test 2 — ResNet-18 vs AlexNet trained with the current U1 objective (fixed U1 preference)", "",
         "M1 encoder output h; mean ± seed sd over seeds 42-44; cells = held-out 3000 / test 200 (%). Chance U1 10, R 6.7.", ""]
    for which in ("best", "final"):
        L += [f"## Probes, {which} checkpoint", "", "| arm | n | U1 1-shot | U1 25-shot | U1 full | R 1-shot | R full |", "|---|---|---|---|---|---|---|"]
        for arm in ARMS:
            R = P.get((arm, which), {})
            if not R:
                L.append(f"| {arm} | 0 | – | – | – | – | – |"); continue
            cells = []
            for f, k in (("U1", 1), ("U1", 25), ("U1", 0), ("R", 1), ("R", 0)):
                cells.append(ms([acc(r, f, k, "heldout") for r in R.values()]) + " / " + ms([acc(r, f, k, "test") for r in R.values()]))
            L.append(f"| {arm} | {len(R)} | " + " | ".join(cells) + " |")
        L.append("")
    if a.random and os.path.exists(os.path.join(a.random, "random_probes.json")):
        rp = json.load(open(os.path.join(a.random, "random_probes.json")))
        L += ["Random-init floors (test 1, held-out): " + "; ".join(
            f"{arch} U1 full {np.mean([v['heldout'] for v in rp[f'{arch}|U1<-M1']['kfull']]):.1f}, 1-shot "
            f"{np.mean([v['heldout'] for v in rp[f'{arch}|U1<-M1']['k1']]):.1f}" for arch in ("alexnet", "resnet18")), ""]
    D = json.load(open(os.path.join(a.diag, "diagnosis.json")))["models"] if os.path.exists(os.path.join(a.diag, "diagnosis.json")) else {}
    if D:
        L += ["## Exp12 diagnosis (held-out; full-label probes on h)", "",
              "| model | U1 clean | U1 on augmented views | U1 fit+test augmented | R clean | instance top-1 | NN shares U1 | U1 margin | R margin |",
              "|---|---|---|---|---|---|---|---|---|"]
        for lab, pat in DIAG.items():
            rs = [D[pat.format(s)] for s in SEEDS if pat.format(s) in D]
            if not rs:
                continue
            g = lambda f: [f(r) * 100 for r in rs]                                   # noqa: E731
            st = rs[0].get("structure", {})
            um = [r["structure"].get("U1_margin", r["structure"].get("margin_U1")) for r in rs] if st else []
            rm = [r["structure"].get("R_margin", r["structure"].get("margin_R")) for r in rs] if st else []
            L.append(f"| {lab} | {ms(g(lambda r: r['probe_U1']['heldout']))} | {ms(g(lambda r: r['probe_U1']['heldout_aug']))} | "
                     f"{ms(g(lambda r: r['probe_U1_augfit']['heldout_aug']))} | {ms(g(lambda r: r['probe_R']['heldout']))} | "
                     f"{ms(g(lambda r: r['instance']['top1']))} | {ms(g(lambda r: r['instance']['nn_U1_purity']))} | "
                     f"{ms([x for x in um if x is not None])} | {ms([x for x in rm if x is not None])} |")
        L.append("")
    # decision
    full = {arm: {s: acc(r, "U1", 0, "heldout") for s, r in P.get((arm, "best"), {}).items()} for arm in ARMS}
    alex = max(("lora_alexnet", "alexnet"), key=lambda k: np.mean(list(full[k].values())) if full[k] else -1)
    L += ["## Decision (rule fixed before results)", ""]
    if full["resnet18"] and full[alex]:
        Pm, rm_ = np.mean(list(full[alex].values())), np.mean(list(full["resnet18"].values()))
        sep = min(full["resnet18"].values()) > max(full[alex].values())
        verdict = "LIFT" if rm_ >= Pm + 8 and sep else ("NO LIFT" if rm_ < Pm + 4 else "PARTIAL")
        L += [f"Plateau P = {alex} {Pm:.1f}; ResNet-18 {rm_:.1f} ({rm_ - Pm:+.1f}); every ResNet seed above every AlexNet seed: {sep}.",
              f"**{verdict}**", ""]
    else:
        L += ["incomplete: missing probe rows", ""]
    open(os.path.join(a.out, "EXP17_test2_resnet18_vs_alexnet_under_the_U1_objective.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

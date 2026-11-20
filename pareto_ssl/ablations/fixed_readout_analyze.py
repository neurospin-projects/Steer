#!/usr/bin/env python3
"""Read out the FIXED-READOUT experiment: does encoder conditioning alone specialise?

    python3 pareto_ssl/ablations/fixed_readout_analyze.py \
        --tri reprobe_<date>_fixed_readout_trifeature \
        --mosei <dir with {arm}.json from task_lambda_probe --readout none>

Under the lambda-independent read-out z = normalize([R;U1;U2]) the preference can
only reach the probe through W(lambda). So the 15-point curve measures encoder
conditioning and nothing else, and two things are worth separating:

  MAGNITUDE  -- the range across the simplex. The lambda-blind arms MUST give
                exactly 0.0 here; that is the control, not a result.
  ALIGNMENT  -- does the curve point the right way? Shape should peak at the R
                vertex, Deformation at U1, Texture at U2. A large but misaligned
                range is the encoder reacting to lambda without specialising,
                which looks like steering in a summary statistic and is not.

Alignment is the question the earlier Delta_enc could not answer: it measured the
size of the encoder effect at a fixed read-out column but never whether the
effect was semantically correct, and it was measured under `dim`, where the
read-out moved along the other axis.

MOSEI is scored honestly: lambda is chosen on the validation AUC curve and the
chosen index is read off the test curve once. The oracle (argmax of the test
curve) is printed beside it, labelled, so the selection gap stays visible.
"""
import argparse
import glob
import json
import os
import statistics as st

import numpy as np

TRI_TASKS = ["share", "unique1", "unique2"]
TRI_NICE = {"share": "Shape (R)", "unique1": "Deform (U1)", "unique2": "Texture (U2)"}
VERTEX = {"share": (1.0, 0.0, 0.0), "unique1": (0.0, 1.0, 0.0),
          "unique2": (0.0, 0.0, 1.0)}
ARMS = ["neither", "loss_only", "lora_only", "full"]
NICE = {"neither": "Neither", "loss_only": "Loss-only",
        "lora_only": "LoRA-only", "full": "Full STEER"}
BLIND = ("neither", "loss_only")


def _ms(v):
    if not v:
        return None, None
    return st.mean(v), (st.stdev(v) if len(v) > 1 else 0.0)


def _cell(v, p=4):
    mu, sd = _ms(v)
    return "--" if mu is None else f"{mu:>8.{p}f}+-{sd:<6.{p}f}"


# ------------------------------------------------------------------- Trifeature
def tri_report(root):
    runs = {}
    for f in sorted(glob.glob(os.path.join(root, "*_s*.json"))):
        d = json.load(open(f))
        runs.setdefault(d["arm"], {})[int(d["seed"])] = d
    if not runs:
        print(f"no results under {root}")
        return
    any_d = next(iter(next(iter(runs.values())).values()))
    prefs = [tuple(round(x, 4) for x in p) for p in any_d["curve"]["preferences"]]
    print(f"\n{'=' * 78}\nTRIFEATURE -- fixed read-out z = normalize([R;U1;U2])\n{'=' * 78}")
    print(f"root: {root}")
    print(f"read-out: {any_d['readout']}   split: {any_d['eval_split']}   "
          f"grid: {len(prefs)} preferences   k-shot: {any_d['k_shot']}")

    print(f"\nMAGNITUDE -- accuracy range across the simplex (pp). "
          f"Blind arms must be 0.0000.")
    print(f"  {'arm':<12}{'n':>3}  " + "".join(f"{TRI_NICE[t]:>22}" for t in TRI_TASKS))
    for a in ARMS:
        if a not in runs:
            continue
        seeds = sorted(runs[a])
        cells = ""
        bad = False
        for t in TRI_TASKS:
            v = [100.0 * (max(runs[a][s]["curve"][t]) - min(runs[a][s]["curve"][t]))
                 for s in seeds]
            if a in BLIND and max(v) > 0:
                bad = True
            cells += f"{_cell(v):>22}"
        flag = "   <-- LEAK: a blind arm moved" if bad else ""
        print(f"  {NICE[a]:<12}{len(seeds):>3}  {cells}{flag}")

    print(f"\nALIGNMENT -- where does each task peak, and is that its home vertex?")
    print(f"  (chance = 1/{len(prefs)} per seed)")
    print(f"  {'arm':<12}{'task':<14}{'seeds peaking at home':>23}"
          f"{'home-vertex margin (pp)':>26}   modal argmax")
    for a in ARMS:
        if a not in runs:
            continue
        seeds = sorted(runs[a])
        for t in TRI_TASKS:
            vj = prefs.index(tuple(round(x, 4) for x in VERTEX[t]))
            hits, margins, argmaxes = 0, [], []
            for s in seeds:
                c = np.array(runs[a][s]["curve"][t], float) * 100.0
                j = int(np.argmax(c))
                argmaxes.append(j)
                if j == vj:
                    hits += 1
                others = np.delete(c, vj)
                margins.append(float(c[vj] - others.mean()))
            modal = max(set(argmaxes), key=argmaxes.count)
            lam = prefs[modal]
            tag = " (=home)" if modal == vj else ""
            print(f"  {NICE[a]:<12}{TRI_NICE[t]:<14}{hits:>14}/{len(seeds):<8}"
                  f"{_cell(margins, 3):>26}   "
                  f"({','.join(f'{x:.2f}' for x in lam)}) x{argmaxes.count(modal)}"
                  f"/{len(seeds)}{tag}")

    print(f"\n  A blind arm's curve is constant, so its argmax is whichever index")
    print(f"  ties first and its margin is 0.000 -- read those rows as 'undefined',")
    print(f"  not as evidence either way.")


# ------------------------------------------------------------------------ MOSEI
def mosei_report(root):
    files = sorted(glob.glob(os.path.join(root, "*.json")))
    if not files:
        print(f"\nno MOSEI results under {root}")
        return
    print(f"\n{'=' * 78}\nCMU-MOSEI -- fixed read-out (readout=none)\n{'=' * 78}")
    print(f"root: {root}")
    rows = {}
    for f in files:
        arm = os.path.splitext(os.path.basename(f))[0]
        d = json.load(open(f))
        cfg = d.get("config", {})
        if cfg.get("readout") not in (None, "none"):
            print(f"  WARNING {arm}: readout={cfg.get('readout')!r}, not 'none'")
        for key, c in d.get("curves", {}).items():
            seed, task = key.split("/")
            if "auc_test" not in c:
                print(f"  {arm} {key}: no test curve (needs --test_all_lam)")
                continue
            rows.setdefault(task, {}).setdefault(arm, {})[int(seed)] = c
    if not rows:
        return
    tasks = [t for t in ("sentiment", "happy", "sad", "disgust", "anger") if t in rows]
    print(f"\nAUC (percent, as stored). lambda chosen on the VALIDATION curve,"
          f" read once off test.")
    print(f"  {'arm':<12}{'task':<11}{'range over lam':>20}{'val-selected test':>21}"
          f"{'mean over lam':>18}{'ORACLE test max':>18}")
    for a in ARMS:
        for t in tasks:
            if a not in rows.get(t, {}):
                continue
            seeds = sorted(rows[t][a])
            rng, sel, mean, orc = [], [], [], []
            for s in seeds:
                # task_lambda_probe already stores AUC in PERCENT (e.g. 73.02),
                # so no rescaling here. Trifeature's probe stores fractions and is
                # scaled to pp above; keep the two conventions straight.
                v = np.array(rows[t][a][s]["auc"], float)
                te = np.array(rows[t][a][s]["auc_test"], float)
                rng.append(float(te.max() - te.min()))
                sel.append(float(te[int(np.argmax(v))]))
                mean.append(float(te.mean()))
                orc.append(float(te.max()))
            print(f"  {NICE[a]:<12}{t:<11}{_cell(rng, 3):>20}{_cell(sel, 3):>21}"
                  f"{_cell(mean, 3):>18}{_cell(orc, 3):>18}")
    print(f"\n  Blind arms must show range 0.000: with readout=none AND a blind")
    print(f"  encoder every preference yields the identical representation.")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tri", default=None)
    ap.add_argument("--mosei", default=None)
    args = ap.parse_args()
    if not (args.tri or args.mosei):
        ap.error("give --tri and/or --mosei")
    if args.tri:
        tri_report(args.tri)
    if args.mosei:
        mosei_report(args.mosei)


if __name__ == "__main__":
    main()

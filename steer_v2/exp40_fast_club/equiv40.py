"""Experiment 40 section 8: training-equivalence gate on the short matched trajectories (equiv.txt). Exit code 0 = PASS (the main
grid may start), 1 = FAIL. Criteria PRESPECIFIED (EXP40_PROTOCOL.md, written before any trajectory was run):
  floor     legacy vs legacy-repeat (same seed; cuDNN / TF32 nondeterminism) per epoch and per probe
  T1 loss   every epoch: |train_fast - train_legacy| / train_legacy <= max(0.02, 2 x floor)   (same for the validation objective)
  T2 probe  final weights, R / U1 / U2 / C x shape / deformation / texture x reps h1, h2, fusedR, u1, u2 (held-out):
            |acc_fast - acc_legacy| <= max(3 pp, 2 x floor), allowed to fail in at most 5 % of the comparisons
  variants  (F05, K: unoptimised fast40 path vs optimised) the same T1 / T2 with the floor of the CLUB pair (A05)
  SECOND GATE (--floor perturb, specified 2026-12-21 after the first gate showed the legacy trainer is deterministic, floor = 0):
            floor of each pair = divergence of its reference rerun with TF32 disabled (a pure arithmetic perturbation);
            same T1 / T2 rules (max(2 %, 2 x floor); max(3 pp, 2 x floor) for >= 95 % of probes).
    python3 steer_v2/exp40_fast_club/equiv40.py --ck <checkpoints dir> --eval <equiv eval dir> --out <json>
"""
import argparse
import json
import os
import sys

import numpy as np

REPS, FACT = ("h1", "h2", "fusedR", "u1", "u2"), ("R", "U1", "U2")
PTS = ("(1.000,0.000,0.000)", "(0.000,1.000,0.000)", "(0.000,0.000,1.000)", "(0.333,0.333,0.333)")


def curve(ck, run, key):
    L = json.load(open(os.path.join(ck, run, "train_log.json")))
    return np.array([r[key] if not isinstance(r[key], dict) else r[key].get("mean", r[key].get("loss", np.nan)) for r in L], float)


def accs(ev, run):
    r = json.load(open(os.path.join(ev, f"{run}__final.json")))
    return {(p, rep, f): 100 * r["points"][p]["acc"][f"{rep}|{f}"]["heldout"] for p in PTS if p in r["points"] for rep in REPS for f in FACT}


def val_curve(ck, run):
    L = json.load(open(os.path.join(ck, run, "train_log.json")))
    out = []
    for r in L:
        v = r["val"]
        out.append(v["total"] if isinstance(v, dict) else v)           # validation objective (mean over the 15 grid preferences)
    return np.array(out, float)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--ck", required=True); ap.add_argument("--eval", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--floor", choices=["repeat", "perturb"], default="repeat", help="perturb = second gate (legacy deterministic): floor from TF32-off reruns")
    a = ap.parse_args()
    R = lambda e, t: f"{e}_cond_{t}_s42"                                                     # noqa: E731
    res, ok_all = {}, True
    floors = {}
    PERT = {"B": (R("exp29", "eqB_legacy"), R("exp29", "eqB_legacy32")), "A05": (R("exp29", "eqA05_legacy"), R("exp29", "eqA05_legacy32")),
            "F05": (R("exp40", "eqF05_plain"), R("exp40", "eqF05_plain32")), "K": (R("exp40", "eqK_plain"), R("exp40", "eqK_plain32"))}
    if a.floor == "perturb":                  # second gate: floor = divergence of the SAME reference under a pure arithmetic change (TF32 off)
        for grp, (L1, L2) in PERT.items():
            tr = np.abs(curve(a.ck, L1, "train_running") - curve(a.ck, L2, "train_running")) / curve(a.ck, L1, "train_running")
            va = np.abs(val_curve(a.ck, L1) - val_curve(a.ck, L2)) / np.abs(val_curve(a.ck, L1))
            A1, A2 = accs(a.eval, L1), accs(a.eval, L2)
            floors[grp] = dict(train=float(tr.max()), val=float(np.nanmax(va)), acc={k: abs(A1[k] - A2[k]) for k in A1})
    for grp in (("B", "A05") if a.floor == "repeat" else ()):
        L1, L2 = R("exp29", f"eq{grp}_legacy"), R("exp29", f"eq{grp}_legacyrep")
        tr = np.abs(curve(a.ck, L1, "train_running") - curve(a.ck, L2, "train_running")) / curve(a.ck, L1, "train_running")
        va = np.abs(val_curve(a.ck, L1) - val_curve(a.ck, L2)) / np.abs(val_curve(a.ck, L1))
        A1, A2 = accs(a.eval, L1), accs(a.eval, L2)
        floors[grp] = dict(train=float(tr.max()), val=float(np.nanmax(va)), acc={k: abs(A1[k] - A2[k]) for k in A1})
    pairs = {"B legacy vs fast": (R("exp29", "eqB_legacy"), R("exp40", "eqB_fast"), "B"), "A05 legacy vs fast": (R("exp29", "eqA05_legacy"), R("exp40", "eqA05_fast"), "A05"),
             "F05 plain vs fast": (R("exp40", "eqF05_plain"), R("exp40", "eqF05_fast"), "A05" if a.floor == "repeat" else "F05"),
             "K plain vs fast": (R("exp40", "eqK_plain"), R("exp40", "eqK_fast"), "A05" if a.floor == "repeat" else "K")}
    for nm, (ref, new, fl) in pairs.items():
        F = floors[fl]
        tr = np.abs(curve(a.ck, ref, "train_running") - curve(a.ck, new, "train_running")) / curve(a.ck, ref, "train_running")
        va = np.abs(val_curve(a.ck, ref) - val_curve(a.ck, new)) / np.abs(val_curve(a.ck, ref))
        Ar, An = accs(a.eval, ref), accs(a.eval, new)
        bad = [k for k in Ar if abs(Ar[k] - An[k]) > max(3.0, 2 * F["acc"].get(k, 0.0))]
        t1 = bool(tr.max() <= max(0.02, 2 * F["train"]) and np.nanmax(va) <= max(0.02, 2 * F["val"]))
        t2 = len(bad) <= 0.05 * len(Ar)
        res[nm] = dict(T1=t1, T2=t2, max_rel_train=float(tr.max()), max_rel_val=float(np.nanmax(va)), n_probe=len(Ar), n_probe_out=len(bad),
                       max_abs_probe=float(max(abs(Ar[k] - An[k]) for k in Ar)), mean_abs_probe=float(np.mean([abs(Ar[k] - An[k]) for k in Ar])),
                       floor_train=F["train"], floor_val=F["val"], floor_mean_abs_probe=float(np.mean(list(F["acc"].values()))))
        ok_all &= t1 and t2
        print(f"  {nm:22s} T1 {'PASS' if t1 else 'FAIL'} (train {tr.max():.3f}, val {np.nanmax(va):.3f}; floor {F['train']:.3f}/{F['val']:.3f})  "
              f"T2 {'PASS' if t2 else 'FAIL'} ({len(bad)}/{len(Ar)} beyond, mean |d| {res[nm]['mean_abs_probe']:.2f} pp vs floor {res[nm]['floor_mean_abs_probe']:.2f})")
    res["PASS"] = bool(ok_all)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)
    print("EQUIV40 PASS" if ok_all else "EQUIV40 FAIL")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Fixed-compromise encoder + adaptive read-out, vs the matched full model.

Step 3 of encoder_vs_readout_preference.py pins the ENCODER at the simplex
centroid -- one single encoder serving every preference -- and sweeps only the
read-out over the 15 operating points. Step 1 lets both move together, which is
the reported configuration.

This is the control behind the claim that "fixed-compromise encoder + adaptive
read-out 42.88 % vs Full STEER 55.53 %". Reported on the same footing on both
sides: per-task best over the 15 points, per-task value at the task's own vertex,
and the 3-task average of each.
"""
import argparse, csv, json, os
import numpy as np

TASKS = ["share", "unique1", "unique2"]
TNICE = {"share": "Shape", "unique1": "Deformation", "unique2": "Texture"}
CO = {"share": 0, "unique1": 1, "unique2": 2}
VX = {"share": (1., 0., 0.), "unique1": (0., 1., 0.), "unique2": (0., 0., 1.)}


def pear(x, y):
    x = np.asarray(x, float) - np.mean(x); y = np.asarray(y, float) - np.mean(y)
    d = float(np.sqrt((x * x).sum() * (y * y).sum()))
    return float((x * y).sum() / d) if d > 0 else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="Output_local/reprobe_20261118_fixed_compromise")
    ap.add_argument("--groups", default="reported,lora_only,full")
    ap.add_argument("--draw", default="42", help='subsample seed, or "avg"')
    a = ap.parse_args()
    rows = list(csv.DictReader(open(os.path.join(a.dir, "enc_vs_readout.csv"))))
    for r in rows:
        for k in ("enc_R", "enc_U1", "enc_U2", "ro_R", "ro_U1", "ro_U2", "test_acc"):
            r[k] = float(r[k])
        r["subsample_seed"] = int(r["subsample_seed"])
    out = {}

    for tag, draw in (("paper draw 42", 42), ("draw-averaged (10)", None)):
        print(f"\n{'='*118}\n{tag}\n{'='*118}")
        print(f"  {'arm':<12}{'configuration':<42}"
              + "".join(f"{TNICE[t]:>15}" for t in TASKS) + f"{'3-task avg':>13}")
        out[tag] = {}
        for g in a.groups.split(","):
            runs = sorted({r["run"] for r in rows
                           if r["run"].rsplit("_s", 1)[0] == g})
            if not runs:
                print(f"  [skip] {g}"); continue
            grid = []
            for r in rows:
                p = (r["ro_R"], r["ro_U1"], r["ro_U2"])
                if p not in grid:
                    grid.append(p)
            grid.sort(key=lambda p: (-p[0], -p[1]))

            def curve(step, run, task):
                acc = {}
                for r in rows:
                    if (r["step"] != step or r["run"] != run or r["task"] != task
                            or (draw is not None and r["subsample_seed"] != draw)):
                        continue
                    acc.setdefault((r["ro_R"], r["ro_U1"], r["ro_U2"]),
                                   []).append(r["test_acc"])
                return np.array([np.mean(acc[p]) * 100 for p in grid])

            cfg = {}
            for step, nice in (("step1_coupled",
                                "encoder + read-out both move (reported)"),
                               ("step3_encoder_pinned",
                                "FIXED centroid encoder, read-out moves")):
                for sel in ("best", "vertex"):
                    vals = {}
                    for t in TASKS:
                        per = [curve(step, run, t) for run in runs]
                        if sel == "best":
                            v = [c.max() for c in per]
                        else:
                            iv = grid.index(VX[t])
                            v = [c[iv] for c in per]
                        vals[t] = (float(np.mean(v)), float(np.std(v, ddof=1)))
                    avg = float(np.mean([vals[t][0] for t in TASKS]))
                    cfg[(step, sel)] = dict(per_task=vals, avg=avg)
                    lbl = f"{nice}, {'best over 15' if sel=='best' else 'at own vertex'}"
                    print(f"  {g:<12}{lbl:<42}"
                          + "".join(f"{vals[t][0]:>9.2f}±{vals[t][1]:.2f}" for t in TASKS)
                          + f"{avg:>13.2f}")
            # correlations under the fixed encoder
            cors = {}
            for t in TASKS:
                v = [pear([p[CO[t]] for p in grid],
                          curve("step3_encoder_pinned", run, t)) for run in runs]
                cors[t] = (float(np.mean(v)), float(np.std(v, ddof=1)),
                           int(sum(1 for x in v if x > 0.521)))
            print(f"  {'':<12}{'  ^ fixed-encoder diagonal Pearson r':<42}"
                  + "".join(f"{cors[t][0]:>+9.3f}[{cors[t][2]}/5]" for t in TASKS))
            delta = {t: cfg[("step1_coupled", "best")]["per_task"][t][0]
                     - cfg[("step3_encoder_pinned", "best")]["per_task"][t][0]
                     for t in TASKS}
            print(f"  {'':<12}{'  ^ Δ (coupled − fixed encoder), best over 15':<42}"
                  + "".join(f"{delta[t]:>+15.2f}" for t in TASKS)
                  + f"{np.mean(list(delta.values())):>+13.2f}")
            out[tag][g] = {f"{k[0]}|{k[1]}": v for k, v in cfg.items()}
            out[tag][g]["diagonal_pearson_fixed_encoder"] = cors
            out[tag][g]["delta_best"] = delta
        print()
    json.dump(out, open(os.path.join(a.dir, "stats_fixed_compromise.json"), "w"),
              indent=1, default=float)
    print(f"-> {a.dir}/stats_fixed_compromise.json")


if __name__ == "__main__":
    main()

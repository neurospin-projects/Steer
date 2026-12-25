"""Training health of one Exp72 run: the launch condition for seeds 43 and 44. Nothing here compares methods or asks whether STEER wins.
    python3 health72.py <run folder>      exit code 0 = healthy"""
import json
import math
import os
import sys

import numpy as np

f = sys.argv[1]; bad = []; L = json.load(open(os.path.join(f, "train_log.json"))); c = json.load(open(os.path.join(f, "config.json")))


def ck(n, ok, info=""): print("OK   " if ok else "WRONG", n, info); bad.extend([] if ok else [n])


ck("finished", os.path.exists(os.path.join(f, "DONE")))
if "method" in c:
    ck("losses finite", all(math.isfinite(r["loss"]) for r in L)); ck("loss lower at the end than at the first evaluation", L[-1]["loss"] < L[0]["loss"], (round(L[0]["loss"], 3), round(L[-1]["loss"], 3))); b = {k: float(np.mean(v)) for k, v in L[-1]["balanced_accuracy"].items()}; ck("features above chance (50) on validation", max(b.values()) > 55, {k: round(v, 1) for k, v in b.items()})
else:
    st, va = [r for r in L if r["kind"] == "step"], [r for r in L if r["kind"] == "validation"]; ls = [k for k in st[-1] if k in ("loss/R", "loss/U1", "loss/U2")]; ck("losses and gradients finite", all(math.isfinite(r["gradient_norm"]) and all(math.isfinite(r[k]) for k in r if k.startswith("loss/")) for r in st)); v0, v1 = va[0]["validation_loss_centroid"], va[-1]["validation_loss_centroid"]; own = [k for k in v1 if f"loss/{k}" in ls]; ck("unique objectives lower at the end than at the first validation, on new recordings", all(v1[k] < v0[k] + .02 for k in own if k != "R"), {k: (v0[k], v1[k]) for k in own})
    er = va[-1]["erank/C"]; use = [h for h in er if h[0] == "h" or h[0].upper() in {k[5] for k in ls}]; ck("no collapsed head: effective rank above 3", all(er[h] > 3 for h in use), {h: er[h] for h in use}); b = {k: float(np.mean(v)) for k, v in va[-1]["balanced_accuracy/C"].items()}; ck("features above chance (50) on validation", max(b.values()) > 55, {k: round(v, 1) for k, v in b.items()})
    if c["configuration"] in ("A1", "54E"):
        q = {k[len("loss/adapter_over_base/"):]: v for r in st for k, v in r.items() if k.startswith("loss/adapter_over_base/")}; ck("adapters of both families grew and stay below the base weights x 3", all(.001 < v < 3 for v in q.values()), {k: round(v, 3) for k, v in q.items()})
    if c["configuration"] == "54E":
        ck("penalty calibrated, active and finite", all(0 < v < 1e6 for v in c["last_gamma"].values()) and max(r["ramp"] for r in st) == 1, {k: round(v, 3) for k, v in c["last_gamma"].items()})
print("HEALTHY" if not bad else f"NOT HEALTHY: {bad}", f, f"{c['minutes']} min"); sys.exit(bool(bad))

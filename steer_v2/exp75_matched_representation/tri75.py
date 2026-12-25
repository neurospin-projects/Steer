"""Exp75 on TriFeature: encoders + four heads joined (EH), with core55.cell unchanged (same probe, subsets and choices as the other formats).   python3 tri75.py --root <folder with features/> --model <name> --n-jobs 22      -> icml_outputs/exp75/tri/<tag>_full.npz, _low.npz"""
import argparse, json, os, sys, time      # noqa: E401

import numpy as np
from joblib import Parallel, delayed

H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "exp55_downstream")); import core55 as K      # noqa: E402,E702
ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--model", required=True); ap.add_argument("--tag", default=""); ap.add_argument("--n-jobs", type=int, default=22); a = ap.parse_args(); O = os.path.join(os.environ.get("STEER_V2_OUT") or os.path.join(H, "..", "..", "icml_outputs"), "exp75", "tri"); os.makedirs(O, exist_ok=True); T = json.load(open(os.path.join(a.root, "tasks.json"))); P = list(json.load(open(os.path.join(a.root, "features", a.model, "audit.json")))["preferences"]); K.REPS["EH"] = ("h1", "h2", "r1", "u1", "r2", "u2")


def one(j):
    K.REPS["EH"] = ("h1", "h2", "r1", "u1", "r2", "u2"); return K.cell(a.root, a.model, spec=T[j["task"]], **j)


for n, J in (("full", [dict(pref=p, rep="EH", task=t) for p in P for t in T]), ("low", [dict(pref=p, rep="EH", task=t, frac=f, sub=s, cv=True) for f in (.1, .05) for s in range(5) for p in P for t in T])):
    fp = os.path.join(O, f"{a.tag or a.model}_{n}.npz"); t0 = time.time()
    if os.path.exists(fp): continue      # noqa: E701
    R = [r for q in Parallel(a.n_jobs)(delayed(one)(j) for j in J) for r in q]; np.savez_compressed(fp + ".tmp.npz", rows=json.dumps([r[0] for r in R]), pred=np.stack([r[1] for r in R])); os.replace(fp + ".tmp.npz", fp); print("DONE", a.model, n, len(J), f"{time.time() - t0:.0f} s", flush=True)

"""Is a dataset complete and healthy? (condition for launching more seeds)   P, A1, 54E: finished, all losses finite, evaluation written without missing values.   python3 health58.py --dataset humor --seed 42"""
import argparse, json, os, sys      # noqa: E401
import numpy as np
ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--seed", default="42"); a = ap.parse_args(); R = os.environ.get("STEER_V2_OUT") or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "icml_outputs"); bad = []
for c in ("P", "A1", "54E"):
    d = os.path.join(R, "exp58", "runs", a.dataset, f"{c}_s{a.seed}"); f = os.path.join(R, "exp58", "cells", a.dataset, f"exp58__{c}{'' if a.seed == '42' else '@' + a.seed}.npz")
    if not os.path.exists(os.path.join(d, "DONE")):
        bad.append(f"{c}: training not finished"); continue
    L = json.load(open(os.path.join(d, "train_log.json"))); st = [e for e in L if e["kind"] == "step"]; va = [e for e in L if e["kind"] == "validation"]; x = [v for e in st for k, v in e.items() if isinstance(v, (int, float))]
    if not np.isfinite(x).all(): bad.append(f"{c}: non-finite value in the log")      # noqa: E701
    r = va[-1]["erank/C"]; print(c, "last losses", {k[5:]: st[-1][k] for k in st[-1] if k.startswith("loss/") and k[5:] in ("R", "U1", "U2", "P_1", "P_2")}, "rank at C", r)
    if min(r["h1"], r["h2"]) < 2: bad.append(f"{c}: collapsed encoder")      # noqa: E701
    if not os.path.exists(f): bad.append(f"{c}: not evaluated"); continue      # noqa: E701,E702
    q = np.load(f, allow_pickle=True); n = len(json.loads(str(q["rows"]))); ok = n == (168 if c == "P" else 168 * 16) and np.isfinite(q["test_bal"]).all(); print("  cells", n); ok or bad.append(f"{c}: evaluation incomplete ({n} cells)")
print("HEALTH", a.dataset, a.seed, "FAIL: " + "; ".join(bad) if bad else "PASS"); sys.exit(bool(bad))

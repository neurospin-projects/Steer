"""Exp58, complements to the report: other label fractions, comparison with the specialists of Exp53, other metrics.   python3 extra58.py --dataset humor"""
import argparse, os, sys      # noqa: E401
import numpy as np
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE); from analyze58 import Cells      # noqa: E402
ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); a = ap.parse_args(); S = Cells(a.dataset); LOW = (.05, .1); seeds = [s for s in (42, 43, 44) if all((m if s == 42 else f"{m}@{s}") in S.d for m in ("P", "A1", "54E"))]; nm = lambda m, s: m if s == 42 else f"{m}@{s}"      # noqa: E731
o = ["## Difference by label fraction", "| difference | seed | 1 % | 5 % | 10 % | 25 % | 100 % |", "|---|---|---|---|---|---|---|"]
for x, y in (("54E", "P"), ("54E", "A1")):
    o += [f"| {x} - {y} | {s} | " + " | ".join(S.diff(S.end(nm(x, s), (f,)), S.end(nm(y, s), (f,))) for f in (.01, .05, .1, .25, 1.)) + " |" for s in seeds]
o += ["", "## Against the Exp53 models (seed 42), 5 and 10 % labels", "| difference | value |", "|---|---|"] + [f"| {m} - {r} | {S.diff(S.end(m, LOW), S.end(r, LOW))} |" for m in ("P", "54E") for r in ("vision", "text", "joint", "shared_controlled", "untrained", "length") if r in S.d]
o += ["", "## Other metrics, seed 42, mean over tasks, 5 and 10 % labels (selection still on balanced accuracy)", "| model | accuracy | macro-F1 | AUROC |", "|---|---|---|---|"] + [f"| {m} | " + " | ".join(f"{100 * np.mean([S.pick(m, f)[2][k] for f in LOW]):.1f}" for k in ("acc", "f1", "auc")) + " |" for m in ("raw", "SimCLR", "CoMM", "FactorCL", "P", "A1", "54E")]
t = "\n".join(o); print(t); open(os.path.join(HERE, "tables", f"extra_{a.dataset}.md"), "w").write(t + "\n")

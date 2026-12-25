"""Exp63 tables from the stored cells.   python3 table63.py humor|mosei_multitask [representation ...]"""
import glob
import json
import os
import re
import sys

import numpy as np

ds = sys.argv[1]; reps = sys.argv[2:] or ["enc", "heads", "cat"]; O = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "icml_outputs", "exp63", ds); T = {}
for f in glob.glob(os.path.join(O, "*.json")):
    b = os.path.basename(f)[:-5].replace("exp58__", "").replace("exp53__", "Exp53 "); m, s = (re.split("@", b) + ["42"])[:2]
    for r in json.load(open(f)):
        for q in ("acc", "bal"):
            if r.get("frac", 1) == 1:
                T.setdefault((m, r["pref"], r["rep"], r["protocol"], r["label"], q), {})[s] = r[q]
cols = [("factorcl", "ge0", "acc"), ("factorcl", "ge0", "bal"), ("comm", "gt0", "bal"), ("ours", "gt0", "bal")] if ds != "humor" else [("factorcl", "gt0", "acc"), ("comm", "gt0", "bal"), ("ours", "gt0", "bal")]; print("| Model | Preference | Representation | " + " | ".join(f"{p}, {l_}, {q}" for p, l_, q in cols) + " | seeds |\n|" + "---|" * (len(cols) + 4))
for m, p, r in sorted({k[:3] for k in T if k[2] in reps}):
    v = [T[m, p, r, *c] for c in cols]; print(f"| {m} | {p} | {r} | " + " | ".join(f"{np.mean(list(x.values())):.1f}" + (f" ± {np.std(list(x.values()), ddof=1):.1f}" if len(x) > 1 else "") for x in v) + f" | {len(v[0])} |")

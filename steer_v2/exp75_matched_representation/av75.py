"""Exp75 on AV-MNIST: encoders + trained heads, with eval72.py unchanged except for the list of representations and the output folder.   python3 av75.py --model A1@42        -> icml_outputs/exp75/av/<model>.npz
SimCLR: [h1, h2, u1, u2] (its r heads were never trained). FactorCL: [h1, h2] and its projections m1, m2. CoMM: its stored blocks only, no joined format"""
import os
import sys

H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp72_avmnist"); sys.path.insert(0, H); f = os.path.join(H, "eval72.py"); s = open(f).read(); m = sys.argv[sys.argv.index("--model") + 1].split("@")[0]
B = {"FactorCL": ("h1", "h2", "m1", "m2"), "SimCLR": ("h1", "h2", "u1", "u2")}.get(m, ("h1", "h2", "r1", "u1", "r2", "u2"))
for a, b in (('REPS = E8.REPS | dict(r1u1=("r1", "u1"), r2u2=("r2", "u2"), shared=("r1", "r2"), unique=("u1", "u2"))', f"REPS = dict(EH={B!r})"), ('fp = os.path.join(out, "cells", a.model + ".npz")', 'fp = os.path.join(out, "..", "exp75", "av", a.model + ".npz")')):
    assert s.count(a) == 1, a; s = s.replace(a, b)      # noqa: E702
sys.argv[0] = f; exec(compile(s, f, "exec"), {"__name__": "__main__", "__file__": f})

"""Exp64 evaluation of one frozen model of a matched pipeline, on the features of that pipeline.
  official   the published probes of exp63 (FactorCL and CoMM, plus ours) at C, R, U1, U2, all training labels   -> exp64/<family>/exp63/<dataset>/
  budgets    16 preferences, 5, 10, 25 and 100 % of the labels, 5 subsets, probes of Exp58                       -> exp64/<family>/exp58/cells/<dataset>/
    python3 eval64.py --family C --dataset mosi --models exp58/54E@42     (also raw, length, untrained)
MOSI groups are the videos (as for MOSEI), so that labelled subsets and folds contain whole videos. UR-FUNNY and MUsTARD have no usable grouping variable."""
import os
import sys

import numpy as np

import pipe64 as P

a = sys.argv; g = lambda k: a[a.index(k) + 1]; fam, ds = g("--family"), g("--dataset"); out = os.path.join(os.environ.get("STEER_V2_OUT") or os.path.join(P.D.ROOT, "icml_outputs"), "exp64", fam); i = a.index("--family"); del a[i:i + 2]
P.install(fam, ds, out)                                              # before the evaluation modules are imported: they copy names
H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(H, "..", "exp63_official_evaluation"), os.path.join(H, "..", "exp58_realdata_steer")]; sys.path.append(os.environ.get("COMM_CODE", ""))
import eval63 as E3                                                 # noqa: E402
import eval58 as E8                                                 # noqa: E402

cache = []


def real(d, dev="cuda", limit=0):
    if not cache:
        q = P.A.Official(d, fam, dev); cache.append(q)
        if d == "mosi":
            q.group = {s: np.array([v.strip("b'").rsplit("_", 1)[0] for v in x]) for s, x in q.group.items()}
    return cache[0]


P.D.Real = real; assert E8.features is P.features and E8.OUT == out; E3.main(); a += ["--fracs", ".05", ".1", ".25", "1"]; E8.main()

"""Exp69: four heads against joined encoders for every model (ablation).   -> tables/exp69_heads_vs_encoders.md"""
import json, os      # noqa: E401
import numpy as np
import lib69 as K
import tables69 as T
r = []
for b, bn in T.B2:
    for s in T.J:
        q = T.J[s][b]; f = lambda m, h: T.pol(q, m, h).mean(1) - T.pol(q, m, h, "enc").mean(1)      # noqa: E731
        p = np.array(q["P|heads"]["test"]).mean(1) - np.array(q["P|enc"]["test"]).mean(1); sp = lambda m, rep: (T.pol(q, m, "hi", rep) - T.pol(q, m, "lo", rep)).mean()      # noqa: E731
        r.append([K.title(s), bn, K.sg(p), K.sg(f("A1", "v1")), K.sg(f("54E", "v1")), K.sg(f("A1", "centroid")), K.sg(f("54E", "centroid"))] + [f"{sp(m, 'heads'):+.1f} / {sp(m, 'enc'):+.1f}" for m in ("A1", "54E")])
T.w("exp69_heads_vs_encoders", "Exp69 ablation: four heads minus joined encoders", "Mean (seeds 42, 43, 44). Positive: the four heads are better. Same models, same probes. Selected = V1 consensus of two seeds, scored on the third, each representation with its own choice.", T.tab(["Dataset", "Labels", "P", "A1 selected", "54E selected", "A1 centroid", "54E centroid", "A1 reproducible span, heads / encoders", "54E reproducible span, heads / encoders"], r))

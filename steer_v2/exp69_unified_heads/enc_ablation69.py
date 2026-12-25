"""Ablation of the representation, second protocol: P, A1, 54E on the four heads and on the encoder outputs [h1, h2], one preference per task chosen on two seeds (V1), scored on the third. -> tables/criteria_T6_representation.md"""
import json
import os

import numpy as np

import criteria69 as C
import lib69 as K

rows = []; fm = lambda v: f"{np.mean(v):.1f}"      # noqa: E731
for src in ("tri", "mm", "own:nn", "F:nn", "C:nn", "own:mosei", "F:mosei", "C:mosei"):
    J = json.load(open(os.path.join(C.OD, src.replace(":", "_") + ".json")))
    for b in ("few", "all"):
        k = K.keep(src, b); g = lambda m, r: (lambda q: None if q is None else tuple(v[..., k] for v in q))(K.L(src, m, r, b)); st = J["budgets"][b]; bs = {n: np.mean([q["test"][t] for t in (k if src == "mm" else range(len(st["kept"])))]) for n, q in st["baselines"].items() if n != "P, four heads"}; best = max(bs, key=bs.get); o = [K.title(src), dict(few="5-10 %", all="100 %")[b]]      # noqa: E731
        for r in ("heads", "enc"):
            o.append(fm(g("P", r)[1]))
            for m in ("A1", "54E"):
                q = g(m, r); o.append("–" if q is None else f"{fm(q[1][:, K.CEN])} → {fm(C.at(q[1], C.picks(q[0], 'v1')).mean(1))}")
        rows.append(o + [f"{best} {bs[best]:.1f}"])
h = ["Dataset", "Labels", "P, heads", "A1, heads", "54E, heads", "P, encoders", "A1, encoders", "54E, encoders", "Strongest baseline"]; t = "\n".join(["| " + " | ".join(h) + " |", "|" + "---|" * len(h)] + ["| " + " | ".join(r) + " |" for r in rows])
open(os.path.join(K.H, "tables", "criteria_T6_representation.md"), "w").write("# Exp69: four heads or encoder outputs\n\nMean over tasks. Arrow: centroid → preference chosen per task on the two other seeds. The four heads are the representation fixed in advance; the encoder columns are the ablation and are not used for any verdict.\n\n" + t + "\n"); print(t)

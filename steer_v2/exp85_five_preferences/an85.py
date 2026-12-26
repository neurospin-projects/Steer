"""Exp85: 5 against 15 preferences per update, with the functions of Exp78/69 unchanged (view85.sh first).   python3 an85.py <source> [...] | diag     -> tables/json/<source>.json"""
import json, os, sys      # noqa: E401

H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(H, "..", q) for q in ("exp69_unified_heads", "exp78_consolidation")]
import lib69 as K      # noqa: E402

K.X = os.path.join(H, "..", "..", "icml_outputs", "exp85", "view"); assert os.path.isdir(K.X); NEW = {"E70": "A1m5", "E71": "54Em5"}
if sys.argv[1] == "diag":
    out = {}
    for m in ("P", "A1", "54E", "E70", "E71"):
        for r in ("u1", "u2", "r1", "r2", "heads"):
            for e, x in (("heldout", None), ("test200", "test200")):
                q = K.L("tri", m, r, "all", x)
                if q is not None: out.setdefault(NEW.get(m, m), {}).setdefault(r, {})[e] = {n: q[1][:, 0 if q[1].shape[1] == 1 else p].tolist() for n, p in zip("C R U1 U2".split(), (K.CEN, K.R, K.U1, K.U2))}      # noqa: E701
    json.dump(out, open(os.path.join(H, "tables", "json", "tri_heads.json"), "w")); import criteria69 as C; import numpy as np; rows = []      # noqa: E401,E702
    for b in ("all", "few"):
        for e, x in (("held-out 3,000", None), ("test 200", "test200")):
            A = {m: K.L("tri", m, "heads", b, x) for m in ("A1", "E70", "54E", "E71")}
            for t, n in enumerate(("shape", "deformation", "texture")):
                r = [n, {"all": "100 %", "few": "5-10 %"}[b], e]
                for m, (V, T) in A.items(): s = {h: C.at(T, C.picks(V, h))[:, t] for h in ("v1", "hi", "lo")}; r.append(f"{T[:, K.CEN, t].mean():.1f} / {s['v1'].mean():.1f} / {(s['hi'] - s['lo']).mean():.1f}")      # noqa: E701,E702
                rows.append(r)
    open(os.path.join(H, "tables", "EXP85_table_6_trifeature_both_test_sets.md"), "w").write("# Exp85, table 6: TriFeature on both test sets\n\nFour heads, linear probe, mean of three seeds: centroid / selected preference / span. Preferences are chosen on validation scores, the same for both test sets.\n\n| Factor | Labels | Test set | A1, 15 | A1, 5 | 54E, 15 | 54E, 5 |\n|---|---|---|---|---|---|---|\n" + "\n".join("| " + " | ".join(r) + " |" for r in rows) + "\n"); sys.exit()
import cons78 as G      # noqa: E402

import numpy as np      # noqa: E402

ext = G.extend


def extend(S):
    """AV-MNIST: the container loads a fixed list of models; the two new ones are added in the same form"""
    S = ext(S)
    if isinstance(S, G.C.AV):
        for m in NEW:
            for d in K.S: z = np.load(os.path.join(K.X, "exp72", "cells", f"{m}@{d}.npz")); S.q[m, d] = dict(rows=json.loads(str(z["rows"])), pred=z["pred"], y=z["y"], g=np.unique(z["group"], return_inverse=True)[1])      # noqa: E701,E702
    return S


G.extend = extend; G.OD = os.path.join(H, "tables", "json")
for s in sys.argv[1:]:
    G.run(s); f = os.path.join(G.OD, s.replace(":", "_") + ".json"); t = open(f).read()
    for a, b in NEW.items(): t = t.replace(f'"{a}', f'"{b}')      # noqa: E701
    open(f, "w").write(t)

"""Exp94: STEER V2 (54E, 15 preferences) and A1 against every external method, the new ones included, with the functions of Exp69 and Exp78 unchanged. A method whose scores are not there yet is left out.
python3 cons94.py <source> ...      tri tri@test200 mm:general mm av own:mosei own:nn C:mosei C:nn F:mosei F:nn own:humor C:humor F:humor C:mosi F:mosi C:sarcasm F:sarcasm      -> tables/json/<source>.json
python3 cons94.py --check           the values of Exp78 must come out again for the methods of Exp78"""
import glob
import json
import os
import sys

H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(H, "..", "exp78_consolidation"), os.path.join(H, "..", "exp69_unified_heads")]; arg = sys.argv[1:]; sys.argv = ["x", "none"]; import cons78 as Z      # noqa: E402,E702
import numpy as np                                                   # noqa: E402

C, K = Z.C, Z.K; NEW = ("DeCUR", "FOCAL", "FOCALnoTemp", "CrossSelf", "InfMasking"); Z.OD = os.path.join(H, "tables", "json"); Z.MODELS = ("A1", "54E"); X94 = os.path.join(K.X, "exp94", "tri"); _tri, _ext = K._tri, Z.extend


def tri(model, seed):
    """the cells of tri94.py, read as those of the other methods"""
    if model not in NEW and not model.startswith("SupCon"): return _tri(model, seed)      # noqa: E701
    n = f"{model}_s{seed}"; best = {}
    for g, few in (("full", 0), ("cvlow", 1)):
        p = os.path.join(X94, n, "cells", f"{g}_{n}.npz")
        if not os.path.exists(p): return None      # noqa: E701
        for i, r in enumerate(json.loads(str(np.load(p, allow_pickle=True)["rows"]))):
            q = (r["rep"], K.pref(r["pref"]), r["frac"], r["subset"] if few else 0, r["task"]); s = (r["cv"], -r["cv_loss"]) if few else (r["val"], -r["val_loss"])
            if q not in best or s > best[q][0]: best[q] = (s, 100 * r["heldout"], 100 * r["test"], (p, i))      # noqa: E701
    return {k: (100 * v[0][0], *v[1:]) for k, v in best.items()}, ["shape", "deformation", "texture"]


def extend(S):
    S = _ext(S)
    for m in NEW:
        for d in K.S:
            if isinstance(S, C.AV):
                f = os.path.join(K.X, "exp72", "cells", f"{m}@{d}.npz")
                if os.path.exists(f): z = np.load(f); S.q[m, d] = dict(rows=json.loads(str(z["rows"])), pred=z["pred"], y=z["y"], g=np.unique(z["group"], return_inverse=True)[1])      # noqa: E701,E702
            if isinstance(S, C.MM):
                f = os.path.join(K.X, "exp69", "mmscores", f"{m}@{d}.npz")
                if os.path.exists(f): z = np.load(f); S.q[m, d] = {k: z[k] for k in z.files}      # noqa: E701,E702
    S.models = S.models + NEW; return S


K._tri, Z.extend = __import__("functools").lru_cache(None)(tri), extend
if __name__ == "__main__":
    if arg == ["--check"]:
        n = bad = 0
        for f in glob.glob(os.path.join(Z.OD, "*.json")):
            a, b = json.load(open(f)), json.load(open(os.path.join(H, "..", "exp78_consolidation", "tables", "json", os.path.basename(f))))
            for bu in b["budgets"]:
                for m, v in b["budgets"][bu]["baselines"].items(): w = a["budgets"][bu]["baselines"][m]; n += 1; bad += v["rep"] != w["rep"] or not np.allclose(v["seeds"], w["seeds"])      # noqa: E701,E702
                for m in ("A1", "54E"):
                    v, w = b["budgets"][bu]["models"][m], a["budgets"][bu]["models"][m]; n += 1; bad += not np.allclose(v["score"]["v1"], w["score"]["v1"]) or any(not np.allclose(q["ci"], w["against"][k]["ci"]) for k, q in v["against"].items() if k.split()[0] not in ("E70", "E71"))
        print("compared", n, "different", bad); assert not bad
    for s in arg if arg != ["--check"] else (): Z.run(s)      # noqa: E701

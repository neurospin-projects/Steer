"""New models inside the unchanged scoring functions of Exp69 and Exp78 (used by Exp88, Exp86-N and Exp87-D). Only the places where files are read are extended; selection, left-out seed, bootstrap and verdicts are the original code.
install({name: (tree, configuration)}): name as shown, tree = output tree of the variant, configuration = name inside the tree (P, A1, 54E)"""
import copy, functools, inspect, json, os, sys      # noqa: E401

import numpy as np

H = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(H, "..", q) for q in ("exp69_unified_heads", "exp78_consolidation")]
import lib69 as K      # noqa: E402

NEW = {}; X = K.X


def patch(mod, name, *rep):
    f = getattr(mod, name); s = inspect.getsource(inspect.unwrap(f))
    for a, b in rep: assert s.count(a) >= 1, (name, a); s = s.replace(a, b)      # noqa: E702
    exec(compile(s, f"{name} (Exp69/78, patched)", "exec"), mod.__dict__)


def install(new, models=()):
    import cons78 as G
    NEW.update(new); K.NEW, K.TREE, K.CFG = NEW, lambda m: NEW[m][0] if m in NEW else K.X, lambda m: NEW[m][1] if m in NEW else m
    patch(K, "_tri", ('model in ("E70", "E71")', '(model in ("E70", "E71") or model in NEW)'), ('os.path.join(X, "exp7071", "tri", f"{model}_s{seed}")', 'os.path.join(TREE(model), *(() if model in NEW else ("exp7071",)), "tri", f"{model}_s{seed}")'), ('os.path.join(X, "exp75"', 'os.path.join(TREE(model), "exp75"'))
    patch(K, "_mm", ("os.path.join(X, q)", "os.path.join(TREE(model), q)"), ("{model}@", "{CFG(model)}@"), ("{model}.npz", "{CFG(model)}.npz"))
    plain = tuple(m for m, (_, c) in NEW.items() if c == "P"); st = tuple(m for m in NEW if m not in plain); K.STEER = K.STEER + st; G.MODELS = ("A1", "54E") + st; G.PLAIN = ("P",) + plain
    patch(G, "run", ('if m == "P" and "heads" in c: base["P, four heads"] = ("P", "heads", c["heads"])', 'if m in PLAIN and "heads" in c: base[m + ", four heads"] = (m, "heads", c["heads"])'))
    ext = G.extend

    def extend(S):
        S = ext(S); S.models = S.models + plain; S.bud = ("all",) if S.src == "mm:general" else ("all", "25 %", "10 %", "5 %", "few")
        for m, (tree, c) in NEW.items():
            for d in K.S:
                if isinstance(S, G.C.AV):
                    f = os.path.join(tree, "exp72", "cells", f"{c}@{d}.npz")
                    if os.path.exists(f): z = np.load(f); S.q[m, d] = dict(rows=json.loads(str(z["rows"])), pred=z["pred"], y=z["y"], g=np.unique(z["group"], return_inverse=True)[1])      # noqa: E701,E702
                if isinstance(S, G.C.MM):
                    f = os.path.join(tree, "exp69", "mmscores", f"{c}@{d}.npz")
                    if os.path.exists(f): z = np.load(f); S.q[m, d] = {k: z[k] for k in z.files}      # noqa: E701,E702
        if isinstance(S, G.C.Released):
            old = S.get

            def get(m, d, r):
                if m not in NEW: return old(m, d, r)      # noqa: E701
                tree, c = NEW[m]; s = copy.copy(S); s.q = {(c, d): S.q[m, d]} if (m, d) in S.q else {}; x, K.X = K.X, tree
                try: return G.C.Released._get(s, c, d, r)      # noqa: E701
                finally: K.X = x      # noqa: E701
            S.get = functools.lru_cache(None)(get)
        return S
    G.extend = extend; return G


T88 = os.path.join(X, "exp88"); EXP88 = {v: (os.path.join(T88, v), v.split("_")[0]) for v in ("P_Std", "A1_PrefStd", "54E_FixedStd", "54E_PrefStd")}
T86, T87 = os.path.join(X, "exp86n"), os.path.join(X, "exp87d"); EXP86 = {"A1std": (T86, "A1"), "54Estd": (T86, "54E")}; EXP87 = {"A1delayed": (T87, "A1"), "54Edelayed": (T87, "54E")}
if __name__ == "__main__":      # python3 lib88.py 88|86|87 <output folder> source ...
    G = install({"88": EXP88, "86": EXP86, "87": EXP87}[sys.argv[1]]); G.OD = sys.argv[2]; os.makedirs(G.OD, exist_ok=True)
    for s in sys.argv[3:]: G.run(s)      # noqa: E701

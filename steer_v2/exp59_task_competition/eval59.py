"""Exp59: matched multimodal read-out (vision encoder + text encoder, 80 dimensions) of the frozen Exp53 specialists. The encoder a specialist does not train stays at its starting weights. unique = encoder of the vision specialist + encoder of the text specialist. Same probe, subsets and cross-validation as eval58.py.   python3 eval59.py"""
import json, os, sys, time      # noqa: E401
import numpy as np
import torch
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "..", "exp58_realdata_steer"), os.path.join(HERE, "..", "exp53_realdata")]
import data53 as D, enc53 as N, obj53 as O, probe53 as PR      # noqa: E401,E402
from train53 import OUT, features      # noqa: E402

dev = "cuda"; data = D.Real("mosei_multitask", dev); Y = {s: torch.as_tensor(data.y[s].T, device=dev) for s in D.SPLITS}; g = data.group["train"]; o = os.path.join(OUT, "exp58", "cells", data.ds)
def Z(run):
    m = N.make(data, 42, dev, True); N.mode(m, False)
    if run: m = N.load(m, os.path.join(OUT, "exp53", "runs", data.ds, run + "_s42"))      # noqa: E701
    return {s: {k: v for k, v in features(m, data, s, O.C).items() if k in ("h1", "h2")} for s in D.SPLITS}
U, V, T = Z(None), Z("vision"), Z("text"); d = lambda a, b, k: max(float((a[s][k] - b[s][k]).abs().max()) for s in a)      # noqa: E731
print("untrained encoder unchanged: text in the vision run", d(V, U, "h2"), "| vision in the text run", d(T, U, "h1"), "| trained ones differ", d(V, U, "h1"), d(T, U, "h2"), flush=True); assert d(V, U, "h2") < 1e-3 and d(T, U, "h1") < 1e-3
for name, (a, b) in dict(vision_mm=(V, V), text_mm=(T, T), unique_mm=(V, T)).items():
    t0 = time.time(); X = {s: PR.join([a[s]["h1"], b[s]["h2"]]) for s in D.SPLITS}; rows, M, bits = [], {}, []
    for fr in (.05, .1, 1.):
        for sub in range(5 if fr < 1 else 1):
            i = PR.subset(g, fr, sub); q, s = PR.fit_eval(X["train"][i], Y["train"][:, i], {k: (X[k], Y[k]) for k in ("valid", "test")}, group=g[i], cv_seed=sub); rows.append(dict(pref="C", rep="enc", frac=fr, subset=sub, n=len(i), dim=X["train"].shape[1])); bits.append(np.packbits((s["test"] > 0).cpu().numpy(), axis=-1)); [M.setdefault(f"{k}_{n}", []).append(v.cpu().numpy().astype(np.float32)) for k in q for n, v in q[k].items()]
    fp = os.path.join(o, f"exp59__{name}.npz"); np.savez_compressed(fp + ".tmp.npz", rows=json.dumps(rows), tasks=np.array(data.tasks), bits=np.stack(bits), y=np.packbits(data.y["test"].T.astype(bool), axis=-1), n=len(data.y["test"]), group=data.group["test"], length=data.len["test"], **{k: np.stack(v) for k, v in M.items()}); os.replace(fp + ".tmp.npz", fp); print(name, rows[0]["dim"], "dims", len(rows), f"cells {time.time() - t0:.0f} s", flush=True)

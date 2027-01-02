"""Exp95: scores of the released CoMM multilabel probe and of our linear probe for every film and genre of MM-IMDb, from existing checkpoints. No network is trained.
python3 ../exp94_external_baselines/patch94.py score95.py --model 54E@42 --root <exp67> --out <folder> --stored <icml_outputs>
Probes (protocol, section 3): R0 released; R1 the same without the final fit on training + validation; R2 as R1, C chosen per genre by validation AP; U our probe with equal instead of balanced class weights; O our probe.
Saved for each preference and representation: validation scores (fit on training films only), test scores, index of C. Decision 0 = probability one half"""
import argparse, inspect, os, sys, time, types      # noqa: E401

import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--root", required=True); ap.add_argument("--out", required=True); ap.add_argument("--stored", required=True); ap.add_argument("--quick", action="store_true", help="TEST ONLY"); a = ap.parse_args(); H = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(H, "..", "exp67_mmimdb")); sys.argv = ["eval67.py", "--model", a.model, "--root", a.root, "--track", "none"] + ["--quick"] * a.quick; t0 = time.time()
import eval67 as E                                                  # noqa: E402
import torch                                                        # noqa: E402
from sklearn.linear_model import LogisticRegression                 # noqa: E402
from sklearn.metrics import f1_score                                # noqa: E402

P, S, n = E.P, E.M.SPLITS, a.model.split("@")[0]; fp = os.path.join(a.out, a.model + ".npz"); os.makedirs(a.out, exist_ok=True); nz, G = torch.nn.functional.normalize, len(E.C); COST = [1e-6, 1e-4, 1e-2, 1, 1e2, 1e4, 1e6]; ix = torch.arange(G, device=E.dev)
if os.path.exists(fp): sys.exit(0)      # noqa: E701
REP = {"raw": ("both", "both_clip", "poster", "plot", "poster_clip", "plot_clip"), "comm": ("fused",), "InfMasking": ("cat",), "factorcl": ("enc",), "shared": ("enc",), "54E": ("heads",), "A1": ("heads",), "P": ("heads", "enc"), "SimCLR": ("enc", "heads")}.get(n, ("enc", "cat")); q = inspect.getsource(P.logistic); w = "torch.where(Y > 0, n / (2 * p), n / (2 * (n - p).clamp(min=1)))"; assert q.count(w) == 1; PU = types.ModuleType("equal"); PU.__dict__.update(P.__dict__); exec(q.replace(w, "torch.ones_like(Y)") + inspect.getsource(P.fit), PU.__dict__)


def _fit(q):
    import warnings
    A, y, ev = E.FIT[q[0]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); m = LogisticRegression(C=q[2], max_iter=100).fit(A, y[:, q[1]]); o = [m.decision_function(x) for x in ev]; del m; import gc; gc.collect(); return o      # without this each fit leaves two copies of the data in memory


def pool(tasks):
    import multiprocessing as mp
    with mp.get_context("fork").Pool(E.a.jobs) as p: return p.map(_fit, tasks, chunksize=1)      # noqa: E701


def released(X):
    """evaluate_linear_probe of CoMM as in eval67.released, with the decision values"""
    y = {s: E.D.Y[s] for s in S}; E.FIT["s"] = X["train"], y["train"], (X["valid"], X["test"]); z = pool([("s", t, c) for c in reversed(COST) for t in range(G)]); v, t = (np.array([r[i] for r in z]).reshape(len(COST), G, -1)[::-1] for i in (0, 1)); F = np.array([[f1_score(y["valid"][:, g], v[c, g] > 0, zero_division=0) for g in range(G)] for c in range(len(COST))]); b = int(F.mean(1).argmax())
    E.FIT["f"] = np.concatenate([X["train"], X["valid"]]), np.concatenate([y["train"], y["valid"]]), (X["test"],); r = np.array([q[0] for q in pool([("f", g, COST[b]) for g in range(G)])]); A = P.ap(E.Y["valid"][:, None], torch.as_tensor(v.copy(), device=E.dev).transpose(0, 1)).argmax(1).cpu().numpy(); g = np.arange(G)
    return dict(R0_valid=v[b], R0_test=r, R1_test=t[b], R2_valid=v[A, g], R2_test=t[A, g], R0_c=np.full(G, b), R2_c=A), 100 * np.array([f1_score(y["test"][:, k], r[k] > 0, zero_division=0) for k in range(G)])


def ours(M, X):
    Q = M.fit(X["train"], E.Y["train"], {s: X[s] for s in ("valid", "test")}); c = P.ap(E.Y["valid"][:, None], Q["valid"]).argmax(1); return [Q[s][ix, c].cpu().numpy() for s in ("valid", "test")] + [c.cpu().numpy()]


old = {}                                                             # stored results that must come out again
for f, k in ((os.path.join(a.stored, "exp67", "eval", "A", a.model + ".npz"), "A"), (os.path.join(a.stored, "exp67", "eval", "A", n + ".npz"), "A"), (os.path.join(a.stored, "exp69", "mmscores", a.model + ".npz"), "S"), (os.path.join(a.stored, "exp69", "mmscores", a.model + "@42.npz"), "S")):
    if os.path.exists(f) and k not in old: z = np.load(f); old[k] = {q: z[q] for q in z.files}      # noqa: E701,E702
o, rows, chk = {}, [], []
for p, Z in E.features():
    for r in REP:
        bl = E.REPS[r]; raw = n == "factorcl" or n in ("comm", "InfMasking"); X = {s: (torch.cat([Z[s][k] for k in bl], 1) if raw else torch.cat([nz(Z[s][k], dim=1) for k in bl], 1)).float().cpu().numpy() for s in S}; d, f = released(X); J = {s: P.join([Z[s][k] for k in bl]) for s in S}
        for m, M in (("O", P), ("U", PU)): d[m + "_valid"], d[m + "_test"], d[m + "_c"] = ours(M, J)      # noqa: E701
        [o.setdefault(k, []).append(v.astype(np.float32) if k[-1] != "c" else v) for k, v in d.items()]; rows.append((E.PREFS.index(E.PREFS[p]), r))
        e = [np.nan, np.nan]
        if "A" in old:
            k = [q for q in old["A"] if q.split("|")[0] == r and q.endswith("|test")]; k = [q for q in k if int(q.split("|")[1]) == p] if n not in ("comm", "InfMasking") else sorted(k, key=lambda q: int(q.split("|")[1]))[-1:]
            if k: e[0] = np.abs(old["A"][k[0]] - f).max()      # noqa: E701
        if "S" in old:
            s = old["S"]; k = np.flatnonzero((s["row_rep"] == r) & (s["row_pref"] == p) & (s["row_frac"] == 1)); q = s["released_pref"].tolist() if "released_pref" in s else []
            if len(k): e[1] = np.abs(s["test_ap"][k[0]] - 100 * P.ap(E.Y["test"], torch.as_tensor(d["O_test"], device=E.dev)).cpu().numpy()).max()      # noqa: E701
            if np.isnan(e[0]) and p in q: e[0] = np.abs(s["released_test"][q.index(p)] - f).max()      # noqa: E701
        chk.append(e); print(f"{a.model} {p} {r}: largest difference to the stored genre F1 {e[0]:.4f}, to the stored genre AP {e[1]:.4f} | {time.time() - t0:.0f} s", flush=True)
np.savez(fp + ".tmp.npz", prefs=np.array(E.PREFS), classes=E.C, y_valid=E.D.Y["valid"].T.astype(bool), y_test=E.D.Y["test"].T.astype(bool), row_pref=[q[0] for q in rows], row_rep=[q[1] for q in rows], check=np.array(chk), **{k: np.stack(v) for k, v in o.items()}); os.replace(fp + ".tmp.npz", fp); print("DONE", a.model, len(rows), f"{time.time() - t0:.0f} s")

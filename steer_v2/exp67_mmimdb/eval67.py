"""Exp67 evaluation of one model.   python3 eval67.py --model raw | comm@42 | factorcl@42 | P@42 | A1@42 | 54E@42 | SimCLR@42 | shared@42 | vision@42 | text@42   [--track A | B]
Track A   the released multilabel probe (scikit-learn, C by validation macro-F1, refit on train + validation)       -> <out>/A/<model>.json + .npz (per genre)
Track B   one probe per genre, preference, representation and label budget (probe67.py)                            -> <out>/B/<model>.npz"""
import argparse
import json
import os
import time

import numpy as np
import torch

import data67 as M
import probe67 as P

ap = argparse.ArgumentParser(); ap.add_argument("--model", required=True); ap.add_argument("--track", default="AB"); ap.add_argument("--jobs", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", 20))); ap.add_argument("--root", default=M.BASE); ap.add_argument("--quick", action="store_true", help="TEST ONLY"); a = ap.parse_args(); name, _, seed = a.model.partition("@"); dev = "cuda"; OUT = os.path.join(a.root, "eval"); C = M.meta()["classes"]
GRID = [(i / 4, j / 4, (4 - i - j) / 4) for i in range(5) for j in range(5 - i)] + [(1 / 3, 1 / 3, 1 / 3)]; STEER = name == "A1" or name.startswith("54E"); PREFS = GRID if STEER else [(1 / 3, 1 / 3, 1 / 3)]; PREFS = PREFS[:1] + PREFS[-1:] if a.quick and STEER else PREFS
t0 = time.time(); D = M.MMIMDB(dev, M.SPLITS, train=False); Y = {s: torch.as_tensor(D.Y[s].T, device=dev) for s in M.SPLITS}


@torch.no_grad()
def run(f, ks=(1, 2), bs=512):
    """f(tokens of modality 1, tokens of modality 2) -> dict of features, for every split"""
    R = {}
    for s in M.SPLITS:
        n = len(D.len[s]); o = {}
        for i in range(0, n, bs):
            x = [D.clean(s, k, np.arange(i, min(n, i + bs))) for k in ks]; [o.setdefault(k, []).append(v) for k, v in f(*x).items()]
        R[s] = {k: torch.cat(v) for k, v in o.items()}
    return R


def comm(epoch):
    M.official(); from models.mmfusion import FusionTransformer; g = FusionTransformer(768, 8, 1).to(dev).eval(); g.load_state_dict(torch.load(os.path.join(a.root, "comm", f"comm_s{seed}", f"fusion_ep{epoch:03d}.pth"), map_location=dev, weights_only=True)); cut = lambda x: (x[..., :-1], x[..., -1] == 0)      # noqa: E731,E702

    def f(x, y):
        (x, mx), (y, my) = cut(x), cut(y); return dict(fused=g([x, y], key_padding_mask=[mx, my]), h1=g([x], key_padding_mask=[mx]), h2=g([y], key_padding_mask=[my]))
    return run(f)


def features():
    """[(preference index, {split: {name: features}})], {representation: blocks}"""
    if name == "raw":
        Q = {s: np.load(os.path.join(M.DATA, f"clean_{s}_pooled.npz")) for s in M.SPLITS}; yield 0, {s: {k: torch.as_tensor(Q[s][k], device=dev) for k in Q[s].files if k[:4] in ("imag", "text")} for s in M.SPLITS}; return
    if name == "comm":
        yield 0, comm(max(int(f[9:12]) for f in os.listdir(os.path.join(a.root, "comm", f"comm_s{seed}")) if f.startswith("fusion_ep"))); return
    import pipe67 as K
    if name == "factorcl":
        import glob; w = torch.load(sorted(glob.glob(os.path.join(a.root, "factorcl", f"factorcl_s{seed}", "net_ep*.pth")))[-1], map_location=dev, weights_only=True); one = torch.ones(1, device=dev); E = []      # noqa: E702
        for k in (0, 1):
            e = K.Encoder(plain=True).to(dev).eval(); e.load_state_dict({q[len(f"backbones.{k}."):]: v for q, v in w.items() if q.startswith(f"backbones.{k}.")}); E.append(e)
        yield 0, run(lambda x, y: dict(h1=E[0].many(x, one, one, False)[0], h2=E[1].many(y, one, one, False)[0])); return
    K.install(a.root); exp, folder = ("exp53", dict(shared="shared_standard").get(name, name)) if name in ("shared", "vision", "text") else ("exp58", name); m = K.N.load(K.N.make(D, 0, dev, not STEER), os.path.join(a.root, exp, "runs", "mmimdb", f"{folder}_s{seed}"))
    for p, l in enumerate(PREFS):
        def f(x, y):
            h = {k: K.encode(m, k, z, l) for k, z in ((1, x), (2, y))}; return {f"h{k}": v for k, v in h.items()} | {f"{q}{k}": m[f"proj_{q}{k}"](v) for k, v in h.items() for q in "ru"}
        yield p, run(f)


REPS = {"raw": dict(poster=("image_cls",), plot=("text_mean",), both=("image_cls", "text_mean"), poster_clip=("image_clip",), plot_clip=("text_clip",), both_clip=("image_clip", "text_clip")), "comm": dict(fused=("fused",), h1=("h1",), h2=("h2",), all=("fused", "h1", "h2")), "factorcl": dict(enc=("h1", "h2"), h1=("h1",), h2=("h2",))}.get(name, dict(enc=("h1", "h2"), h1=("h1",), h2=("h2",), shared=("r1", "r2"), unique=("u1", "u2"), heads=("r1", "u1", "r2", "u2")))


FIT = {}


def _fit(q):
    """one estimator of the released probe; the arrays are inherited by the forked workers"""
    import warnings
    from sklearn.linear_model import LogisticRegression
    A, y, E = FIT[q[0]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore"); return LogisticRegression(C=q[2], max_iter=100).fit(A, y[:, q[1]]).predict(E)


def pool(tasks, jobs):
    import multiprocessing as mp
    with mp.get_context("fork").Pool(jobs) as p:
        return p.map(_fit, tasks, chunksize=1)


def released(X, jobs):
    """evaluate_linear_probe of CoMM (multilabel, use_sklearn, fastsearch), the same estimators fitted in parallel. X {split: array}"""
    from sklearn.metrics import f1_score
    costs = [1e-6, 1e-4, 1e-2, 1, 1e2, 1e4, 1e6]; y = {s: D.Y[s] for s in M.SPLITS}; FIT["search"] = X["train"], y["train"], X["valid"]; v = np.array(pool([("search", t, c) for c in reversed(costs) for t in range(len(C))], jobs)).reshape(len(costs), len(C), -1)[::-1]; F = np.array([[f1_score(y["valid"][:, t], v[c, t], zero_division=0) for t in range(len(C))] for c in range(len(costs))]); b = int(F.mean(1).argmax())
    FIT["final"] = np.concatenate([X["train"], X["valid"]]), np.concatenate([y["train"], y["valid"]]), X["test"]; p = np.array(pool([("final", t, costs[b]) for t in range(len(C))], jobs))
    f = np.array([f1_score(y["test"][:, t], p[t], zero_division=0) for t in range(len(C))]); w = y["test"].sum(0); return dict(macro_f1=100 * f.mean(), weighted_f1=100 * float((f * w).sum() / w.sum()), micro_f1=100 * f1_score(y["test"], p.T, average="micro"), accuracy=100 * float((p.T == y["test"]).mean()), subset_accuracy=100 * float((p.T == y["test"]).all(1).mean()), cost=costs[b], validation_macro_f1=100 * F[b].mean()), dict(test=100 * f, valid=100 * F[b], pred=np.packbits(p.astype(bool), axis=1))


def track_a():
    os.makedirs(os.path.join(OUT, "A"), exist_ok=True); res, arr = {}, {}; T = lambda Z, b, raw: {s: (torch.cat([Z[s][k] for k in b], 1) if raw else torch.cat([torch.nn.functional.normalize(Z[s][k], dim=1) for k in b], 1)).float().cpu().numpy() for s in M.SPLITS}      # noqa: E731

    def put(k, X):
        res[k], g = released(X, a.jobs); arr.update({f"{k}|{q}": v for q, v in g.items()}); print(f"A {a.model} {k}: weighted-F1 {res[k]['weighted_f1']:.2f} macro-F1 {res[k]['macro_f1']:.2f} (validation macro-F1 {res[k]['validation_macro_f1']:.2f}) {time.time() - t0:.0f} s", flush=True); json.dump(res, open(os.path.join(OUT, "A", a.model + ".json"), "w"), indent=1)
    if name == "comm":
        last = max(int(f[9:12]) for f in os.listdir(os.path.join(a.root, "comm", f"comm_s{seed}")) if f.startswith("fusion_ep"))
        for e in ([last] if a.quick else sorted({70, 100} | set(range(5, 101, 5)))):
            put(f"fused|{e}", T(comm(e), ("fused",), True))
    else:
        for p, Z in features():
            for r in (("both", "both_clip", "poster_clip", "plot_clip") if name == "raw" else ("enc",) if STEER and PREFS[p] != PREFS[-1] or name == "factorcl" else ("enc", "heads")):
                put(f"{r}|{p}", T(Z, REPS[r], name == "factorcl"))
    np.savez_compressed(os.path.join(OUT, "A", a.model + ".npz"), prefs=np.array(PREFS), **arr)


def track_b():
    os.makedirs(os.path.join(OUT, "B"), exist_ok=True); rows, o, NT = [], {}, len(D.len["train"]); main = "fused" if name == "comm" else "both" if name == "raw" else "enc"
    for p, Z in features():
        for r, b in REPS.items():
            X = {s: P.join([Z[s][k] for k in b]) for s in M.SPLITS}
            for fr, ks in P.BUDGETS.items():
                if STEER and r != main and fr == .25:             # secondary representations: 5, 10 and 100 % only
                    continue
                for k in ks[:1] if a.quick else ks:
                    i = torch.as_tensor(P.subset(NT, fr, k), device=dev); S = P.fit(X["train"][i], Y["train"][:, i], dict(valid=X["valid"], test=X["test"]) if fr == 1 else dict(test=X["test"]), cv=None if fr == 1 else k); ys, ss = (Y["valid"], S["valid"]) if fr == 1 else (Y["train"][:, i], S["cv"]); q = P.ap(ys[:, None], ss); c = q.argmax(1); ix = torch.arange(len(C), device=dev); v, t = ss[ix, c], S["test"][ix, c]; th = P.best_threshold(ys, v)[:, None]
                    rows.append((p, r, fr, k)); [o.setdefault(n, []).append(z.cpu().numpy()) for n, z in dict(sel_ap=100 * q[ix, c], test_ap=100 * P.ap(Y["test"], t), sel_f1=100 * P.f1(ys, v > th), test_f1=100 * P.f1(Y["test"], t > th), test_auc=100 * P.auroc(Y["test"], t), cost=c).items()]
                    if r == main and fr == 1:
                        [o.setdefault(n, []).append(z) for n, z in dict(valid_scores=v.float().cpu().numpy(), test_pred=np.packbits((t > th).cpu().numpy(), axis=1)).items()]
        print(f"B {a.model} preference {p + 1}/{len(PREFS)} {main} test AP not shown, {time.time() - t0:.0f} s", flush=True)
    np.savez_compressed(os.path.join(OUT, "B", a.model + ".npz"), prefs=np.array(PREFS), row_pref=[q[0] for q in rows], row_rep=[q[1] for q in rows], row_frac=[q[2] for q in rows], row_subset=[q[3] for q in rows], classes=C, **{k: np.stack(v) for k, v in o.items()})


print(a.model, "tokens ready", f"{time.time() - t0:.0f} s", flush=True)
for t, f in (("A", track_a), ("B", track_b)):
    if t in a.track and not os.path.exists(os.path.join(OUT, t, a.model + ".npz")):
        f()
print("DONE eval", a.model, f"{time.time() - t0:.0f} s")

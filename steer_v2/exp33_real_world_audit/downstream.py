"""Experiment 33 -- downstream diagnostics on FROZEN checkpoints (sections 6, 7, 11, 12-downstream, 14, 15, 18).

One (dataset, model, seed) per call. Nothing is trained except linear probes on frozen features.

Probe protocol (identical for every model and every representation; = probe.py --probe_fit train):
  standard scaler fit on TRAIN, logistic regression fit on TRAIN for every C in probe.py's grid, C chosen on the FULL
  validation split (accuracy; balanced accuracy when the validation majority >= 60%, as probe.py), test read at that C.
  Test never selects anything here: every (representation, preference) cell stores its validation AND test score, and
  preference selection (consensus_pick's rule, near-optimal regions, bootstrap) happens afterwards in analyze_exp33.py
  from the validation numbers only.

Blocks written per task:
  landscape      fused FIXED representation and the ADAPTIVE read-out (probe.py --readout dim), encoder preference ==
                 read-out preference, 15 grid points (+ centroid): configurations A-J of section 6
  pinned         encoder PINNED at the centroid, adaptive read-out swept (the "fixed encoder + adaptive read-out" control
                 for conditioned encoders; for blind / matched models this IS their adaptive configuration)
  components     the 11 probe inputs of section 11 at every encoder preference (dimension reported per input)
  ablation       adapters off / R only / U only (coefficients never renormalised) at vertices, centroid, mixed points
  transfer       15 x 15 frozen-probe transfer matrix on the fused fixed representation (+ from the centroid / the
                 adapters-off probe), validation and test
  lowlabel       k-per-class budgets x matched draws x 15 preferences (fixed C = 1.0 for every model), fused fixed,
                 adaptive and the U2/R blocks; limited-validation selection subsets stored with the same draw index
  val_correct    per-sample validation correctness at every preference (fused fixed, adaptive) for the paired bootstrap

    python3 steer_v2/exp33_real_world_audit/downstream.py --dataset mosei --model V2_exclusive --seed 42 --out <dir>
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from joblib import Parallel, delayed
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import common33 as C                                                            # noqa: E402
P = C.P

BUDGETS = (1, 5, 10, 25, 50, 100)
N_DRAWS = 10


def fit_probe(Ztr, ytr, Zva, yva, Zte, yte, nn=None, grid=None, cw=None, sel_bacc=False):
    sc = StandardScaler().fit(Ztr)
    tr, va, te = sc.transform(Ztr), sc.transform(Zva), sc.transform(Zte)
    best = None
    for c in (grid or P._lr_grid()):
        clf = LogisticRegression(C=c, max_iter=1000, random_state=42, class_weight=cw).fit(tr, ytr)
        pv = clf.predict(va)
        s = balanced_accuracy_score(yva, pv) if sel_bacc else float((pv == yva).mean())
        if best is None or s > best[0]:
            best = (s, c, clf, pv)
    _, c, clf, pv = best
    pt = clf.predict(te)
    out = dict(C=c, val_acc=100 * float((pv == yva).mean()), val_bacc=100 * balanced_accuracy_score(yva, pv),
               test_acc=100 * float((pt == yte).mean()), test_bacc=100 * balanced_accuracy_score(yte, pt))
    if len(np.unique(yte)) == 2:
        out["test_auc"] = 100 * float(roc_auc_score(yte, clf.decision_function(te)))
    if nn is not None:
        mv, mt = nn
        out["val_nn_sameprobe"] = 100 * float((pv[mv] == yva[mv]).mean()); out["test_nn_sameprobe"] = 100 * float((pt[mt] == yte[mt]).mean())
    return out, (sc, clf), (pv == yva)


def lowlabel(Ztr, ytr, Zva, yva, Zte, yte, draws_tr, draws_va):
    """fixed C = 1.0, standard scaler on the labelled subset; returns per (k, draw): limited-val, full-val, test acc."""
    rows = []
    for k, dl in draws_tr.items():
        for di, idx in enumerate(dl):
            if len(np.unique(ytr[idx])) < 2:
                continue
            sc = StandardScaler().fit(Ztr[idx])
            clf = LogisticRegression(C=1.0, max_iter=1000, random_state=42).fit(sc.transform(Ztr[idx]), ytr[idx])
            pv, pt = clf.predict(sc.transform(Zva)), clf.predict(sc.transform(Zte))
            lv = draws_va[k][di]
            rows.append(dict(k=k, draw=di, val_full=100 * float((pv == yva).mean()), val_limited=100 * float((pv[lv] == yva[lv]).mean()),
                             test=100 * float((pt == yte).mean()), test_bacc=100 * balanced_accuracy_score(yte, pt)))
    return rows


def draws(y, budgets, n, seed):
    """stratified k-per-class index sets, identical for every model (seeded by dataset/task/split only)."""
    rng = np.random.default_rng(seed)
    cls = np.unique(y)
    out = {}
    for k in budgets:
        out[k] = []
        for _ in range(n):
            idx = np.concatenate([rng.choice(np.where(y == c)[0], size=min(k, int((y == c).sum())), replace=False) for c in cls])
            out[k].append(np.sort(idx))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=C.DATASETS); ap.add_argument("--model", required=True)
    ap.add_argument("--seed", type=int, required=True); ap.add_argument("--out", required=True); ap.add_argument("--device", default="cuda")
    ap.add_argument("--jobs", type=int, default=16); ap.add_argument("--blocks", default="landscape,pinned,components,ablation,transfer,lowlabel")
    ap.add_argument("--max-train", type=int, default=None, help="SMOKE ONLY: cap the train split")
    ap.add_argument("--lowlabel-reps", default="fused_fixed,adaptive,R_fused,u2,u1", help="representations evaluated at every label budget")
    ap.add_argument("--comp-train-cap", type=int, default=None, help="cap the TRAIN rows for the section-11 component probes only")
    a = ap.parse_args()
    want = set(a.blocks.split(","))
    reg = C.registry(a.dataset)
    if a.model not in reg:
        print(f"[missing] {a.model} is not defined for {a.dataset}"); return
    tmpl, seeds, family, kind = reg[a.model]
    d = tmpl.format(seed=a.seed)
    if not os.path.exists(os.path.join(d, "train_meta.json")):
        print(f"[missing checkpoint] {d}"); return
    os.makedirs(a.out, exist_ok=True)
    t0 = time.time()
    M = C.load(d, a.dataset, a.device)
    st = C.self_test(M, a.dataset, a.device)
    print(f"{a.dataset} {a.model} s{a.seed} cond={M['cond']} kind={kind} read-out reproduction max|diff| {max(st.values()):.1e}", flush=True)
    tasks = P.usable_tasks(a.dataset) if P.is_multitask_dataset(a.dataset) else [None]
    grid = C.GRID15
    enc_pts = (grid + [C.CENTROID]) if M["cond"] and kind == "conditioned" else [C.CENTROID]
    PIN = C.pin(M) if kind in ("pinned", "pinned_centroid") else C.CENTROID     # a pinned model is evaluated at ITS training preference
    abl_pts = list(C.VERTICES.values()) + [C.CENTROID] + list(C.MIXED.values())
    for task in tasks:
        P._MT_TASK[0] = task
        tag = task or "-"
        fp = os.path.join(a.out, f"{a.dataset}__{a.model}__s{a.seed}__{tag}.json")
        res = dict(dataset=a.dataset, model=a.model, seed=a.seed, task=tag, family=family, kind=kind, ckpt=d, cond=M["cond"],
                   readout_selftest=st, encoder_points=[list(p) for p in enc_pts], pinned_at=list(PIN))
        H = {}
        for sp in ("train", "valid", "test"):
            for p in enc_pts:
                lam = p if M["cond"] and kind == "conditioned" else PIN
                hv, ht, y = C.extract(M, a.dataset, sp, lam, a.device, max_n=a.max_train if sp == "train" else None)
                H[(sp, p)] = (hv, ht, y, C.blocks(M, hv, ht, a.device))
        y = {sp: H[(sp, enc_pts[0])][2] for sp in ("train", "valid", "test")}
        nn = None
        mv, mt = P._neutral_mask(a.dataset, "valid"), P._neutral_mask(a.dataset, "test")
        if mv is not None and len(mv) == len(y["valid"]) and len(mt) == len(y["test"]):
            nn = (mv, mt)
        cw = "balanced" if P._is_skewed(y["train"]) else None
        sel_bacc = P._majority_baseline(y["valid"]) >= 60.0
        res["n"] = {k: int(len(v)) for k, v in y.items()}; res["class_weight"] = cw; res["select_on"] = "bacc" if sel_bacc else "acc"
        enc_of = (lambda q: q) if len(enc_pts) > 1 else (lambda q: C.CENTROID)                       # noqa: E731

        def Z(p_enc, rep, ro_lam=None, abl=None):
            out = []
            for sp in ("train", "valid", "test"):
                hv, ht, _, B = H[(sp, p_enc)] if abl is None else abl[sp]
                out.append(C.components(hv, ht, B)[rep] if rep != "adaptive" else C.adaptive(B, ro_lam))
            return out

        jobs, keys = [], []

        def add(key, zs, rows_cap=None):
            ztr, zva, zte = zs
            ytr = y["train"]
            if rows_cap and len(ztr) > rows_cap:
                ix = np.random.default_rng(0).choice(len(ztr), rows_cap, replace=False); ztr, ytr = ztr[ix], ytr[ix]
            keys.append(key); jobs.append(delayed(fit_probe)(ztr, ytr, zva, y["valid"], zte, y["test"], nn, None, cw, sel_bacc))

        if "landscape" in want:
            for p in grid + [C.CENTROID]:
                if len(enc_pts) > 1 or p == C.CENTROID:          # a blind / pinned encoder has ONE fixed representation
                    add(("landscape", "fixed", p), Z(enc_of(p), "fused_fixed"))
                add(("landscape", "adaptive", p), Z(enc_of(p), "adaptive", p))
        if "pinned" in want and len(enc_pts) > 1:
            for p in grid:
                add(("pinned", "adaptive", p), Z(C.CENTROID, "adaptive", p))
        if "components" in want:
            for p in (grid + [C.CENTROID]) if len(enc_pts) > 1 else [C.CENTROID]:
                for rep in ("raw_M1", "raw_M2", "h1+h2", "r1", "r2", "R_fused", "u1", "u2", "R+u1", "R+u2", "u1+u2", "R+r1", "R+r2"):
                    add(("components", rep, p), Z(enc_of(p), rep), a.comp_train_cap)
        AB = {}
        if "ablation" in want and M["cond"] and kind == "conditioned":
            for p in abl_pts:
                for ab in ("off", "r_only", "u_only"):
                    AB[(ab, p)] = {}
                    for sp in ("train", "valid", "test"):
                        hv, ht, yy = C.extract(M, a.dataset, sp, p, a.device, ablation=ab, max_n=a.max_train if sp == "train" else None)
                        AB[(ab, p)][sp] = (hv, ht, yy, C.blocks(M, hv, ht, a.device))
                    for rep in ("fused_fixed", "R_fused", "u1", "u2"):
                        add(("ablation", f"{ab}:{rep}", p), Z(None, rep, abl=AB[(ab, p)]))
        print(f"  [{tag}] {len(jobs)} probe fits on {a.jobs} workers", flush=True)
        outs = Parallel(n_jobs=a.jobs)(jobs)
        fitted = {}
        res["cells"] = []
        for k, (m, mdl, corr) in zip(keys, outs):
            blk, rep, p = k
            res["cells"].append(dict(block=blk, rep=rep, lam=list(p), dim=None, **m))
            if blk == "landscape":
                fitted[(rep, p)] = (mdl, corr)
        # dimensionality of every probe input (section 11)
        p0 = enc_pts[0]
        dims = {rep: int(C.components(H[("valid", p0)][0], H[("valid", p0)][1], H[("valid", p0)][3])[rep].shape[1])
                for rep in ("raw_M1", "raw_M2", "h1+h2", "r1", "r2", "R_fused", "u1", "u2", "R+u1", "R+u2", "u1+u2", "R+r1", "R+r2", "fused_fixed")}
        res["dims"] = dims
        for c in res["cells"]:
            c["dim"] = dims.get(c["rep"].split(":")[-1]) if c["rep"] != "adaptive" else 64
        if "landscape" in want:     # per-sample validation correctness for the paired bootstrap
            np.savez_compressed(fp.replace(".json", "__valcorrect.npz"),
                                **{f"{rep}|{','.join(f'{x:.4f}' for x in p)}": fitted[(rep, p)][1] for (rep, p) in fitted})
        if "transfer" in want and "landscape" in want and len(enc_pts) > 1:
            T = {"val": [], "test": [], "src": []}
            srcs = [(p, fitted[("fixed", p)][0]) for p in grid] + [("centroid", fitted[("fixed", C.CENTROID)][0])]
            for sp_name, (sc, clf) in srcs:
                rv, rt = [], []
                for q in grid:
                    _, zva, zte = Z(enc_of(q), "fused_fixed")
                    rv.append(100 * float((clf.predict(sc.transform(zva)) == y["valid"]).mean()))
                    rt.append(100 * float((clf.predict(sc.transform(zte)) == y["test"]).mean()))
                T["src"].append(list(sp_name) if sp_name != "centroid" else "centroid"); T["val"].append(rv); T["test"].append(rt)
            if AB:            # probe fit on the adapters-OFF representation (at the centroid point), applied to every preference
                zs = Z(None, "fused_fixed", abl=AB[("off", C.CENTROID)])
                _, (sc, clf), _ = fit_probe(zs[0], y["train"], zs[1], y["valid"], zs[2], y["test"], None, None, cw, sel_bacc)
                rv, rt = [], []
                for q in grid:
                    _, zva, zte = Z(enc_of(q), "fused_fixed")
                    rv.append(100 * float((clf.predict(sc.transform(zva)) == y["valid"]).mean()))
                    rt.append(100 * float((clf.predict(sc.transform(zte)) == y["test"]).mean()))
                T["src"].append("adapters_off@centroid"); T["val"].append(rv); T["test"].append(rt)
            res["transfer"] = T
        if "lowlabel" in want:
            dseed = 1234 + sum(ord(ch) for ch in a.dataset + tag)          # deterministic across processes (hash() is salted)
            dtr = draws(y["train"], BUDGETS, N_DRAWS, dseed)
            dva = draws(y["valid"], BUDGETS, N_DRAWS, dseed + 1)
            LL, ljobs, lkeys = [], [], []
            for p in grid if len(enc_pts) > 1 else [C.CENTROID]:
                for rep in a.lowlabel_reps.split(","):
                    zs = Z(enc_of(p), rep, p) if rep == "adaptive" else Z(enc_of(p), rep)
                    lkeys.append((rep, p)); ljobs.append(delayed(lowlabel)(zs[0], y["train"], zs[1], y["valid"], zs[2], y["test"], dtr, dva))
            if len(enc_pts) == 1:               # blind / matched models: the adaptive read-out still sweeps the 15 points
                for p in grid:
                    zs = Z(C.CENTROID, "adaptive", p)
                    lkeys.append(("adaptive", p)); ljobs.append(delayed(lowlabel)(zs[0], y["train"], zs[1], y["valid"], zs[2], y["test"], dtr, dva))
            for (rep, p), rows in zip(lkeys, Parallel(n_jobs=a.jobs)(ljobs)):
                for r in rows:
                    LL.append(dict(rep=rep, lam=list(p), **r))
            res["lowlabel"] = LL; res["lowlabel_protocol"] = dict(budgets=BUDGETS, draws=N_DRAWS, C=1.0, draw_seed=dseed,
                                                                  note="same index sets for every model; limited validation = k per class from valid, same draw index")
        res["minutes"] = (time.time() - t0) / 60
        json.dump(res, open(fp, "w"))
        print(f"  -> {fp} ({res['minutes']:.1f} min)", flush=True)


if __name__ == "__main__":
    main()

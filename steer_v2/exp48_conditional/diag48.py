"""Exp48 diagnostics, no network training: (1) label-free recovery of the shared groups, (2) conditional deviations, (3) cross-group correspondences by transport.
Labels are read only to SCORE. Rules and choices: EXP48DIAG_protocol_*.md
Conditioning always uses the OTHER modality's shared head (h1 / u1 with r2, h2 / u2 with r1): it cannot contain the unique factor that is being looked for.
    python3 steer_v2/exp48_conditional/diag48.py --selftest | --out <dir> (GPU) | --table (Neurospin, after the pull)
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(HERE, "..", "exp47b_bottleneck")]
RUNS = {"A": "exp48_orig_std_s42", "B": "exp48_orig_cond_s42", "D": "exp48_red_cond_s42", "E": "exp48_red128_cond_s42", "F": "exp48_red128_condmine_s42",
        "X42": "exp29_off_unifull_C_s42", "X43": "exp29_off_unifull_C_s43", "X44": "exp29_off_unifull_C_s44"}
KS, FRACS, MAIN, EPS, SEEDS, NAME = (5, 8, 10, 12, 15, 20, 25, 30), (0.5, 0.05, 0.01), 0.05, 0.05, (0, 1, 2), {"R": "shape", "U1": "deformation", "U2": "texture"}


def nrm(x):
    import torch.nn.functional as F
    return F.normalize(x, dim=1)


def weights(Q, B, s, self_ix=None):
    """w_ij ~ exp(-||q_i - b_j||^2 / 2 s^2) over the training bank, rows sum to 1, the image itself excluded."""
    L = -(2 - 2 * Q @ B.T).clamp(min=0) / (2 * s * s)
    if self_ix is not None:
        L[range(len(Q)), self_ix] = float("-inf")
    return L.softmax(1)


def bandwidth(B, frac):
    import torch
    ix = torch.randperm(len(B), generator=torch.Generator().manual_seed(0))[:1500].to(B.device); lo, hi = 1e-3, 1e2
    for _ in range(30):
        s = math.sqrt(lo * hi); w = weights(B[ix], B, s, ix); lo, hi = (s, hi) if float((1 / (w ** 2).sum(1)).mean()) / (len(B) - 1) < frac else (lo, s)
    return math.sqrt(lo * hi)


def groups(Z, seed):
    """k-means on L2-normalised features; K chosen without labels by the silhouette."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    sub = np.random.default_rng(seed).choice(len(Z), min(3000, len(Z)), replace=False); M = {k: KMeans(k, n_init=5, random_state=seed).fit(Z) for k in KS}
    sil = {k: float(silhouette_score(Z[sub], m.labels_[sub])) if len(set(m.labels_[sub])) > 1 else -1 for k, m in M.items()}; k = max(sil, key=sil.get); return M, k, sil


def match(D, g, how, seed=0):
    """one partner per anchor in every OTHER group. nn: nearest; ot: entropic transport with uniform marginals; random. Returns (n, G) indices (-1 = own group) and cosines."""
    import torch
    gs = np.unique(g); n = len(D); Q, S = np.full((n, len(gs)), -1), np.full((n, len(gs)), -np.inf, dtype=np.float32); rg = np.random.default_rng(seed); I = [np.where(g == c)[0] for c in gs]
    for a in range(len(gs)):
        for b in range(a + 1, len(gs)):
            C = D[I[a]] @ D[I[b]].T
            if how == "random":
                pa, pb = rg.integers(0, len(I[b]), len(I[a])), rg.integers(0, len(I[a]), len(I[b]))
            else:
                P = C / EPS
                if how == "ot":
                    for _ in range(60):
                        P = P - P.logsumexp(1, keepdim=True) + math.log(len(I[b])); P = P - P.logsumexp(0, keepdim=True) + math.log(len(I[a]))
                pa, pb = P.argmax(1).cpu().numpy(), P.argmax(0).cpu().numpy()
            C = C.cpu().numpy(); Q[I[a], b], S[I[a], b] = I[b][pa], C[np.arange(len(pa)), pa]; Q[I[b], a], S[I[b], a] = I[a][pb], C[pb, np.arange(len(pb))]
    return Q, S


def quality(Q, S, lab):
    """all: every cross-group correspondence; best: the most similar partner of each anchor. Diversity = effective number of distinct partners / number of images."""
    from sklearn.metrics import normalized_mutual_info_score as nmi
    n = len(Q); i, k = np.where(Q >= 0); q = Q[i, k]; b = Q[np.arange(n), S.argmax(1)]; ne = lambda p: float(1 / ((np.bincount(p, minlength=n) / len(p)) ** 2).sum() / n)      # noqa: E731
    r = {f"all_{f}": float((lab[f][i] == lab[f][q]).mean()) for f in lab} | {f"best_{f}": float((lab[f] == lab[f][b]).mean()) for f in lab}
    return r | dict(best_shape_nmi=float(nmi(lab["R"], lab["R"][b])), diversity_all=ne(q), diversity_best=ne(b), distinct_best=len(set(b)) / n)


def additivity(H, r, u):
    """balanced two-way decomposition of the class-cell means of h: share of shape, unique factor and interaction (sampling noise removed)."""
    R, U = np.unique(r), np.unique(u); M = np.stack([[H[(r == a) & (u == b)].mean(0) for b in U] for a in R]); n = np.array([[((r == a) & (u == b)).sum() for b in U] for a in R])
    nz = np.array([[H[(r == a) & (u == b)].var(0, ddof=1).sum() for b in U] for a in R]); e = float((nz / n).mean()); g = M.mean((0, 1)); mr, mu = M.mean(1) - g, M.mean(0) - g; it = M - g - mr[:, None] - mu[None]
    a, b = len(R), len(U); v = dict(shape=(mr ** 2).sum(1).mean() - e * (a - 1) / (a * b), unique=(mu ** 2).sum(1).mean() - e * (b - 1) / (a * b), interaction=(it ** 2).sum(2).mean() - e * (a - 1) * (b - 1) / (a * b)); v = {k: max(0.0, float(x)) for k, x in v.items()}
    return v | dict(within=float(nz.mean()), interaction_over_unique_plus_interaction=v["interaction"] / max(1e-12, v["unique"] + v["interaction"]))


def transfer(H, r, u):
    """linear probe of the unique factor trained on 10 shapes, tested on the 5 unseen ones (3 folds)."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from threadpoolctl import threadpool_limits
    o = []
    with threadpool_limits(1):
        for f in range(3):
            te = np.isin(r, np.unique(r)[f::3]); s = StandardScaler().fit(H[~te]); o.append(LogisticRegression(C=0.01, max_iter=500).fit(s.transform(H[~te]), u[~te]).score(s.transform(H[te]), u[te]))
    return float(np.mean(o))


def selftest():
    import torch
    rg = np.random.default_rng(0); n = 3000; r, u, v = rg.integers(0, 15, n), rg.integers(0, 10, n), rg.integers(0, 10, n); lab = dict(R=r, U1=u, U2=v); e = lambda k, s: s * rg.normal(size=(k, 64))      # noqa: E731
    a, b, c = e(15, 2), e(10, 1), rg.normal(size=(15, 10, 64)); q = nrm(torch.tensor(rg.normal(size=(15, 32))[r] + .1 * rg.normal(size=(n, 32)), dtype=torch.float32)); M, k, _ = groups(q.numpy(), 0); g = M[k].labels_; ok = True
    for nm, h in (("additive", a[r] + b[u] + e(n, .3)), ("interaction only", a[r] + c[r, u] + e(n, .3))):
        h = torch.tensor(h, dtype=torch.float32); d = nrm(h - weights(q, q, bandwidth(q, MAIN), np.arange(n)) @ h); p = quality(*match(d, g, "ot"), lab); ad = additivity(h.numpy(), r, u)["interaction_over_unique_plus_interaction"]
        print(f"{nm}: K {k}, same unique {p['all_U1']:.2f}, same shape {p['all_R']:.2f}, unrelated factor {p['all_U2']:.2f}, diversity {p['diversity_all']:.2f}, interaction share {ad:.2f}"); ok &= (p["all_U1"] > .9 and ad < .1) if nm == "additive" else (p["all_U1"] < .3 and ad > .85)
    p = quality(*match(d, g, "random"), lab); print("random:", {x: round(y, 2) for x, y in p.items()}); ok &= abs(p["all_U1"] - .1) < .02 and p["all_R"] < .01; print("SELFTEST", "PASS" if ok else "FAIL"); sys.exit(0 if ok else 1)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--out", default=os.path.join(HERE, "..", "..", "icml_outputs", "jeanzay", "exp48_conditional")); ap.add_argument("--table", action="store_true"); ap.add_argument("--selftest", action="store_true")
    ap.add_argument("--runs", nargs="+", default=list(RUNS.values())); ap.add_argument("--n-jobs", type=int, default=22); a = ap.parse_args()
    if a.selftest:
        selftest()
    if a.table:
        table(a.out); return
    import torch
    from joblib import Parallel, delayed
    from sklearn.metrics import adjusted_rand_score as ari, normalized_mutual_info_score as nmi
    import eval47b as W
    import diag48 as S_
    import train as T
    t0 = time.time(); n, t = W.N_TRAIN, W.N_TEST; recs = json.load(open(os.path.join(W.DATA, "metadata.json"))); pool = T.ExpandedTrain(W.DATA, str(W.PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200")).records; assert len(pool) == 9600 and n == 2400
    split = {"pool": pool, "val": recs[n:n + t], "test": recs[n + t:n + 2 * t], "heldout": json.load(open(os.path.join(W.DATA, "metadata_heldout.json")))}; lab = {s: {f: np.array([r[f] for r in rr]) for f in NAME} for s, rr in split.items()}
    ids = {f: {("train" if s == "pool" else s): (v[f][:n] if s == "pool" else v[f]) for s, v in lab.items()} for f in NAME}
    X = {s: [torch.cat(list(torch.utils.data.DataLoader(W.Imgs(W.DATA, rr, k), batch_size=250, num_workers=20))) for k in ("M1_path", "M2_path")] for s, rr in split.items()}; print(f"images {(time.time() - t0) / 60:.1f} min", flush=True)
    res, jobs, keys, part = {}, [], [], {}
    A_ = os.path.join(HERE, "..")                                     # the existing handcrafted partners, scored with the same code
    z = np.load(os.path.join(A_, "exp22_mined_positives", "assets", "mining9600_s42.npz"))["full"].astype(int); res["handcrafted_single_U1"] = quality(z[:, None], np.zeros((9600, 1)), lab["pool"])
    z = np.load(os.path.join(A_, "exp47b_bottleneck", "assets", "balanced9600_s42.npz")); own = np.arange(int(z["clusters"].max()) + 1)[None] == z["clusters"][:, None]
    for k in (1, 2):
        res[f"handcrafted_balanced_U{k}"] = quality(np.where(own, -1, z[f"p{k}"].astype(int)), np.where(own, -np.inf, z[f"s{k}"]), lab["pool"])
    for run in a.runs:
        m, cfg = W.load(os.path.join(str(W.PHASES["exp29"].parent / "checkpoints"), run), "final", "cuda"); assert cfg["arm"] == "off"; Z = {}
        with torch.no_grad():
            for s, xs in X.items():
                for k in (1, 2):
                    e = m[f"enc_m{k}"]; h = torch.cat([W.head(e, W.trunk(e, xs[k - 1][i:i + 500].cuda()), *W.mix(W.LAMS["C"])[k - 1]) for i in range(0, len(xs[k - 1]), 500)])
                    Z[s, f"h{k}"], Z[s, f"r{k}"], Z[s, f"u{k}"] = h, nrm(m[f"proj_r{k}"](h)), nrm(m[f"proj_u{k}"](h))
            o = res[run] = dict(clustering={}, bandwidth={}, additivity={}, matching={}); G = {}
            for nm in ("r1", "r2", "r1r2"):                           # ---------- 1. groups
                f = lambda s: (nrm(torch.cat([Z[s, "r1"], Z[s, "r2"]], 1)) if nm == "r1r2" else Z[s, nm]).cpu().numpy()      # noqa: E731
                P = f("pool"); part[run, nm] = []
                for sd in SEEDS:
                    M, k, sil = groups(P, sd); part[run, nm].append(M[k].labels_); G[nm, sd] = M[k].labels_; G[nm, sd, "held"] = M[k].predict(f("heldout")); q = dict(K=k, silhouette=sil[k])
                    for w, kk in (("free", k), ("K15", 15)):
                        for s in ("pool", "heldout", "test"):
                            y, c = lab[s]["R"], M[kk].predict(f(s)); q[f"{w}_{s}"] = dict(ari=float(ari(y, c)), nmi=float(nmi(y, c)))
                    o["clustering"][f"{nm}|{sd}"] = q
                for s in ("heldout", "test"):
                    ix = (torch.tensor(f(s)) @ torch.tensor(P).T).topk(10, 1).indices.numpy(); o["clustering"][f"{nm}|purity10_{s}"] = float((lab["pool"]["R"][ix] == lab[s]["R"][:, None]).mean())
                o["clustering"][f"{nm}|restart_agreement"] = float(np.mean([ari(part[run, nm][i], part[run, nm][j]) for i, j in ((0, 1), (0, 2), (1, 2))]))
            for k in (1, 2):
                c, B, U = f"r{3 - k}", Z["pool", f"r{3 - k}"], f"U{k}"; reps, mean = {("orig", None): {s: Z[s, f"h{k}"] for s in split}}, {}
                for fr in FRACS:                                     # ---------- 2. conditional mean and deviation; the bank is the training pool only
                    bw = bandwidth(B, fr); o["bandwidth"][f"{c}|{fr}"] = bw
                    for s in split:
                        w = weights(Z[s, c], B, bw, np.arange(9600) if s == "pool" else None); mu = w @ Z["pool", f"h{k}"]; reps.setdefault(("mean", fr), {})[s] = mu; reps.setdefault(("dev", fr), {})[s] = Z[s, f"h{k}"] - mu
                        if fr == MAIN:
                            mean[s] = Z[s, f"u{k}"] - w @ Z["pool", f"u{k}"]
                for (nm, fr), q in reps.items():
                    N = {("train" if s == "pool" else s): (x[:n] if s == "pool" else x).cpu().numpy()[None] for s, x in q.items()}
                    for f in NAME:
                        for kind in (("linear", "mlp") if fr in (None, MAIN) else ("linear",)):
                            jobs.append(delayed(W.probe_job)(kind, N, ids[f])); keys.append((run, "probes", f"h{k}|{nm}|{fr}|{f}|{kind}"))
                    if fr in (None, MAIN) and nm != "mean":
                        P = q["pool"].cpu().numpy(); jobs.append(delayed(S_.transfer)(P, lab["pool"]["R"], lab["pool"][U])); keys.append((run, "transfer", f"h{k}|{nm}"))
                o["additivity"][f"h{k}"] = additivity(Z["pool", f"h{k}"].cpu().numpy(), lab["pool"]["R"], lab["pool"][U])
                y = torch.tensor(np.unique(lab["pool"]["R"], return_inverse=True)[1], device="cuda"); ho = Z["pool", f"h{k}"]; cm = torch.stack([ho[y == j].mean(0) for j in range(int(y.max()) + 1)])[y]
                feat = {"raw": ho - ho.mean(0), "dev": reps["dev", MAIN]["pool"], "dev_u": mean["pool"]}; hf = {"raw": Z["heldout", f"h{k}"] - ho.mean(0), "dev": reps["dev", MAIN]["heldout"], "dev_u": mean["heldout"]}
                for sd in SEEDS:                                     # ---------- 3. correspondences between groups of the other modality's shared head
                    for fn in feat:
                        for how in ("nn", "ot"):
                            o["matching"][f"{U}|{fn}|{how}|{sd}"] = quality(*match(nrm(feat[fn]), G[c, sd], how), lab["pool"]); o["matching"][f"{U}|{fn}|{how}|{sd}|heldout"] = quality(*match(nrm(hf[fn]), G[c, sd, "held"], how), lab["heldout"])
                    o["matching"][f"{U}|random|random|{sd}"] = quality(*match(nrm(feat["dev"]), G[c, sd], "random", sd), lab["pool"])
                o["matching"][f"{U}|dev_true_shapes|ot|0"] = quality(*match(nrm(ho - cm), lab["pool"]["R"], "ot"), lab["pool"])
        print(f"{run} {(time.time() - t0) / 60:.1f} min", flush=True); torch.cuda.empty_cache()
    for (run, a1, a2), v in zip(keys, Parallel(n_jobs=a.n_jobs, backend="loky")(jobs)):
        res[run].setdefault(a1, {})[a2] = v
    X3 = [RUNS[k] for k in ("X42", "X43", "X44") if RUNS[k] in a.runs]
    res["seed_agreement_exp29"] = {nm: float(np.mean([ari(part[p, nm][0], part[q, nm][0]) for i, p in enumerate(X3) for q in X3[i + 1:]])) for nm in ("r1", "r2", "r1r2")} if len(X3) > 1 else {}
    os.makedirs(a.out, exist_ok=True); json.dump(res, open(os.path.join(a.out, "diag48.json"), "w"), indent=1); print(f"DONE {len(keys)} probes, {(time.time() - t0) / 60:.1f} min"); table(a.out)


def table(d):
    R = json.load(open(os.path.join(d, "diag48.json"))); ms = [(k, R[v]) for k, v in RUNS.items() if v in R] or [(k, v) for k, v in R.items() if isinstance(v, dict) and "matching" in v]; pc = lambda x: f"{100 * x:.1f}"      # noqa: E731
    sp = lambda v: f"{100 * np.mean(v):.1f} ± {100 * np.std(v):.1f}"      # noqa: E731
    L = ["# EXP48 diagnostics: shared groups, conditional deviations, transport correspondences", "", "A 512/256 SimCLR; B 512/256 conditional; D 256/64 conditional; E 256/128 conditional; F = E + mining; X42-X44 = exp29_off_unifull_C (mined, 3 seeds). Labels only score. ± = SD over 3 restarts of the clustering.",
         "**F and X were trained with handcrafted U1 partners: their deformation results are circular and do not count as evidence.**", "", "## 1. Label-free shared groups", "", "| model | features | K found | ARI train pool | ARI held-out [test] | NMI held-out [test] | ARI held-out at K = 15 | purity@10 held-out [test] | restart agreement (ARI) |", "|---|---|---|---|---|---|---|---|---|"]
    for k, o in ms:
        for nm in ("r1", "r2", "r1r2"):
            q = [o["clustering"][f"{nm}|{s}"] for s in SEEDS]; c = lambda w, x: np.mean([v[w][x] for v in q])      # noqa: E731
            L.append(f"| {k} | {nm} | {', '.join(str(v['K']) for v in q)} | {c('free_pool', 'ari'):.2f} | {c('free_heldout', 'ari'):.2f} [{c('free_test', 'ari'):.2f}] | {c('free_heldout', 'nmi'):.2f} [{c('free_test', 'nmi'):.2f}] | {c('K15_heldout', 'ari'):.2f} | {pc(o['clustering'][f'{nm}|purity10_heldout'])} [{pc(o['clustering'][f'{nm}|purity10_test'])}] | {o['clustering'][f'{nm}|restart_agreement']:.2f} |")
    if R.get("seed_agreement_exp29"):
        L += ["", "Agreement of the groups across the 3 training seeds of Exp29 (ARI): " + ", ".join(f"{k} {v:.2f}" for k, v in R["seed_agreement_exp29"].items()) + "."]
    L += ["", f"## 2. Conditional mean and deviation (neighbourhood = {100 * MAIN:.0f} % effective; linear / MLP, held-out [test])", "", "| model | representation | shape | deformation | texture |", "|---|---|---|---|---|"]
    for k, o in ms:
        for h in ("h1", "h2"):
            for nm, fr, ti in (("orig", None, "original"), ("mean", MAIN, "conditional mean"), ("dev", MAIN, "conditional deviation")):
                v = lambda f, kd, s: pc(o["probes"][f"{h}|{nm}|{fr}|{f}|{kd}"][s])      # noqa: E731
                L.append(f"| {k} | {h} {ti} | " + " | ".join(f"{v(f, 'linear', 'heldout')} / {v(f, 'mlp', 'heldout')} [{v(f, 'linear', 'test')} / {v(f, 'mlp', 'test')}]" for f in NAME) + " |")
    L += ["", "### Is the encoder additive in shape and unique factor?", "", "Interaction share = interaction / (unique + interaction) variance of the class means; 0 = additive. Unseen shapes = linear probe of the unique factor trained on 10 shapes, tested on 5 others.", "",
          "| model | encoder | shape / unique / interaction / within variance | interaction share | unseen shapes: original | unseen shapes: deviation | deviation, linear shape at 50 / 5 / 1 % | deviation, linear unique at 50 / 5 / 1 % |", "|---|---|---|---|---|---|---|---|"]
    for k, o in ms:
        for i in (1, 2):
            v = o["additivity"][f"h{i}"]; s = lambda f: " / ".join(pc(o["probes"][f"h{i}|dev|{fr}|{f}|linear"]["heldout"]) for fr in FRACS)      # noqa: E731
            L.append(f"| {k} | h{i} | {v['shape']:.3f} / {v['unique']:.3f} / {v['interaction']:.3f} / {v['within']:.3f} | {v['interaction_over_unique_plus_interaction']:.2f} | {pc(o['transfer'][f'h{i}|orig'])} | {pc(o['transfer'][f'h{i}|dev'])} | {s('R')} | {s(f'U{i}')} |")
    L += ["", "## 3. Correspondences between groups (training pool of 9,600)", "", "all = one partner in every other group; best = the most similar partner of each anchor. Chance: wanted factor 10. Diversity = effective number of distinct partners / images.", "",
          "| wanted | model | feature, method | same wanted: all | same wanted: best | held-out: all | same OTHER unique: all | same shape: all / best | shape NMI (best) | diversity all / best |", "|---|---|---|---|---|---|---|---|---|---|"]
    TI = {("raw", "nn"): "h, nearest", ("raw", "ot"): "h, transport", ("dev", "nn"): "deviation of h, nearest", ("dev", "ot"): "**deviation of h, transport (primary)**", ("dev_u", "ot"): "deviation of u, transport", ("random", "random"): "random", ("dev_true_shapes", "ot"): "oracle: true shapes, transport"}
    for U, other in (("U1", "U2"), ("U2", "U1")):
        for k, o in ms:
            for (fn, how), ti in TI.items():
                q = [o["matching"][x] for s in SEEDS for x in [f"{U}|{fn}|{how}|{s}"] if x in o["matching"]]; hq = [o["matching"][x] for s in SEEDS for x in [f"{U}|{fn}|{how}|{s}|heldout"] if x in o["matching"]]; g = lambda x: np.mean([v[x] for v in q])      # noqa: E731
                L.append(f"| {NAME[U]} | {k} | {ti} | {sp([v[f'all_{U}'] for v in q])} | {pc(g(f'best_{U}'))} | {pc(np.mean([v[f'all_{U}'] for v in hq])) if hq else '-'} | {pc(g(f'all_{other}'))} | {pc(g('all_R'))} / {pc(g('best_R'))} | {g('best_shape_nmi'):.2f} | {g('diversity_all'):.2f} / {g('diversity_best'):.2f} |")
        for nm in (["handcrafted_single_U1"] if U == "U1" else []) + [f"handcrafted_balanced_{U}"]:
            q = R[nm]; L.append(f"| {NAME[U]} | {nm} | reference | {pc(q[f'all_{U}'])} | {pc(q[f'best_{U}'])} | - | {pc(q[f'all_{other}'])} | {pc(q['all_R'])} / {pc(q['best_R'])} | {q['best_shape_nmi']:.2f} | {q['diversity_all']:.2f} / {q['diversity_best']:.2f} |")
    L += ["", "## Prespecified reading (primary method; mining-free models only)", "", "Promising: same wanted factor >= 50 and same shape <= 10 (all). Weak: 25-50. Not useful: < 25.", "", "| model | deformation | texture |", "|---|---|---|"]
    for k, o in ms:
        r = []
        for U in ("U1", "U2"):
            q = [o["matching"][f"{U}|dev|ot|{s}"] for s in SEEDS]; w, s_ = 100 * np.mean([v[f"all_{U}"] for v in q]), 100 * np.mean([v["all_R"] for v in q]); r.append(f"{w:.1f}: " + ("circular, not counted" if U == "U1" and k[0] in "FX" else "shape leaks" if s_ > 10 else "promising" if w >= 50 else "weak" if w >= 25 else "not useful"))
        L.append(f"| {k} | {r[0]} | {r[1]} |")
    open(os.path.join(d, "EXP48DIAG_tables.md"), "w").write("\n".join(L) + "\n"); print("\n".join(L))


if __name__ == "__main__":
    main()

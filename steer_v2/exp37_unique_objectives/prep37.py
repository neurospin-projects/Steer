"""Experiment 37, Part I sections 5-8: frozen teacher features, cross-modal predictors, cross-fitted residual targets and
their validation, BEFORE any STEER-Residual training. Labels are used ONLY for the diagnostic probes, never for targets.

  teacher (frozen, preference-independent, identical for every seed / arm):
      MultiBench: Exp35 V2_matched_lc0 seed 42 (fixed-centroid LoRA encoder, no CLUB), encoder outputs h1 / h2 (40-d)
      Trifeature: Exp29 off_unifull_C seed 42 (plain encoder, uniform loss), encoder outputs h1 / h2 (512-d)
  predictors P21: t2 -> t1, P12: t1 -> t2, fitted on TRAIN, hyper-parameters on VALID, evaluated on held-out splits:
      ridge (alpha grid) and an MLP (1 hidden layer 512, Adam, early stopping on valid).
      PRESPECIFIED choice: ridge, unless the MLP raises the valid R^2 by >= 0.05 in that direction.
  residuals e1 = t1 - P21(t2), e2 = t2 - P12(t1); training-split residuals are 5-fold OUT-OF-FOLD (cross-fitting).
  variants (same transform): true | shuffled (predictor fitted on randomly re-paired training samples) | distill (e = t)
  transform (train statistics only): per-dimension standardisation -> dimension matching to the u-head width ->
      L2 normalisation (the u heads are L2-normalised by architecture):
      MultiBench 40 -> 64: a FIXED random orthonormal lift (lossless isometry);
      Trifeature 512 -> 256: PCA fitted on the training residuals (retained variance and probe accessibility audited).
  PRESPECIFIED validity gate (per dataset; the residual and shuffled arms train only if it passes; distill always trains):
      G1 both directions: valid R^2(P) - valid R^2(shuffled-pair P) >= 0.05   (the predictor removes something real)
      G2 both modalities: effective rank of the final targets >= 0.25 x that of the distill targets   (not collapsed)
      G3 both modalities: valid R^2(t_k -> e_k, ridge) >= 0.25   (the target is recoverable from its own modality)
    python3 steer_v2/exp37_unique_objectives/prep37.py --dataset avmnist --out <dir>
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "exp31_real_world"), os.path.join(HERE, "..", "exp33_real_world_audit"),
                os.path.join(HERE, "..", "exp34_real_specialists"), os.path.join(HERE, "..", "exp28_steer_v2_reference"),
                os.path.join(HERE, "..", "exp07_final_benchmark")]
ALPHAS = (1e-3, 1e-2, 0.1, 1.0, 10.0, 100.0, 1000.0)
CS = (1e-2, 0.1, 1.0, 10.0)
TEACHER = {"real": "V2_matched_lc0", "trifeature": "exp29_off_unifull_C_s42"}


# ------------------------------------------------------------------ features
@torch.no_grad()
def real_features(ds, device, small):
    import train_mb_v2 as TR
    import common33 as C
    from gradients34 import load_v2
    d = C.registry(ds)[TEACHER["real"]][0].format(seed=42)
    ev, et, heads, _, _ = load_v2(d, ds, device)
    pin = tuple(json.load(open(os.path.join(d, "train_meta.json")))["steer_v2"].get("fixed_lam") or (1 / 3,) * 3)
    MB = TR.MB
    if MB.is_multitask_dataset(ds):
        from pareto_ssl.multibench.mosei_multitask import collate_probe as col
    else:
        from pareto_ssl.multibench.image_backends import _collate_probe as col
    def clean(d_):
        d_ = copy.copy(d_); d_.ssl = False
        if hasattr(d_, "task"):
            d_.task = None
        return d_
    sets = {"train": clean(MB._ssl_loader(ds, 128, num_workers=0).dataset), "valid": clean(TR.ssl_val_loader(ds, 128).dataset),
            "test": MB._probe_loader(ds, "test", 128, num_workers=0).dataset}
    out = {}
    for sp, d_ in sets.items():
        T1, T2, Y = [], [], []
        for i, (X, y) in enumerate(torch.utils.data.DataLoader(d_, batch_size=256, shuffle=False, num_workers=4, collate_fn=col)):
            if small and i == 4:
                break
            v, t = X[0].float().to(device), X[1].float().to(device)
            T1.append(TR.fwd(ev, v, pin[0], pin[1]).cpu()); T2.append(TR.fwd(et, t, pin[0], pin[2]).cpu()); Y.append(torch.as_tensor(np.asarray(y)))
        out[sp] = (torch.cat(T1).numpy(), torch.cat(T2).numpy(), torch.cat(Y).numpy())
    if MB.is_multitask_dataset(ds):
        from pareto_ssl.multibench.mosei_multitask import USABLE_TASKS, task_index
        tasks = {t: (lambda Y, j=task_index(t): (Y[:, j] > 0).astype(int)) for t in USABLE_TASKS}
    else:
        tasks = {"digit": lambda Y: Y.astype(int)}
    return out, tasks, d


@torch.no_grad()
def trif_features(device, small):
    import simplex_diagnostics as SD           # noqa: F401  (puts exp08 / exp07 on sys.path)
    import train as T
    from probe_encoders import Imgs, N_TRAIN, N_TEST
    from common import load, trunk, head, DATA
    from lib.paths import PHASES
    ck = os.path.join(str(PHASES["exp29"].parent / "checkpoints"), TEACHER["trifeature"])
    m, cfg = load(ck, "cwes", device)
    XD = str(PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200")
    train_recs = T.ExpandedTrain(DATA, XD).records                       # the 9,600 training pairs (trainer order)
    recs = json.load(open(os.path.join(DATA, "metadata.json"))); held = json.load(open(os.path.join(DATA, "metadata_heldout.json")))
    sets = {"train": train_recs, "valid": recs[N_TRAIN:N_TRAIN + N_TEST], "test": recs[N_TRAIN + N_TEST:N_TRAIN + 2 * N_TEST], "heldout": held}
    out = {}
    for sp, rr in sets.items():
        rr = rr[:300] if small else rr
        F = []
        for e, key in (("enc_m1", "M1_path"), ("enc_m2", "M2_path")):
            fs = []
            for x in torch.utils.data.DataLoader(Imgs(DATA, rr, key), batch_size=250, num_workers=8):
                fs.append(head(m[e], trunk(m[e], x.to(device)), 1 / 3, 1 / 3).cpu())
            F.append(torch.cat(fs).numpy())
        Y = np.array([[r["R"], r["U1"], r["U2"]] for r in rr])
        out[sp] = (F[0], F[1], Y)
    tasks = {"shape (R)": lambda Y: Y[:, 0], "deformation (U1)": lambda Y: Y[:, 1], "texture (U2)": lambda Y: Y[:, 2]}
    return out, tasks, ck


# ------------------------------------------------------------------ predictors
def r2(Y, P):
    ss = ((Y - Y.mean(0)) ** 2).sum()
    per = 1 - ((Y - P) ** 2).sum(0) / np.maximum(((Y - Y.mean(0)) ** 2).sum(0), 1e-12)
    return dict(r2=float(1 - ((Y - P) ** 2).sum() / max(ss, 1e-12)), r2_dim_mean=float(per.mean()), r2_dim_median=float(np.median(per)),
                r2_dim_q10=float(np.quantile(per, 0.1)), r2_dim_q90=float(np.quantile(per, 0.9)), nrmse=float(((Y - P) ** 2).sum() / max(ss, 1e-12)))


class Lin:
    def __init__(self, alpha):
        self.alpha = alpha

    def fit(self, X, Y):
        self.sx = StandardScaler().fit(X); self.m = Ridge(alpha=self.alpha).fit(self.sx.transform(X), Y); return self

    def predict(self, X):
        return self.m.predict(self.sx.transform(X))


class MLP:
    def __init__(self, device, hidden=512, epochs=200, Xva=None, Yva=None):
        self.device, self.hidden, self.epochs, self.Xva, self.Yva = device, hidden, epochs, Xva, Yva

    def fit(self, X, Y):
        torch.manual_seed(0)
        self.sx = StandardScaler().fit(X)
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], self.hidden), torch.nn.ReLU(), torch.nn.Linear(self.hidden, Y.shape[1])).to(self.device)
        opt = torch.optim.Adam(net.parameters(), lr=1e-3, weight_decay=1e-5)
        Xt = torch.tensor(self.sx.transform(X), dtype=torch.float32, device=self.device); Yt = torch.tensor(Y, dtype=torch.float32, device=self.device)
        va = self.Xva is not None
        if va:
            Xv = torch.tensor(self.sx.transform(self.Xva), dtype=torch.float32, device=self.device); Yv = torch.tensor(self.Yva, dtype=torch.float32, device=self.device)
        best, state, bad = float("inf"), None, 0
        for ep in range(self.epochs):
            perm = torch.randperm(len(Xt), device=self.device)
            for i in range(0, len(Xt), 256):
                j = perm[i:i + 256]; opt.zero_grad(); ((net(Xt[j]) - Yt[j]) ** 2).mean().backward(); opt.step()
            if va:
                with torch.no_grad():
                    l = float(((net(Xv) - Yv) ** 2).mean())
                if l < best - 1e-6:
                    best, state, bad = l, copy.deepcopy(net.state_dict()), 0
                else:
                    bad += 1
                    if bad >= 10:
                        break
        if state is not None:
            net.load_state_dict(state)
        self.net = net.eval(); return self

    @torch.no_grad()
    def predict(self, X):
        return self.net(torch.tensor(self.sx.transform(X), dtype=torch.float32, device=self.device)).cpu().numpy()


def fit_direction(Xtr, Ytr, Xva, Yva, device):
    """returns the chosen predictor factory, the record of the ridge / MLP comparison."""
    rid = {a_: r2(Yva, Lin(a_).fit(Xtr, Ytr).predict(Xva))["r2"] for a_ in ALPHAS}
    a_best = max(rid, key=rid.get)
    mlp = r2(Yva, MLP(device, Xva=Xva, Yva=Yva).fit(Xtr, Ytr).predict(Xva))["r2"]
    use_mlp = mlp >= rid[a_best] + 0.05
    make = (lambda: MLP(device, Xva=Xva, Yva=Yva)) if use_mlp else (lambda: Lin(a_best))
    return make, dict(ridge_valid_r2_by_alpha=rid, ridge_alpha=a_best, ridge_valid_r2=rid[a_best], mlp_valid_r2=mlp, chosen="mlp" if use_mlp else "ridge")


def oof(make, X, Y, k=5, seed=0):
    P = np.zeros_like(Y)
    for tr, te in KFold(k, shuffle=True, random_state=seed).split(X):
        P[te] = make().fit(X[tr], Y[tr]).predict(X[te])
    return P


def erank(X):
    s = np.linalg.svd(X - X.mean(0), compute_uv=False); p = s / max(s.sum(), 1e-12)
    return float(np.exp(-(p * np.log(p + 1e-12)).sum()))


def probe(Xtr, ytr, Xva, yva, tests, max_train=12000):
    if len(Xtr) > max_train:
        i = np.random.default_rng(0).choice(len(Xtr), max_train, replace=False); Xtr, ytr = Xtr[i], ytr[i]
    sc = StandardScaler().fit(Xtr); best = None
    for C_ in CS:
        clf = LogisticRegression(C=C_, max_iter=2000).fit(sc.transform(Xtr), ytr)
        v = clf.score(sc.transform(Xva), yva)
        if best is None or v > best[0]:
            best = (v, C_, clf)
    return dict(C=best[1], valid=float(best[0]), **{n: float(best[2].score(sc.transform(X), y)) for n, (X, y) in tests.items()})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True, choices=["trifeature", "mosei_multitask", "avmnist"]); ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--small", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    F, tasks, teacher_dir = trif_features(a.device, a.small) if a.dataset == "trifeature" else real_features(a.dataset, a.device, a.small)
    held = [s for s in F if s not in ("train", "valid")]
    udim = 256 if a.dataset == "trifeature" else 64
    rep = dict(dataset=a.dataset, teacher=teacher_dir, n={s: len(v[0]) for s, v in F.items()}, teacher_dim=int(F["train"][0].shape[1]), u_dim=udim)
    t1, t2 = {s: v[0] for s, v in F.items()}, {s: v[1] for s, v in F.items()}
    rng = np.random.default_rng(0)
    pred, resid = {}, {"true": {}, "shuffled": {}, "distill": {}}
    for k, (X, Y) in (("1", (t2, t1)), ("2", (t1, t2))):            # direction k predicts t_k from the other modality
        make, rec = fit_direction(X["train"], Y["train"], X["valid"], Y["valid"], a.device)
        full = make().fit(X["train"], Y["train"])
        perm = rng.permutation(len(X["train"]))
        make_s = (lambda: Lin(rec["ridge_alpha"])) if rec["chosen"] == "ridge" else make
        full_s = make_s().fit(X["train"][perm], Y["train"])          # shuffled-pair control predictor
        rec["eval"] = {s: dict(true=r2(Y[s], full.predict(X[s])), shuffled=r2(Y[s], full_s.predict(X[s]))) for s in ["valid"] + held}
        P = {"train": oof(make, X["train"], Y["train"]), **{s: full.predict(X[s]) for s in ["valid"] + held}}
        Ps = {"train": oof(make_s, X["train"][perm], Y["train"]), **{s: full_s.predict(X[s]) for s in ["valid"] + held}}
        rec["train_oof"] = dict(true=r2(Y["train"], P["train"]), shuffled=r2(Y["train"], Ps["train"]))
        pred[k] = rec
        for s in F:
            resid["true"].setdefault(k, {})[s] = Y[s] - P[s]
            resid["shuffled"].setdefault(k, {})[s] = Y[s] - Ps[s]
            resid["distill"].setdefault(k, {})[s] = Y[s].copy()
        resid.setdefault("_pred", {})[k] = P
        print(f"  direction ->{k}: {rec['chosen']} valid R2 {max(rec['ridge_valid_r2'], rec['mlp_valid_r2']):.3f} "
              f"(shuffled {rec['eval']['valid']['shuffled']['r2']:.3f})", flush=True)
    rep["predictors"] = pred
    # ---- transform to unit targets (train statistics only)
    targets, tinfo = {}, {}
    Q = np.linalg.qr(np.random.default_rng(12345).normal(size=(udim, rep["teacher_dim"])))[0] if rep["teacher_dim"] <= udim else None
    for var in ("true", "shuffled", "distill"):
        for k in ("1", "2"):
            E = resid[var][k]
            mu, sd = E["train"].mean(0), E["train"].std(0) + 1e-6
            Z = {s: (E[s] - mu) / sd for s in E}
            if Q is not None:
                M = {s: Z[s] @ Q.T for s in Z}; info = dict(matching="orthonormal lift", retained_variance=1.0)
            else:
                U, S, Vt = np.linalg.svd(Z["train"] - Z["train"].mean(0), full_matrices=False)
                M = {s: (Z[s] - Z["train"].mean(0)) @ Vt[:udim].T for s in Z}
                info = dict(matching="train PCA", retained_variance=float((S[:udim] ** 2).sum() / (S ** 2).sum()))
            Un = {s: M[s] / np.maximum(np.linalg.norm(M[s], axis=1, keepdims=True), 1e-12) for s in M}
            info.update(erank_raw=erank(E["train"]), erank_target=erank(Un["train"]), dead_dims=int((Un["train"].std(0) < 1e-6).sum()))
            targets[(var, k)] = Un; tinfo[f"{var}_{k}"] = info
    rep["targets"] = tinfo
    # ---- probe audit (labels for diagnostics only): t, P, e, final targets
    def reps_for(var):
        out = {}
        for k, t in (("1", t1), ("2", t2)):
            out[f"t{k}"] = t
            if var == "true":
                out[f"P(t{3 - int(k)}->{k})"] = resid["_pred"][k]
            out[f"e{k} [{var}]"] = resid[var][k]
            out[f"target{k} [{var}] (unit, {udim}-d)"] = targets[(var, k)]
        return out
    acc = {}
    for var in ("true", "shuffled"):
        for name, Rp in reps_for(var).items():
            if name in acc:
                continue
            acc[name] = {tn: probe(Rp["train"], f(F["train"][2]), Rp["valid"], f(F["valid"][2]), {s: (Rp[s], f(F[s][2])) for s in held})
                         for tn, f in tasks.items()}
    rep["probe_accessibility"] = acc
    # ---- learnability from the own modality (ridge, linear) and remaining cross-modal (non)linear predictability
    learn = {}
    for k, own, other in (("1", t1, t2), ("2", t2, t1)):
        E = resid["true"][k]
        lr_ = Lin(10.0).fit(own["train"], E["train"]); learn[f"e{k} <- t{k} (ridge)"] = {s: r2(E[s], lr_.predict(own[s]))["r2"] for s in ["valid"] + held}
        lo = Lin(10.0).fit(other["train"], E["train"]); learn[f"e{k} <- t{3 - int(k)} (ridge)"] = {s: r2(E[s], lo.predict(other[s]))["r2"] for s in ["valid"] + held}
        mo = MLP(a.device, Xva=other["valid"], Yva=E["valid"]).fit(other["train"], E["train"])
        learn[f"e{k} <- t{3 - int(k)} (MLP, nonlinear leftover)"] = {s: r2(E[s], mo.predict(other[s]))["r2"] for s in held}
    rep["learnability"] = learn
    # ---- prespecified gate
    g1 = all(pred[k]["eval"]["valid"]["true"]["r2"] - pred[k]["eval"]["valid"]["shuffled"]["r2"] >= 0.05 for k in ("1", "2"))
    g2 = all(tinfo[f"true_{k}"]["erank_target"] >= 0.25 * tinfo[f"distill_{k}"]["erank_target"] for k in ("1", "2"))
    g3 = all(learn[f"e{k} <- t{k} (ridge)"]["valid"] >= 0.25 for k in ("1", "2"))
    rep["gate"] = dict(G1_predictor_beats_shuffled=g1, G2_not_collapsed=g2, G3_recoverable_from_own_modality=g3, residual_arms_train=bool(g1 and g2 and g3))
    os.makedirs(a.out, exist_ok=True)
    split_names = ("train", "valid")
    for var in ("true", "shuffled", "distill"):
        np.savez(os.path.join(a.out, f"targets_{a.dataset}_{var}.npz"),
                 **{f"{sp}_{'v' if k == '1' else 't'}": targets[(var, k)][sp].astype(np.float32) for sp in split_names for k in ("1", "2")})
    rep["minutes"] = (time.time() - t0) / 60
    json.dump(rep, open(os.path.join(a.out, f"prep_{a.dataset}.json"), "w"), indent=1)
    json.dump(rep["gate"], open(os.path.join(a.out, f"gate_{a.dataset}.json"), "w"))
    print(f"gate {a.dataset}: {rep['gate']}  ({rep['minutes']:.1f} min) -> {a.out}", flush=True)


if __name__ == "__main__":
    main()

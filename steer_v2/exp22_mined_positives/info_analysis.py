"""Exp22 representation-level analysis (inference only): decoder-based information LOWER BOUNDS, cross-shape deformation
generalisation, factor similarity structure and loss trajectories, for fixed-preference models.

Representations (M1, at the model's own preference): encoder output h (512-d) and the u1 head alone (256-d).
Splits: decoders fitted on TRAIN (2,400) labels, hyper-parameters (C / MLP L2) chosen on VALIDATION (200) by
cross-entropy, everything reported on the HELD-OUT 3,000 (and the small test 200).
  I_LB(Y; Z)      = H(Y) - CE_heldout(q(Y | Z)) in bits, with H(U1) = log2 10, H(R) = log2 15 (balanced design).
                    q = linear logistic regression and a 1-hidden-layer MLP (256 units). This is a LOWER BOUND on the
                    mutual information (any decoder's cross-entropy upper-bounds H(Y | Z)); it is not the exact MI and
                    depends on the decoder family and the 2,400 training labels.
  I_LB(U1; Z | R) = H(U1 | R) - CE(q(U1 | Z, onehot R)); U1 is independent of R by design, so H(U1 | R) = H(U1) and this
                    bounds I(U1; Z | R) = I(U1; Z, R). Reported only for the linear decoder (stable with 15 extra inputs).
  cross-shape     U1 linear probe fitted on training images of shapes 0-7, tested on held-out images of shapes 8-14, and
                  the reverse; mean of both (deformation knowledge that transfers to UNSEEN shapes).
  similarity      mean cosine on held-out features: same U1 / different R, different U1 / same R, and both different
                  (within- vs between-deformation and within- vs between-shape similarity).
  losses          from train_log.json: L_U1 (original-loss validation) and train-eval at epochs 10 / 25 / 50 / 100.
Models are named LABEL=CHECKPOINT_STEM (checkpoints STEM_s42/43/44, best).

    python3 steer_v2/exp22_mined_positives/info_analysis.py --ckpts <checkpoints> --models orig_U1=exp08_fixed_U1 ... --out <dir>
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference"), os.path.join(HERE, "..", "exp07_final_benchmark")]
from common import DATA, PREFS, load, trunk, head, mix          # noqa: E402
from probe_encoders import Imgs                                  # noqa: E402
from pareto_ssl.datasets import N_TRAIN, N_TEST                  # noqa: E402

LOG2 = np.log(2)


@torch.no_grad()
def feats(m, lam, recs, device):
    (a, b), _ = mix(lam)
    H, Z = [], []
    for x in DataLoader(Imgs(DATA, recs, "M1_path"), batch_size=250, num_workers=8):
        h = head(m["enc_m1"], trunk(m["enc_m1"], x.to(device)), a, b)
        H.append(h.cpu().numpy()); Z.append(m["proj_u1"](h).cpu().numpy())
    return np.concatenate(H), np.concatenate(Z)


def ce(p, y):
    return float(-np.mean(np.log(np.clip(p[np.arange(len(y)), y], 1e-12, 1.0)))) / LOG2


def fit_ce(Xtr, ytr, Xva, yva, tests, kind):
    sc = StandardScaler().fit(Xtr)
    best = None
    grid = (0.001, 0.01, 0.1, 1.0, 10.0) if kind == "linear" else (1e-4, 1e-3, 1e-2, 1e-1)
    for g in grid:
        if kind == "linear":
            clf = LogisticRegression(C=g, max_iter=2000).fit(sc.transform(Xtr), ytr)
        else:
            clf = MLPClassifier((256,), alpha=g, max_iter=400, early_stopping=True, random_state=0).fit(sc.transform(Xtr), ytr)
        v = ce(clf.predict_proba(sc.transform(Xva)), yva)
        if best is None or v < best[0]:
            best = (v, clf)
    clf = best[1]
    return {k: (ce(clf.predict_proba(sc.transform(X)), y), float((clf.predict(sc.transform(X)) == y).mean())) for k, (X, y) in tests.items()}


def simstats(X, U, R, rng, n=1500):
    i = rng.choice(len(X), n, replace=False)
    Z = X[i] / np.linalg.norm(X[i], axis=1, keepdims=True); u, r = U[i], R[i]
    S = Z @ Z.T; iu = np.triu_indices(n, 1); s = S[iu]
    su, sr = (u[:, None] == u[None])[iu], (r[:, None] == r[None])[iu]
    return dict(sameU1_diffR=float(s[su & ~sr].mean()), diffU1_sameR=float(s[~su & sr].mean()), diff_both=float(s[~su & ~sr].mean()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True)
    ap.add_argument("--models", nargs="+", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--out", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--which", default="best", help="checkpoint (best | cwes | final)")
    ap.add_argument("--lam", default=None, help="evaluate every model at this named preference (conditional models); default: own lambda / C")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    fp = os.path.join(a.out, "info.json")
    res = json.load(open(fp)) if os.path.exists(fp) else {}
    recs = json.load(open(os.path.join(DATA, "metadata.json"))); held = json.load(open(os.path.join(DATA, "metadata_heldout.json")))
    S = {"train": recs[:N_TRAIN], "val": recs[N_TRAIN:N_TRAIN + N_TEST], "test": recs[N_TRAIN + N_TEST:N_TRAIN + 2 * N_TEST], "heldout": held}
    Y = {f: {s: np.array([r[f] for r in rr]) for s, rr in S.items()} for f in ("U1", "R")}
    rng = np.random.default_rng(0)
    for spec in a.models:
        lab, stem = spec.split("=", 1)
        for s in a.seeds:
            key = f"{lab}_s{s}"
            ck = os.path.join(a.ckpts, f"{stem}_s{s}")
            if key in res or not os.path.exists(os.path.join(ck, "config.json")):
                continue
            m, cfg = load(ck, a.which, a.device)
            for v in m.values():
                v.eval()
            lam = PREFS[a.lam] if a.lam else (tuple(cfg["train_lam"]) if cfg.get("train_lam") else PREFS["C"])
            F = {sp: feats(m, lam, rr, a.device) for sp, rr in S.items()}
            r_ = {}
            for rep, ix in (("h", 0), ("u1", 1)):
                X = {sp: F[sp][ix] for sp in S}
                for f, H in (("U1", np.log2(10)), ("R", np.log2(15))):
                    for kind in ("linear", "mlp"):
                        out = fit_ce(X["train"], Y[f]["train"], X["val"], Y[f]["val"],
                                     {"heldout": (X["heldout"], Y[f]["heldout"]), "test": (X["test"], Y[f]["test"])}, kind)
                        r_[f"{rep}|{f}|{kind}"] = {sp: dict(I_lb=H - c, ce=c, acc=acc) for sp, (c, acc) in out.items()}
                oh = {sp: np.eye(15)[Y["R"][sp]] for sp in S}
                out = fit_ce(np.c_[X["train"], oh["train"]], Y["U1"]["train"], np.c_[X["val"], oh["val"]], Y["U1"]["val"],
                             {"heldout": (np.c_[X["heldout"], oh["heldout"]], Y["U1"]["heldout"])}, "linear")
                r_[f"{rep}|U1givenR|linear"] = {sp: dict(I_lb=np.log2(10) - c, ce=c, acc=acc) for sp, (c, acc) in out.items()}
                xs = []
                for A_, B_ in ((range(0, 8), range(8, 15)), (range(8, 15), range(0, 8))):
                    tr = np.isin(Y["R"]["train"], list(A_)); te = np.isin(Y["R"]["heldout"], list(B_))
                    sc = StandardScaler().fit(X["train"][tr])
                    clf = LogisticRegression(C=1.0, max_iter=2000).fit(sc.transform(X["train"][tr]), Y["U1"]["train"][tr])
                    xs.append(float((clf.predict(sc.transform(X["heldout"][te])) == Y["U1"]["heldout"][te]).mean()))
                r_[f"{rep}|cross_shape_U1"] = float(np.mean(xs))
                r_[f"{rep}|similarity"] = simstats(X["heldout"], Y["U1"]["heldout"], Y["R"]["heldout"], rng)
            lg = json.load(open(os.path.join(ck, "train_log.json")))
            r_["loss"] = {str(e): dict(val=lg[e - 1]["val"]["L_U1"], train=lg[e - 1]["train_eval"]["L_U1"]) for e in (10, 25, 50, 100) if e <= len(lg)}
            res[key] = r_
            json.dump(res, open(fp, "w"), indent=1)
            print(key, {k: (round(v["heldout"]["I_lb"], 3) if isinstance(v, dict) and "heldout" in v else v) for k, v in r_.items()
                        if "|U1|" in k or k.endswith("cross_shape_U1")}, flush=True)
    # table
    labs = []
    for spec in a.models:
        lab = spec.split("=", 1)[0]
        if lab not in labs:
            labs.append(lab)
    g = lambda lab, f: [f(res[k]) for k in res if k.rsplit("_s", 1)[0] == lab]           # noqa: E731
    ms = lambda v: "–" if not v else (f"{np.mean(v):.2f} ± {np.std(v, ddof=1):.2f}" if len(v) > 1 else f"{v[0]:.2f}")  # noqa: E731
    L = ["# EXP22 information-level analysis — decoder lower bounds (bits), cross-shape generalisation, similarity structure", "",
         "Held-out 3000. I_LB = H(Y) - held-out cross-entropy of a decoder fitted on the 2,400 training labels (validation-selected): a LOWER "
         "bound on mutual information, not the exact MI. H(U1) = 3.32 bits, H(R) = 3.91 bits. Mean ± seed sd.", "",
         "| model | rep | I_LB(U1; Z) linear | I_LB(U1; Z) MLP | I_LB(U1; Z ∣ R) linear | I_LB(R; Z) linear | I_LB(R; Z) MLP | cross-shape U1 acc | sim same-U1/diff-R | sim diff-U1/same-R | sim both diff |",
         "|---|---|---|---|---|---|---|---|---|---|---|"]
    for lab in labs:
        for rep in ("h", "u1"):
            L.append(f"| {lab} | {rep} | {ms(g(lab, lambda r: r[f'{rep}|U1|linear']['heldout']['I_lb']))} | {ms(g(lab, lambda r: r[f'{rep}|U1|mlp']['heldout']['I_lb']))} | "
                     f"{ms(g(lab, lambda r: r[f'{rep}|U1givenR|linear']['heldout']['I_lb']))} | {ms(g(lab, lambda r: r[f'{rep}|R|linear']['heldout']['I_lb']))} | "
                     f"{ms(g(lab, lambda r: r[f'{rep}|R|mlp']['heldout']['I_lb']))} | {ms([x * 100 for x in g(lab, lambda r: r[f'{rep}|cross_shape_U1'])])} | "
                     f"{ms(g(lab, lambda r: r[f'{rep}|similarity']['sameU1_diffR']))} | {ms(g(lab, lambda r: r[f'{rep}|similarity']['diffU1_sameR']))} | "
                     f"{ms(g(lab, lambda r: r[f'{rep}|similarity']['diff_both']))} |")
    L += ["", "## U1 loss trajectories (original-loss validation / train-eval; mean over seeds)", "", "| model | epoch 10 | 25 | 50 | 100 |", "|---|---|---|---|---|"]
    for lab in labs:
        cells = []
        for e in ("10", "25", "50", "100"):
            v = g(lab, lambda r: r["loss"].get(e, {}).get("val")); t = g(lab, lambda r: r["loss"].get(e, {}).get("train"))
            v = [x for x in v if x is not None]; t = [x for x in t if x is not None]
            cells.append("–" if not v else f"{np.mean(v):.3f} / {np.mean(t):.3f}")
        L.append(f"| {lab} | " + " | ".join(cells) + " |")
    open(os.path.join(a.out, "EXP22_information_lower_bounds_and_structure.md"), "w").write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()

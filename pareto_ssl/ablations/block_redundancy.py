#!/usr/bin/env python3
"""Do R and U2 encode the SAME THING? Label-information tests, not geometry.

WHY THIS EXISTS. Two measurements on MOSEI disagree:

  * CKA(R, U) = 0.0091 (vision) / 0.0199 (text)  -> the blocks are geometrically
    almost unrelated, and probe.py's stored interpretation string even says
    "LOW -- heads extract genuinely different sub-structure. Pareto curve is real."
  * accuracy says they are interchangeable: R alone 65.47, U2 alone 66.22,
    R+U2 at matched 64-d width 65.36 -- combining buys NOTHING.

Both can be true at once: two orthogonal directions can carry the SAME label
information through different coordinates. CKA measures representational
similarity, which is not the question. The question is whether U2 tells you
anything about the LABEL that R does not, and CKA cannot answer it.

"R + U2 is no better than either" is also not enough on its own, because three
different situations produce that same observation:

  H_red    redundancy       -- U2's label information is already in R
  H_sat    saturation       -- both are at the achievable ceiling, so nothing helps
  H_probe  probe limitation -- the information is complementary but a LINEAR probe
                               cannot combine it

These tests separate them. Run them per block pair; (R, U2) is the interesting one
and (R, U1) is the control, since U1 is near chance on MOSEI and AT chance on
UR-FUNNY.

  1. block-alone accuracy at matched width          (reproduces the known numbers)
  2. correctness contingency + McNemar + Cohen kappa
         kappa high, both-wrong overlap high  -> H_red
         errors disjoint                      -> information IS complementary
  3. per-sample ORACLE over the two probes
         oracle >> best single AND >> concat   -> H_probe
  4. residual test: can U2 predict WHERE R fails?
         AUC ~ 0.50                           -> H_red confirmed, U2 adds nothing
         AUC > 0.60                           -> U2 knows R's failures
  5. non-linear probe on [R;U2] vs linear
         non-linear >> linear                 -> H_probe
  6. linear cross-predictability ridge R -> U2 (R^2), to sit beside CKA

INPUT. One npz per seed holding the 192-d `--readout none` representation, which
is `cat([R, U1, U2])` in that order (probe.py:1087), so the blocks are
z[:, :64], z[:, 64:128], z[:, 128:192]. NOTE the concat is L2-normalised as a
whole, so each block is re-normalised here before use.

Produce the npz with (one per seed, lambda is irrelevant for `none`):

  ENC_DIR=<ckpt> OUT_DIR=/tmp/bz DATASET=mosei APPROACH=5 \
  FILM=simplex_enc_decomp_R PROJ_DIM=64 ENC_DIM=40 READOUT=none \
  PROBE_FIT=valid SAVE_Z=<out>/blocks_seed42.npz \
    bash pareto_ssl/ablations/local/probe_ckpt_local.sh

Then:
  ./general_env/bin/python pareto_ssl/ablations/block_redundancy.py <out>/blocks_seed4*.npz
"""
import sys, json, statistics as st
import numpy as np
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score

C_GRID = (0.01, 0.1, 1.0, 10.0)
BLOCKS = {"R": (0, 64), "U1": (64, 128), "U2": (128, 192)}


def _norm(X):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, 1e-12)


def _fit(Xtr, ytr, Xte, nonlinear=False):
    """Probe fitted exactly as probe.py does: standardise, tune C on the fit split."""
    sc = StandardScaler().fit(Xtr)
    a, b = sc.transform(Xtr), sc.transform(Xte)
    if nonlinear:
        m = MLPClassifier(hidden_layer_sizes=(128,), max_iter=600, random_state=0).fit(a, ytr)
        return m.predict(b), m.predict_proba(b)[:, 1]
    best, bs = None, -1
    for C in C_GRID:
        m = LogisticRegression(C=C, max_iter=2000).fit(a, ytr)
        s = m.score(a, ytr)
        if s > bs:
            best, bs = m, s
    return best.predict(b), best.predict_proba(b)[:, 1]


def analyse(paths, pair=("R", "U2")):
    rows = []
    for p in paths:
        d = np.load(p)
        zv, zt = d["z_valid"], d["z_test"]
        yv, yt = d["y_valid"], d["y_test"]
        if zv.shape[1] != 192:
            sys.exit(f"{p}: expected 192-d (readout=none), got {zv.shape[1]}")
        A, B = pair
        ia, ib = BLOCKS[A], BLOCKS[B]
        Av, At = _norm(zv[:, ia[0]:ia[1]]), _norm(zt[:, ia[0]:ia[1]])
        Bv, Bt = _norm(zv[:, ib[0]:ib[1]]), _norm(zt[:, ib[0]:ib[1]])
        # 1. each block alone, and the matched-width pair (32+32 = 64)
        pa, sa = _fit(Av, yv, At)
        pb, sb = _fit(Bv, yv, Bt)
        half = ia[1] - ia[0]
        pc, _ = _fit(np.c_[Av[:, :half // 2], Bv[:, :half // 2]], yv,
                     np.c_[At[:, :half // 2], Bt[:, :half // 2]])
        pf, _ = _fit(np.c_[Av, Bv], yv, np.c_[At, Bt])
        ca, cb = (pa == yt), (pb == yt)
        # 2. contingency + kappa
        n11 = int((ca & cb).sum()); n10 = int((ca & ~cb).sum())
        n01 = int((~ca & cb).sum()); n00 = int((~ca & ~cb).sum())
        n = len(yt)
        po = (n11 + n00) / n
        pe = ((n11 + n10) * (n11 + n01) + (n01 + n00) * (n10 + n00)) / n ** 2
        kappa = (po - pe) / (1 - pe) if pe < 1 else float("nan")
        mcnemar = (abs(n10 - n01) - 1) ** 2 / (n10 + n01) if (n10 + n01) else 0.0
        # 3. oracle over the two probes
        oracle = float((ca | cb).mean() * 100)
        # 4. can B predict where A fails?
        err = (~ca).astype(int)
        res_auc = float("nan")
        if 0 < err.sum() < len(err):
            # fit on TEST-side B against A's errors, cross-fit by halves to stay honest
            h = len(err) // 2
            try:
                _, s1 = _fit(Bt[:h], err[:h], Bt[h:])
                _, s2 = _fit(Bt[h:], err[h:], Bt[:h])
                res_auc = float(np.mean([roc_auc_score(err[h:], s1),
                                         roc_auc_score(err[:h], s2)]))
            except ValueError:
                pass
        # 5. non-linear on the concat
        pn, _ = _fit(np.c_[Av, Bv], yv, np.c_[At, Bt], nonlinear=True)
        # 6. linear cross-predictability A -> B
        r = Ridge(alpha=1.0).fit(Av, Bv)
        pred = r.predict(At)
        ss_res = float(((Bt - pred) ** 2).sum())
        ss_tot = float(((Bt - Bt.mean(0)) ** 2).sum())
        rows.append(dict(
            seed=str(p), a=float(ca.mean() * 100), b=float(cb.mean() * 100),
            pair32=float((pc == yt).mean() * 100), full=float((pf == yt).mean() * 100),
            oracle=oracle, kappa=float(kappa), mcnemar=float(mcnemar),
            res_auc=res_auc, nonlin=float((pn == yt).mean() * 100),
            cross_r2=1 - ss_res / ss_tot,
            n11=n11, n10=n10, n01=n01, n00=n00))
    return rows


def main():
    paths = sys.argv[1:]
    if not paths:
        sys.exit(__doc__)
    for pair in (("R", "U2"), ("R", "U1")):
        rows = analyse(paths, pair)
        A, B = pair
        m = lambda k: st.mean([r[k] for r in rows])
        s = lambda k: st.stdev([r[k] for r in rows]) if len(rows) > 1 else 0.0
        print(f"\n{'='*66}\n{A} vs {B}   ({len(rows)} seeds)\n{'='*66}")
        print(f"  1. {A} alone (64-d)                {m('a'):6.2f} +- {s('a'):.2f}")
        print(f"     {B} alone (64-d)                {m('b'):6.2f} +- {s('b'):.2f}")
        print(f"     [{A}32;{B}32] matched 64-d        {m('pair32'):6.2f} +- {s('pair32'):.2f}")
        print(f"     [{A};{B}] full 128-d             {m('full'):6.2f} +- {s('full'):.2f}")
        print(f"  2. Cohen kappa on correctness     {m('kappa'):6.3f}   "
              f"McNemar chi2 {m('mcnemar'):.2f}")
        print(f"     contingency  both-right {m('n11'):7.0f}  only-{A} {m('n10'):6.0f}  "
              f"only-{B} {m('n01'):6.0f}  both-wrong {m('n00'):6.0f}")
        print(f"  3. per-sample ORACLE of the two   {m('oracle'):6.2f}   "
              f"(gap over best single {m('oracle')-max(m('a'),m('b')):+.2f})")
        print(f"  4. can {B} predict {A}'s errors?     AUC {m('res_auc'):6.3f}   "
              f"(0.50 = {B} adds nothing)")
        print(f"  5. non-linear probe on [{A};{B}]     {m('nonlin'):6.2f}   "
              f"(vs linear {m('full'):.2f}, {m('nonlin')-m('full'):+.2f})")
        print(f"  6. linear cross-predictability    ridge {A}->{B} R2 = {m('cross_r2'):6.3f}")
    print("\nreading:  kappa high + oracle gap small + residual AUC ~0.50  -> REDUNDANT")
    print("          oracle gap large or non-linear >> linear             -> probe limitation")
    print("          residual AUC >> 0.50 with no linear gain             -> complementary but unusable")


if __name__ == "__main__":
    main()

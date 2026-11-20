#!/usr/bin/env python3
"""UR-FUNNY: reported valid-fit protocol vs standard train-fit linear evaluation.

Answers the reviewer's "the baseline performance on UR-FUNNY is notably low; FactorCL
reported over 60%" by re-evaluating EVERY method on the SAME checkpoints under the
standard protocol (probe fit on the 8074-row train split) and printing both columns
side by side.

The valid-fit column is read from the results already on disk -- the reported numbers,
not a re-run -- and the train-fit column from the isolated reprobe root this script is
pointed at. Nothing is retrained: probe_fit is an evaluation-time choice.

Usage:
    python3 pareto_ssl/ablations/urfunny_probefit_analyze.py <reprobe root> [--out DIR]

The reprobe root is what launch_urfunny_probefit.sh wrote:
    <root>/prism/<run>_seed*/readout_dim/probefit_train/fixedlam_*/probe_validation.json
    <root>/baselines/multibench/humor/approach2/<name>_matched_seed*/probefit_train/probe_matched.json
"""
import argparse
import csv
import glob
import json
import os
import statistics as st
import sys

SEEDS = (42, 43, 44, 45, 46)

# UR-FUNNY's canonical splits, read off the pickle. The whole point of the study.
N_TRAIN, N_VALID, N_TEST = 8074, 1034, 1058

# ---------------------------------------------------------------------------
# FACTORCL'S OWN PROTOCOL, read off their official code, not inferred:
#   github.com/pliang279/FactorCL  Multibench/multibench_example.ipynb, "Humor" cell
#
#     clf = LogisticRegression(max_iter=200).fit(train_embeds, train_labels)
#     score = clf.score(test_embeds, test_labels)
#
# so, item by item:
#   fit split   TRAIN (8074 rows)          <- the decisive difference from our reported
#                                             protocol, which fits on valid (1034)
#   C           sklearn default C = 1.0, NEVER tuned
#   scaler      none; raw concatenated embeddings
#   metric      clf.score = plain top-1 (not balanced)
#   valid split BUILT AND NEVER USED -- `eval_valid_loader` is constructed and then
#               not referenced in the downstream cell. No model selection at all.
#   seeds       ONE run. Their Table 2 carries no error bars.
#   features    concat of both modalities' 5-head embeddings = 400-d on UR-FUNNY
#
# Everything upstream of the probe matches ours already (appendix D.2 + the notebook):
# vision 371 / text 300, Transformer 5 heads x 5 layers -> 40-d, 100 epochs, Adam 1e-4,
# and the same 8074/1034/1058 MultiBench splits. Only the probe protocol differed.
#
# Our probe_fit=train matches their FITTING SPLIT, which is the difference that moves
# the numbers. The two leftovers make our protocol stricter, not kinder: we tune C on a
# held-out split instead of fixing C=1, we standardise coordinates, we select lambda on
# validation (they select nothing -- they have one representation and need no
# selection), and we average 5 seeds instead of reporting one run.
FACTORCL_PAPER = {
    # Table 2, UR-FUNNY column. SSL is the row comparable to us.
    "FACTORCL-SSL": (60.50, "self-supervised -- the comparable row"),
    "FACTORCL-SUP": (63.52, "SUPERVISED: uses labels during representation learning"),
    "Cross+Self+Fact": (59.91, "self-supervised"),
    "OurCL-SSL": (58.79, "self-supervised"),
    "Cross+Self": (56.52, "self-supervised"),
    "SupCon": (50.98, "supervised"),
    "SimCLR": (50.09, "self-supervised -- at UR-FUNNY's 50.66% majority rate"),
}

# What the paper's UR-FUNNY table reports, and where each valid-fit number lives.
# `probe_glob` is relative to the repo root (the local jeanzay_backup mirror).
PAPER = {
    "PRISM (ours)": dict(
        width=64, published=58.19, published_sd=1.57,
        valid_glob="pareto_ssl/multibench/results/reprobe_2026-10-04_lc025_m5/humor_seed{s}_fixedlam.json",
        valid_key="test_top1_acc"),
    "FactorCL": dict(
        width=70, published=56.86, published_sd=0.81,
        valid_glob="jeanzay_backup/Output/probe/multibench/humor/approach2/"
                   "factorcl_filmnone_pd7_official_base_matched_seed{s}/probe_matched.json",
        valid_key="test_top1_acc"),
    "GMC": dict(
        width=64, published=55.18, published_sd=0.51,
        valid_glob="jeanzay_backup/Output/probe/multibench/humor/approach2/"
                   "gmc_filmnone_fo64_base_matched_seed{s}/probe_matched.json",
        valid_key="test_top1_acc"),
    "CoMM": dict(
        width=64, published=54.56, published_sd=1.62,
        valid_glob="jeanzay_backup/Output/probe/multibench/humor/approach2/"
                   "comm_filmnone_fo64_base_matched_seed{s}/probe_matched.json",
        valid_key="test_top1_acc"),
    "CLIP": dict(
        width=64, published=54.63, published_sd=0.94,
        valid_glob="jeanzay_backup/Output/probe/multibench/humor/approach2/"
                   "clip_filmnone_pd32_base_matched_seed{s}/probe_matched.json",
        valid_key="test_top1_acc"),
    # Omitted from the paper's table; included here because the reviewer also calls the
    # number of comparison methods limited, and because it is a published baseline that
    # already BEATS us under the valid-fit protocol. Including it is not a free win.
    "Cross+Self": dict(
        width=64, published=59.98, published_sd=1.90,
        valid_glob="jeanzay_backup/Output/probe/multibench/humor/approach2/"
                   "cross_self_filmnone_pd32_base_matched_seed{s}/probe_matched.json",
        valid_key="test_top1_acc"),
}

# Where each method's TRAIN-fit result lands under the reprobe root.
TRAIN_SUB = {
    "PRISM (ours)": ("prism/simclr_single_per_batch_filmsimplex_enc_decomp_R_loralinear"
                     "_lc025_m5_base_seed{s}/readout_dim/probefit_train/fixedlam_*/"
                     "probe_validation.json"),
    "FactorCL":   "baselines/multibench/humor/approach2/factorcl_filmnone_pd7_official_base_matched_seed{s}/probefit_train/probe_*.json",
    "GMC":        "baselines/multibench/humor/approach2/gmc_filmnone_fo64_base_matched_seed{s}/probefit_train/probe_*.json",
    "CoMM":       "baselines/multibench/humor/approach2/comm_filmnone_fo64_base_matched_seed{s}/probefit_train/probe_*.json",
    "CLIP":       "baselines/multibench/humor/approach2/clip_filmnone_pd32_base_matched_seed{s}/probefit_train/probe_*.json",
    "Cross+Self": "baselines/multibench/humor/approach2/cross_self_filmnone_pd32_base_matched_seed{s}/probefit_train/probe_*.json",
}

ORDER = ["PRISM (ours)", "Cross+Self", "FactorCL", "GMC", "CoMM", "CLIP"]


def _pct(v):
    """Scores are stored as percentages in some files and fractions in others."""
    return None if v is None else (v * 100.0 if v <= 1.0 else v)


def _read(path, key):
    with open(path) as f:
        d = json.load(f)
    return _pct(d.get(key)), d


def collect(root, repo):
    rows = {}
    for name in ORDER:
        spec = PAPER[name]
        valid, train, lams, pf = {}, {}, {}, set()
        for s in SEEDS:
            vp = os.path.join(repo, spec["valid_glob"].format(s=s))
            if os.path.exists(vp):
                v, _ = _read(vp, spec["valid_key"])
                if v is not None:
                    valid[s] = v
            hits = sorted(glob.glob(os.path.join(root, TRAIN_SUB[name].format(s=s))))
            if len(hits) > 1 and name == "PRISM (ours)":
                sys.exit(f"ABORT: {name} seed {s} has {len(hits)} fixedlam dirs; "
                         f"the consensus lambda is ambiguous:\n  " + "\n  ".join(hits))
            if hits:
                t, d = _read(hits[0], "test_top1_acc")
                if t is not None:
                    train[s] = t
                pf.add((d.get("acc2") or {}).get("probe_fit") or d.get("probe_fit"))
                if d.get("best_lambda"):
                    lams[s] = tuple(d["best_lambda"])
        rows[name] = dict(valid=valid, train=train, lams=lams, probe_fit=pf, **spec)
    return rows


def _ms(d):
    v = [d[s] for s in sorted(d)]
    if not v:
        return None, None, 0
    return st.mean(v), (st.pstdev(v) if len(v) > 1 else 0.0), len(v)


def _paired_t(a, b):
    """Paired t-test over the seeds both arms have. Returns (diff, p, n_pos, n)."""
    ks = sorted(set(a) & set(b))
    if len(ks) < 2:
        return None, None, None, len(ks)
    d = [a[k] - b[k] for k in ks]
    m, sd = st.mean(d), st.pstdev(d)
    n = len(d)
    if sd == 0:
        return m, 0.0 if m else 1.0, sum(x > 0 for x in d), n
    t = m / (sd / (n - 1) ** 0.5)
    try:
        from scipy import stats
        p = float(2 * (1 - stats.t.cdf(abs(t), n - 1)))
    except Exception:
        p = None
    return m, p, sum(x > 0 for x in d), n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("root", help="the reprobe root launch_urfunny_probefit.sh wrote")
    ap.add_argument("--repo", default=".", help="repo root holding the valid-fit results")
    ap.add_argument("--out", default=None, help="where to write the deliverables "
                                                "(default: <root>)")
    ap.add_argument("--force", action="store_true",
                    help="write the report even if a sanity check fails")
    a = ap.parse_args()
    out = a.out or a.root
    os.makedirs(out, exist_ok=True)
    rows = collect(a.root, a.repo)

    print("=" * 78)
    print("UR-FUNNY -- probe-fit protocol: reported valid-fit vs standard train-fit")
    print("=" * 78)
    print(f"splits: train {N_TRAIN}  valid {N_VALID}  test {N_TEST}   "
          f"({N_TRAIN / N_VALID:.1f}x more rows to fit on)")
    print()

    # ---- sanity checks ----------------------------------------------------
    fails = []
    for n, r in rows.items():
        if r["train"] and r["probe_fit"] - {"train"}:
            fails.append(f"{n}: train column is not all probe_fit=train: {r['probe_fit']}")
        if r["valid"]:
            m, sd, k = _ms(r["valid"])
            tol = max(2.0 * max(sd, r["published_sd"]), 0.5)
            if abs(m - r["published"]) > tol:
                fails.append(f"{n}: valid-fit re-read {m:.2f} vs published "
                             f"{r['published']:.2f}, gap exceeds 2x the seed spread")
    pl = rows["PRISM (ours)"]["lams"]
    if pl and len(set(pl.values())) > 1:
        fails.append(f"PRISM: more than one consensus lambda across seeds: {set(pl.values())}")
    missing = [f"{n} train {sorted(set(SEEDS) - set(r['train']))}"
               for n, r in rows.items() if len(r["train"]) != len(SEEDS)]
    if missing:
        fails.append("incomplete train-fit seeds: " + "; ".join(missing))

    if fails:
        print("SANITY CHECKS FAILED:")
        for f in fails:
            print("  x " + f)
        print()
        if not a.force:
            print("Nothing written. Fix these or pass --force.")
            return 1
    else:
        print("All sanity checks passed.")
        print()

    # ---- the table --------------------------------------------------------
    hdr = f"{'method':13s} {'width':>5s}  {'valid-fit (reported)':>21s}  {'train-fit (standard)':>21s}  {'delta':>7s}"
    print(hdr)
    print("-" * len(hdr))
    table = []
    for n in ORDER:
        r = rows[n]
        vm, vs, vn = _ms(r["valid"])
        tm, ts, tn = _ms(r["train"])
        dl = (tm - vm) if (tm is not None and vm is not None) else None
        vtxt = f"{vm:6.2f} +- {vs:4.2f} (n{vn})" if vm is not None else f"{'--':>21s}"
        ttxt = f"{tm:6.2f} +- {ts:4.2f} (n{tn})" if tm is not None else f"{'--':>21s}"
        print(f"{n:13s} {r['width']:5d}  {vtxt:>21s}  {ttxt:>21s}  "
              f"{(f'{dl:+7.2f}' if dl is not None else '     --')}")
        table.append(dict(method=n, width=r["width"],
                          valid_fit_mean=None if vm is None else round(vm, 2),
                          valid_fit_sd=None if vs is None else round(vs, 2),
                          valid_fit_n=vn,
                          train_fit_mean=None if tm is None else round(tm, 2),
                          train_fit_sd=None if ts is None else round(ts, 2),
                          train_fit_n=tn,
                          delta=None if dl is None else round(dl, 2),
                          published=r["published"], published_sd=r["published_sd"]))
    print()
    if pl:
        print(f"PRISM consensus lambda* under train-fit: {sorted(set(pl.values()))}"
              f"   (reported under valid-fit: (0.00, 0.50, 0.50))")
        print()

    # ---- FactorCL's own published column, for positioning -----------------
    print("FactorCL's published UR-FUNNY numbers (their Table 2), for reference.")
    print("  Their protocol, from their official notebook: LogisticRegression(max_iter=200)")
    print("  fit on TRAIN, scored on test. C=1 untuned, no scaler, valid split unused,")
    print("  ONE run, no error bars. Upstream (features, encoders, epochs, splits) = ours.")
    for k, (v, note) in FACTORCL_PAPER.items():
        print(f"    {k:17s} {v:5.2f}   {note}")
    print()

    # ---- does FactorCL clear 60 under the standard protocol? --------------
    f = rows["FactorCL"]
    fm, fs, fn = _ms(f["train"])
    if fm is not None:
        verdict = ("CLEARS" if fm >= 60.0 else
                   "within one seed-sd of" if fm + fs >= 60.0 else "stays below")
        print(f"Reviewer's claim: FactorCL > 60% on UR-FUNNY.")
        print(f"  their FACTORCL-SSL (comparable)  : {FACTORCL_PAPER['FACTORCL-SSL'][0]:.2f}   (1 run)")
        print(f"  their FACTORCL-SUP (uses labels) : {FACTORCL_PAPER['FACTORCL-SUP'][0]:.2f}   (1 run, NOT an SSL number)")
        print(f"  our FactorCL, standard protocol  : {fm:.2f} +- {fs:.2f}  -> {verdict} 60.0")
        print(f"  our FactorCL, reported protocol  : {f['published']:.2f} +- {f['published_sd']:.2f}")
        pm, ps, _ = _ms(rows["PRISM (ours)"]["train"])
        if pm is not None:
            print(f"  OUR method, standard protocol    : {pm:.2f} +- {ps:.2f}")
        print()

    # ---- PRISM vs each baseline, under the standard protocol --------------
    print("PRISM vs each baseline, TRAIN-fit, paired by seed")
    print(f"  {'vs':13s} {'diff':>7s} {'p':>8s} {'wins':>6s}")
    diffs = []
    prism = rows["PRISM (ours)"]["train"]
    for n in ORDER[1:]:
        d, p, npos, nn = _paired_t(prism, rows[n]["train"])
        if d is None:
            print(f"  {n:13s}   (too few shared seeds)")
            continue
        print(f"  {n:13s} {d:+7.2f} {('%8.4f' % p) if p is not None else '      --':>8s} "
              f"{npos}/{nn:<4d}")
        diffs.append(dict(contrast=f"PRISM - {n}", protocol="train", diff=round(d, 2),
                          p=None if p is None else round(p, 4), seeds_positive=npos, n=nn))
    print()

    # ---- deliverables -----------------------------------------------------
    def _csv(fn, recs):
        if not recs:
            return
        with open(os.path.join(out, fn), "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(recs[0].keys()))
            w.writeheader()
            w.writerows(recs)
        print(f"  wrote {os.path.join(out, fn)}")

    per_seed = [dict(method=n, seed=s, protocol=pr, score=round(v, 2))
                for n in ORDER for pr, dd in (("valid", rows[n]["valid"]),
                                              ("train", rows[n]["train"]))
                for s, v in sorted(dd.items())]
    _csv("urfunny_probefit_table.csv", table)
    _csv("urfunny_probefit_per_seed.csv", per_seed)
    _csv("urfunny_probefit_contrasts.csv", diffs)

    with open(os.path.join(out, "urfunny_probefit_report.md"), "w") as fh:
        fh.write("# UR-FUNNY: probe-fit protocol\n\n")
        fh.write(f"Splits: train {N_TRAIN}, valid {N_VALID}, test {N_TEST}. The reported\n"
                 f"protocol fits the linear probe on **valid** ({N_VALID} rows) and, for\n"
                 f"PRISM, selects lambda on a 20% slice of it (~{int(N_VALID*0.2)} rows).\n"
                 f"The standard linear-evaluation protocol fits on **train**\n"
                 f"({N_TRAIN} rows, {N_TRAIN/N_VALID:.1f}x more) and selects on the full\n"
                 f"valid split. Same checkpoints in both columns; nothing retrained.\n\n")
        fh.write("| method | width | valid-fit (reported) | train-fit (standard) | delta |\n")
        fh.write("|---|---:|---:|---:|---:|\n")
        for r in table:
            v = ("%.2f ± %.2f" % (r["valid_fit_mean"], r["valid_fit_sd"])) if r["valid_fit_mean"] is not None else "—"
            t = ("%.2f ± %.2f" % (r["train_fit_mean"], r["train_fit_sd"])) if r["train_fit_mean"] is not None else "—"
            d = ("%+.2f" % r["delta"]) if r["delta"] is not None else "—"
            fh.write(f"| {r['method']} | {r['width']} | {v} | {t} | {d} |\n")
        fh.write("\n## FactorCL's own protocol\n\n")
        fh.write("Read off their official code (`github.com/pliang279/FactorCL`,\n"
                 "`Multibench/multibench_example.ipynb`, the Humor cell), not inferred:\n\n")
        fh.write("```python\n"
                 "clf = LogisticRegression(max_iter=200).fit(train_embeds, train_labels)\n"
                 "score = clf.score(test_embeds, test_labels)\n"
                 "```\n\n")
        fh.write("| | FactorCL | ours (reported) | ours (`probe_fit=train`) |\n")
        fh.write("|---|---|---|---|\n")
        fh.write(f"| probe fit on | train ({N_TRAIN}) | **valid ({N_VALID})** | train ({N_TRAIN}) |\n")
        fh.write("| logistic C | 1.0, untuned | tuned on held-out | tuned on valid |\n")
        fh.write("| feature scaling | none | per-coordinate sd | per-coordinate sd |\n")
        fh.write("| metric | plain top-1 | plain top-1 | plain top-1 |\n")
        fh.write("| valid split | built, never used | fit + select | select C and lambda |\n")
        fh.write("| runs | 1, no error bar | 5 seeds | 5 seeds |\n")
        fh.write("| feature width | 400 (2 x 5 heads x 40) | 64 | 64 |\n\n")
        fh.write("Everything upstream matches already (their appendix D.2 and notebook):\n"
                 "vision 371 / text 300, Transformer 5 heads x 5 layers to 40-d, 100 epochs,\n"
                 f"Adam 1e-4, splits {N_TRAIN}/{N_VALID}/{N_TEST}. Only the probe protocol differed.\n\n")
        fh.write("Their published UR-FUNNY column (Table 2), single run:\n\n")
        fh.write("| model | UR-FUNNY | note |\n|---|---:|---|\n")
        for k, (v, note) in FACTORCL_PAPER.items():
            fh.write(f"| {k} | {v:.2f} | {note} |\n")
        fh.write("\nThe reviewer's \"over 60%\" is FACTORCL-SSL 60.50 or FACTORCL-SUP 63.52.\n"
                 "Only 60.50 is comparable: FACTORCL-SUP uses labels during representation\n"
                 "learning. Note also their SimCLR scores 50.09, at UR-FUNNY's 50.66%\n"
                 "majority rate, while our weakest baseline clears 54 even under the\n"
                 "handicapped protocol -- the reimplementations are not weak, the probe\n"
                 "protocol differed.\n")
        fh.write("\n<!-- INTERPRETATION, to write once the numbers are in:\n"
                 "  * Does FactorCL reach the >60 the reviewer cites? If yes, the gap was\n"
                 "    the protocol and we say so plainly, report both columns, and state\n"
                 "    which one the paper will use.\n"
                 "  * Does the RANKING change? GMC gained the most in the partial\n"
                 "    train-fit data already on disk (+5.1). If PRISM gains less, say so;\n"
                 "    do not pick the protocol by which answer it gives.\n"
                 "  * Whichever protocol the paper reports, it must be the SAME for every\n"
                 "    method on the dataset, and stated in the text.\n"
                 "-->\n")
    print(f"  wrote {os.path.join(out, 'urfunny_probefit_report.md')}")
    return 0


if __name__ == "__main__":
    sys.exit(main())

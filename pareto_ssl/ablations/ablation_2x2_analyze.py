#!/usr/bin/env python3
"""The 2x2 encoder-vs-read-out ablation: tables, paired contrasts, report.

                              read-out OFF (dim_uniform)   read-out ON (dim)
   encoder OFF (loss_only)    none                         readout_only
   encoder ON  (reported run) encoder_only                 full

Reads the tree written by ablations/jeanzay/ablation_2x2_probe.sh:

    <root>/<dataset>/<cell>/<run_seedNN>/readout_<ro>/[probefit_train/]
        probe_validation.json                  <- the 15-preference VALIDATION sweep
        fixedlam_<a>_<b>_<c>/probe_validation.json   <- test, read ONCE at consensus

SELECTION. The reported number of every preference-dependent cell is the test score
at the CONSENSUS lambda, which consensus_pick.py chose from validation curves only.
Each seed's own validation argmax is also recorded, but never reported: five seeds
at five different operating points is an optimistically biased statistic. `none` has
no preference to choose -- its 15 curve entries must be identical, and that identity
is asserted rather than assumed.

METRICS are the paper's own, per dataset, and are not re-derived here:
    MOSEI     acc2["non_neutral"]   (binary sentiment, neutral clips dropped)
    UR-FUNNY  test_top1_acc
    AV-MNIST  test_top1_acc, probe fit on TRAIN (standard linear evaluation)

    python3 pareto_ssl/ablations/ablation_2x2_analyze.py <root> [--out <dir>]
"""
import argparse
import glob
import json
import os
import statistics as st
import sys

# Six cells: the 2x2, with the read-out-OFF column done TWO ways.
#   SPLIT  dim_uniform, 64-d  [22,21,21]  -- capacity-matched to `dim`
#   CONCAT none,       192-d  [64,64,64]  -- upper-capacity control
#   FIXEDPCA  fixed_pca,  64-d  -- joint PCA of the WHOLE 192-d [R;U1;U2], one
#             lambda-free basis fitted on the probe-fit split. This is the
#             REVIEWER's fixed read-out: all three blocks are available before
#             compression, the output is exactly 64-d, and lambda never reaches
#             it. It replaces dim_uniform as the primary fixed control because
#             dim_uniform keeps LEADING coordinates, and training never ordered
#             them (`dim` scores the same as `dim_rand`), so the old fixed arm
#             was handicapped by an arbitrary truncation.
#   FIXEDRAND fixed_rand, 64-d  -- seeded Gaussian 192->64, same role, checks the
#             PCA basis is not itself doing the work.
# g is LABEL-FREE by design: a 192->64 map fitted on labels followed by a linear
# probe is a rank-64-constrained linear probe on 192 dims, and for a scalar label
# that is no constraint -- the cell would secretly be the 192-d cell.
CELLS = ("none_fixedpca", "encoder_only_fixedpca",
         "none_fixedrand", "encoder_only_fixedrand",
         "none_split", "none_concat", "readout_only",
         "encoder_only_split", "encoder_only_concat", "full")
# (encoder conditioning, adaptive read-out) -- the 2x2 coordinates of each cell.
FACTORS = {"none_split": (0, 0), "none_concat": (0, 0), "readout_only": (0, 1),
           "encoder_only_split": (1, 0), "encoder_only_concat": (1, 0),
           "none_fixedpca": (0, 0), "encoder_only_fixedpca": (1, 0),
           "none_fixedrand": (0, 0), "encoder_only_fixedrand": (1, 0),
           "full": (1, 1)}
LABEL = {"none_split": "None (split)", "none_concat": "None (concat)",
         "readout_only": "Read-out-only",
         "encoder_only_split": "Encoder-only (split)",
         "encoder_only_concat": "Encoder-only (concat)",
         "none_fixedpca": "None (fixed PCA)",
         "encoder_only_fixedpca": "Encoder-only (fixed PCA)",
         "none_fixedrand": "None (fixed rand)",
         "encoder_only_fixedrand": "Encoder-only (fixed rand)",
         "full": "Full STEER"}
READOUT = {"none_split": "dim_uniform", "none_concat": "none",
           "readout_only": "dim", "encoder_only_split": "dim_uniform",
           "encoder_only_concat": "none",
           "none_fixedpca": "fixed_pca", "encoder_only_fixedpca": "fixed_pca",
           "none_fixedrand": "fixed_rand", "encoder_only_fixedrand": "fixed_rand",
           "full": "dim"}
# Total representation width per cell, for the fairness statement in the report.
WIDTH = {"none_split": 64, "none_concat": 192, "readout_only": 64,
         "encoder_only_split": 64, "encoder_only_concat": 192,
         "none_fixedpca": 64, "encoder_only_fixedpca": 64,
         "none_fixedrand": 64, "encoder_only_fixedrand": 64,
         "full": 64}
# The capacity-matched four-row table the reviewer gets. The fixed rows are the
# lambda-free joint-PCA compression, NOT the leading-coordinate split.
MAIN = ("none_fixedpca", "readout_only", "encoder_only_fixedpca", "full")
# Kept as a diagnostic: the same 2x2 read through the OLD leading-coordinate
# fixed control, to show whether the earlier null was a truncation artefact.
MAIN_OLDSPLIT = ("none_split", "readout_only", "encoder_only_split", "full")
FIXEDRAND = ("none_fixedrand", "encoder_only_fixedrand")
# The upper-capacity control, compared only WITHIN itself.
CONCAT = ("none_concat", "encoder_only_concat")
# The SAME 2x2, but with the fixed read-out being the untouched 192-d concat of all
# three heads rather than a 64-d compression of them.
#
# Why this is the version a sceptical reviewer should be shown. Every 64-d fixed
# control (PCA, random projection, leading-coordinate split) must THROW AWAY two
# thirds of the representation to match `dim`'s width, so a win for the adaptive
# read-out is confounded: it may be allocating well, or it may simply be the only
# arm that was not made to discard information. The concat arm discards NOTHING,
# fits nothing and never sees lambda, so if the adaptive 64-d read-out still cannot
# beat it, the allocation is not adding information -- it is at best recovering what
# the compression cost.
#
# It is NOT capacity-matched, and the asymmetry runs AGAINST the adaptive read-out
# (192-d vs 64-d). Read it as an upper bound on what allocation can be worth, and
# read MAIN for the matched comparison. The two together bracket the answer.
MAIN_CONCAT = ("none_concat", "readout_only", "encoder_only_concat", "full")

# dataset dir name -> (pretty name, probe_fit, metric extractor, published mean/sd)
def _non_neutral(d):
    return d["acc2"]["non_neutral"]

def _top1(d):
    return d["test_top1_acc"]

def _bacc(d):
    # balanced_acc lives INSIDE acc2, next to non_neutral -- not at the top
    # level of the probe json (probe.py writes it into the acc2 dict).
    return d["acc2"]["balanced_acc"]

# Which multitask LABEL is being analysed, and therefore which validation curve
# the consensus was taken from. Set by --task; None for single-label datasets.
_TASK = [None]

DATASETS = {
    "mosei":   ("CMU-MOSEI", "valid", _non_neutral, "acc2 non-neutral", (73.14, 0.94)),
    "humor":   ("UR-FUNNY",  "valid", _top1,        "test top-1",       (58.03, 1.06)),
    "avmnist": ("AV-MNIST",  "train", _top1,        "test top-1",       (69.70, 0.13)),
    # The 7-label build. sad/happy/disgust are 18-28% positive, so the metric is
    # BALANCED accuracy -- plain accuracy is beaten by a constant predictor and
    # would make every cell look identical. There is no published 2x2 row to check
    # against (the paper reports per-task lambda SELECTION on this build, not a
    # headline accuracy), hence `None` in place of the published mean/sd.
    "mosei_multitask": ("CMU-MOSEI multitask", "valid", _bacc,
                        "balanced accuracy", None),
}


def _CURVE_KEY():
    """The validation curve consensus_pick.py selected on, so the analyzer's
    `val_at_pick` column and the lambda-degeneracy check read the SAME numbers the
    pick was made from. Selecting on accuracy and auditing balanced accuracy (or
    the reverse) would silently describe a different experiment."""
    return "val_bacc_pct" if _TASK[0] else "val_acc_pct"


def _pf_sub(fit):
    return "" if fit == "valid" else "probefit_%s" % fit


def _seed_of(run_dir):
    base = os.path.basename(run_dir.rstrip("/"))
    for p in base.split("_"):
        if p.startswith("seed"):
            return int(p[4:])
    return None


def load_cell(root, ds, cell):
    """-> {seed: {val_curve, lambdas, val_at_pick, test, pick, paths...}}"""
    fit = DATASETS[ds][1]
    sub = _pf_sub(fit)
    out = {}
    pat = os.path.join(root, ds, cell, "*_base_seed*")
    for run in sorted(d for d in glob.glob(pat) if os.path.isdir(d)):
        seed = _seed_of(run)
        base = [run, "readout_%s" % READOUT[cell]] + ([sub] if sub else [])
        # probe.py applies _task_dir() INSIDE the per-task loop, i.e. after out_dir
        # has already been extended by readout / proto / fixedlam. So task_<t> is
        # the LAST component on both paths, not a sibling of fixedlam_*.
        tsub = ["task_%s" % _TASK[0]] if _TASK[0] else []
        sweep_p = os.path.join(*(base + tsub), "probe_validation.json")
        if not os.path.isfile(sweep_p):
            print("  [skip] no sweep at %s" % sweep_p, file=sys.stderr)
            continue
        sweep = json.load(open(sweep_p))
        fixed = sorted(glob.glob(os.path.join(*base, "fixedlam_*",
                                              *(tsub + ["probe_validation.json"]))))
        if len(fixed) > 1:
            sys.exit("MORE THAN ONE consensus lambda under %s:\n  %s\n"
                     "Two test reads at two operating points is exactly the thing "
                     "this protocol exists to prevent -- delete the stale one."
                     % (os.path.join(*base), "\n  ".join(fixed)))
        rec = {"run": run, "sweep_path": sweep_p,
               "lambdas": [tuple(x) for x in sweep["lambdas"]],
               "val_curve": sweep[_CURVE_KEY()],
               "own_best_lambda": tuple(sweep["best_lambda"]),
               "own_best_val": sweep["best_val_bacc" if _TASK[0]
                                     else "best_val_acc"]}
        if fixed:
            fx = json.load(open(fixed[0]))
            rec["pick"] = tuple(fx["best_lambda"])
            rec["test"] = DATASETS[ds][2](fx)
            rec["val_at_pick"] = dict(zip(rec["lambdas"],
                                          rec["val_curve"])).get(rec["pick"])
            rec["test_path"] = fixed[0]
        out[seed] = rec
    return out


def mean_sd(xs):
    xs = list(xs)
    if not xs:
        return float("nan"), float("nan")
    return st.mean(xs), (st.stdev(xs) if len(xs) > 1 else 0.0)


def fmt(m, s):
    return "n/a" if m != m else "%.2f ± %.2f" % (m, s)


def sanity(root, data):
    """Every check from the experiment spec, run BEFORE any number is interpreted."""
    ok, lines = True, []

    def say(good, msg):
        nonlocal ok
        ok = ok and good
        lines.append("%s %s" % ("PASS" if good else "FAIL", msg))

    for ds, cells in data.items():
        present = [c for c in CELLS if cells.get(c)]
        if not present:
            continue
        pretty = DATASETS[ds][0]

        # 1 & 2: cells in the same ROW share one encoder checkpoint, per seed.
        for a, b, what in (("none_split", "readout_only", "encoder-blind"),
                           ("none_concat", "readout_only", "encoder-blind"),
                           ("encoder_only_split", "full", "encoder-conditioned"),
                           ("encoder_only_concat", "full", "encoder-conditioned")):
            if not (cells.get(a) and cells.get(b)):
                continue
            shared = sorted(set(cells[a]) & set(cells[b]))
            same = all(os.path.basename(cells[a][s]["run"])
                       == os.path.basename(cells[b][s]["run"]) for s in shared)
            say(same, "%s: %s and %s use the same %s checkpoint "
                      "(%d seeds)" % (pretty, LABEL[a], LABEL[b], what, len(shared)))

        # 3 & 4: the read-out factor is the same implementation within a COLUMN.
        for a, b in (("none_split", "encoder_only_split"),
                     ("none_concat", "encoder_only_concat"),
                     ("readout_only", "full")):
            if cells.get(a) and cells.get(b):
                say(READOUT[a] == READOUT[b],
                    "%s: %s and %s share read-out '%s'"
                    % (pretty, LABEL[a], LABEL[b], READOUT[a]))

        # 5: BOTH None cells must be degenerate -- a lambda-blind encoder behind a
        # lambda-blind read-out can only produce ONE representation. This is not an
        # assumption but a theorem (PROOF_loss_weighting_collapses.md): with a blind
        # encoder, any spread across lambda can only come from the read-out, and
        # neither dim_uniform nor none has one. A non-zero spread means something
        # still depends on lambda and the whole row is mislabelled.
        # Listing the cells one by one is how `fixed_pca`/`fixed_rand` escaped this
        # check when they were added on 2026-11-10 (they had to be verified by hand
        # afterwards). Derive the set from FACTORS instead, so every present cell
        # with encoder=0 AND readout=0 is checked and a new one is covered for free.
        for c in [x for x in present if FACTORS[x] == (0, 0)]:
            if not cells.get(c):
                continue
            spreads = [max(r["val_curve"]) - min(r["val_curve"])
                       for r in cells[c].values()]
            say(max(spreads) == 0.0,
                "%s: %s is lambda-degenerate — max spread over the 15 "
                "preferences = %.4f pp (must be exactly 0)"
                % (pretty, LABEL[c], max(spreads)))

        # 5b: the two fixed read-outs must differ in WIDTH only in the way claimed.
        for a, b in (("none_split", "none_concat"),
                     ("encoder_only_split", "encoder_only_concat")):
            if cells.get(a) and cells.get(b):
                say(WIDTH[a] * 3 == WIDTH[b],
                    "%s: %s is %d-d and %s is %d-d (3x), as the capacity control "
                    "requires" % (pretty, LABEL[a], WIDTH[a], LABEL[b], WIDTH[b]))

        # 6: one consensus lambda per cell, shared by every seed, and it is the
        # lambda the test read used.
        for c in present:
            picks = {r.get("pick") for r in cells[c].values() if "pick" in r}
            if not picks:
                lines.append("....  %s: %s has no test read yet" % (pretty, LABEL[c]))
                continue
            say(len(picks) == 1, "%s: %s read test at ONE lambda %s"
                % (pretty, LABEL[c], sorted(picks)))

        # 7: no cell's reported test came from its own validation argmax, which
        # would be the biased statistic. Equality is allowed (the consensus may
        # coincide with a seed's argmax); what is checked is that the number was
        # taken from the fixed-lambda read, not the sweep.
        for c in present:
            have = [s for s, r in cells[c].items() if "test" in r]
            say(len(have) == len(cells[c]),
                "%s: %s reports test from the fixed-lambda read for all %d seeds"
                % (pretty, LABEL[c], len(cells[c])))

        # 8: five seeds, the same five, everywhere.
        seedsets = {c: tuple(sorted(cells[c])) for c in present}
        say(len(set(seedsets.values())) == 1,
            "%s: all cells use the same seeds %s" % (pretty, seedsets[present[0]]))

    # 9: nothing was written into the checkpoint tree.
    say("/approach5/" not in os.path.abspath(root) or "reprobe" in os.path.abspath(root),
        "results root is outside the checkpoint tree (%s)" % root)
    return ok, lines


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("root", help="the pulled reprobe_<stamp>_ablation_2x2 directory")
    ap.add_argument("--out", default=None, help="where the CSVs/report go "
                                                "(default: <root>)")
    ap.add_argument("--force", action="store_true",
                    help="write the report even if a sanity check failed")
    ap.add_argument("--task", default=None,
                    help="multitask datasets only: which label to analyse "
                         "(mosei_multitask: sentiment|happy|sad|anger|disgust). "
                         "Switches the metric to BALANCED accuracy and reads the "
                         "task_<t>/ sub-directory. One invocation per task.")
    a = ap.parse_args()
    _TASK[0] = a.task
    out = a.out or a.root
    # Per-task outputs must not overwrite each other, nor the single-label run's.
    if a.task:
        out = os.path.join(out, "analysis_task_%s" % a.task)
    os.makedirs(out, exist_ok=True)

    data = {ds: {c: load_cell(a.root, ds, c) for c in CELLS}
            for ds in DATASETS if os.path.isdir(os.path.join(a.root, ds))}
    data = {ds: cells for ds, cells in data.items() if any(cells.values())}
    if not data:
        sys.exit("no 2x2 results under %s" % a.root)

    ok, checks = sanity(a.root, data)
    print("=" * 78 + "\nSANITY CHECKS\n" + "=" * 78)
    for l in checks:
        print("  " + l)
    if not ok and not a.force:
        sys.exit("\nA sanity check FAILED. The experimental design is not what the "
                 "table would claim; fix it before reporting. --force to override.")

    # ---------------------------------------------------- 1. per-seed summary
    rows = [("dataset", "seed", "encoder_conditioning", "adaptive_readout",
             "cell", "val_at_selected_lambda", "selected_lambda", "test",
             "own_val_argmax_lambda", "own_best_val")]
    for ds, cells in data.items():
        for c in CELLS:
            for s in sorted(cells.get(c, {})):
                r = cells[c][s]
                e, ro = FACTORS[c]
                rows.append((DATASETS[ds][0], s, e, ro, c,
                             r.get("val_at_pick", ""),
                             "|".join("%g" % x for x in r["pick"]) if "pick" in r else "",
                             r.get("test", ""),
                             "|".join("%g" % x for x in r["own_best_lambda"]),
                             r["own_best_val"]))
    _csv(os.path.join(out, "ablation_2x2_summary.csv"), rows)

    # ---------------------------------------------------- 2. the main table
    dss = [d for d in ("mosei", "humor", "avmnist", "mosei_multitask")
           if d in data]
    stats = {}
    for c in CELLS:
        for d in dss:
            xs = [r["test"] for r in data[d].get(c, {}).values() if "test" in r]
            m, sd = mean_sd(xs)
            stats[(d, c)] = (m, sd, xs)

    trows = [("table", "encoder_conditioning", "adaptive_readout", "variant",
              "width") + tuple(DATASETS[d][0] for d in dss)]
    for title, group, note in (
            ("MAIN TABLE (capacity-matched, every cell 64-d)", MAIN, "main"),
            ("CONCAT-FIXED 2x2 (fixed read-out = untouched 192-d concat of the "
             "heads;\nthe fixed arm discards NOTHING, so it is the strongest "
             "read-out control)", MAIN_CONCAT, "main_concat"),
            ("UPPER-CAPACITY CONTROL (fixed read-out = full 192-d concat)",
             CONCAT, "concat_control")):
        print("\n" + "=" * 78 + "\n%s\ntest metric at the consensus lambda, "
              "mean ± sd over seeds\n" % title + "=" * 78)
        print("  %-4s %-4s %-22s %-6s" % ("enc", "r/o", "variant", "width")
              + "".join("%18s" % DATASETS[d][0] for d in dss))
        for c in group:
            e, ro = FACTORS[c]
            cs = [fmt(*stats[(d, c)][:2]) for d in dss]
            print("  %-4s %-4s %-22s %-6s"
                  % ("Y" if e else "N", "Y" if ro else "N", LABEL[c], WIDTH[c])
                  + "".join("%18s" % x for x in cs))
            trows.append((note, e, ro, LABEL[c], WIDTH[c]) + tuple(cs))
        if note == "main_concat":
            print("\n  The fixed rows are 192-d and the adaptive rows 64-d, so this"
                  "\n  block is NOT capacity-matched -- the handicap is on the"
                  "\n  ADAPTIVE side. A fixed row that wins here cannot be"
                  "\n  explained away as 'the control was starved of information'.")
        if note == "concat_control":
            print("\n  Read within this block only: both rows are 192-d and differ"
                  "\n  ONLY in whether lambda reaches the encoder. Against 64-d Full"
                  "\n  they are a capacity reference, not an ablation.")
    _csv(os.path.join(out, "ablation_2x2_table.csv"), trows)

    # Consistency check, NOT a reproduction: the `full` cell is a RETRAINED arm
    # (--ablation full), not the paper's checkpoint, so it is not expected to match
    # to the last decimal. What would be alarming is a gap larger than the seed
    # spread -- that would mean the retrain is not the same experiment.
    print("\n  retrained Full STEER vs the published row (consistency, not "
          "reproduction):")
    for d in dss:
        m, sd, xs = stats[(d, "full")]
        if DATASETS[d][4] is None:
            print("    %-10s no published 2x2 row to check against "
                  "(retrained full = %s)" % (DATASETS[d][0], fmt(m, sd)))
            continue
        pm, ps = DATASETS[d][4]
        tol = max(2.0 * max(ps, sd if sd == sd else 0.0), 0.5)
        mark = ("" if m != m else
                ("  consistent" if abs(m - pm) <= tol else
                 "  <-- GAP EXCEEDS 2x THE SEED SPREAD, investigate before reporting"))
        print("    %-10s published %.2f ± %.2f   retrained %s%s"
              % (DATASETS[d][0], pm, ps, fmt(m, sd), mark))

    # ---------------------------------------------------- 3. paired contrasts
    # THE FOUR THE REVIEWER ASKED FOR, against the lambda-free joint-PCA fixed
    # read-out. These are the primary numbers; the dim_uniform versions of the
    # same four follow as a truncation diagnostic.
    CONTRASTS = (("readout_only", "none_fixedpca", "Read-out-only - None",
                  "gain from preference-dependent allocation on a fixed encoder"),
                 ("encoder_only_fixedpca", "none_fixedpca", "Encoder-only - None",
                  "gain from preference-conditioned LoRA with the read-out fixed"),
                 ("full", "readout_only", "Full - Read-out-only",
                  "does LoRA add anything beyond the adaptive read-out?"),
                 ("full", "encoder_only_fixedpca", "Full - Encoder-only",
                  "does adaptive allocation add anything beyond the conditioned encoder?"),
                 # Is the PCA basis itself doing the work? Same contrast, random basis.
                 ("encoder_only_fixedrand", "none_fixedrand",
                  "Enc-only - None [fixed rand]",
                  "encoder factor under a seeded random 192->64 projection"),
                 # TRUNCATION DIAGNOSTIC: the same four under the OLD fixed control,
                 # which keeps leading coordinates. A large discrepancy against the
                 # fixedpca rows means the earlier null WAS a truncation artefact.
                 ("readout_only", "none_split", "Read-out-only - None [old split]",
                  "diagnostic: adaptive vs the leading-coordinate fixed control"),
                 ("encoder_only_split", "none_split", "Encoder-only - None [old split]",
                  "diagnostic: encoder factor under leading-coordinate truncation"),
                 ("full", "encoder_only_split", "Full - Encoder-only [old split]",
                  "diagnostic: adaptive allocation over the old fixed control"),
                 ("none_fixedpca", "none_split", "None fixedpca - None split",
                  "what the lambda-free PCA recovers over leading-coordinate truncation"),
                 # THE CONCAT-FIXED 2x2: the same four questions asked against a fixed
                 # control that was denied nothing. If the adaptive read-out's gain
                 # over the 64-d fixed controls is really the cost of compression
                 # rather than the value of allocation, it vanishes in these two rows.
                 ("readout_only", "none_concat", "Read-out-only - None [concat fixed]",
                  "does adaptive allocation beat an UNCOMPRESSED lambda-free read-out?"),
                 ("full", "encoder_only_concat", "Full - Encoder-only [concat fixed]",
                  "same question with lambda also in the encoder on both sides"),
                 # Upper-capacity control: both arms 192-d, so this is the encoder
                 # factor at full width. A null here cannot be blamed on the fixed
                 # read-out discarding information.
                 ("encoder_only_concat", "none_concat",
                  "Enc-only - None [concat]",
                  "does encoder conditioning help when the read-out hides nothing?"),
                 # Pure capacity effect, no mechanism involved: what the 3x width
                 # buys on its own. Calibrates how big the mechanism effects are.
                 ("none_concat", "none_split", "None concat - None split",
                  "pure capacity: what 192-d buys over 64-d with no conditioning"))
    print("\n" + "=" * 78 + "\nPAIRED SEED-WISE CONTRASTS\n" + "=" * 78)
    crows = [("dataset", "contrast", "mean_diff", "sd_diff", "seeds_positive",
              "n_seeds", "question")]
    for d in dss:
        print("\n  %s" % DATASETS[d][0])
        print("    %-26s%10s%9s%11s" % ("contrast", "mean", "sd", "seeds >0"))
        for hi, lo, name, q in CONTRASTS:
            A, B = data[d].get(hi, {}), data[d].get(lo, {})
            shared = sorted(s for s in set(A) & set(B)
                            if "test" in A[s] and "test" in B[s])
            if not shared:
                continue
            diffs = [A[s]["test"] - B[s]["test"] for s in shared]
            m, sd = mean_sd(diffs)
            pos = sum(1 for x in diffs if x > 0)
            print("    %-26s%+10.2f%9.2f%8d/%d" % (name, m, sd, pos, len(diffs)))
            crows.append((DATASETS[d][0], name, "%.4f" % m, "%.4f" % sd,
                          pos, len(diffs), q))
        # interaction, diagnostic only.
        # Guard on the cells this block actually INDEXES (the split quadruple),
        # not on MAIN (the fixedpca one): a run that has the fixedpca cells but
        # not the split ones passed the MAIN guard and then died on KeyError,
        # which is what the mosei_multitask 4-cell run hit.
        _INTER = ("none_split", "readout_only", "encoder_only_split", "full")
        if all(data[d].get(c) for c in _INTER):
            shared = sorted(set.intersection(*[set(data[d][c]) for c in _INTER]))
            shared = [s for s in shared
                      if all("test" in data[d][c][s] for c in _INTER)]
            if shared:
                inter = [data[d]["full"][s]["test"]
                         - data[d]["encoder_only_split"][s]["test"]
                         - data[d]["readout_only"][s]["test"]
                         + data[d]["none_split"][s]["test"]
                         for s in shared]
                m, sd = mean_sd(inter)
                print("    %-26s%+10.2f%9.2f%8d/%d"
                      % ("interaction", m, sd, sum(1 for x in inter if x > 0),
                         len(inter)))
                crows.append((DATASETS[d][0],
                              "interaction (Full - Enc - R/O + None) [split]",
                              "%.4f" % m, "%.4f" % sd,
                              sum(1 for x in inter if x > 0), len(inter),
                              "diagnostic: non-additivity of the two mechanisms"))
    _csv(os.path.join(out, "ablation_2x2_paired_differences.csv"), crows)

    # ---------------------------------------------------- 4. validation curves
    vrows = [("dataset", "cell", "seed", "lambda_R", "lambda_U1", "lambda_U2",
              "val_acc_pct", "is_selected")]
    for ds, cells in data.items():
        for c in CELLS:
            for s in sorted(cells.get(c, {})):
                r = cells[c][s]
                for lam, v in zip(r["lambdas"], r["val_curve"]):
                    vrows.append((DATASETS[ds][0], c, s) + lam
                                 + (v, int(lam == r.get("pick"))))
    _csv(os.path.join(out, "ablation_2x2_validation_curves.csv"), vrows)

    _latex(out, dss, stats)
    _report(out, a.root, data, dss, stats, checks, CONTRASTS)
    print("\nwrote 4 CSVs, ablation_2x2_table.tex and ablation_2x2_report.md to %s"
          % out)


def _csv(path, rows):
    import csv
    with open(path, "w", newline="") as f:
        csv.writer(f).writerows(rows)
    print("  wrote %s (%d rows)" % (path, len(rows) - 1))


def _latex(out, dss, stats):
    cols = "".join("r" for _ in dss)
    L = [r"\begin{tabular}{ccl" + cols + "}", r"\toprule",
         r"Encoder & Adaptive & & " + " & ".join(DATASETS[d][0] for d in dss) + r" \\",
         r"cond.\ & R/U read-out & Variant & "
         + " & ".join(DATASETS[d][3] for d in dss) + r" \\", r"\midrule"]
    def _row(c, name=None):
        e, ro = FACTORS[c]
        cells = []
        for d in dss:
            m, sd, _ = stats.get((d, c), (float("nan"), float("nan"), []))
            cells.append("--" if m != m else r"$%.2f \pm %.2f$" % (m, sd))
        return (r"%s & %s & %s & %s \\"
                % (r"\xmark" if not e else r"\cmark",
                   r"\xmark" if not ro else r"\cmark",
                   name or LABEL[c], " & ".join(cells)))

    for c in MAIN:
        L.append(_row(c, "None" if c == "none_split" else
                         ("Encoder-only" if c == "encoder_only_split" else LABEL[c])))
    if any(stats.get((d, "none_concat"), (float("nan"),))[0] ==
           stats.get((d, "none_concat"), (float("nan"),))[0] for d in dss):
        L += [r"\midrule",
              r"\multicolumn{%d}{l}{\emph{Upper-capacity control: fixed read-out "
              r"= full concatenation, $3D$ instead of $D$}} \\" % (3 + len(dss))]
        for c in CONCAT:
            L.append(_row(c, "None" if c == "none_concat" else "Encoder-only"))
    L += [r"\bottomrule", r"\end{tabular}"]
    p = os.path.join(out, "ablation_2x2_table.tex")
    open(p, "w").write("\n".join(L) + "\n")
    print("  wrote %s" % p)


def _report(out, root, data, dss, stats, checks, CONTRASTS):
    def g(d, c):
        m, s, _ = stats.get((d, c), (float("nan"), float("nan"), []))
        return m, s

    L = ["# Separating the two mechanisms: preference-conditioned encoder vs."
         " preference-dependent R/U read-out", "",
         "Reviewer question: *\u201cThe preference vector controls both the encoder "
         "parameters through LoRA and the allocation of R/U features. How much does "
         "each mechanism contribute to the final performance gains?\u201d*", "",
         "## Design", "",
         "| | Preference-conditioned encoder | Preference-dependent read-out | "
         "encoder checkpoint | read-out |", "|---|---|---|---|---|"]
    for c in CELLS:
        e, ro = FACTORS[c]
        src = ("`--ablation loss_only`" if not e else "`--ablation full`")
        L.append("| %s | %s | %s | %s | `%s` (%d-d) |"
                 % (LABEL[c], "no" if not e else "**yes**",
                    "no" if not ro else "**yes**", src, READOUT[c], WIDTH[c]))
    L += ["",
          "Only two training conditions exist, because the read-out factor is an "
          "evaluation-time choice: the encoder-blind checkpoint "
          "(`--ablation loss_only`) and the encoder-conditioned one, which is the "
          "paper's own reported checkpoint. Each is probed twice, with the adaptive "
          "read-out and with the fixed equal-budget one.", "",
          "**The preference-weighted loss is active in all four cells.** The blind "
          "arm is `loss_only`, not `neither`: `benchmark_multibench.py:1036` makes "
          "both arms encoder-blind, but line 1038 sets `uniform_loss` only for "
          "`neither`/`lora_only`. Using `neither` would have switched the loss "
          "weighting off too and turned this 2x2 into a three-factor design. Every "
          "earlier ablation in this project used `neither`; this one does not.", "",
          "**The fixed read-out is run two ways, because they answer different "
          "objections.** *Split* (`dim_uniform`) is `dim`'s own largest-remainder "
          "allocation with the budget split equally: `[22, 21, 21]`, total 64, the "
          "same leading coordinates of each block \u2014 so every cell of the "
          "four-row table is 64-d and the mechanism is isolated from capacity. "
          "*Concat* (`none`) keeps the whole `[R;U1;U2]` at full width, 192-d. That "
          "is deliberately not capacity-matched: it is the upper-capacity control, "
          "and it answers *\u201cdid you cripple the fixed read-out?\u201d*. If a "
          "preference-conditioned encoder cannot beat a blind one even when the "
          "read-out discards nothing and has three times the dimensions, the null "
          "cannot be attributed to the fixed read-out throwing information away. "
          "The concat arms are compared **within their own pair** (both 192-d, "
          "differing only in encoder conditioning); against 64-d Full STEER they "
          "are a capacity reference, never an ablation.", "",
          "**Selection.** Each cell's reported number is the test score at the "
          "consensus lambda, chosen by `consensus_pick.py` from validation curves "
          "only and then read on test exactly once per seed. No lambda is selected "
          "on test anywhere in this pipeline.", "",
          "## Sanity checks", ""]
    L += ["- `%s`" % c for c in checks]
    L += ["", "## Main result", "",
          "| Encoder conditioning | Adaptive R/U read-out | "
          + " | ".join(DATASETS[d][0] for d in dss) + " |",
          "|---|---|" + "---:|" * len(dss)]
    for c in MAIN:
        e, ro = FACTORS[c]
        L.append("| %s | %s | " % ("\u2717" if not e else "\u2713",
                                   "\u2717" if not ro else "\u2713")
                 + " | ".join(fmt(*g(d, c)) for d in dss) + " |")
    L += ["", "Upper-capacity control, fixed read-out = full 192-d concatenation "
          "(read within this pair only):", "",
          "| Encoder conditioning | Adaptive R/U read-out | "
          + " | ".join(DATASETS[d][0] for d in dss) + " |",
          "|---|---|" + "---:|" * len(dss)]
    for c in CONCAT:
        e, ro = FACTORS[c]
        L.append("| %s | %s | " % ("\u2717" if not e else "\u2713",
                                   "\u2717" if not ro else "\u2713")
                 + " | ".join(fmt(*g(d, c)) for d in dss) + " |")
    L += ["", "Metric: " + ", ".join("%s = %s" % (DATASETS[d][0], DATASETS[d][3])
                                     for d in dss)
          + ". Mean ± sd over 5 seeds. The last row is Full STEER.", "",
          "All six cells are RETRAINED arms (`--ablation full` / "
          "`--ablation loss_only`), submitted through one launcher so that no cell "
          "comes from a different state of the code than the others. The paper's "
          "own checkpoints are neither read nor written by this ablation; the "
          "published row below is a consistency reference, not a cell.", "",
          # DATASETS[d][4] is None for a dataset with no published 2x2 row
          # (mosei_multitask): skip it instead of unpacking None.
          "Published Full STEER row, for reference: "
          + (", ".join("%s %.2f ± %.2f" % (DATASETS[d][0], *DATASETS[d][4])
                       for d in dss if DATASETS[d][4]) or "none published")
          + ".", "",
          "## Contribution analysis", "",
          "| Dataset | Contrast | Mean paired diff | sd | Seeds > 0 |",
          "|---|---|---:|---:|---:|"]
    for d in dss:
        for hi, lo, name, _ in CONTRASTS:
            A, B = data[d].get(hi, {}), data[d].get(lo, {})
            sh = sorted(s for s in set(A) & set(B)
                        if "test" in A[s] and "test" in B[s])
            if not sh:
                continue
            diffs = [A[s]["test"] - B[s]["test"] for s in sh]
            m, sd = mean_sd(diffs)
            L.append("| %s | %s | %+.2f | %.2f | %d/%d |"
                     % (DATASETS[d][0], name, m, sd,
                        sum(1 for x in diffs if x > 0), len(diffs)))
    L += ["", "Paired by seed within a column (the two cells of a contrast share "
          "one encoder checkpoint wherever the encoder factor is held fixed). These "
          "are differences in the metric's own units; they are deliberately not "
          "converted into percentages of a total, and the two mechanisms are not "
          "assumed to be additive \u2014 the interaction term in "
          "`ablation_2x2_paired_differences.csv` is reported precisely because it "
          "need not be zero.", "",
          "## Interpretation", "", "<!-- fill in from the numbers above: ",
          "  Case A  Encoder-only > None AND Full > Read-out-only "
          "-> encoder conditioning contributes independently",
          "  Case B  Read-out-only improves strongly, Encoder-only does not "
          "-> the gain is adaptive allocation. Say so plainly.",
          "  Case C  both improve, Full strongest -> complementary",
          "  Case D  neither alone helps but Full does -> interaction",
          "  Case E  Full is not better than a simpler control -> name the simpler "
          "mechanism that explains the result and do not dress it up.", "-->", "",
          "## Provenance", ""]
    for d in dss:
        L.append("**%s** (probe fit on `%s`)" % (DATASETS[d][0], DATASETS[d][1]))
        for c in CELLS:
            for s in sorted(data[d].get(c, {})):
                r = data[d][c][s]
                L.append("- `%s` %s seed %d: `%s`"
                         % (c, READOUT[c], s, r.get("test_path", r["sweep_path"])))
        L.append("")
    p = os.path.join(out, "ablation_2x2_report.md")
    open(p, "w").write("\n".join(L) + "\n")
    print("  wrote %s" % p)


if __name__ == "__main__":
    main()

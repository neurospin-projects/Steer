#!/usr/bin/env python3
"""THE reported configuration, and a gate that refuses to run against anything else.

WHY THIS FILE EXISTS
--------------------
On 2026-11-09 we found that every MOSEI ablation had silently been computed on the
WRONG checkpoints. Two complete families exist on disk, 4 arms x 5 seeds each:

    ..._lc025_abl<arm>_base_seed*       prefs_per_batch = 0   <- NOT the paper
    ..._lc025_abl<arm>_m5_base_seed*    prefs_per_batch = 5   <- the paper

and the glob `_abl<arm>_base_seed*` matches only the first, because `_m5` sits
between the arm name and `_base`. Nothing failed. The probes ran, the numbers
looked plausible, and four separate analyses were built on them.

`train_meta.json` CANNOT distinguish the two by its `num_preferences` field: it
reads 5 for base, _m3 and _m5 alike. Only `prefs_per_batch` and the directory tag
can, which is exactly why this gate checks `prefs_per_batch`.

HOW TO USE IT
-------------
Never hand-write a checkpoint glob again. Ask for one:

    from reported_config import runs_glob, assert_matches
    glob = runs_glob("mosei", arm="full")          # carries _m5 automatically
    assert_matches("mosei", some_run_dir)          # raises on any mismatch

From the shell, before submitting anything:

    python3 pareto_ssl/ablations/reported_config.py --check mosei <run dirs...>

It exits non-zero and names every offending field, so a launcher that calls it
with `set -e` cannot submit jobs against the wrong model.

Every value below was read out of the reported checkpoints' own train_meta.json,
not from notes.
"""
import argparse
import glob as _glob
import json
import os
import sys

# ---------------------------------------------------------------------------
# MOSEI: pinned from
#   .../approach5/ablation/simclr_single_per_batch_filmsimplex_enc_decomp_R
#        _loralinear_lc025_ablfull_m5_base_seed42/train_meta.json
# Trifeature: pinned from
#   pareto_ssl/results_ablation_mech/_parts/full_s42/
#        simclr_simplex_enc_decomp_R/train_meta.json
# ---------------------------------------------------------------------------
# Put ABSENT in a tuple of expected values to say "this checkpoint may predate the
# field being written". It is NOT the same as the value None: MOSEI's lora_alpha is
# genuinely None (unset => forward scale 1.0) and must be present and equal to None.
ABSENT = "<field-absent-is-ok>"

REPORTED = {
    "mosei": {
        "_desc": "CMU-MOSEI multitask, approach 5, the paper's _m5 arm",
        # Fields that MUST match the reported run, checked against train_meta.json.
        "must_match": {
            "prefs_per_batch": 5,        # <- the field the 2026-11-09 bug turned on
            "lora_rank": 4,
            "lora_alpha": None,          # unset => forward scale is exactly 1.0
            "lora_lr_mult": 10.0,
            "epochs": 200,
            "enc_dim": 40,
            "proj_dim": 64,
            "approach": 5,
            "film_mode": "simplex_enc_decomp_R",
            "lora_branches": 2,
            "preference_schedule": "annealed",
            "anneal_mode": "power",
            "dataset": "mosei_multitask",
        },
        # num_preferences is deliberately NOT checked: it reads 5 for base, _m3 and
        # _m5 alike, which is what made the wrong arm invisible.
        "ignore": ("num_preferences",),
        "seeds": [42, 43, 44, 45, 46],
        "arm_tag": "_m5",
        "lc_tag": "lc025",
        "readout": "dim",
        "root": "$SCRATCH/Output/multibench/mosei_multitask/approach5/ablation",
        "pattern": ("*filmsimplex_enc_decomp_R*loralinear_{lc_tag}"
                    "_abl{arm}{arm_tag}_base_seed*"),
    },
    # ----------------------------------------------------------------- 2x2
    # The three MultiBench datasets of the reviewer's encoder-vs-read-out ablation.
    # Each pins the arm the PAPER's MultiBench table reports, verified against the
    # checkpoints' own train_meta.json:
    #   MOSEI    lc025_m5, dataset `mosei` (single sentiment label), 200 epochs
    #   UR-FUNNY lc025_m5, dataset `humor`, 100 epochs
    #   AV-MNIST lc025_m5, dataset `avmnist`, 100 epochs, probe fit on TRAIN
    #
    # NOTE the dataset trap: the existing "mosei" entry above is `mosei_multitask`,
    # the 7-label build whose ablation arms already exist. The reported MultiBench
    # TABLE row is the single-label `mosei` build, a DIFFERENT dataset tag with its
    # own checkpoints -- so the 2x2 cannot borrow the multitask ablation arms, and
    # this entry exists to make that impossible to do by accident.
    #
    # `pattern` is the encoder-CONDITIONED checkpoint (the reported run itself);
    # `ablation_pattern` under `ablation_root` is the encoder-BLIND one, which must
    # be `loss_only` -- NOT `neither`. loss_only strips lambda from the encoder and
    # KEEPS the preference-weighted loss; `neither` also switches the loss weighting
    # off, which would make the comparison a three-factor design.
    "mosei_main": {
        "_desc": "CMU-MOSEI single-label (sentiment), the paper's MultiBench row",
        "must_match": {
            "prefs_per_batch": 5,
            "lora_rank": 4,
            "lora_alpha": None,
            "lora_lr_mult": 10.0,
            "epochs": 200,
            "enc_dim": 40,
            "proj_dim": 64,
            "approach": 5,
            "film_mode": "simplex_enc_decomp_R",
            "lora_branches": 2,
            "preference_schedule": "annealed",
            "anneal_mode": "power",
            "dataset": "mosei",
        },
        "ignore": ("num_preferences",),
        "seeds": [42, 43, 44, 45, 46],
        "arm_tag": "_m5",
        "lc_tag": "lc025",
        "readout": "dim",
        "probe_fit": "valid",
        "metric": "acc2 non-neutral",
        "root": "$SCRATCH/Output/multibench/mosei/approach5",
        "pattern": ("simclr_single_per_batch_filmsimplex_enc_decomp_R"
                    "_loralinear_{lc_tag}{arm_tag}_base_seed*"),
        "ablation_root": "$SCRATCH/Output/multibench/mosei/approach5/ablation",
        "ablation_pattern": ("simclr_single_per_batch_filmsimplex_enc_decomp_R"
                             "_loralinear_{lc_tag}_abl{arm}{arm_tag}_base_seed*"),
    },
    "urfunny": {
        "_desc": "UR-FUNNY (dataset tag `humor`), the paper's MultiBench row",
        "must_match": {
            "prefs_per_batch": 5,
            "lora_rank": 4,
            "lora_alpha": None,
            "lora_lr_mult": 10.0,
            "epochs": 100,
            "enc_dim": 40,
            "proj_dim": 64,
            "approach": 5,
            "film_mode": "simplex_enc_decomp_R",
            "lora_branches": 2,
            "preference_schedule": "annealed",
            "anneal_mode": "power",
            "dataset": "humor",
        },
        "ignore": ("num_preferences",),
        "seeds": [42, 43, 44, 45, 46],
        "arm_tag": "_m5",
        "lc_tag": "lc025",
        "readout": "dim",
        "probe_fit": "valid",
        "metric": "test top-1",
        "root": "$SCRATCH/Output/multibench/humor/approach5",
        "pattern": ("simclr_single_per_batch_filmsimplex_enc_decomp_R"
                    "_loralinear_{lc_tag}{arm_tag}_base_seed*"),
        "ablation_root": "$SCRATCH/Output/multibench/humor/approach5/ablation",
        "ablation_pattern": ("simclr_single_per_batch_filmsimplex_enc_decomp_R"
                             "_loralinear_{lc_tag}_abl{arm}{arm_tag}_base_seed*"),
    },
    "avmnist": {
        "_desc": "AV-MNIST, the paper's MultiBench row (probe fit on TRAIN)",
        "must_match": {
            "prefs_per_batch": 5,
            "lora_rank": 4,
            "lora_alpha": None,
            "lora_lr_mult": 10.0,
            "epochs": 100,
            "enc_dim": 40,
            "proj_dim": 64,
            "approach": 5,
            "film_mode": "simplex_enc_decomp_R",
            "lora_branches": 2,
            "preference_schedule": "annealed",
            "anneal_mode": "power",
            "dataset": "avmnist",
        },
        "ignore": ("num_preferences",),
        "seeds": [42, 43, 44, 45, 46],
        "arm_tag": "_m5",
        "lc_tag": "lc025",
        "readout": "dim",
        # NOT a free choice: AV-MNIST only reproduces its published 69.70 with the
        # standard linear-evaluation protocol (fit on the 55k train split, select on
        # the clean 5k holdout). See project-avmnist-split-fix.
        "probe_fit": "train",
        "metric": "test top-1",
        "root": "$SCRATCH/Output/multibench/avmnist/approach5",
        "pattern": ("simclr_single_per_batch_filmsimplex_enc_decomp_R"
                    "_loralinear_{lc_tag}{arm_tag}_base_seed*"),
        "ablation_root": "$SCRATCH/Output/multibench/avmnist/approach5/ablation",
        "ablation_pattern": ("simclr_single_per_batch_filmsimplex_enc_decomp_R"
                             "_loralinear_{lc_tag}_abl{arm}{arm_tag}_base_seed*"),
    },
    "trifeature": {
        "_desc": "Trifeature mechanism ablation, tri15_corr00",
        "must_match": {
            # run_trifeature_corr.slurm:86 -- "0 = every preference every step,
            # which is the REPORTED configuration (M=15 on the side-5 grid)".
            # benchmark.py:1352 reads `prefs_per_batch or len(simplex_prefs)`, so 0
            # means ALL 15. The reported corr00_*_lc05 runs predate this field being
            # written, hence None (absent) is accepted as the then-default 0 -- the
            # _m1/_m3/_m5 siblings beside them are what prove the un-suffixed arm is
            # M=15. The mechanism ablation used 5, i.e. the _m5 sibling, NOT the
            # reported arm.
            "prefs_per_batch": (0, ABSENT),
            "lora_rank": 4,
            "lora_alpha": 8.0,
            # These three postdate the reported runs, which therefore do not record
            # them. None is accepted ONLY because each code default equals the
            # reported value: --lora_alpha_enc defaults to --lora_alpha (=8, and
            # lora_alpha IS recorded and checked above), --lora_lr_mult defaults to
            # 10.0, --anneal_mode defaults to "power". Absent here means "the
            # default was used", not "unknown".
            "lora_alpha_enc": (8.0, ABSENT),
            "lora_lr_mult": (10.0, ABSENT),
            "epochs": 100,
            "proj_dim": 256,
            "latent_dim": 512,
            "lam_club": 0.5,
            "simplex_side": 5,
            "anneal_mode": ("power", ABSENT),
            "method": "simclr_simplex_enc_decomp_R",
        },
        "ignore": (),
        "seeds": [42, 43, 44, 45, 46],
        "arm_tag": "",
        "lc_tag": "",
        "readout": "dim",
        # The REPORTED Trifeature runs. The ablation arms do not live here -- only
        # the full method does -- so an ablation at the reported configuration has
        # to be trained; see ablations/jeanzay/run_ablation_reported.slurm.
        "root": "pareto_ssl/results_corr_sweep/_parts",
        "pattern": "corr00_simclr_simplex_enc_decomp_R_s*_lc05",
        "ablation_root": "pareto_ssl/results_ablation_mech_m15/_parts",
        "ablation_pattern": "{arm}_s*",
    },
}

ARMS = ("neither", "loss_only", "lora_only", "full")



def runs_glob(dataset, arm, root=None):
    """The ONE place a checkpoint glob is built. Carries the arm tag."""
    c = REPORTED[dataset]
    return os.path.join(root or c["root"],
                        c["pattern"].format(arm=arm, arm_tag=c["arm_tag"],
                                            lc_tag=c["lc_tag"]))


def _meta_path(run_dir):
    p = os.path.join(run_dir, "train_meta.json")
    if os.path.isfile(p):
        return p
    hits = sorted(_glob.glob(os.path.join(run_dir, "*", "train_meta.json")))
    return hits[0] if hits else None


def check(dataset, run_dir, allow=()):
    """-> list of human-readable mismatches; empty means the run is the reported one.

    `allow` names fields a DELIBERATE sweep is manipulating (e.g. lora_rank for the
    rank sweep). Everything not named must still match, so a sweep can only differ
    in the way it says it differs -- which is the point of a one-factor design, and
    is checked here rather than trusted.
    """
    c = REPORTED[dataset]
    mp = _meta_path(run_dir)
    if mp is None:
        return [f"no train_meta.json under {run_dir}"]
    meta = json.load(open(mp))
    bad = []
    for k, want in c["must_match"].items():
        if k in allow:
            continue
        # A tuple lists every acceptable value; None inside it means "this field may
        # be absent", which older checkpoints need because the field postdates them.
        wants = want if isinstance(want, tuple) else (want,)
        if k not in meta:
            if ABSENT in wants:
                continue
            bad.append(f"{k}: MISSING (reported {want!r})")
            continue
        got = meta[k]
        ok = False
        for w in wants:
            if w is ABSENT:
                continue
            if isinstance(w, float) and isinstance(got, (int, float)) \
                    and not isinstance(got, bool):
                ok = ok or abs(float(got) - w) < 1e-9
            else:
                ok = ok or got == w
        if not ok:
            bad.append(f"{k}: {got!r}  !=  reported {want!r}")
    return bad


def assert_matches(dataset, run_dir, allow=()):
    bad = check(dataset, run_dir, allow)
    if bad:
        raise SystemExit(f"NOT the reported {dataset} configuration: {run_dir}\n  "
                         + "\n  ".join(bad))


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", metavar="DATASET", choices=sorted(REPORTED))
    ap.add_argument("run_dirs", nargs="*")
    ap.add_argument("--show", metavar="DATASET", choices=sorted(REPORTED),
                    help="print the pinned config and the globs it builds")
    ap.add_argument("--allow", nargs="*", default=[], metavar="FIELD",
                    help="fields a deliberate sweep manipulates, e.g. "
                         "--allow lora_rank lora_alpha. Everything else must "
                         "still match the reported run.")
    args = ap.parse_args()

    if args.show:
        c = REPORTED[args.show]
        print(f"{args.show}: {c['_desc']}")
        print(f"  seeds   {c['seeds']}")
        print(f"  readout {c['readout']}")
        for k, v in c["must_match"].items():
            print(f"  {k:<22}{v!r}")
        print("  globs:")
        for a in ARMS:
            print(f"    {a:<11}{runs_glob(args.show, a)}")
        return

    if not args.check:
        ap.error("give --check DATASET <run dirs> or --show DATASET")
    dirs = []
    for d in args.run_dirs:
        dirs.extend(sorted(_glob.glob(d)) or [d])
    if not dirs:
        sys.exit("no run dirs given or matched -- refusing to pass vacuously")
    fails = 0
    for d in dirs:
        bad = check(args.check, d, tuple(args.allow))
        if bad:
            fails += 1
            print(f"FAIL {d}")
            for b in bad:
                print(f"       {b}")
        else:
            print(f"ok   {os.path.basename(d.rstrip('/'))}")
    if fails:
        sys.exit(f"\n{fails}/{len(dirs)} run(s) are NOT the reported "
                 f"{args.check} configuration -- refusing.")
    extra = ("  (allowing " + " ".join(args.allow) + ")") if args.allow else ""
    print("\nall %d run(s) match the reported %s configuration.%s"
          % (len(dirs), args.check, extra))


if __name__ == "__main__":
    main()

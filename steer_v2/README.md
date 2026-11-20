# STEER V2 — ICML research phase

Objective: **intrinsic preference-conditioned information steering, without adaptive
dimension allocation and without any preference-dependent post-processing.**

## Preservation guarantee

Nothing in this directory modifies existing code, checkpoints or results.

- All V1 code stays untouched in `pareto_ssl/`. Code here IMPORTS from it; it does
  not edit it. The frozen V1 tree is also on disk at `../Program-iclr-baseline/`
  (tag `baseline-steer-iclr`), so any V1 number can be re-derived at any time.
- ICLR checkpoints, logs, configs and outputs are inventoried in
  `icml_outputs/ICLR_ARTIFACTS_DO_NOT_TOUCH.md` and are never written to.
- ALL ICML outputs -- checkpoints, logs, configs, audits, analysis -- go under
  `icml_outputs/` (gitignored). `lib/paths.py:out_dir()` / `run_dir()` enforce it:
  any other destination raises.

If a V2 experiment needs different behaviour from a V1 file, the change is made by
a wrapper or a subclass in `steer_v2/lib/`, never by editing the V1 file. The one
exception requiring discussion is the probing path (`probe.py`, `benchmark.py:_probe`,
`run_model_pid_steer.py`, `consensus_pick.py`): editing those silently invalidates
every comparison against a published number, so they are treated as read-only.

## Layout

    PLAN.md                  the experimental plan (read this first)
    audit/                   Phase 0: protocol audit, no training
    exp1_baselines/          Phase 1: matched baseline comparison
    exp2_fixed_preference/   Phase 2: objective isolated from conditioning
    lib/                     shared wrappers over pareto_ssl

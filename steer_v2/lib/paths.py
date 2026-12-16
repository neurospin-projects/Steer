"""Output-path guard for the ICML (STEER V2) phase.

Every V2 script resolves its output directory through ``out_dir()``. Any path
that would land outside ``icml_outputs/`` raises, so no V2 run can write into an
ICLR checkpoint, log, config or re-probe tree. The banned roots are listed in
``icml_outputs/ICLR_ARTIFACTS_DO_NOT_TOUCH.md``.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path

import os

# V2 root = the directory holding steer_v2/ (locally .../Program; on Jean-Zay
# $SCRATCH/icml_v2). V1 root = where pareto_ssl/ and CoMM/data live, read-only
# (locally the same tree; on Jean-Zay $SCRATCH/pareto_ssl_multibench).
REPO = Path(__file__).resolve().parents[2]
V1_ROOT = Path(os.environ.get("STEER_V1_ROOT", REPO)).resolve()
ICML = Path(os.environ.get("STEER_V2_OUT", REPO / "icml_outputs")).resolve()

PHASES = {
    "exp01": ICML / "exp01_random_frozen",
    "exp02": ICML / "exp02_architecture_audit",
    "exp03": ICML / "exp03_texture_redesign",
    "exp04": ICML / "exp04_shape_visibility",
    "exp05": ICML / "exp05_m1_audit",
    "exp06": ICML / "exp06_m1_deformation",
    "exp07": ICML / "exp07_final_benchmark_ssl",
    "exp08": ICML / "exp08_steer_preference_diagnosis",
    "exp09": ICML / "exp09_training_capacity",
    "exp10": ICML / "exp10_conditional_training_diagnosis",
    "exp10a": ICML / "exp10a_annealing_gradients",
    "exp10c": ICML / "exp10c_lora_expressivity",
    "exp11": ICML / "exp11_adapter_placement",
    "exp12": ICML / "exp12_u1_objective_diagnosis",
    "exp13": ICML / "exp13_u1_hard_negatives",
    "exp14": ICML / "exp14_datascale",
    "exp15": ICML / "exp15_color_u1",
    "exp16": ICML / "exp16_motion_u1",
    "exp17": ICML / "exp17_resnet18_u1",
    "exp18": ICML / "exp18_u1_positives",
    "exp19": ICML / "exp19_u1_oracle_positives",
    "exp20": ICML / "exp20_club_strength",
    "exp21": ICML / "exp21_u1_positives_and_fresh_renderings",
    "exp22": ICML / "exp22_mined_positives",
    "exp23": ICML / "exp23_r_memorisation",
    "exp24": ICML / "exp24_cond_mined_positives",
    "exp25": ICML / "exp25_gradient_routing",
    "exp26": ICML / "exp26_unified_u1",
    "exp27": ICML / "exp27_exclusive_routing",
    "exp28": ICML / "exp28_steer_v2_reference",
    "exp29": ICML / "exp29_steer_v2_ablations",
    "exp30": ICML / "exp30_synthetic_comparison",
    "exp31": ICML / "exp31_real_world",
    "exp31a": ICML / "exp31a_quality_audit",
    "exp31b": ICML / "exp31b_gradient_interaction",
    "exp31c": ICML / "exp31c_backbone_lr",
    "exp32": ICML / "exp32_adapter_strength_and_interference",
    "datasets": ICML / "datasets",
    "phase0": ICML / "phase0_audit",
    "phase1": ICML / "phase1_baselines",
    "phase2": ICML / "phase2_fixed_preference",
    "checkpoints": ICML / "checkpoints",
    "logs": ICML / "logs",
    "configs": ICML / "configs",
    "analysis": ICML / "analysis",
}

# Anything an ICLR result, checkpoint, log or config can live under. Checked as a
# path prefix, so subdirectories are covered.
ICLR_ROOTS = (
    "pareto_ssl/results",
    "pareto_ssl/tri_ablation",
    "pareto_ssl/multibench/results",
    "pareto_ssl/mmimdb/results",
    "jeanzay_backup",
    "Output_local",
    "_snapshots",
    "runs",
    "runs_lupi_comm",
    "runs_lupi_m1_simclr",
    "runs_lupi_m2_simclr",
    "runs_lupi_m3_simclr",
    "results_lupi",
    "trifeature_lupi_corr50",
    "reprobe_",
    "steer_neuro",
    "data",
)


def _check_out_root():
    """The output root itself must never sit in an ICLR tree. When V1 lives in a
    separate tree (Jean-Zay), the output root must be entirely outside it."""
    if V1_ROOT != REPO:
        try:
            ICML.relative_to(V1_ROOT)
            raise RuntimeError(f"STEER_V2_OUT={ICML} is inside the V1/ICLR tree {V1_ROOT}")
        except ValueError:
            pass
    for base in (REPO, V1_ROOT):
        try:
            s = ICML.relative_to(base).as_posix()
        except ValueError:
            continue
        if any(s == r or s.startswith(r) for r in ICLR_ROOTS):
            raise RuntimeError(f"output root {ICML} is inside an ICLR artifact root")


_check_out_root()


def assert_writable(path) -> Path:
    """Return ``path`` resolved, or raise if it is not under ``icml_outputs/``."""
    p = Path(path)
    p = (p if p.is_absolute() else REPO / p).resolve()
    try:
        p.relative_to(ICML)
        inside = True
    except ValueError:
        inside = False
    if not inside:
        s = p.as_posix()
        for base in (REPO, V1_ROOT):
            try:
                s = p.relative_to(base).as_posix(); break
            except ValueError:
                pass
        hit = next((r for r in ICLR_ROOTS if s == r or s.startswith(r)), None)
        detail = f" ({hit!r} is an ICLR artifact root)" if hit else ""
        raise RuntimeError(
            f"refusing to write outside {ICML}: {s}{detail}\n"
            "All STEER V2 output must go under icml_outputs/ -- see "
            "icml_outputs/ICLR_ARTIFACTS_DO_NOT_TOUCH.md"
        )
    return p


def out_dir(phase: str, what: str, date: str | None = None, create: bool = True) -> Path:
    """``icml_outputs/<phase dir>/<date>_<what>/``, created and verified.

    ``phase`` is a key of :data:`PHASES`. ``date`` defaults to today as YYYYMMDD.
    """
    if phase not in PHASES:
        raise KeyError(f"unknown phase {phase!r}; expected one of {sorted(PHASES)}")
    date = date or _dt.date.today().strftime("%Y%m%d")
    p = assert_writable(PHASES[phase] / f"{date}_{what}")
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return p


def run_dir(kind: str, run_name: str, create: bool = True) -> Path:
    """``icml_outputs/{checkpoints,logs,configs}/<run_name>/`` for one training run."""
    if kind not in ("checkpoints", "logs", "configs"):
        raise KeyError(f"kind must be checkpoints|logs|configs, got {kind!r}")
    p = assert_writable(PHASES[kind] / run_name)
    if create:
        p.mkdir(parents=True, exist_ok=True)
    return p

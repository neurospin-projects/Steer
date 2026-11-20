"""Output-path guard for the ICML (STEER V2) phase.

Every V2 script resolves its output directory through ``out_dir()``. Any path
that would land outside ``icml_outputs/`` raises, so no V2 run can write into an
ICLR checkpoint, log, config or re-probe tree. The banned roots are listed in
``icml_outputs/ICLR_ARTIFACTS_DO_NOT_TOUCH.md``.
"""

from __future__ import annotations

import datetime as _dt
from pathlib import Path

# repo root = .../Program, two levels above this file
REPO = Path(__file__).resolve().parents[2]
ICML = REPO / "icml_outputs"

PHASES = {
    "exp01": ICML / "exp01_random_frozen",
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


def assert_writable(path) -> Path:
    """Return ``path`` resolved, or raise if it is not under ``icml_outputs/``."""
    p = Path(path).resolve()
    try:
        rel = p.relative_to(REPO)
    except ValueError:
        raise RuntimeError(
            f"refusing to write outside the repository: {p}"
        ) from None
    s = rel.as_posix()
    if not s.startswith("icml_outputs/") and s != "icml_outputs":
        hit = next((r for r in ICLR_ROOTS if s == r or s.startswith(r)), None)
        detail = f" ({hit!r} is an ICLR artifact root)" if hit else ""
        raise RuntimeError(
            f"refusing to write outside icml_outputs/: {s}{detail}\n"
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

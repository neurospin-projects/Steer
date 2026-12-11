"""Exp11b analysis: 200-epoch schedule with component-wise early-stopping (cwes) checkpoints.

Families (512/256, PaLoRA schedule, seeds 42-44):
    B_late_e200 / B_all_e200   exp11_cond_<arm>_e200_s*, 200 epochs (cosine over 200), probed at the cwes checkpoint
    B_late_fin / B_all_fin     the 100-epoch Exp11 runs at their FINAL epoch (what cwes selects on 100 epochs: 97-100)
    B_late / B_all             the 100-epoch runs at the original best-mean-objective checkpoint
    A                          final-layer LoRA (Exp10a PaLoRA runs), original checkpoint
Two outputs, same tables (both test sets, encoder h + fused heads, paths, gradient diagnostics):
  1. base = A, candidates = the e200 arms  -> the Exp11 steering rule (unchanged five criteria)
  2. base = <arm>_fin, candidates = <arm>_e200 -> does training to 200 epochs raise U2 (accuracy at lambda = U2 and at C)?
PRESPECIFIED (2026-12-11, before any e200 run): "longer training helps U2" for an arm iff acc(U2 at lambda = U2,
encoder h, full supervision, held-out) of <arm>_e200 minus <arm>_fin has a 95 % CI above 0 and is positive in the
small test set; the steering verdict uses the Exp11 rule with A as the base.

    python3 steer_v2/exp11_adapter_placement/analyze_long.py --probes <exp09> <exp10a> <exp11> <exp11b probes> --ckpts <ckpts> --out <dir>
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp10a_annealing_gradients"))
import analyze_schedules as S      # noqa: E402

FAMS = {"A": ("exp10a_cond_palora_s", "best"),
        "B_late": ("exp11_cond_B_late_s", "best"), "B_all": ("exp11_cond_B_all_s", "best"),
        "B_late_fin": ("exp11_cond_B_late_s", "final"), "B_all_fin": ("exp11_cond_B_all_s", "final"),
        "B_late_e200": ("exp11_cond_B_late_e200_s", "cwes"), "B_all_e200": ("exp11_cond_B_all_e200_s", "cwes")}


def run(base, cands, outname, title):
    S.SCHED = list(FAMS)
    S.PREFIX = {f: p for f, (p, _) in FAMS.items()}
    S.WHICH = {f: w for f, (_, w) in FAMS.items()}
    S.BASE, S.CANDS, S.REF = base, cands, "exp08_cond"
    S.TITLE, S.OUTNAME = title, outname
    S.main()


if __name__ == "__main__":
    run("A", ["B_late_e200", "B_all_e200"], "EXP11b_tables_200_epochs_cwes_steering_vs_final_layer_heldout_and_test.md",
        "200-epoch conv-adapter models at the component-wise early-stopping checkpoint vs final-layer LoRA")
    for arm in ("B_late", "B_all"):
        run(f"{arm}_fin", [f"{arm}_e200"], f"EXP11b_tables_{arm}_200_vs_100_epochs_heldout_and_test.md",
            f"{arm}: 200 epochs (cwes checkpoint) vs 100 epochs (final epoch)")

"""Exp11 analysis: does conditioning more of AlexNet (and the PaLoRA adapter recipe) give intrinsic steering?

Reuses exp10a_annealing_gradients/analyze_schedules.py (same tables, paths, gradient diagnostics, both test sets) with
the Exp11 families. All runs use the PaLoRA preference schedule (STEER V2 default from Exp11 on), 512/256, seeds 42-44:
    A       exp10a_cond_palora_s*        final-layer LoRA (the Exp10a PaLoRA runs; identical recipe otherwise)
    B_late  exp11_cond_B_late_s*         + rank-4 dual adapters in conv4, conv5; same alpha (2.0), LoRA lr x10, init, mean
    B_all   exp11_cond_B_all_s*          + adapters in conv1-5; same recipe
    D_all   exp11_cond_D_all_s*          conv1-5 + final with PaLoRA strength only: alpha / r = 0.25, LoRA lr x3
    C_all   exp11_cond_C_all_s*          full PaLoRA-inspired recipe: conv1-5 + final, alpha / r = 0.25, LoRA lr x3,
                                         PaLoRA init (Kaiming input side), losses summed over preferences
references: steer (exp10a_cond_steer, original schedule), Exp08 fixed-preference models and preference-off STEER.
Placement effects are B_late / B_all vs A (only placement differs); strength is D_all vs B_all; init + summation is
C_all vs D_all. No family changes annealing (all PaLoRA) or the SSL losses.

DECISION RULE (fixed before any Exp11 result; held-out decides, small test confirms; encoder h, full supervision
primary): a family X in {B_late, B_all, D_all, C_all} gives intrinsic steering of v (U2, then U1, then R) iff
(1) X's targeted response (acc at v - acc at C) >= +2.0, CI > 0, 3/3 seeds; (2) X - A response CI > 0;
(3) specificity > 0; (4) centroid accuracy within 2.0 points of A on every factor; (5) monotone along the path ending
at v in 3/3 seeds. "Approaches fixed-preference specialisation" is reported as the share of the fixed models'
response reproduced; parameters and compute are tabulated.

    python3 steer_v2/exp11_adapter_placement/analyze_placement.py --probes <exp09 20261127_probes> <exp10a probes> <exp11 probes> --ckpts <ckpts> --out <dir>
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp10a_annealing_gradients"))
import analyze_schedules as S      # noqa: E402

S.SCHED = ["A", "B_late", "B_all", "D_all", "C_all", "steer"]
S.PREFIX = {"A": "exp10a_cond_palora_s", "steer": "exp10a_cond_steer_s",
            **{f: f"exp11_cond_{f}_s" for f in ("B_late", "B_all", "D_all", "C_all")}}
S.BASE, S.CANDS, S.REF = "A", ["B_late", "B_all", "D_all", "C_all"], "exp08_cond"
S.TITLE = "adapter placement and strength vs intrinsic steering (PaLoRA schedule throughout)"
S.OUTNAME = "EXP11_tables_adapter_placement_vs_intrinsic_steering_heldout_and_test.md"

if __name__ == "__main__":
    S.main()

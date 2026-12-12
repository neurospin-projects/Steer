"""Exp14 steering tables with the full Exp11 machinery (paths, specificity, gradient diagnostics; both test sets):
A = exp14_cond_d2400 (2,400 pairs), B = exp14_cond_d9600 (9,600 pairs, equal updates), both at the cwes checkpoint.
The Exp11 five-criterion rule is applied with A as the base (secondary to analyze_datascale.py's prespecified Q1-Q5).

    python3 steer_v2/exp11_adapter_placement/analyze_schedules_exp14.py --probes <exp14 probes> --ckpts <ckpts> --out <dir>
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp10a_annealing_gradients"))
import analyze_schedules as S      # noqa: E402

if __name__ == "__main__":
    S.SCHED = ["d2400", "d9600"]
    S.PREFIX = {"d2400": "exp14_cond_d2400_s", "d9600": "exp14_cond_d9600_s"}
    S.WHICH = {"d2400": "cwes", "d9600": "cwes"}
    S.BASE, S.CANDS, S.REF = "d2400", ["d9600"], "exp08_cond"
    S.TITLE = "training-set size: 9,600 vs 2,400 pairs at equal updates (cwes checkpoint)"
    S.OUTNAME = "EXP14_tables_steering_d9600_vs_d2400_heldout_and_test.md"
    S.main()

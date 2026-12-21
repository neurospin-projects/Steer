"""Writes steer_v2/jeanzay/exp40_tasks/*.txt for Experiments 40 and 41 (Trifeature only). One line = one GPU task.
Variables ($E08 $E36 $E40 $E41 $O $CK $XD) are set by exp40.slurm.
  equiv.txt        short matched trajectories (10 epochs): legacy vs optimised (+ legacy repeat = nondeterminism floor), and
                   unoptimised vs optimised fast40 path for the CLUB variants; each line then evaluates its checkpoints
  train.txt        main grid, TWO trainings per GPU (the benchmark: 1.47x throughput), each pair = one line
  byrun/<i>.txt    evaluations of the runs of train line i (each depends only on that line, submit_exp40.sh)
  ref.txt          evaluations of reused references + Exp41 diagnostics (no dependency)
    python3 steer_v2/exp40_fast_club/gen40_tasks.py
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__)); T = os.path.join(HERE, "..", "jeanzay", "exp40_tasks")
SEEDS = (42, 43, 44)
REC = "--placement all --epochs 200 --cwes --extra-train \"$XD\" --samples-per-epoch 2400 --u1-loss mined --mine-mode full --nn-weight 1.0 --u1-form unified --routing exclusive"
FASTF = "--group-backward --fast-club --pref-chunk 5"
VALE = "--val-every 5"                                             # main grid only (equivalence runs validate every epoch)
COND, FIXED = "--arm cond --schedule palora", "--arm fixed --lam C"
E40 = {   # F05h FIRST: the Exp42 stability reference (Trifeature coefficient beta 0.5 = beta_max, gradient cap c 0.5; user 2026-12-21)
    "F05h": (COND, "--lam-club 0.5 --club-beta-max 0.5 --club-ramp progressive --club-cap 0.5"),
}
E40 |= {  # Exp39 manifest (train_mb_v2 --exp39 semantics) on Trifeature; beta 0.25 = the Exp39 real-data coefficient (Trifeature reference = 0.5)
    "A":   (COND, "--lam-club 0.25"),
    "A05": (COND, "--lam-club 0.5"),                                                  # established synthetic coefficient (= exp27 D, legacy trainer)
    "B":   (COND, "--lam-club 0"),                                                    # = exp29 club0 recipe (legacy trainer)
    "G":   (COND, "--lam-club 0.25 --club-weight global"),
    "P":   (COND, "--lam-club 0.75"),
    "NB":  (COND, "--lam-club 0.25 --club-route nobase"),
    "E":   (COND, "--lam-club 0.25 --club-ramp progressive --critic-warmup on"),
    "E0":  (COND, "--lam-club 0.25 --club-ramp progressive --critic-warmup off"),
    "F01": (COND, "--lam-club 0.25 --club-ramp progressive --club-cap 0.1"),
    "F05": (COND, "--lam-club 0.25 --club-ramp progressive --club-cap 0.5"),
    "K":   (COND, "--lam-club 0.25 --critic-steps 5"),
    "FK":  (COND, "--lam-club 0.25 --club-ramp progressive --club-cap 0.5 --critic-steps 5"),
    "X":   (FIXED, "--lam-club 0.25 --club-ramp progressive --club-cap 0.5"),
}
E41 = {   # cross-modal residual (no CLUB, no distillation, no covariance)
    "E": (COND, "--lam-club 0 --xres-schedule immediate"),
    "F": (COND, "--lam-club 0 --xres-schedule progressive"),
    "G": (COND, "--lam-club 0 --xres-schedule progressive --xres-shuffle"),
    "H": (FIXED, "--lam-club 0 --xres-schedule progressive"),
}
SNAP = ("ep010", "ep020", "ep040", "ep060", "ep100", "ep150", "ep000")
SNAP40 = ("A", "E", "E0", "F05", "F05h", "FK", "K")
CRIT40 = ("A", "A05", "G", "P", "NB", "E", "E0", "F01", "F05", "F05h", "K", "FK", "X")


def name(exp, tag, s):
    return f"{exp}_fixed_{tag}_C_s{s}" if tag in ("X", "H") else f"{exp}_cond_{tag}_s{s}"


def train_cmd(exp, tag, s, spec):
    arm, fl = spec
    return f'python "$E08/train.py" --exp {exp} {REC} {arm} {fl} {FASTF} {VALE} --variant {tag} --seed {s}'


def evals(exp, tag, s):
    r = name(exp, tag, s)
    out = [f'python "$E40/evalfast.py" --run {r} --which final --full --out "$O/eval"']
    if (exp == "exp40" and tag in SNAP40) or exp == "exp41":
        out += [f'python "$E40/evalfast.py" --run {r} --which {w} --no-extra --out "$O/eval_snap"' for w in SNAP]
    if exp == "exp40" and tag in CRIT40:
        out += [f'python "$E36/critic36.py" --source trifeature --run {r} --which {w} --out "$O/critic"' for w in ("final", "ep020", "ep060")]
    return out


DEFER = ("K", "FK")                                           # 5-critic-step arms: deferred (user 2026-12-21), own file train_deferred.txt
runs = [("exp40", t, s, spec) for t, spec in E40.items() if t not in DEFER for s in SEEDS] + [("exp41", t, s, spec) for t, spec in E41.items() for s in SEEDS]
runs_def = [("exp40", t, s, E40[t]) for t in DEFER for s in SEEDS]
L = {"train": [], "equiv": [], "ref": []}
BY = {}
for i in range(0, len(runs), 2):
    pair = runs[i:i + 2]
    cmds = [train_cmd(*r) for r in pair]
    j = len(L["train"])
    L["train"].append(" & P1=$!; ".join(cmds) + (" & P2=$!; wait $P1 && wait $P2" if len(cmds) == 2 else ""))
    BY[j] = [e for r in pair for e in evals(r[0], r[1], r[2])]
L["train_deferred"] = [train_cmd(*r) for r in runs_def]          # one run per GPU (unoptimised-path decision pending)
# short training-equivalence trajectories (prespecified in EXP40_PROTOCOL.md; analysed by equiv40.py)
SH = REC.replace("--epochs 200", "--epochs 10") + " --dry-run"
EQ = [("legacy", "exp29", "--lam-club 0", "eqB_legacy"), ("legacy", "exp29", "--lam-club 0", "eqB_legacyrep"), ("fast", "exp40", "--lam-club 0 " + FASTF, "eqB_fast"),
      ("legacy", "exp29", "--lam-club 0.5", "eqA05_legacy"), ("legacy", "exp29", "--lam-club 0.5", "eqA05_legacyrep"), ("fast", "exp40", "--lam-club 0.5 " + FASTF, "eqA05_fast"),
      ("plain", "exp40", "--lam-club 0.25 --club-ramp progressive --club-cap 0.5", "eqF05_plain"), ("fast", "exp40", "--lam-club 0.25 --club-ramp progressive --club-cap 0.5 " + FASTF, "eqF05_fast"),
      ("plain", "exp40", "--lam-club 0.25 --critic-steps 5", "eqK_plain"), ("fast", "exp40", "--lam-club 0.25 --critic-steps 5 " + FASTF, "eqK_fast")]
# perturbation floor (added after the first gate: the legacy trainer is deterministic, so legacy vs legacy-repeat = 0):
# the same runs with TF32 disabled (NVIDIA_TF32_OVERRIDE=0) = a pure arithmetic perturbation of each reference
EQP = [("legacy", "exp29", "--lam-club 0", "eqB_legacy32"), ("legacy", "exp29", "--lam-club 0.5", "eqA05_legacy32"),
       ("plain", "exp40", "--lam-club 0.25 --club-ramp progressive --club-cap 0.5", "eqF05_plain32"), ("plain", "exp40", "--lam-club 0.25 --critic-steps 5", "eqK_plain32")]
L["equivp"] = []
for kind, exp, fl, tag in EQP:
    r = f"{exp}_cond_{tag}_s42"
    L["equivp"].append(f'NVIDIA_TF32_OVERRIDE=0 python "$E08/train.py" --exp {exp} {SH} {COND} {fl} --variant {tag} --seed 42 && '
                       f'python "$E40/evalfast.py" --run {r} --which final --no-extra --out "$O/equiv"')
for kind, exp, fl, tag in EQ:
    r = f"{exp}_cond_{tag}_s42"
    L["equiv"].append(f'python "$E08/train.py" --exp {exp} {SH} {COND} {fl} --variant {tag} --seed 42 && '
                      f'python "$E40/evalfast.py" --run {r} --which final --no-extra --out "$O/equiv"')
# references (reused, legacy trainer) and Exp41 diagnostics
REFS = [f"exp27_cond_d9600unifullexcl_s{s}" for s in SEEDS] + [f"exp29_cond_unifullexcl_club0_s{s}" for s in SEEDS] + \
       [f"exp37_cond_res_s{s}" for s in SEEDS] + [f"exp38_cond_{k}_s{s}" for k in ("immediate", "progressive") for s in SEEDS] + \
       [f"exp29_fixed_unifullexcl_{p}_s{s}" for p in ("R", "U1", "U2", "C") for s in SEEDS]
L["ref"] += [f'python "$E40/evalfast.py" --run {r} --which final --full --out "$O/eval"' for r in REFS]
L["ref"] += [f'python "$E36/critic36.py" --source trifeature --run exp27_cond_d9600unifullexcl_s{s} --which final --out "$O/critic"' for s in SEEDS]
L["ref"] += ['python "$E41/diag41_exp37.py" --teacher "$CK/exp29_off_unifull_C_s42" --out "$O/diag41_exp37.json"',
             'python "$E41/theory41.py" --out "$O/theory41.json"',
             'python "$E41/diag41_exp38.py" --eval "$STEER_V2_OUT/exp38_residual_pathway/${EXP38_DATE:-20261220}/eval" --out "$O/EXP41_diag_exp38_subtraction_vs_preference.md"']
os.makedirs(os.path.join(T, "byrun"), exist_ok=True)
for f in os.listdir(os.path.join(T, "byrun")):
    os.remove(os.path.join(T, "byrun", f))
for k, v in L.items():
    open(os.path.join(T, f"{k}.txt"), "w").write("\n".join(v) + "\n")
for j, v in BY.items():
    open(os.path.join(T, "byrun", f"{j}.txt"), "w").write("\n".join(v) + "\n")
print({k: len(v) for k, v in L.items()}, "byrun", len(BY), "eval lines", sum(len(v) for v in BY.values()))

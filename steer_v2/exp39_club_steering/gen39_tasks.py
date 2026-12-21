"""Writes steer_v2/jeanzay/exp39_tasks/*.txt (one command per line; $TRN/$E33/$E35/$E36/$E39/$O/$CK39/$CK34 set by exp39.slurm).
    python3 steer_v2/exp39_club_steering/gen39_tasks.py
"""
import os

HERE = os.path.dirname(os.path.abspath(__file__)); T = os.path.join(HERE, "..", "jeanzay", "exp39_tasks")
DS = ("mosei_multitask", "humor"); SEEDS = (42, 43, 44)
SNAP = {"mosei_multitask": (20, 40, 60, 100), "humor": (10, 20, 30, 50)}
COMMON = "--mode cond --routing exclusive --loss-weight pref --anneal-schedule palora --epoch-diag --ckpt-root \"$CK39\""
ARMS = {                                                   # tag -> extra trainer flags (beta 0.25 unless stated)
    "A": "--exp39 --lam-club 0.25",                                                     # original STEER V2 CLUB (asym + pref already)
    "B": "--lam-club 0",                                                                # no CLUB (critic still fitted, never applied)
    "G": "--exp39 --lam-club 0.25 --club-weight global",                                # global (preference-blind) CLUB, same beta
    "P": "--exp39 --lam-club 0.75",                                                     # preference-weighted, budget-matched to G (mean lambda_Uk = 1/3)
    "NB": "--exp39 --lam-club 0.25 --club-route nobase",                                # CLUB blocked from the base backbone
    "E": "--exp39 --lam-club 0.25 --club-ramp progressive --critic-warmup on",          # progressive + critic warm-up (primary)
    "E0": "--exp39 --lam-club 0.25 --club-ramp progressive --critic-warmup off",        # progressive, critic idle during the delay
    "F01": "--exp39 --lam-club 0.25 --club-ramp progressive --club-cap 0.1",            # E + gradient cap c = 0.1 (beta_max 0.25)
    "F05": "--exp39 --lam-club 0.25 --club-ramp progressive --club-cap 0.5",            # E + gradient cap c = 0.5
    "K": "--exp39 --lam-club 0.25 --critic-steps 5",                                    # critic-only control (original CLUB)
    "FK": "--exp39 --lam-club 0.25 --club-ramp progressive --club-cap 0.5 --critic-steps 5",   # F05 + improved critic
    "X": "--exp39 --lam-club 0.25 --club-ramp progressive --club-cap 0.5",              # F05 config, preference-independent (fixedC)
}
SNAPARMS = ("A", "G", "P", "NB", "E", "E0", "F05", "K", "FK")
REFS = {"mosei_multitask": ("V2_exclusive", "V2_matched", "B2_matched_R", "B2_matched_U1", "B2_matched_U2"),
        "humor": ("V2_exclusive", "V2_matched", "B2_matched_R", "B2_matched_U1", "B2_matched_U2")}
L = {k: [] for k in ("train", "ds", "enc", "dep", "obj", "grad", "critic")}
TIDX = {}                                                  # (ds, model base name, seed) -> training array index
BYRUN = {}                                                 # (training index or "ref", "short" | "ds") -> eval lines


def tidx(ds, m, s):
    return TIDX.get((ds, m.split("@")[0], s), "ref")
for ds in DS:
    for tag, fl in ARMS.items():
        base = COMMON.replace("--mode cond", "--mode fixedC") if tag == "X" else COMMON
        for s in SEEDS:
            TIDX[(ds, f"V2_e39{tag}", s)] = len(L["train"])
            L["train"].append(f'python "$TRN" --dataset {ds} --seed {s} {base} {fl} --tag _e39{tag} --snapshot-epochs {",".join(map(str, SNAP[ds]))}')
    if ds == "humor":                                      # UR-FUNNY has no fixed-preference specialists yet (Exp34 trained MOSEI-mt / AV-MNIST)
        for lam in ("1,0,0", "0,1,0", "0,0,1"):
            for s in SEEDS:
                TIDX[("humor", "B2_matched_" + {"1,0,0": "R", "0,1,0": "U1", "0,0,1": "U2"}[lam], s)] = len(L["train"])
                L["train"].append(f'python "$TRN" --dataset humor --seed {s} --mode fixedC --routing exclusive --fixed-lam {lam} --lam-club 0.25 --ckpt-root "$CK34"')
    models = [f"V2_e39{t}" for t in ARMS] + list(REFS[ds])
    snaps = [f"V2_e39{t}@e{e:03d}" for t in SNAPARMS for e in SNAP[ds]]
    for s in SEEDS:
        for m in models:
            L["ds"].append(f'python "$E33/downstream.py" --dataset {ds} --model {m} --seed {s} --out "$O/downstream" --blocks landscape,components,lowlabel '
                           f'--lowlabel-reps fused_fixed,h1+h2,R_fused,u1,u2 --jobs 16')
            L["dep"].append(f'python "$E35/real35.py" --dataset {ds} --model {m} --seed {s} --out "$O/dep"')
            L["obj"].append(f'python "$E39/obj39.py" --dataset {ds} --model {m} --seed {s} --out "$O/obj"')
        for m in models + snaps:
            L["enc"].append(f'python "$E33/encoder_diag.py" --dataset {ds} --model {m} --seed {s} --out "$O/encoder"')
        for m in [f"V2_e39{t}" for t in ARMS] + snaps:     # the runs' own saved critics
            L["grad"].append(f'python "$E35/clubgrad35.py" --dataset {ds} --model "{m}" --seed {s} --out "$O/clubgrad" --critic original')
            L["critic"].append(f'python "$E36/critic36.py" --source real --dataset {ds} --model "{m}" --seed {s} --out "$O/critic"')
for k, v in L.items():
    if k == "train":
        continue
    for line in v:
        ds = line.split("--dataset ")[1].split()[0]; m = line.split("--model ")[1].split()[0].strip('"'); sd = int(line.split("--seed ")[1].split()[0])
        BYRUN.setdefault((tidx(ds, m, sd), "ds" if k == "ds" else "short"), []).append(line)
os.makedirs(os.path.join(T, "byrun"), exist_ok=True)
for f in os.listdir(os.path.join(T, "byrun")):
    os.remove(os.path.join(T, "byrun", f))
for (i, kind), v in BYRUN.items():
    open(os.path.join(T, "byrun", f"{i}_{kind}.txt"), "w").write("\n".join(v) + "\n")
print("byrun files", len(BYRUN))
os.makedirs(T, exist_ok=True)
for k, v in L.items():
    open(os.path.join(T, f"{k}.txt"), "w").write("\n".join(v) + "\n"); print(k, len(v))

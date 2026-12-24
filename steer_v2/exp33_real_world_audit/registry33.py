"""Experiment 33 checkpoint registry (no torch import; also used by the job script to resolve directories).

    python3 registry33.py <dataset> <model> <seed>   -> prints the checkpoint directory
"""
import os
import sys

SEEDS_V2 = (42, 43, 44)
SEEDS_V1 = (42, 43, 44, 45, 46)
BETAS35 = (0.0, 0.5, 1.0, 2.0, 5.0)              # Exp35 new conditional runs (0.25 = the Exp31 reference, reused)
COND37 = ("res", "distill", "resshuf", "covweak", "covmoderate", "covstrong", "covsym")    # Exp37 conditional arms (MultiBench)
SPEC37 = {"noclub": ("U1", "U2"), "res": ("U1", "U2", "C"), "distill": ("U1", "U2"), "resshuf": ("U1", "U2"),
          "covweak": ("U1", "U2", "C"), "covmoderate": ("U1", "U2", "C"), "covstrong": ("U1", "U2", "C"), "covrefmoderate": ("U1", "U2")}
BETAS35_CONTROL = (0.0, 1.0, 5.0)                # Exp35 new preference-independent (matched-capacity, centroid) controls
# Exp39 arms: tag -> (directory stem, family kind); stems follow train_mb_v2's naming (lam_club in the name, then the tag)
ARMS39 = {"A": "exclusive_pref_lc0.25", "B": "exclusive_pref_lc0", "G": "exclusive_pref_lc0.25", "P": "exclusive_pref_lc0.75",
          "NB": "exclusive_pref_lc0.25", "E": "exclusive_pref_lc0.25", "E0": "exclusive_pref_lc0.25", "F01": "exclusive_pref_lc0.25",
          "F05": "exclusive_pref_lc0.25", "K": "exclusive_pref_lc0.25", "FK": "exclusive_pref_lc0.25", "X": "fixedC_lc0.25"}
SNAP39 = {"mosei_multitask": (20, 40, 60, 100), "humor": (10, 20, 30, 50)}   # 10 / 20 / 30 / 50 % of training
SNAP35 = {"mosei_multitask": (20, 100), "avmnist": (10, 50), "mosei": (20, 100), "humor": (10, 50)}   # 10 % and 50 % of training


_T = "simclr_single_per_batch_filmsimplex_enc_decomp_R_loralinear_lc025_{}base_seed{}"


def registry(ds):
    """model -> (dir template with {seed}, seeds, family, encoder_kind). Missing arms are simply absent."""
    v2 = os.path.join(os.environ.get("STEER_V2_OUT", "icml_outputs"), "exp31_real_world", "checkpoints", ds)
    v1 = os.path.join(os.environ.get("V1_CKPT_ROOT", "jeanzay_backup/Output/multibench"), ds, "approach5")
    R = {
        "V2_exclusive": (os.path.join(v2, "steerv2_exclusive_pref_lc0.25_seed{seed}"), SEEDS_V2, "V2", "conditioned"),
        "V2_unrestricted": (os.path.join(v2, "steerv2_none_pref_lc0.25_seed{seed}"), SEEDS_V2, "V2", "conditioned"),
        "V2_matched": (os.path.join(v2, "steerv2_fixedC_lc0.25_seed{seed}"), SEEDS_V2, "V2", "pinned_centroid"),
        "V2_plain": (os.path.join(v2, "steerv2_plain_lc0.25_seed{seed}"), SEEDS_V2, "V2", "blind"),
    }
    if ds == "mosei_multitask":
        R["V1_paper"] = (os.path.join(v1, "ablation", _T.format("ablfull_m5_", "{seed}")), SEEDS_V1, "V1", "conditioned")
        R["V1_blind_neither"] = (os.path.join(v1, "ablation", _T.format("ablneither_m5_", "{seed}")), SEEDS_V1, "V1", "blind")
    else:
        R["V1_paper"] = (os.path.join(v1, _T.format("m5_", "{seed}")), SEEDS_V1, "V1", "conditioned")
        if ds == "mosei":
            R["V1_blind_neither"] = (os.path.join(v1, "ablation", _T.format("ablneither_m5_", "{seed}")), SEEDS_V1, "V1", "blind")
        else:   # neither was never trained here; loss_only = lambda-blind encoder with lambda-weighted loss
            R["V1_blind_loss_only"] = (os.path.join(v1, "ablation", _T.format("ablloss_only_m5_", "{seed}")), SEEDS_V1, "V1", "blind")
    # ---- Experiment 34: fixed-preference specialists (trained with --fixed-lam into their own tree) -------------------
    s34 = os.path.join(os.environ.get("STEER_V2_OUT", "icml_outputs"), "exp34_specialists", "checkpoints", ds)
    for tag, lam in (("R", "1-0-0"), ("U1", "0-1-0"), ("U2", "0-0-1")):
        R[f"B1_plain_{tag}"] = (os.path.join(s34, f"steerv2_plain_fl{lam}_lc0.25_seed{{seed}}"), SEEDS_V2, "V2", "blind")
        R[f"B2_matched_{tag}"] = (os.path.join(s34, f"steerv2_fixedC_fl{lam}_lc0.25_seed{{seed}}"), SEEDS_V2, "V2", "pinned")
    for tag, lam in (("U1", "0-1-0"), ("U2", "0-0-1")):          # pure-objective controls: no CLUB
        R[f"B1_plain_{tag}_noCLUB"] = (os.path.join(s34, f"steerv2_plain_fl{lam}_lc0_seed{{seed}}"), SEEDS_V2, "V2", "blind")
    # ---- Experiment 35: CLUB-strength grid (conditional STEER V2 exclusive) and preference-independent controls ----------
    #      the real-data reference beta is 0.25 (Exp31, lc0.25 = "V2_exclusive" / "V2_matched" above); snapshots at 10 % / 50 %
    s35 = os.path.join(os.environ.get("STEER_V2_OUT", "icml_outputs"), "exp35_club", "checkpoints", ds)
    snaps = SNAP35[ds]
    for b_ in BETAS35:
        R[f"V2_exclusive_lc{b_:g}"] = (os.path.join(s35, f"steerv2_exclusive_pref_lc{b_:g}_seed{{seed}}"), SEEDS_V2, "V2", "conditioned")
        for e in snaps:
            R[f"V2_exclusive_lc{b_:g}@e{e:03d}"] = (os.path.join(s35, f"steerv2_exclusive_pref_lc{b_:g}_seed{{seed}}", f"snap_e{e:03d}"), SEEDS_V2, "V2", "conditioned")
    for b_ in BETAS35_CONTROL:
        R[f"V2_matched_lc{b_:g}"] = (os.path.join(s35, f"steerv2_fixedC_lc{b_:g}_seed{{seed}}"), SEEDS_V2, "V2", "pinned")
    R["V2_exclusive_lc0.25"] = R["V2_exclusive"]; R["V2_matched_lc0.25"] = (R["V2_matched"][0], SEEDS_V2, "V2", "pinned")
    # ---- Experiment 37: unique-objective redesign (CLUB removed; V1 annealing as every MultiBench reference) -----------
    s37 = os.path.join(os.environ.get("STEER_V2_OUT", "icml_outputs"), "exp37_unique_objectives", "checkpoints", ds)
    for tag in COND37:
        R[f"V2_{tag}"] = (os.path.join(s37, f"steerv2_exclusive_pref_lc0_{tag}_seed{{seed}}"), SEEDS_V2, "V2", "conditioned")
    for var, pts in SPEC37.items():
        for pt in pts:
            ft = {"U1": "_fl0-1-0", "U2": "_fl0-0-1", "C": ""}[pt]
            R[f"S37_{var}_{pt}"] = (os.path.join(s37, f"steerv2_fixedC{ft}_lc0{'' if var == 'noclub' else '_' + var}_seed{{seed}}"), SEEDS_V2, "V2", "pinned")
    R["S37_noclub_C"] = R["V2_matched_lc0"]            # reused (Exp35 matched beta 0)
    R["S37_any_R"] = R["B2_matched_R"]                 # R vertex: lambda_U = 0, every unique formulation trains the same model (Exp34)
    # ---- Experiment 36: critic-update and annealing grids (beta 0.25, full logging, critics saved) -------------------
    s36 = os.path.join(os.environ.get("STEER_V2_OUT", "icml_outputs"), "exp36_critic_annealing", "checkpoints", ds)
    for tag in ("cs1", "cs3", "cs5", "cs10", "anpalora", "annone"):
        R[f"V2_{tag}"] = (os.path.join(s36, f"steerv2_exclusive_pref_lc0.25_{tag}_seed{{seed}}"), SEEDS_V2, "V2", "conditioned")
        for e in SNAP35[ds]:
            R[f"V2_{tag}@e{e:03d}"] = (os.path.join(s36, f"steerv2_exclusive_pref_lc0.25_{tag}_seed{{seed}}", f"snap_e{e:03d}"), SEEDS_V2, "V2", "conditioned")
    # ---- Experiment 39: CLUB formulation grid (PaLoRA annealing; critics + critic optimiser saved at SNAP39 and final) ------
    s39 = os.path.join(os.environ.get("STEER_V2_OUT", "icml_outputs"), "exp39_club_steering", "checkpoints", ds)
    for tag, stem in ARMS39.items():
        kind = "pinned" if tag == "X" else "conditioned"
        R[f"V2_e39{tag}"] = (os.path.join(s39, f"steerv2_{stem}_e39{tag}_seed{{seed}}"), SEEDS_V2, "V2", kind)
        for e in SNAP39.get(ds, ()):
            R[f"V2_e39{tag}@e{e:03d}"] = (os.path.join(s39, f"steerv2_{stem}_e39{tag}_seed{{seed}}", f"snap_e{e:03d}"), SEEDS_V2, "V2", kind)
    # ---- STEER_EXP50 on real data: conditional negatives (A), + removal inside the objectives (B); steer_exp50/train50mb.py ------
    s50 = os.path.join(os.environ.get("STEER_V2_OUT", "icml_outputs"), "steer_exp50mb", "checkpoints", ds)
    for c50 in [c + e for c in "ABCD" for e in ("", "_pcafull", "_pca")]:      # C, D: train50mbc.py; _pcafull, _pca: pca50mbc.py
        R[f"V2_s50{c50}"] = (os.path.join(s50, f"steer_exp50mb{os.environ.get('S50_TAG', '')}_{c50[0]}_seed{{seed}}{c50[1:]}"), SEEDS_V2, "V2", "conditioned")
    R["B1_plain_C"] = R["V2_plain"]                              # the Exp31 centroid runs ARE the B1 / B2 centroid conditions
    R["B2_matched_C"] = (R["V2_matched"][0], SEEDS_V2, "V2", "pinned")
    return R


if __name__ == "__main__":
    ds, model, seed = sys.argv[1], sys.argv[2], sys.argv[3]
    print(registry(ds)[model][0].format(seed=seed))

"""Probe PRISM-neuro checkpoints on three external validation tasks:
  - prematurity  (ABCD, redundant/R-preferring task -- ported from
    DeepLearning_Tracto/ALMA_ABCD_Prematurity.py)
  - cognition    (HCP, ALMA/diffusion-preferring task -- ported from
    DeepLearning_Tracto/ALMA_HCP_COG_SKLEARN.py, varimax_cog behavior)
  - isomap       (HCP, Champollion/sulci-preferring task -- ported from the
    label/split files behind 2025_Babdelghani_morphometric_y-aware/.../
    embeddings_pipeline.py's isomap calls; that framework's own
    compute_embeddings/train_classifiers machinery is NOT reused -- it
    expects its own hydra model format, incompatible with PrismNeuroModel)

Each task uses a DIFFERENT cohort than the UKB pipeline the rest of this
project runs on. This script extracts a fresh 15-point simplex grid per
checkpoint x cohort via extract_embeddings.py (subprocess, same pattern
run_full_eval.py's ensure_grid_extracted() uses), using paired_dataset.py's
STEER_NEURO_COHORT env var (see paired_dataset.py's own docstring for the
abcd id-matching/session-filtering it does under the hood).

Side (left/right) is auto-detected per checkpoint from its own ALMA Linear
layer width (128-d=right, 512-d=left -- confirmed against the real left/right
checkpoints, 2026-09-08) rather than assumed, since args.json doesn't record
it (STEER_NEURO_SIDE is an env var read at import time, not a
train_prism_neuro.py CLI flag).

Cognition is currently BLOCKED: MMP_HCP_componentscores.csv and
MMP_HCP_60_splits.mat live under a personal, permission-restricted home
directory (/home/cm283129/Téléchargements/...). The task is skipped with a
clear message until that access is granted -- everything else about it is
built and will start working the moment the files become readable (no code
change needed, just override COG_SCORES/COG_SPLITS via CLI if they move).

Usage:
  python3 probe_external_tasks.py --ckpt <ckpt1> [--ckpt <ckpt2> ...] \\
      --task all --out_csv results/external_probe.csv
  python3 probe_external_tasks.py --ckpt <ckpt> --task isomap --limit 50   # smoke test
"""
import argparse
import glob
import os
import re
import subprocess
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
import warnings

# PYTHONWARNINGS (env var, not just filterwarnings) is what actually reaches
# joblib's "loky" worker processes (run_prematurity's/run_cognition's
# Parallel(...) calls) and the extract_embeddings.py subprocess -- each is a
# fresh Python interpreter that doesn't inherit this process's warnings
# registry, only what's in its environment. filterwarnings below still
# covers everything printed in THIS process (main loop, non-parallel calls).
os.environ["PYTHONWARNINGS"] = "ignore"
warnings.filterwarnings("ignore")

# CRITICAL, must be set before numpy/scipy/sklearn are imported (BLAS libraries
# read these once at first use, not reconfigurable after): without this, each
# of run_prematurity()'s/run_cognition()'s joblib Parallel(n_jobs=8) WORKER
# PROCESSES also lets its own numpy/OpenBLAS calls spawn threads freely --
# on a big shared machine (confirmed: 96 cores on this one) that's up to
# 8 processes x dozens of BLAS threads each, fighting over the same cores.
# Confirmed happening 2026-09-09: a --n_permutations 1000 reference run sat
# for 7.5 wall-clock hours while one single worker alone had burned through
# >1 CPU-DAY of thread time -- runaway oversubstription, not genuine
# workload cost (the reference script's own 1000-permutation default is
# fine; this contention was the actual problem). Pinning each worker to 1
# BLAS thread makes joblib's own process-level parallelism (n_jobs) the only
# parallelism layer, which is the standard fix for this class of bug.
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("NUMEXPR_NUM_THREADS", "1")

import contextlib

import joblib
import numpy as np
import pandas as pd
import torch
from joblib import Parallel, delayed
from scipy.io import loadmat
from scipy.stats import pearsonr
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LinearRegression, LogisticRegression, RidgeCV
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GridSearchCV, KFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

warnings.filterwarnings("ignore", category=ConvergenceWarning)

HERE = os.path.dirname(os.path.abspath(__file__))


@contextlib.contextmanager
def tqdm_joblib(desc, total):
    """Real tqdm progress tied to actual joblib task completion (not just
    dispatch) -- the standard recipe of temporarily patching joblib's own
    completion callback. Used around the two genuinely slow Parallel(...)
    calls here: run_prematurity's 1000-permutation test and run_cognition's
    per-seed loop -- both otherwise run silent for however long they take."""
    bar = tqdm(desc=desc, total=total)

    class _Callback(joblib.parallel.BatchCompletionCallBack):
        def __call__(self, *args, **kwargs):
            bar.update(n=self.batch_size)
            return super().__call__(*args, **kwargs)

    old_callback = joblib.parallel.BatchCompletionCallBack
    joblib.parallel.BatchCompletionCallBack = _Callback
    try:
        yield
    finally:
        joblib.parallel.BatchCompletionCallBack = old_callback
        bar.close()

# ── Task 1: Prematurity (ABCD) ──────────────────────────────────────────────
PREMATURITY_LABELS = "/neurospin/dico/rmenasria/Runs/03_main/Input/ABCD/prematurity_labels_true_classes.csv"
PREMATURITY_CONFOUNDS = "/neurospin/dico/rmenasria/Runs/03_main/Input/ABCD/all_labels_clean_abcd_new_classes.csv"
PREMATURITY_INCOME = "/neurospin/dico/rmenasria/Runs/03_main/Input/ABCD/income.csv"
PREMATURITY_THRESHOLD = "28-32"  # vs ">=37" -- matches ALMA_ABCD_Prematurity.py's own default

# ── Task 2: Cognition (HCP) ──────────────────────────────────────────────────
# COG_SCORES/COG_SPLITS/COG_SUB_LIST were all blocked under cm283129's
# personal /home/ (permission denied at every level, confirmed 2026-09-08).
# Readable copies showed up under babdelghani's own dico/ 2026-09-09 and are
# now mirrored into our own data/ dir, matching the project convention of
# keeping external inputs there rather than depending on someone else's
# personal path staying reachable. Cognition is unblocked as of 2026-09-09.
COG_SCORES = os.environ.get(
    "STEER_NEURO_COG_SCORES_CSV",
    os.path.join(os.path.dirname(__file__), "data", "MMP_HCP_componentscores.csv"),
)
COG_SPLITS = os.environ.get(
    "STEER_NEURO_COG_SPLITS_MAT",
    os.path.join(os.path.dirname(__file__), "data", "MMP_HCP_60_splits.mat"),
)
COG_PARTICIPANTS = "/neurospin/dico/cmendoza/Runs/DeepLearning/Program/HCP_restricted/participants.csv"
COG_RESTRICTED = "/neurospin/dico/cmendoza/Runs/DeepLearning/Program/HCP_restricted/RESTRICTED_jfmangin_9_26_2018_3_24_50_.csv"
# The Ooi et al. 2022 MMP-HCP study's canonical 753-subject population (after
# excluding related/family subjects for statistical independence) -- COG_SPLITS'
# 60x10 folds are built ONLY over these subjects. Missed this filter when first
# porting from ALMA_HCP_COG_SKLEARN.py (2026-09-08): without it, subjects
# outside this list who happen to have both scores and our own paired crops
# would never appear in any fold's test set, but WOULD sit in every fold's
# training set -- a real leakage risk (e.g. HCP siblings/twins whose scores
# correlate with a held-out relative's), not just an optional restriction.
# None if not found -- run_cognition then trains on the unrestricted pool
# with a printed warning, rather than silently doing the same leaky thing.
COG_SUB_LIST = os.environ.get(
    "STEER_NEURO_COG_SUB_LIST_TXT",
    os.path.join(os.path.dirname(__file__), "data", "MMP_HCP_753_subs.txt"),
)
COG_BEHAVIOR = "varimax_cog"  # the one behavior the user asked for; satisf/er are in the same file if ever wanted
COG_ALPHAS = np.logspace(-3, 3, 23)

# ── Task 3: Isomap (HCP) ──────────────────────────────────────────────────────
ISOMAP_LABELS = {
    "left": "/neurospin/dico/data/deep_folding/current/datasets/hcp/hcp_isomap_labels_SC-sylv_left.csv",
    "right": "/neurospin/dico/data/deep_folding/current/datasets/hcp/hcp_isomap_labels_SC-sylv_right.csv",
}
ISOMAP_TRAIN_VAL_SPLIT = {
    "left": "/neurospin/dico/data/deep_folding/current/datasets/hcp/Isomap/splits/union/fake_train_val.csv",
    "right": "/neurospin/dico/data/deep_folding/current/datasets/hcp/Isomap/splits_right/train_val_split.csv",
}
ISOMAP_TEST_SPLIT = {
    "left": "/neurospin/dico/data/deep_folding/current/datasets/hcp/Isomap/splits/union/union_custom_splits_train_val.csv",
    "right": "/neurospin/dico/data/deep_folding/current/datasets/hcp/Isomap/splits_right/test_split.csv",
}
ISOMAP_ALPHAS = np.logspace(-3, 3, 23)

TASK_COHORT = {"prematurity": "abcd", "cognition": "hcp", "isomap": "hcp"}


# ── Checkpoint side auto-detection + grid extraction ─────────────────────────

def detect_side(ckpt_path):
    """ALMA's own final Linear layer width tells the side unambiguously:
    128-d = right, 512-d = left (see encoders.py). args.json doesn't record
    this since STEER_NEURO_SIDE is an env var read at import time, not a
    train_prism_neuro.py CLI flag."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    w = ckpt["model_state_dict"]["enc_alma.convnet.encoder.Linear.base.weight"]
    dim = w.shape[0]
    if dim == 128:
        return "right"
    if dim == 512:
        return "left"
    raise ValueError(f"unrecognized ALMA embed dim {dim} in {ckpt_path} -- add it to detect_side()")


def _expected_n_paired(side, cohort, limit):
    """Lightweight subprocess (no torch/model loading, just pandas + os.listdir)
    to get the real paired-subject count for this side/cohort/limit -- used to
    tell a stale/smaller cached grid apart from a genuinely complete one."""
    env = dict(os.environ, STEER_NEURO_SIDE=side, STEER_NEURO_COHORT=cohort)
    code = f"from paired_dataset import paired_subjects; print(len(paired_subjects(limit={limit!r})))"
    out = subprocess.run([sys.executable, "-c", code], env=env, cwd=HERE,
                         capture_output=True, text=True, check=True)
    return int(out.stdout.strip())


def _expected_width(ckpt_path):
    """The checkpoint's own proj_dim -- the correct 'dim' readout width per
    PAPER_prism_method.tex sec:readout. Used to catch a cached grid that has
    the right subject count but the WRONG dimensionality (e.g. from before
    the 2026-09-08 total_dim=3*proj_dim -> proj_dim fix) -- row count alone
    can't tell that apart from a genuinely current grid."""
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    return ckpt["args"]["proj_dim"]


def extract_grid(ckpt_path, side, cohort, out_dir, device, batch_size, num_workers, limit=None, readout="dim"):
    """Runs extract_embeddings.py --grid as a subprocess with STEER_NEURO_SIDE/
    STEER_NEURO_COHORT set for it -- subprocess, not import, because
    paired_dataset.py/encoders.py read those env vars once at import time, so
    switching cohort/side within this same long-lived process wouldn't work.
    readout: 'dim' (default) or 'dim_pca' -- see extract_embeddings.py --readout.
    Caller is responsible for giving dim vs dim_pca distinct out_dirs (this
    function itself does no readout-aware cache-busting beyond that)."""
    existing = sorted(glob.glob(os.path.join(out_dir, "*.csv")))
    if len(existing) >= 15:
        # a --limit smoke-test run and a full run must never share a cache hit --
        # check row/column count against what THIS call actually expects, not
        # just file count (bit us twice: once from a --limit 50 run's CSVs
        # getting reused by a later full run, once from a pre-total_dim-fix
        # 192-wide grid getting reused after the fix to 64-wide).
        with open(existing[0]) as f:
            header = f.readline()
            n_rows = sum(1 for _ in f)
        n_cols = len(header.strip().split(",")) - 1  # minus "subject" column
        n_expected = _expected_n_paired(side, cohort, limit)
        w_expected = _expected_width(ckpt_path)
        if n_rows >= n_expected and n_cols == w_expected:
            print(f"[extract] {out_dir}: already has 15/15 grid CSVs "
                 f"({n_rows}/{n_expected} subjects, {n_cols}-dim), skipping", flush=True)
            return out_dir
        print(f"[extract] {out_dir}: existing grid is stale ({n_rows}/{n_expected} subjects, "
             f"{n_cols}-dim vs expected {w_expected}-dim), re-extracting", flush=True)
    env = dict(os.environ, STEER_NEURO_SIDE=side, STEER_NEURO_COHORT=cohort)
    cmd = [sys.executable, os.path.join(HERE, "extract_embeddings.py"),
           "--ckpt", ckpt_path, "--out_dir", out_dir, "--grid",
           "--batch_size", str(batch_size), "--num_workers", str(num_workers),
           "--device", device, "--readout", readout]
    if limit is not None:
        cmd += ["--limit", str(limit)]
    print(f"[extract] side={side} cohort={cohort} readout={readout} -> {out_dir}", flush=True)
    subprocess.run(cmd, env=env, check=True)
    return out_dir


def extract_reference(side, cohort, out_dir, device, batch_size, num_workers, limit=None):
    """Runs extract_reference_embeddings.py as a subprocess (mirrors
    extract_grid()) -- the frozen encoders' OWN (non-PRISM, non-LoRA)
    embeddings, side/cohort-aware via the same STEER_NEURO_SIDE/
    STEER_NEURO_COHORT env vars paired_dataset.py/encoders.py already read.
    Used to test whether the trained PRISM adapters are adding anything a
    plain frozen encoder wouldn't already give you on these tasks."""
    champo_csv = os.path.join(out_dir, "champollion_reference.csv")
    alma_csv = os.path.join(out_dir, "alma_reference_raw.csv")
    if os.path.exists(champo_csv) and os.path.exists(alma_csv):
        n_rows = sum(1 for _ in open(champo_csv)) - 1
        n_expected = _expected_n_paired(side, cohort, limit)
        if n_rows >= n_expected:
            print(f"[extract] {out_dir}: reference embeddings already present "
                 f"({n_rows}/{n_expected} subjects), skipping", flush=True)
            return out_dir
        print(f"[extract] {out_dir}: existing reference has only {n_rows}/{n_expected} "
             f"subjects, re-extracting", flush=True)
    env = dict(os.environ, STEER_NEURO_SIDE=side, STEER_NEURO_COHORT=cohort)
    cmd = [sys.executable, os.path.join(HERE, "extract_reference_embeddings.py"),
           "--out_dir", out_dir, "--batch_size", str(batch_size),
           "--num_workers", str(num_workers), "--device", device]
    if limit is not None:
        cmd += ["--limit", str(limit)]
    print(f"[extract] reference side={side} cohort={cohort} -> {out_dir}", flush=True)
    subprocess.run(cmd, env=env, check=True)
    return out_dir


def load_grid(grid_dir):
    """{lam_name: DataFrame(subject, 0..N-1)} for all CSVs in grid_dir.
    Subject IDs are whatever extract_embeddings.py wrote (its own
    bare_subs = strip 'sub-' convention) -- each task's own run_* function
    re-keys to its label file's id convention."""
    grid = {}
    for path in sorted(glob.glob(os.path.join(grid_dir, "prism_neuro_ukb_lam-*.csv"))):
        name = os.path.basename(path)[len("prism_neuro_ukb_lam-"):-len(".csv")]
        grid[name] = pd.read_csv(path, dtype={"subject": str})
    return grid


# ── Task 1: Prematurity ──────────────────────────────────────────────────────

def _prematurity_confounds():
    cf = pd.read_csv(PREMATURITY_CONFOUNDS, low_memory=False)
    cf = pd.get_dummies(cf, columns=["site_id_l"], prefix="", prefix_sep="", drop_first=True)
    income_df = pd.read_csv(PREMATURITY_INCOME)
    income_df["src_subject_id_clean"] = income_df["src_subject_id"].str.replace("_", "")
    income_df = income_df[["src_subject_id_clean", "income_continuous", "missing_income"]]
    cf["sex"] = cf["demo_sex_v2"].map({1.0: 0, 2.0: 1, 3.0: 1})
    cf.drop(columns=["demo_sex_v2"], inplace=True)
    cf["interview_age"] = cf["interview_age"].fillna(cf["interview_age"].median())
    mu, sd = cf["interview_age"].mean(), cf["interview_age"].std()
    cf["scan_age"] = (cf["interview_age"] - mu) / sd
    cf = cf.merge(income_df, on="src_subject_id_clean", how="left")
    site_cols = [c for c in cf.columns if re.match(r"^site", c)]
    keep = ["scan_age", "sex", "src_subject_id_clean", "income_continuous", "missing_income"] + site_cols
    return cf[[c for c in keep if c in cf.columns]]


def run_prematurity(emb_df, n_permutations=200, n_jobs=8, threshold=PREMATURITY_THRESHOLD, subjects_filter=None):
    """emb_df: subject (NDARINVxxxxxxx, no 'sub-' prefix -- extract_embeddings.py's
    own bare_subs convention) + numeric dim columns, ONE lambda point.
    subjects_filter: optional set of ID_clean values -- restricts to this subset
    AFTER the label merge (e.g. a persisted val/test split for a val-select,
    test-report protocol, see select_lambda_val_test.py). None = no restriction,
    original behavior."""
    emb = emb_df.rename(columns={c: f"dim_{c}" for c in emb_df.columns if c != "subject"}).copy()
    emb["ID_clean"] = emb["subject"].astype(str)

    labels_df = pd.read_csv(PREMATURITY_LABELS, low_memory=False)
    labels_df["src_subject_id"] = labels_df["src_subject_id"].str.replace("_", "")
    confounds_df = _prematurity_confounds()

    merged = emb.merge(labels_df, left_on="ID_clean", right_on="src_subject_id", how="inner")
    if subjects_filter is not None:
        merged = merged[merged["ID_clean"].isin(subjects_filter)].reset_index(drop=True)
    df = merged.merge(confounds_df, left_on="ID_clean", right_on="src_subject_id_clean",
                      how="inner", suffixes=("", "_cf"))
    df = df[df["prem_class"].isin([threshold, ">=37"])].copy()
    df["y"] = (df["prem_class"] == threshold).astype(int)

    n_pos, n_tot = int(df["y"].sum()), len(df)
    if n_pos < 5 or (n_tot - n_pos) < 5:
        return {"n": n_tot, "n_pos": n_pos, "skipped": "too few subjects in one class"}

    dim_cols = [c for c in df.columns if c.startswith("dim_")]
    conf_continuous = [c for c in ("scan_age", "income_continuous") if c in df.columns]
    conf_discrete = [c for c in ("missing_income", "sex") if c in df.columns]
    site_cols = [c for c in df.columns if re.match(r"^site\d+$", c)]
    conf_ols = conf_continuous + conf_discrete + site_cols

    def _fill_na(d, ref=None):
        out = d.copy().astype(float)
        for c in out.columns:
            med = (ref[c].median() if ref is not None else out[c].median())
            out[c] = out[c].fillna(med)
        return out

    y_all = df["y"].values.astype(int)
    X_all = df[dim_cols].astype(float).values
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    folds = []
    for train_idx, test_idx in outer.split(X_all, y_all):
        ctr = _fill_na(df.iloc[train_idx][conf_ols])
        cte = _fill_na(df.iloc[test_idx][conf_ols], ref=ctr)
        lr = LinearRegression().fit(ctr.values, X_all[train_idx])
        resid_tr = X_all[train_idx] - lr.predict(ctr.values)
        resid_te = X_all[test_idx] - lr.predict(cte.values)
        folds.append((train_idx, test_idx, resid_tr, resid_te))

    # global C tuning (mild leak, same as the reference script -- residualizes
    # everyone together just to pick one fixed_C, never used for the reported AUC)
    c_full = _fill_na(df[conf_ols])
    lr_full = LinearRegression().fit(c_full.values, X_all)
    X_resid_full = X_all - lr_full.predict(c_full.values)
    pipe = Pipeline([("scaler", StandardScaler()),
                     ("clf", LogisticRegression(solver="lbfgs", penalty="l2", max_iter=2000,
                                                class_weight="balanced", random_state=0))])
    inner_cv = StratifiedKFold(n_splits=min(5, n_pos, n_tot - n_pos), shuffle=True, random_state=0)
    grid = GridSearchCV(pipe, {"clf__C": [10 ** k for k in range(-3, 4)]}, cv=inner_cv,
                        scoring="roc_auc", refit=True, n_jobs=n_jobs, verbose=1)
    # verbose=1: sklearn's own per-fit progress line (35 fits: 7 C values x 5
    # inner folds) -- the gap that left run_prematurity silent right before
    # the permutation loop (confirmed 2026-09-09: on ALMA's 512-dim reference,
    # this step alone can run for minutes with zero visibility otherwise,
    # easy to mistake for a hang even though it's healthy computation).
    print(f"[prematurity] tuning C over {len(grid.param_grid['clf__C'])} values "
         f"x {inner_cv.get_n_splits()} inner folds on {X_resid_full.shape} data...", flush=True)
    grid.fit(X_resid_full, y_all)
    C_fixed = float(grid.best_params_["clf__C"])

    def _fit_score(Xtr, Xte, ytr, C):
        m = Pipeline([("scaler", StandardScaler()),
                     ("clf", LogisticRegression(solver="lbfgs", penalty="l2", C=C, max_iter=2000,
                                                class_weight="balanced", random_state=0))])
        m.fit(Xtr, ytr)
        return m.predict_proba(Xte)[:, 1]

    oof_scores, oof_true, auc_per_fold = [], [], []
    for (train_idx, test_idx, Xtr, Xte) in folds:
        ytr, yte = y_all[train_idx], y_all[test_idx]
        if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
            continue
        s = _fit_score(Xtr, Xte, ytr, C_fixed)
        oof_scores.append(s); oof_true.append(yte)
        auc_per_fold.append(roc_auc_score(yte, s))
    if not oof_true:
        return {"n": n_tot, "n_pos": n_pos, "skipped": "every fold was mono-class"}
    auc_obs = roc_auc_score(np.concatenate(oof_true), np.concatenate(oof_scores))

    rng = np.random.default_rng(0)

    def _one_perm(_):
        y_perm = rng.permutation(y_all)
        ps, pt = [], []
        for (train_idx, test_idx, Xtr, Xte) in folds:
            ytr_p, yte_p = y_perm[train_idx], y_perm[test_idx]
            if len(np.unique(ytr_p)) < 2 or len(np.unique(yte_p)) < 2:
                continue
            ps.append(_fit_score(Xtr, Xte, ytr_p, C_fixed)); pt.append(yte_p)
        if not pt:
            return np.nan
        return roc_auc_score(np.concatenate(pt), np.concatenate(ps))

    with tqdm_joblib("permutations", n_permutations):
        perm_scores = np.array(Parallel(n_jobs=n_jobs)(delayed(_one_perm)(i) for i in range(n_permutations)))
    perm_scores = perm_scores[~np.isnan(perm_scores)]
    pvalue = (np.sum(perm_scores >= auc_obs) + 1) / (perm_scores.size + 1)

    return {"n": n_tot, "n_pos": n_pos, "auc_mean": float(np.mean(auc_per_fold)),
           "auc_std": float(np.std(auc_per_fold)), "auc_oof": float(auc_obs),
           "fixed_C": C_fixed, "perm_pvalue": float(pvalue), "n_perms": int(perm_scores.size)}


# ── Task 2: Cognition ─────────────────────────────────────────────────────────

def _hcp_cog_meta():
    if not (os.path.exists(COG_SCORES) and os.path.exists(COG_SPLITS)):
        return None, None
    scores = pd.read_csv(COG_SCORES)
    scores["Subject"] = scores["Subject"].astype(str)
    part = pd.read_csv(COG_PARTICIPANTS, usecols=["Subject", "Gender"])
    part["Subject"] = part["Subject"].astype(str)
    part["sex"] = (part["Gender"] == "M").astype(float)
    restr = pd.read_csv(COG_RESTRICTED, usecols=["Subject", "Age_in_Yrs"])
    restr["Subject"] = restr["Subject"].astype(str)
    meta = (scores.merge(part[["Subject", "sex"]], on="Subject", how="inner")
                  .merge(restr, on="Subject", how="inner")
                  .rename(columns={"Age_in_Yrs": "age"})
                  .dropna(subset=[COG_BEHAVIOR, "age", "sex"])
                  .reset_index(drop=True))
    if COG_SUB_LIST and os.path.exists(COG_SUB_LIST):
        allowed = set(open(COG_SUB_LIST).read().split())
        meta = meta[meta["Subject"].isin(allowed)].reset_index(drop=True)
    else:
        print("[cognition] WARNING: COG_SUB_LIST (the 753-subject canonical population "
              "the split .mat was built over) not set/found -- training on the full "
              "unrestricted pool instead. See COG_SUB_LIST's comment for the leakage "
              "risk this skips guarding against.", flush=True)
    mat = loadmat(COG_SPLITS)
    folds_struct = mat["folds"]
    seeds = []
    for s in range(1, 61):
        seed = folds_struct[f"seed_{s}"][0, 0]
        subfold = seed["sub_fold"][0, 0]
        seed_folds = []
        for f in range(10):
            fold = subfold[f, 0]
            sl = fold["subject_list"]
            test_subs = {str(sl.flat[i].flat[0]) for i in range(sl.size)}
            seed_folds.append(test_subs)
        seeds.append(seed_folds)
    return meta, seeds


def run_cognition(emb_df, n_seeds=10, n_jobs=4, subjects_filter=None,
                  n_permutations=0, n_perm_seeds=5, perm_seed=0):
    """subjects_filter: optional set of Subject values -- restricts to this
    subset AFTER the label merge (val/test split protocol). None = no
    restriction, original behavior. The official 10-fold structure per seed
    still comes from the full 60-seed .mat; test_idx/train_idx just draw from
    a smaller pool when filtered (sub_to_idx lookups already skip missing
    subjects), no change needed to _one_seed itself.

    n_permutations: OFF by default (0) -- unlike run_prematurity, this task
    never had a real chance-level significance test, only cross-seed std
    (which measures consistency, not "could this r have happened by chance").
    Opt in via --n_permutations_cognition on the CLI. Real cost: each
    permutation reruns the seed-fold RidgeCV procedure, same order of
    magnitude as one full run_cognition() call -- so permutations use only
    n_perm_seeds folds each (default 5, not the full n_seeds), trading some
    precision for a permutation test that's actually affordable instead of
    n_permutations x as expensive as this function already is."""
    meta, splits = _hcp_cog_meta()
    if meta is None:
        return {"skipped": f"COG_SCORES/COG_SPLITS not accessible (blocked under /home/cm283129/) -- {COG_SCORES}"}
    splits = splits[:n_seeds]

    emb = emb_df.rename(columns={"subject": "Subject"})
    merged = emb.merge(meta, on="Subject", how="inner")
    if subjects_filter is not None:
        merged = merged[merged["Subject"].isin(subjects_filter)].reset_index(drop=True)
    if len(merged) < 20:
        return {"n": len(merged), "skipped": "too few subjects"}

    feat_cols = [c for c in emb.columns if c != "Subject"]
    sub_arr = merged["Subject"].values
    X_all = merged[feat_cols].values.astype(float)
    Y_all = merged[[COG_BEHAVIOR]].values.astype(float)
    cov_all = merged[["age", "sex"]].values.astype(float)
    sub_to_idx = {s: i for i, s in enumerate(sub_arr)}

    def _one_seed(seed_folds):
        fold_rs = []
        for test_subs in seed_folds:
            test_idx = np.array([sub_to_idx[s] for s in test_subs if s in sub_to_idx])
            train_idx = np.array([i for i, s in enumerate(sub_arr) if s not in test_subs])
            if len(test_idx) < 5 or len(train_idx) < 10:
                continue
            X_tr, X_te = X_all[train_idx], X_all[test_idx]
            Y_tr, Y_te = Y_all[train_idx], Y_all[test_idx]
            C_tr, C_te = cov_all[train_idx], cov_all[test_idx]
            Ctr = np.column_stack([np.ones(len(C_tr)), C_tr])
            Cte = np.column_stack([np.ones(len(C_te)), C_te])
            beta, _, _, _ = np.linalg.lstsq(Ctr, Y_tr, rcond=None)
            Y_tr_res, Y_te_res = Y_tr - Ctr @ beta, Y_te - Cte @ beta
            # alpha_per_target=True needs >=2 target columns to keep sklearn's
            # predict() 2-D -- with a single behavior (COG_BEHAVIOR) it silently
            # returns a 1-D array instead, so index accordingly rather than
            # assuming a fixed ndim (confirmed: single-target RidgeCV.predict()
            # is 1-D even though .fit() was given a (n,1) y).
            model = RidgeCV(alphas=COG_ALPHAS, cv=None, fit_intercept=True, alpha_per_target=True)
            model.fit(X_tr, Y_tr_res)
            Y_pred = model.predict(X_te)
            y_te = Y_te_res[:, 0]
            y_pr = Y_pred[:, 0] if Y_pred.ndim == 2 else Y_pred
            if np.std(y_te) < 1e-8 or np.std(y_pr) < 1e-8:
                continue
            fold_rs.append(pearsonr(y_te, y_pr)[0])
        return float(np.nanmean(fold_rs)) if fold_rs else np.nan

    with tqdm_joblib("cognition seeds", len(splits)):
        r_per_seed = np.array(Parallel(n_jobs=n_jobs, prefer="threads")(
            delayed(_one_seed)(sf) for sf in splits))
    valid = r_per_seed[~np.isnan(r_per_seed)]
    mean_r_obs = float(np.nanmean(r_per_seed)) if valid.size else float("nan")

    result = {"n": len(merged), "behavior": COG_BEHAVIOR,
             "mean_r": mean_r_obs,
             "std_r": float(np.nanstd(r_per_seed)) if valid.size else float("nan"),
             "n_seeds": int(valid.size)}

    if n_permutations > 0 and valid.size:
        perm_splits = splits[:n_perm_seeds]
        rng = np.random.default_rng(perm_seed)

        def _one_seed_perm(seed_folds, Y_shuffled):
            fold_rs = []
            for test_subs in seed_folds:
                test_idx = np.array([sub_to_idx[s] for s in test_subs if s in sub_to_idx])
                train_idx = np.array([i for i, s in enumerate(sub_arr) if s not in test_subs])
                if len(test_idx) < 5 or len(train_idx) < 10:
                    continue
                X_tr, X_te = X_all[train_idx], X_all[test_idx]
                Y_tr, Y_te = Y_shuffled[train_idx], Y_shuffled[test_idx]
                C_tr, C_te = cov_all[train_idx], cov_all[test_idx]
                Ctr = np.column_stack([np.ones(len(C_tr)), C_tr])
                Cte = np.column_stack([np.ones(len(C_te)), C_te])
                beta, _, _, _ = np.linalg.lstsq(Ctr, Y_tr, rcond=None)
                Y_tr_res, Y_te_res = Y_tr - Ctr @ beta, Y_te - Cte @ beta
                model = RidgeCV(alphas=COG_ALPHAS, cv=None, fit_intercept=True, alpha_per_target=True)
                model.fit(X_tr, Y_tr_res)
                Y_pred = model.predict(X_te)
                y_te = Y_te_res[:, 0]
                y_pr = Y_pred[:, 0] if Y_pred.ndim == 2 else Y_pred
                if np.std(y_te) < 1e-8 or np.std(y_pr) < 1e-8:
                    continue
                fold_rs.append(pearsonr(y_te, y_pr)[0])
            return float(np.nanmean(fold_rs)) if fold_rs else np.nan

        def _one_perm(_):
            Y_shuffled = Y_all[rng.permutation(len(Y_all))]
            r_seeds = [_one_seed_perm(sf, Y_shuffled) for sf in perm_splits]
            r_seeds = [r for r in r_seeds if not np.isnan(r)]
            return float(np.mean(r_seeds)) if r_seeds else np.nan

        with tqdm_joblib("cognition permutations", n_permutations):
            perm_means = np.array(Parallel(n_jobs=n_jobs)(delayed(_one_perm)(i) for i in range(n_permutations)))
        perm_means = perm_means[~np.isnan(perm_means)]
        pvalue = (np.sum(perm_means >= mean_r_obs) + 1) / (perm_means.size + 1)
        result["perm_pvalue"] = float(pvalue)
        result["n_perms"] = int(perm_means.size)
        result["n_perm_seeds"] = len(perm_splits)

    return result


# ── Task 3: Isomap ────────────────────────────────────────────────────────────

def run_isomap(emb_df, side, n_seeds=10, n_folds=10, n_jobs=4, subjects_filter=None):
    """Repeated K-fold CV, matching run_cognition()'s own structure exactly
    (see its _one_seed): each seed is a fresh random n_folds-way partition of
    the FULL isomap-labeled population (the official train_val/test split
    files are still used to define which subjects count as "the isomap
    population" -- their union -- but each seed re-partitions that same
    population itself rather than reusing the one fixed split). Every
    subject gets an out-of-fold prediction once per seed; mean_r is the
    across-target Pearson r on those pooled out-of-fold predictions.
    mean_r/std_r are then taken across seeds -- real retraining variance
    (n_seeds models actually refit per seed x n_folds), not a bootstrap of
    one fixed fit's predictions (see git history for that first attempt,
    replaced 2026-09-10 once cognition's own protocol was the clearer match)."""
    labels_path = ISOMAP_LABELS[side]
    train_val_path = ISOMAP_TRAIN_VAL_SPLIT[side]
    test_path = ISOMAP_TEST_SPLIT[side]
    if not all(os.path.exists(p) for p in (labels_path, train_val_path, test_path)):
        return {"skipped": f"isomap label/split files not found for side={side}"}

    labels = pd.read_csv(labels_path)
    labels["Subject"] = labels["Subject"].astype(str)
    target_cols = [c for c in labels.columns if re.match(rf"^Isomap_central_{side}_dim\d+$", c)]
    if not target_cols:
        return {"skipped": f"no Isomap_central_{side}_dim* columns found in {labels_path}"}

    def _read_split(path):
        with open(path) as f:
            return {line.strip().strip('"') for line in f if line.strip()}
    # union of the official train_val + test subject lists -- same population
    # as before, just no longer tied to that one specific partition of it.
    pop_subs = _read_split(train_val_path) | _read_split(test_path)

    emb = emb_df.rename(columns={"subject": "Subject"})
    merged = emb.merge(labels[["Subject"] + target_cols], on="Subject", how="inner")
    merged = merged[merged["Subject"].isin(pop_subs)].reset_index(drop=True)
    if subjects_filter is not None:
        merged = merged[merged["Subject"].isin(subjects_filter)].reset_index(drop=True)
    feat_cols = [c for c in emb.columns if c != "Subject"]
    n = len(merged)
    if n < 2 * n_folds:
        return {"n": n, "n_dims": len(target_cols), "skipped": "too few subjects for the requested n_folds"}

    X_all = merged[feat_cols].values.astype(float)
    Y_all = merged[target_cols].values.astype(float)

    def _mean_r(y_true, y_pred):
        rs = []
        for bi in range(y_true.shape[1]):
            y_te, y_pr = y_true[:, bi], y_pred[:, bi]
            if np.std(y_te) < 1e-8 or np.std(y_pr) < 1e-8:
                continue
            rs.append(pearsonr(y_te, y_pr)[0])
        return float(np.mean(rs)) if rs else float("nan")

    def _one_seed(seed):
        kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
        preds = np.full_like(Y_all, np.nan)
        for train_idx, test_idx in kf.split(X_all):
            # cv=None -> GCV (sklearn forbids explicit-cv + alpha_per_target
            # together); same choice run_cognition() makes for the same reason.
            model = RidgeCV(alphas=ISOMAP_ALPHAS, cv=None, fit_intercept=True, alpha_per_target=True)
            model.fit(X_all[train_idx], Y_all[train_idx])
            preds[test_idx] = model.predict(X_all[test_idx])
        return _mean_r(Y_all, preds)

    with tqdm_joblib("isomap seeds", n_seeds):
        r_per_seed = np.array(Parallel(n_jobs=n_jobs, prefer="threads")(
            delayed(_one_seed)(seed) for seed in range(n_seeds)))
    valid = r_per_seed[~np.isnan(r_per_seed)]
    return {"n": n, "n_dims": len(target_cols),
           "mean_r": float(np.nanmean(r_per_seed)) if valid.size else float("nan"),
           "std_r": float(np.nanstd(r_per_seed)) if valid.size else float("nan"),
           "n_seeds": int(valid.size)}


# ── Driver ─────────────────────────────────────────────────────────────────────

RESULT_FIELDS = ["config", "task", "side", "lam", "n", "n_pos", "n_train", "n_test", "n_dims",
                 "metric_name", "metric_mean", "metric_std", "p_value", "n_folds_or_seeds", "skipped"]


def _row(config, task, side, lam, res, metric_name):
    row = {k: None for k in RESULT_FIELDS}
    row.update(config=config, task=task, side=side, lam=lam, metric_name=metric_name)
    row["n"] = res.get("n")
    row["n_pos"] = res.get("n_pos")
    row["n_train"] = res.get("n_train")
    row["n_test"] = res.get("n_test")
    row["n_dims"] = res.get("n_dims")
    row["skipped"] = res.get("skipped")
    if task == "prematurity":
        row["metric_mean"], row["metric_std"] = res.get("auc_oof"), res.get("auc_std")
        row["p_value"] = res.get("perm_pvalue")
        row["n_folds_or_seeds"] = res.get("n_perms")
    elif task == "cognition":
        row["metric_mean"], row["metric_std"] = res.get("mean_r"), res.get("std_r")
        row["n_folds_or_seeds"] = res.get("n_seeds")
        row["p_value"] = res.get("perm_pvalue")  # only set when --n_permutations_cognition > 0
    elif task == "isomap":
        row["metric_mean"], row["metric_std"] = res.get("mean_r"), res.get("std_r")
        row["n_folds_or_seeds"] = res.get("n_seeds")
    return row


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    p.add_argument("--ckpt", action="append", default=[],
                   help="repeatable. A checkpoint .pt file, OR a directory -- every "
                        "prism_neuro_final.pt found recursively under it is probed "
                        "(e.g. --ckpt results/Output_prism_neuro/sc_left/bottleneck/ "
                        "picks up every alpha_alma run under that scope in one go). "
                        "Not required if --reference is set and --ckpt is omitted entirely.")
    p.add_argument("--reference", action="store_true",
                   help="also (or only, if --ckpt is omitted) probe the frozen encoders' "
                        "OWN embeddings (no PRISM/LoRA at all) as Champollion_reference/ "
                        "ALMA_raw_reference -- the control for whether trained PRISM "
                        "adapters add anything over the plain pretrained encoders.")
    p.add_argument("--side", choices=["left", "right"], default="left",
                   help="side for --reference (checkpoints auto-detect their own side; "
                        "reference embeddings have no checkpoint to detect it from)")
    p.add_argument("--task", choices=["prematurity", "cognition", "isomap", "all"], default="all")
    p.add_argument("--readout", choices=["dim", "dim_pca"], default="dim",
                   help="passed through to extract_embeddings.py --readout. 'dim_pca' "
                        "fits per-lambda PCA on this extraction's own cohort instead of "
                        "keeping raw first-d_b coordinates for mixed grid points (see "
                        "simplex.dim_readout_pca) -- only affects --ckpt configs, has no "
                        "effect on --reference (that path never calls dim_readout at all). "
                        "Grid cache dir and CSV 'config' label both get a '+pca' suffix so "
                        "results/caches never collide with a 'dim' run of the same checkpoint.")
    p.add_argument("--out_csv", default=os.path.join(HERE, "results", "external_probe.csv"))
    p.add_argument("--limit", type=int, default=None, help="subject-count cap on extraction, for smoke tests")
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--num_workers", type=int, default=4)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--n_permutations", type=int, default=200,
                   help="prematurity permutation-test count (reference script default is 1000; "
                        "reduced here for practical runtime -- raise it for a final reported number")
    p.add_argument("--n_seeds", type=int, default=10,
                   help="seed count for BOTH cognition (reference script default is 60; reduced "
                        "here for practical runtime) and isomap (repeated K-fold CV, matching "
                        "cognition's own protocol -- see run_isomap's docstring). Each seed is a "
                        "fresh n_folds-way CV partition, model refit per fold; mean_r/std_r are "
                        "then taken across seeds -- real retraining variance, not a bootstrap.")
    p.add_argument("--n_permutations_cognition", type=int, default=0,
                   help="OFF by default (0) -- opt-in permutation test for cognition's mean_r "
                        "(the reported std_r only measures cross-seed consistency, NOT whether "
                        "the correlation could have happened by chance; prematurity already had "
                        "this via run_prematurity, cognition never did until 2026-09-16). Each "
                        "permutation reruns a cheap n_perm_seeds-fold version of the seed-fold "
                        "procedure (see run_cognition's own docstring) -- a few hundred is "
                        "usually enough for a p-value, e.g. 200-1000.")
    p.add_argument("--n_jobs", type=int, default=8,
                   help="threads/processes used WITHIN a single (config, task, lambda) "
                        "evaluation's own permutation-test/seed-loop")
    p.add_argument("--outer_jobs", type=int, default=1,
                   help="how many (config, task, lambda) evaluations to run CONCURRENTLY "
                        "(default 1 = sequential, current/original behavior). Each still "
                        "uses its own --n_jobs internally, so total cores used is roughly "
                        "outer_jobs * n_jobs -- this machine has 96 cores shared with ~65 "
                        "other users, so keep that product well under 96 (e.g. "
                        "--outer_jobs 4 --n_jobs 4 = 16 cores) rather than maxing it out. "
                        "Safe to raise now that OMP/MKL/OPENBLAS threads are pinned to 1 "
                        "(see the top of this file) -- without that pinning this would "
                        "reproduce the exact thread-oversubscription bug found 2026-09-09.")
    return p.parse_args()


def resolve_checkpoints(ckpt_args):
    """Each --ckpt value can be a checkpoint file directly, OR a directory --
    in which case every prism_neuro_final.pt found recursively under it is
    used (same auto-discovery run_full_eval.py's find_checkpoints() does).
    Lets you just point this script at a scope/hyperparameter directory
    (e.g. results/Output_prism_neuro/sc_left/bottleneck/) instead of having
    to spell out each dated run's exact .pt path."""
    resolved = []
    for c in ckpt_args:
        if os.path.isdir(c):
            found = sorted(glob.glob(os.path.join(c, "**", "prism_neuro_final.pt"), recursive=True))
            if not found:
                print(f"[warn] no prism_neuro_final.pt found under {c}, skipping", flush=True)
            resolved.extend(found)
        else:
            resolved.append(c)
    return resolved


def _eval_one(task, emb_df, side, n_permutations, n_jobs, n_seeds, n_permutations_cognition=0):
    """Explicit params rather than an argparse.Namespace so this is directly
    submittable to a ProcessPoolExecutor (module-level + picklable args) for
    --outer_jobs>1, not just callable in-process."""
    if task == "prematurity":
        res = run_prematurity(emb_df, n_permutations=n_permutations, n_jobs=n_jobs)
        metric_name = "auc_oof"
    elif task == "cognition":
        res = run_cognition(emb_df, n_seeds=n_seeds, n_jobs=n_jobs, n_permutations=n_permutations_cognition)
        metric_name = "pearson_r"
    else:
        # n_seeds shared with cognition -- run_isomap() now uses the exact
        # same repeated-K-fold-CV protocol, so one CLI knob covers both.
        res = run_isomap(emb_df, side, n_seeds=n_seeds, n_jobs=n_jobs)
        metric_name = "pearson_r"
    return res, metric_name


def main():
    args = parse_args()
    if not args.ckpt and not args.reference:
        raise SystemExit("nothing to do -- pass --ckpt and/or --reference")
    tasks = ["prematurity", "cognition", "isomap"] if args.task == "all" else [args.task]
    ckpts = resolve_checkpoints(args.ckpt)
    if args.ckpt:
        print(f"resolved {len(args.ckpt)} --ckpt argument(s) -> {len(ckpts)} checkpoint(s) to probe", flush=True)

    # Written incrementally (one row per (config, task, lam), flushed
    # immediately) so a kill partway through a long multi-config/multi-task
    # run never loses already-computed rows. Resumable: rerunning the exact
    # same command skips whatever's already in --out_csv rather than
    # recomputing it -- same pattern eval_downstream.py already uses, ported
    # here 2026-09-09 once it became clear a full config x 15-lambda x
    # 3-task sweep can run for many hours.
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    done = set()
    header_written = [False]  # mutable cell: list of one bool, so _emit's closure can flip it after the first real write
    if os.path.exists(args.out_csv):
        prior = pd.read_csv(args.out_csv, dtype={"lam": str})
        done = set(zip(prior["config"], prior["task"], prior["lam"].fillna("None")))
        header_written[0] = len(prior) > 0
        print(f"[resume] {len(done)} (config, task, lam) rows already in {args.out_csv}, skipping those", flush=True)
    out_f = open(args.out_csv, "a")

    def _emit(config, task, side, lam, res, metric_name):
        key = (config, task, str(lam) if lam is not None else "None")
        if key in done:
            print(f"  [{task}] {config} lam={lam}: already done, skipping", flush=True)
            return
        row = _row(config, task, side, lam, res, metric_name)
        pd.DataFrame([row]).to_csv(out_f, index=False, header=not header_written[0])
        out_f.flush()
        header_written[0] = True

    # Phase 1 (always sequential -- GPU-bound, and already fast): make sure
    # every grid/reference is extracted, and build one flat list of every
    # still-outstanding (config, task, side, lam, emb_df) evaluation. Phase 2
    # below is what actually gets parallelised, since evaluation (pure CPU
    # sklearn work) is where the real time goes at scale, not extraction.
    work_items = []  # (config, task, side, lam, emb_df)
    readout_suffix = "" if args.readout == "dim" else f"+{args.readout.split('_', 1)[1]}"  # "dim_pca" -> "+pca"
    for ckpt_path in ckpts:
        config = os.path.basename(os.path.dirname(ckpt_path)) + readout_suffix
        side = detect_side(ckpt_path)
        print(f"\n=== {ckpt_path} (side={side}, readout={args.readout}) ===", flush=True)

        for task in tasks:
            cohort = TASK_COHORT[task]
            grid_dir_name = f"embeddings_{cohort}_grid" + ("" if args.readout == "dim" else f"_{args.readout}")
            grid_dir = os.path.join(os.path.dirname(ckpt_path), grid_dir_name)
            grid_dir = extract_grid(ckpt_path, side, cohort, grid_dir, args.device,
                                    args.batch_size, args.num_workers, args.limit, args.readout)
            grid = load_grid(grid_dir)
            for lam, emb_df in grid.items():
                if (config, task, str(lam)) not in done:
                    work_items.append((config, task, side, lam, emb_df))

    if args.reference:
        side = args.side
        print(f"\n=== reference encoders (side={side}, no PRISM/LoRA) ===", flush=True)
        for task in tasks:
            cohort = TASK_COHORT[task]
            ref_dir = os.path.join(HERE, "results", f"reference_embeddings_{side}_{cohort}")
            ref_dir = extract_reference(side, cohort, ref_dir, args.device,
                                        args.batch_size, args.num_workers, args.limit)
            champo_df = pd.read_csv(os.path.join(ref_dir, "champollion_reference.csv"), dtype={"subject": str})
            alma_df = pd.read_csv(os.path.join(ref_dir, "alma_reference_raw.csv"), dtype={"subject": str})
            for config, emb_df in (("Champollion_reference", champo_df), ("ALMA_raw_reference", alma_df)):
                if (config, task, "None") not in done:
                    work_items.append((config, task, side, None, emb_df))

    print(f"\n{len(work_items)} (config, task, lambda) evaluations to run "
         f"(outer_jobs={args.outer_jobs}, n_jobs per job={args.n_jobs})", flush=True)

    # Phase 2: sequential (outer_jobs=1, original behavior) or dispatched
    # across a process pool -- either way, _emit() (writing + resumability)
    # only ever runs in THIS process, so concurrent workers never touch the
    # CSV directly and there's no write-race to worry about.
    if args.outer_jobs <= 1:
        for i, (config, task, side, lam, emb_df) in enumerate(work_items, 1):
            print(f"  [{i}/{len(work_items)}] [{task}] {config} lam={lam} ...", flush=True)
            res, metric_name = _eval_one(task, emb_df, side, args.n_permutations, args.n_jobs, args.n_seeds, args.n_permutations_cognition)
            if res.get("skipped"):
                print(f"    skipped: {res['skipped']}", flush=True)
            else:
                print(f"    {res}", flush=True)
            _emit(config, task, side, lam, res, metric_name)
    else:
        with ProcessPoolExecutor(max_workers=args.outer_jobs) as pool:
            futures = {
                pool.submit(_eval_one, task, emb_df, side, args.n_permutations, args.n_jobs, args.n_seeds, args.n_permutations_cognition):
                    (config, task, side, lam)
                for config, task, side, lam, emb_df in work_items
            }
            for i, fut in enumerate(as_completed(futures), 1):
                config, task, side, lam = futures[fut]
                res, metric_name = fut.result()
                if res.get("skipped"):
                    print(f"  [{i}/{len(work_items)}] [{task}] {config} lam={lam}: skipped: {res['skipped']}", flush=True)
                else:
                    print(f"  [{i}/{len(work_items)}] [{task}] {config} lam={lam}: {res}", flush=True)
                _emit(config, task, side, lam, res, metric_name)

    out_f.close()
    print(f"\nsaved -> {args.out_csv} (written incrementally, resumable if interrupted)")


if __name__ == "__main__":
    main()

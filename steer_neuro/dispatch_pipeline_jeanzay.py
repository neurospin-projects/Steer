"""Dispatches the full prism_neuro evaluation as many small, independently-
parallel Jean-Zay SLURM jobs: one extraction job per checkpoint missing its
15-point grid embeddings, and one eval job per (embedding config, label)
pair -- 15 checkpoints + 3 references, x 2 labels = up to 36 eval jobs, each
covering just ITS OWN config, so they all run at once instead of one big job
working through everything sequentially. A checkpoint's two eval jobs
(handedness, interruption) depend only on THAT checkpoint's own extraction
job (via SLURM --dependency), not on every other checkpoint's -- so anything
already extracted starts evaluating immediately.

Already-complete work is skipped, not resubmitted: a checkpoint with a full
grid isn't re-extracted, and a (config, label) whose per-config result file
already has all its rows isn't re-evaluated.

Run this on the Jean-Zay LOGIN NODE (it only calls sbatch, no compute of its
own):
  python3 dispatch_pipeline_jeanzay.py

Once squeue shows everything finished, combine the per-config results into
final tables with:
  python3 merge_eval_results.py --label both
"""
import glob
import os
import subprocess

from run_full_eval import find_checkpoints

CODE_ROOT = "/lustre/fsn1/projects/rech/miu/ulq59dy"
OUTPUT_ROOT = os.path.join(CODE_ROOT, "Output_prism_neuro")
PRISM_DIR = os.path.join(CODE_ROOT, "prism_neuro")
PER_CONFIG_DIR = os.path.join(PRISM_DIR, "results", "per_config")
REFERENCE_DIR = os.path.join(PRISM_DIR, "results", "reference_embeddings")  # OUR computed embeddings
DATA_DIR = os.path.join(PRISM_DIR, "data")  # external inputs we don't generate (labels, ALMA's own curated baseline)
# Champollion_reference/ALMA_raw_reference are OUR OWN computed output (via
# extract_reference_embeddings.py) -> results/reference_embeddings/. ALMA_baseline
# is an external, pre-existing curated embedding we didn't generate -> data/,
# same category as the label files. Both need copies already rsynced up from
# neurospin (unreachable from Jean Zay compute nodes) before this runs.
LABELS = ("handedness", "interruption")


def build_configs():
    """[(name, kind, path, ckpt_dir), ...] -- kind in {"dir","csv"}. ckpt_dir
    is None for reference configs (nothing to extract for those)."""
    configs = []
    for name, ckpt_dir, _ in find_checkpoints(OUTPUT_ROOT):
        configs.append((name, "dir", os.path.join(ckpt_dir, "embeddings_ukb_grid"), ckpt_dir))
    configs.append(("Champollion_reference", "csv", os.path.join(REFERENCE_DIR, "champollion_reference.csv"), None))
    configs.append(("ALMA_raw_reference", "csv", os.path.join(REFERENCE_DIR, "alma_reference_raw.csv"), None))
    configs.append(("ALMA_baseline", "csv", os.path.join(DATA_DIR, "alma_baseline.csv"), None))
    return configs


def sbatch(script_and_args, dependency=None):
    """Returns the job id, or None on failure -- NEVER raises, so one bad
    submission (e.g. a rejected account/QOS) can't abort every other
    independent job still waiting to be submitted. Prints sbatch's own
    stdout/stderr on failure so the real rejection reason is visible instead
    of a bare Python traceback."""
    cmd = ["sbatch", "--parsable"]
    if dependency:
        cmd.append(f"--dependency=afterok:{dependency}")
    cmd += script_and_args
    result = subprocess.run(cmd, cwd=PRISM_DIR, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  [FAILED] sbatch {' '.join(script_and_args)}", flush=True)
        if result.stdout.strip():
            print(f"    stdout: {result.stdout.strip()}", flush=True)
        if result.stderr.strip():
            print(f"    stderr: {result.stderr.strip()}", flush=True)
        return None
    return result.stdout.strip()


def n_expected(kind):
    return 15 if kind == "dir" else 1


def already_done(out_csv, expected_n, newer_than=None):
    """newer_than: the checkpoint's own mtime (dir kind only) -- if the result
    file is OLDER than its checkpoint, the checkpoint was retrained since
    that result was computed (e.g. a corrupted-checkpoint rerun reusing the
    same descriptive label) and must be redone, not skipped. This is checked
    by mtime, not by identity, because results are named by label alone, and
    a label can outlive the specific checkpoint that produced it."""
    if not os.path.exists(out_csv):
        return False
    if newer_than is not None and os.path.getmtime(out_csv) < newer_than:
        return False
    with open(out_csv) as f:
        return sum(1 for _ in f) - 1 >= expected_n  # minus header


def main():
    os.makedirs(PER_CONFIG_DIR, exist_ok=True)
    os.makedirs(os.path.join(PRISM_DIR, "logs"), exist_ok=True)  # every #SBATCH --output=logs/... needs this to pre-exist
    configs = build_configs()
    n_ckpts = sum(1 for c in configs if c[1] == "dir")
    print(f"discovered {len(configs)} embedding configs ({n_ckpts} checkpoints + "
          f"{len(configs) - n_ckpts} references)")

    print("\n--- extraction (parallel, one job per checkpoint missing its grid) ---")
    extraction_job = {}
    n_extract_failed = 0
    for name, kind, path, ckpt_dir in configs:
        if kind != "dir":
            continue
        n = len(glob.glob(os.path.join(path, "*.csv")))
        if n >= 15:
            continue
        rel = os.path.relpath(ckpt_dir, OUTPUT_ROOT)
        job_id = sbatch(["extract_grid_jeanzay.slurm", rel])
        if job_id is None:
            n_extract_failed += 1
            continue
        print(f"  {name}: {n}/15 -> job {job_id}")
        extraction_job[ckpt_dir] = job_id
    if not extraction_job and n_extract_failed == 0:
        print("  (none -- every checkpoint already has its complete grid)")

    print("\n--- evaluation (parallel, one job per config x label) ---")
    n_submitted = n_skipped = n_eval_failed = n_stale = 0
    for name, kind, path, ckpt_dir in configs:
        dep = extraction_job.get(ckpt_dir) if kind == "dir" else None
        ckpt_mtime = None
        if kind == "dir":
            ckpt_path = os.path.join(ckpt_dir, "prism_neuro_final.pt")
            if os.path.exists(ckpt_path):
                ckpt_mtime = os.path.getmtime(ckpt_path)
        for label in LABELS:
            out_csv = os.path.join(PER_CONFIG_DIR, f"{label}_{name}.csv")
            if os.path.exists(out_csv) and ckpt_mtime is not None and os.path.getmtime(out_csv) < ckpt_mtime:
                print(f"  [stale] {label}/{name}: result predates its checkpoint -- redoing", flush=True)
                n_stale += 1
            if already_done(out_csv, n_expected(kind), newer_than=ckpt_mtime):
                n_skipped += 1
                continue
            job_id = sbatch(["eval_one_config_jeanzay.slurm", label, name, kind, path, out_csv], dependency=dep)
            if job_id is None:
                n_eval_failed += 1
                continue
            suffix = f" (after extraction job {dep})" if dep else ""
            print(f"  {label}/{name} -> job {job_id}{suffix}")
            n_submitted += 1

    print(f"\n{n_submitted} eval jobs submitted ({n_stale} of those were stale results redone), "
          f"{n_skipped} already complete and skipped, "
          f"{n_eval_failed} eval + {n_extract_failed} extraction submissions FAILED (see [FAILED] lines above).")
    print("Track with: squeue -u $USER")
    print("Once everything finishes: python3 merge_eval_results.py --label both")
    print("If anything failed above, fix the cause and just rerun this script -- already-submitted/"
          "completed work is skipped, only the failures get retried.")


if __name__ == "__main__":
    main()

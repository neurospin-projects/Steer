"""
Summarize MultiBench Pareto-SSL probe results into tables.

Scans a results directory for all probe_validation.json and probe_fewshot.json files,
parses them, and prints two tables:
  1. Validation — Test Top-1 Acc (%) + best λ
  2. Few-shot   — mean±std Top-1 Acc (%) for K∈{5,10,20,50}

Usage:
  # On Jean Zay (after probing):
  python pareto_ssl/multibench/summarize_results.py \
      --results_dir $SCRATCH/Output/probe/multibench

  # On neurospin (after rsyncing results back):
  python pareto_ssl/multibench/summarize_results.py \
      --results_dir pareto_ssl/multibench/results/probe

  # Save to CSV:
  python pareto_ssl/multibench/summarize_results.py \
      --results_dir $SCRATCH/Output/probe/multibench --save_csv
"""

import argparse
import contextlib
import io
import json
import os
from pathlib import Path

# ── Pretty name helpers ───────────────────────────────────────────────────────
APPROACH_NAME    = {1: "MeanPool", 2: "Transformer", 3: "DualFiLM", 4: "LoRA", 5: "LoRA-Enc"}
LORA_BRANCH_NAME = {2: "linear", 3: "curve"}   # approaches 4/5
METHOD_SHORT  = {
    "simclr_single_per_batch": "SimCLR",
    "factorcl_warmup":         "FactorCL-W",
    "factorcl":                "FactorCL",
    "gmc":                     "GMC",
    "comm":                    "CoMM",
}
FEWSHOT_K = [5, 10, 20, 50]


def _find_jsons(results_dir: str):
    """Walk results_dir and collect all probe_*.json files with parsed path metadata."""
    found = []
    for root, _, files in os.walk(results_dir):
        for fname in files:
            if fname.startswith("probe_") and fname.endswith(".json"):
                fpath = os.path.join(root, fname)
                try:
                    with open(fpath) as f:
                        data = json.load(f)
                    found.append((fpath, data))
                except Exception as e:
                    print(f"  [warn] Could not read {fpath}: {e}")
    return found


def _infer_meta(fpath: str, data: dict):
    """Extract dataset / approach / method / film_mode / seed from path or JSON."""
    dataset  = data.get("dataset", "?")
    approach = data.get("approach", "?")

    parts  = Path(fpath).parent.name
    method = "?"
    # check longer names first so "factorcl_warmup" isn't matched by "factorcl"
    for m in sorted(METHOD_SHORT, key=len, reverse=True):
        if m in parts:
            method = m
            break

    seed = "?"
    for p in parts.split("_"):
        if p.startswith("seed"):
            seed = p.replace("seed", "")

    # "filmpalora_proj" must be tested BEFORE the shorter film tags so it is not
    # mis-parsed (approach 1/2 PaLoRA-style four-head output mixture).
    if "filmsimplex6h" in parts:
        film_mode = "simplex6h"
    elif "filmsimplex4h_norm" in parts:
        film_mode = "simplex4h_norm"
    elif "filmsimplex4h" in parts:
        film_mode = "simplex4h"
    elif "filmsimplex" in parts:
        film_mode = "simplex"
    elif "filmpalora_proj" in parts:
        film_mode = "palora_proj"
    elif "filmpalora_enc" in parts:
        film_mode = "palora_enc"
    elif "filmfull" in parts:
        film_mode = "full"
    elif "filmtoken" in parts:
        film_mode = "token"
    elif "filmnone" in parts:
        film_mode = "none"
    elif "filmproj" in parts:
        film_mode = "proj"
    elif "filmlora" in parts:
        film_mode = "lora"
    else:
        film_mode = "legacy"

    # parse ablation tag — match known tags explicitly
    # if no tag found but film_mode was detected, treat as "base" (pre-tag run)
    # if no film_mode either, it is a fully legacy run — skip it
    # NOTE: "fix8" must precede "base" — fix8 run dirs are named
    # ..._loralinear_fix8_base_seed42, so a "base" match would shadow it and make
    # fix8 runs indistinguishable from the base runs in every table.
    # α-sweep variants are named ..._fix8_a20_base_... — list them before plain
    # "fix8" so the α is kept in the ablation label instead of being swallowed.
    KNOWN_TAGS = ("wv2_hlr5", "wv2", "hlr5", "fix1soft", "fix1", "fix23",
                  "fix9", "fix8_a4", "fix8_a20", "fix8_a40", "fix8_a16", "fix8_a32", "fix8",
                  "fix7", "fix6", "fix2", "fix3_r64", "fix3", "prenorm", "base")
    abl_tag = None
    for t in KNOWN_TAGS:
        if f"_{t}_" in parts or parts.endswith(f"_{t}"):
            abl_tag = t
            break
    if abl_tag is None:
        if film_mode == "legacy":
            abl_tag = "legacy"
        else:
            abl_tag = "base"

    arch = "comm_based" if ("_cb" in parts or "comm_based" in parts) else "factorcl_based"

    lora_layers = 3
    if "_ll1" in parts:
        lora_layers = 1
    elif "_ll2" in parts:
        lora_layers = 2

    return dataset, approach, method, film_mode, seed, abl_tag, arch, lora_layers


def _lamstr(lam, p=1):
    """Format a preference for printing: scalar λ, or a simplex tuple.

    The simplex stores each grid point as a 3-vector, so any "{lam:.1f}" site
    raises TypeError on those runs. That killed the summary partway through —
    after the validation table had printed, so the crash looked like "simplex is
    missing from the later sections" rather than an error in formatting.
    """
    if isinstance(lam, (tuple, list)):
        return "(" + ",".join(f"{float(c):.2f}" for c in lam) + ")"
    try:
        return f"{float(lam):.{p}f}"
    except (TypeError, ValueError):
        return str(lam)


def _col(s, w):
    return str(s).ljust(w)


def _print_table(headers, rows):
    widths = [max(len(str(h)), max((len(str(r[i])) for r in rows), default=0))
              for i, h in enumerate(headers)]
    sep = "+" + "+".join("-" * (w + 2) for w in widths) + "+"
    def _row(cells):
        return "|" + "|".join(f" {str(c).ljust(w)} " for c, w in zip(cells, widths)) + "|"
    print(sep)
    print(_row(headers))
    print(sep)
    for r in rows:
        print(_row(r))
    print(sep)


@contextlib.contextmanager
def _section(show):
    if show:
        yield
    else:
        with contextlib.redirect_stdout(io.StringIO()):
            yield


def summarize(results_dir: str, save_csv: bool, film_filter: str = None, dataset_filter: str = None, modality_only: bool = False, method_filter: str = None, approach_filter: int = None, ablation_filter: str = None, arch_filter: str = None, sections: set = None, aggregate_seeds: bool = False, per_seed: bool = False, branch_filter: str = None):
    all_files = _find_jsons(results_dir)
    if not all_files:
        print(f"No probe_*.json files found under {results_dir}")
        return

    val_rows        = []
    modality_rows   = []
    fewshot_rows    = []
    fixed_rows      = []
    cka_rows        = []
    cka_curve_rows  = []
    cka_matrix_rows = []  # (meta, mat_overall, curvature)

    for fpath, data in sorted(all_files, key=lambda x: x[0]):
        dataset, approach, method, film_mode, seed, abl_tag, arch, lora_layers = _infer_meta(fpath, data)
        if film_mode == "legacy":
            continue
        if dataset_filter and dataset.lower() != dataset_filter.lower():
            continue
        if film_filter and film_mode != film_filter:
            continue
        if method_filter and method != method_filter:
            continue
        if approach_filter is not None and approach != approach_filter:
            continue
        if ablation_filter and abl_tag != ablation_filter:
            continue
        if arch_filter and arch_filter != "all" and arch != arch_filter:
            continue
        ap_name  = APPROACH_NAME.get(approach, f"ap{approach}")
        branch_name = None
        if approach in (4, 5):
            branches = data.get("lora_branches", None)
            if branches is None:
                _path_str = fpath.lower()
                if "loracurve" in _path_str or "lora_curve" in _path_str:
                    branches = 3
                else:
                    branches = 2  # old runs + loralinear tag → both are linear
            branch_name = LORA_BRANCH_NAME.get(branches, str(branches))
            ll_tag = f"-ll{lora_layers}" if lora_layers != 3 else ""
            # approach 5 + palora_enc = λ-conditioned LoRA encoder + 4 separate heads;
            # name it distinctly so it does not read like a plain ap4 LoRA head run.
            #
            # The SAME hazard applies to every other approach-5 film mode: ap4 and
            # ap5 both produced "LoRA-linear", and the aggregation key does not
            # include the approach, so their seeds were silently pooled into one
            # row (e.g. N=10 for a 5-seed run). They are different architectures —
            # ap4 keeps a λ-blind encoder, ap5 conditions the encoder too — so the
            # "-enc" suffix keeps them apart. ap4 names are unchanged, so existing
            # tables still read the same.
            if approach == 5 and film_mode == "palora_enc":
                ap_name = "palora_enc_4h"
            elif approach == 5:
                ap_name = f"LoRA-{branch_name}{ll_tag}-enc"
            else:
                ap_name = f"LoRA-{branch_name}{ll_tag}"
        if branch_filter and branch_filter != "all":
            if branch_name != branch_filter:
                continue
        mth_name = METHOD_SHORT.get(method, method)
        mode     = data.get("mode", "?")

        if mode in ("validation", "validation_cv"):
            best_lam = data.get("best_lambda", "?")
            test_acc = data.get("test_top1_acc", "?")
            lambdas  = data.get("lambdas", [])
            # validation_cv reports the val curve as mean-per-λ (val_acc_mean_pct);
            # plain validation reports a single 80/20-split curve (val_acc_pct).
            val_accs = data.get("val_acc_mean_pct", []) if mode == "validation_cv" else data.get("val_acc_pct", [])
            modality = data.get("modality", "both")
            acc2_nn  = (data.get("acc2") or {}).get("non_neutral")   # mosi/mosei only
            row = {
                "Dataset":      dataset.upper(),
                "Encoder":      ap_name,
                "Method":       mth_name,
                "Film":         film_mode,
                "Ablation":     abl_tag,
                "Mode":         mode,
                "Best λ":       best_lam,
                "Test Acc (%)": f"{test_acc:.2f}" if isinstance(test_acc, float) else test_acc,
                "Acc2-nn (%)":  f"{acc2_nn:.2f}" if isinstance(acc2_nn, (int, float)) else "—",
                "_lambdas":     lambdas,
                "_val_accs":    val_accs,
                "_seed":        seed,
                "_approach":    approach,
            }
            if modality != "both":
                row["Modality"] = modality
                modality_rows.append(row)
            else:
                val_rows.append(row)

        elif mode == "cka_curve":
            curve = data.get("curve", [])
            if curve:
                first, last = curve[0], curve[-1]
                delta = last["cka_overall"] - first["cka_overall"]
                import numpy as _np
                std   = float(_np.std([c["cka_overall"] for c in curve]))
                trend = "GROWING" if delta > 0.05 else "SHRINKING" if delta < -0.05 else "STABLE"
                osc   = "HIGH" if std > 0.08 else "MED" if std > 0.04 else "LOW"
                cka_curve_rows.append([
                    dataset.upper(), ap_name, mth_name,
                    str(len(curve)),
                    f"{first['cka_overall']:.4f}",
                    f"{last['cka_overall']:.4f}",
                    f"{delta:+.4f}",
                    f"{std:.4f}",
                    f"{trend} / osc={osc}",
                ])

        elif mode == "cka":
            cka_rows.append([
                dataset.upper(), ap_name, mth_name, film_mode, abl_tag,
                f"{data.get('cka_vision',  '?'):.4f}" if isinstance(data.get('cka_vision'),  float) else "?",
                f"{data.get('cka_text',    '?'):.4f}" if isinstance(data.get('cka_text'),    float) else "?",
                f"{data.get('cka_overall', '?'):.4f}" if isinstance(data.get('cka_overall'), float) else "?",
                data.get("interpretation", "?")[:40],
            ])

        elif mode == "cka_matrix":
            mat_all = data.get("matrix_overall", [])
            grid = data.get("lam_grid", [0.0, 0.25, 0.5, 0.75, 1.0])
            curvature = data.get("curvature_indicator", None)
            if mat_all:
                cka_matrix_rows.append({
                    "dataset": dataset.upper(), "ap_name": ap_name,
                    "method": mth_name, "film": film_mode, "ablation": abl_tag,
                    "grid": grid, "seed": seed,
                    "mat_v":   data.get("matrix_vision", []),
                    "mat_t":   data.get("matrix_text",   []),
                    "mat_all": mat_all,
                    "curvature": curvature,
                })

        elif mode == "ensemble":
            test_acc_raw = data.get("test_top1_acc")
            fixed_rows.append({
                "Dataset":      dataset.upper(),
                "Encoder":      ap_name,
                "Method":       mth_name + "-ens",
                "Arch":         arch,
                "Val Acc (%)":  "—",
                "Test Acc (%)": f"{test_acc_raw:.2f}" if isinstance(test_acc_raw, float) else "?",
                "_seed":        seed,
                "_approach":    approach,
                "_test_acc_f":  float(test_acc_raw) if isinstance(test_acc_raw, float) else None,
                "_cka_r_u":     None,
            })

        elif mode in ("fixed", "matched"):
            arch_label = data.get("arch", arch)  # prefer JSON field, fall back to path detection
            # Prefer the MATCHED-protocol number (plain top-1, probe fit on valid) so
            # baselines are comparable to the λ-methods. Fall back to the CoMM-protocol
            # balanced accuracy only for older probe jsons that predate the matched
            # metric — those rows are flagged with a trailing '*'.
            matched_raw = data.get("test_top1_acc")
            legacy_only = not isinstance(matched_raw, (int, float))
            test_acc_raw = data.get("test_acc") if legacy_only else matched_raw
            acc2_nn = (data.get("acc2") or {}).get("non_neutral")
            _fmt = (f"{test_acc_raw:.2f}" + ("*" if legacy_only else "")
                    if isinstance(test_acc_raw, (int, float)) else "?")
            fixed_rows.append({
                "Dataset":      dataset.upper(),
                "Encoder":      ap_name,
                "Method":       mth_name,
                "Arch":         arch_label,
                "Val Acc (%)":  f"{data.get('val_acc', '?'):.2f}" if isinstance(data.get('val_acc'), float) else "?",
                "Test Acc (%)": _fmt,
                "Acc2-nn (%)":  f"{acc2_nn:.2f}" if isinstance(acc2_nn, (int, float)) else "—",
                "_seed":        seed,
                "_approach":    approach,
                "_test_acc_f":  float(test_acc_raw) if isinstance(test_acc_raw, (int, float)) else None,
                "_legacy":      legacy_only,
                "_cka_r_u":     data.get("cka_r_u"),
            })

        elif mode == "fewshot":
            K_results = data.get("K_results", {})
            row = [dataset.upper(), ap_name, mth_name, film_mode, abl_tag]
            for K in FEWSHOT_K:
                kr   = K_results.get(str(K), {})
                mean = kr.get("mean_top1_acc", None)
                std  = kr.get("std_top1_acc",  None)
                row.append(f"{mean:.1f}±{std:.1f}" if mean is not None else "—")
            fewshot_rows.append(row)

    _show = lambda s: not sections or s in sections

    # ── Modality table — printed FIRST so it's always visible ─────────────────
    if modality_rows and _show("modality"):
        print()
        print("=" * 60)
        print("  MODALITY PROBE — Test Top-1 Accuracy (%)")
        print("  vision/text     : best-λ probe of each modality alone")
        print("  shared_avg      : (shared_vision + shared_text) / 2  — shared heads only")
        print("  unique_v/unique_t: each unique head probed alone")
        print("  both(ref)       : full representation, best λ")
        print("=" * 60)
        modality_rows.sort(key=lambda r: (r["Dataset"], r["Method"], r["Ablation"], r["Modality"]))
        mod_data = {}
        for r in modality_rows:
            key = (r["Dataset"], r["Method"], r["Ablation"])
            mod_data.setdefault(key, {})[r["Modality"]] = r["Test Acc (%)"]
        # best both-modality result across ALL ablations and film modes per (dataset, method)
        best_both = {}  # (dataset, method) -> {"acc": float, "lam": val, "abl": str}
        for r in val_rows:
            dm = (r["Dataset"], r["Method"])
            try:
                acc = float(r["Test Acc (%)"])
            except (TypeError, ValueError):
                continue
            if dm not in best_both or acc > best_both[dm]["acc"]:
                best_both[dm] = {"acc": acc, "lam": r["Best λ"], "abl": r["Ablation"]}
        for key in mod_data:
            dataset, method, _ = key
            dm = (dataset, method)
            if dm in best_both:
                mod_data[key]["both"]     = f"{best_both[dm]['acc']:.2f}"
                mod_data[key]["both_lam"] = best_both[dm]["lam"]
                mod_data[key]["both_abl"] = best_both[dm]["abl"]
        mod_table = []
        for key in sorted(mod_data):
            dataset, method, abl = key
            d = mod_data[key]
            sv = d.get("shared_vision")
            st = d.get("shared_text")
            try:
                shared_avg = f"{(float(sv) + float(st)) / 2:.2f}" if sv and st else "—"
            except (TypeError, ValueError):
                shared_avg = "—"
            both_str = d.get("both", "—")
            both_lam = d.get("both_lam", "—")
            both_abl = d.get("both_abl", "—")
            mod_table.append([
                dataset, method, abl,
                d.get("vision",        "—"),
                d.get("text",          "—"),
                shared_avg,
                d.get("unique_vision", "—"),
                d.get("unique_text",   "—"),
                both_str,
                both_lam,
                both_abl,
            ])
        _print_table(
            ["Dataset", "Method", "Ablation",
             "vision", "text", "shared_avg", "unique_v", "unique_t",
             "both(ref)", "best_λ", "best_abl"],
            mod_table,
        )
        if modality_only:
            return

    # ── Validation table ──────────────────────────────────────────────────────
    print()
    print("=" * 60)
    print("  VALIDATION PROBE — Test Top-1 Accuracy (%)")
    print("=" * 60)
    if val_rows:
        if aggregate_seeds:
            agg = _aggregate_val_rows(val_rows)
            table_rows = [[r["Dataset"], r["Encoder"], r["Method"], r["Film"], r["Ablation"], r["Mode"], r["N"],
                           r["Mean±Std Acc (%)"], r.get("Mean±Std Acc2-nn (%)", "—")]
                          for r in agg]
            _print_table(["Dataset", "Encoder", "Method", "Film", "Ablation", "Mode", "N seeds",
                          "Acc2 0-incl (mean±std)", "Acc2 non-neut (mean±std)"], table_rows)
        else:
            val_rows.sort(key=lambda r: (r["Dataset"], r["Encoder"], r["Method"], r["Film"], r["Ablation"], r["Mode"]))
            table_rows = [[r["Dataset"], r["Encoder"], r["Method"], r["Film"], r["Ablation"], r["Mode"],
                           r["Best λ"], r["Test Acc (%)"], r.get("Acc2-nn (%)", "—")]
                          for r in val_rows]
            _print_table(["Dataset", "Encoder", "Method", "Film", "Ablation", "Mode", "Best λ",
                          "Acc2 0-incl (%)", "Acc2 non-neut (%)"], table_rows)

        # ── Full λ curve ──────────────────────────────────────────────────────
        with _section(_show("pareto")):
            print()
            print("  PARETO CURVES — Validation accuracy across λ")
            print("  (shows whether shared/unique trade-off has real structure)")
            print()
            BAR_WIDTH = 30
            if per_seed:
                display_val = sorted(val_rows, key=lambda r: (r["Dataset"], r["Encoder"], r["Method"], r["Film"], r["Ablation"], r["Mode"], r["_seed"]))
            else:
                seen_curves = set()
                display_val = []
                for r in val_rows:
                    # _approach included so ap4/ap5 curves are not deduped together
                    key = (r["Dataset"], r["Encoder"], r["Method"], r["Film"],
                           r["Ablation"], r["Mode"], r.get("_approach"))
                    if key not in seen_curves:
                        seen_curves.add(key)
                        display_val.append(r)
            for r in display_val:
                lambdas  = r["_lambdas"]
                val_accs = r["_val_accs"]
                if not lambdas or not val_accs:
                    continue
                abl = r["Ablation"]
                seed_str = f" | seed={r['_seed']}" if per_seed else ""
                label = f"{r['Dataset']} | {r['Encoder']} | {r['Method']} | film={r['Film']} | abl={abl} | mode={r['Mode']}{seed_str}  best_λ={_lamstr(r['Best λ'])}  test={r['Test Acc (%)']}%"
                print(f"  {label}")
                print(f"  {'─' * len(label)}")
                max_acc = max(val_accs) if val_accs else 100
                min_acc = min(val_accs) if val_accs else 0
                for lam, acc in zip(lambdas, val_accs):
                    bar_len = int((acc - min_acc) / max(max_acc - min_acc, 1e-6) * BAR_WIDTH)
                    marker  = " ← best" if lam == r["Best λ"] else ""
                    print(f"  λ={_lamstr(lam):>8s}  {'█' * bar_len}{'░' * (BAR_WIDTH - bar_len)}  {acc:.1f}%{marker}")
                print()

        if save_csv:
            _save_csv("probe_validation.csv",
                      ["Dataset", "Encoder", "Method", "Best λ", "Test Acc (%)"],
                      table_rows)

        # ── Ablation comparison table ─────────────────────────────────────────
        ABL_ORDER = ["base", "wv2", "hlr5", "wv2_hlr5"]
        # collect film=none rows that have at least one non-base ablation tag
        abl_runs = {}
        for r in val_rows:
            if r["Film"] != "none":
                continue
            key = (r["Dataset"], r["Encoder"], r["Method"])
            abl_runs.setdefault(key, {})[r["Ablation"]] = r

        has_ablations = any(
            set(v.keys()) - {"base"} for v in abl_runs.values()
        )
        if has_ablations:
            print()
            print("=" * 60)
            print("  ABLATION COMPARISON — film=none, Test Acc (%) / CKA")
            print("  base=control  wv2=balanced warmup  hlr5=head LR×5  wv2_hlr5=both")
            print("=" * 60)
            abl_headers = ["Dataset", "Method"] + ABL_ORDER
            abl_table = []
            for key in sorted(abl_runs):
                dataset, encoder, method = key
                row = [dataset, method]
                for tag in ABL_ORDER:
                    r = abl_runs[key].get(tag)
                    if r:
                        cka_f = None
                        # find matching cka row
                        for cr in cka_rows:
                            if (cr[0] == dataset and cr[2] == method
                                    and cr[3] == "none" and cr[4] == tag):
                                cka_f = cr[6]
                                break
                        cka_str = f" CKA={cka_f}" if cka_f and cka_f != "?" else ""
                        row.append(f"{r['Test Acc (%)']}{cka_str}")
                    else:
                        row.append("—")
                abl_table.append(row)
            _print_table(abl_headers, abl_table)

    else:
        print("  No validation results found.")


    # ── CKA curve table ───────────────────────────────────────────────────────
    with _section(_show("cka_curve")):
        print()
        print("=" * 60)
        print("  CKA CURVE — separation trend over training checkpoints")
        print("  (SHRINKING = heads separating = good, HIGH osc = unstable encoder)")
        print("=" * 60)
        if cka_curve_rows:
            cka_curve_rows.sort(key=lambda r: (r[0], r[1], r[2]))
            _print_table(
                ["Dataset", "Encoder", "Method", "#ckpts",
                 "CKA@start", "CKA@end", "Δ", "Std", "Verdict"],
                cka_curve_rows,
            )
        else:
            print("  No CKA curve results found. Run: python probe.py --mode cka_curve")

    # ── CKA diagnostic table ──────────────────────────────────────────────────
    with _section(_show("cka_diag")):
        print()
        print("=" * 60)
        print("  CKA DIAGNOSTIC — z(λ=0) vs z(λ=1)  [low = good, high = collapsed]")
        print("=" * 60)
        if cka_rows:
            seen_cka = set()
            deduped = []
            for r in cka_rows:
                key = (r[0], r[1], r[2], r[3], r[4])  # dataset, encoder, method, film, ablation
                if key not in seen_cka:
                    seen_cka.add(key)
                    deduped.append(r)
            cka_rows = deduped
            cka_rows.sort(key=lambda r: (r[0], r[1], r[2], r[3], r[4]))
            _print_table(
                ["Dataset", "Encoder", "Method", "Film", "Ablation", "CKA vision", "CKA text", "CKA overall", "Verdict"],
                cka_rows,
            )
            if save_csv:
                _save_csv("probe_cka.csv",
                          ["Dataset", "Encoder", "Method", "CKA vision", "CKA text", "CKA overall", "Verdict"],
                          cka_rows)
        else:
            print("  No CKA results found. Run: python probe.py --mode cka")

    # ── CKA matrix table ─────────────────────────────────────────────────────
    with _section(_show("cka_matrix")):
        print()
        print("=" * 60)
        print("  CKA MATRIX — pairwise CKA(z(λ_i), z(λ_j))  [smooth decay = learned curve]")
        print("  Curvature indicator: CKA(z0,z0.5) − (1+CKA(z0,z1))/2")
        print("  Positive = z(0.5) pulled toward z(0); Negative = genuine interior curvature")
        print("=" * 60)
        if cka_matrix_rows:
            if aggregate_seeds:
                display_mats = _aggregate_cka_matrices(cka_matrix_rows)
                display_mats.sort(key=lambda r: (r["dataset"], r["ap_name"], r["method"]))
                for r in display_mats:
                    grid = r["grid"]
                    curv = r["curvature"]
                    curv_std = r.get("curvature_std")
                    curv_str = (f"{curv:+.4f}±{curv_std:.4f}" if curv_std is not None else f"{curv:+.4f}") if curv is not None else "?"
                    print(f"\n  [{r['dataset']}] {r['ap_name']} / {r['method']} / film={r['film']} / {r['ablation']}"
                          f"   curvature={curv_str}  (n={r['n_seeds']} seeds)")
                    col_w = 13
                    lam_strs = [f"{l:.2f}" for l in grid]
                    header = "  λ      | " + "  ".join(f"{s:>{col_w}}" for s in lam_strs)
                    sep = "  " + "-" * (len(header) - 2)
                    for label, mat_mean, mat_std in [
                        ("VISION",  r["mat_v"],   r["mat_v_std"]),
                        ("TEXT",    r["mat_t"],   r["mat_t_std"]),
                        ("OVERALL", r["mat_all"], r["mat_all_std"]),
                    ]:
                        if not mat_mean:
                            continue
                        print(f"  [{label}]")
                        print(header); print(sep)
                        for i, lam_i in enumerate(grid):
                            if mat_std:
                                row_vals = "  ".join(f"{mat_mean[i][j]:.3f}±{mat_std[i][j]:.3f}".rjust(col_w) for j in range(len(grid)))
                            else:
                                row_vals = "  ".join(f"{mat_mean[i][j]:>{col_w}.4f}" for j in range(len(grid)))
                            print(f"  {lam_i:.2f}   | {row_vals}")
                        print()
            else:
                seen_mat = set()
                deduped_mat = []
                for r in cka_matrix_rows:
                    key = (r["dataset"], r["ap_name"], r["method"], r["film"], r["ablation"])
                    if key not in seen_mat:
                        seen_mat.add(key)
                        deduped_mat.append(r)
                deduped_mat.sort(key=lambda r: (r["dataset"], r["ap_name"], r["method"]))
                for r in deduped_mat:
                    grid = r["grid"]
                    curv = r["curvature"]
                    curv_str = f"{curv:+.4f}" if curv is not None else "?"
                    print(f"\n  [{r['dataset']}] {r['ap_name']} / {r['method']} / film={r['film']} / {r['ablation']}"
                          f"   curvature={curv_str}")
                    col_w = 7
                    lam_strs = [f"{l:.2f}" for l in grid]
                    header = "  λ      | " + "  ".join(f"{s:>{col_w}}" for s in lam_strs)
                    sep = "  " + "-" * (len(header) - 2)
                    for label, mat in [("VISION", r["mat_v"]), ("TEXT", r["mat_t"]), ("OVERALL", r["mat_all"])]:
                        if not mat:
                            continue
                        print(f"  [{label}]")
                        print(header); print(sep)
                        for i, lam_i in enumerate(grid):
                            row_vals = "  ".join(f"{mat[i][j]:>{col_w}.4f}" for j in range(len(grid)))
                            print(f"  {lam_i:.2f}   | {row_vals}")
                        print()
        else:
            print("  No CKA matrix results found. Run: python probe.py --mode cka_matrix")

    # ── Fixed probe table (gmc / comm / factorcl) ─────────────────────────────
    with _section(_show("fixed")):
        print()
        print("=" * 60)
        print("  FIXED PROBE — Test Top-1 Accuracy (%)  [gmc / comm / factorcl]")
        print("=" * 60)
        if fixed_rows:
            fixed_rows.sort(key=lambda r: (r["Dataset"], r["Arch"], r["Method"]))
            _print_table(["Dataset", "Encoder", "Method", "Arch", "Acc2 0-incl (%)", "Acc2 non-neut (%)"],
                         [[r["Dataset"], r["Encoder"], r["Method"], r["Arch"],
                           r["Test Acc (%)"], r.get("Acc2-nn (%)", "—")]
                          for r in fixed_rows])
        else:
            print("  No fixed probe results found.")

    # ── Final comparison table (all methods, mean±std) ────────────────────────
    with _section(_show("final_table")):
        print()
        print("=" * 60)
        print("  FINAL TABLE — Mean±Std Acc (%) + CKA disentanglement across seeds")
        print("  CKA col: LoRA-curve=CKA(z_λ0,z_λ1) | FactorCL=CKA(z_R,z_U) | GMC/CoMM=—")
        print("=" * 60)
        final_rows = _build_final_table_rows(val_rows, fixed_rows, cka_matrix_rows)
        if final_rows:
            final_rows.sort(key=lambda r: (r["Dataset"], r["Method"]))
            _print_table(
                ["Dataset", "Method", "N", "Test Acc (%)", "CKA"],
                [[r["Dataset"], r["Method"], r["N"], r["Test Acc (%)"], r["CKA"]] for r in final_rows],
            )
        else:
            print("  No results found. Run probes with --aggregate_seeds results or check paths.")

    # ── Few-shot table ────────────────────────────────────────────────────────
    with _section(_show("fewshot")):
        print()
        print("=" * 60)
        print("  FEW-SHOT PROBE — Test Top-1 Accuracy (%) mean±std over 5 seeds")
        print("=" * 60)
        if fewshot_rows:
            fewshot_rows.sort(key=lambda r: (r[0], r[1], r[2], r[3], r[4]))
            _print_table(
                ["Dataset", "Encoder", "Method", "Film", "Ablation", "K=5", "K=10", "K=20", "K=50"],
                fewshot_rows,
            )
            if save_csv:
                _save_csv("probe_fewshot.csv",
                          ["Dataset", "Encoder", "Method", "K=5", "K=10", "K=20", "K=50"],
                          fewshot_rows)
        else:
            print("  No few-shot results found.")
    print()


def _aggregate_val_rows(rows):
    import numpy as np
    groups = {}
    for r in rows:
        # _approach is in the key so two architectures can never be pooled even if
        # their display names collide again. Without it, ap4 and ap5 simplex runs
        # both rendered as "LoRA-linear" and their seeds merged into one N=10 row.
        key = (r["Dataset"], r["Encoder"], r["Method"], r["Film"], r["Ablation"],
               r["Mode"], r.get("_approach"))
        g = groups.setdefault(key, {"acc": [], "nn": []})
        try:
            g["acc"].append(float(r["Test Acc (%)"]))
        except (TypeError, ValueError):
            pass
        try:                                    # non-neutral Acc2 ("—" for datasets w/o neutrals)
            g["nn"].append(float(r.get("Acc2-nn (%)")))
        except (TypeError, ValueError):
            pass
    agg = []
    for key, g in sorted(groups.items()):
        accs, nns = g["acc"], g["nn"]
        mean, std = float(np.mean(accs)), float(np.std(accs))
        dataset, encoder, method, film, ablation, mode, _approach = key
        nn_str = f"{float(np.mean(nns)):.2f}±{float(np.std(nns)):.2f}" if nns else "—"
        agg.append({
            "Dataset": dataset, "Encoder": encoder, "Method": method,
            "Film": film, "Ablation": ablation, "Mode": mode,
            "N": len(accs),
            "Mean±Std Acc (%)": f"{mean:.2f}±{std:.2f}",
            "Mean±Std Acc2-nn (%)": nn_str,
        })
    return agg


def _aggregate_cka_matrices(rows):
    import numpy as np
    groups = {}
    for r in rows:
        key = (r["dataset"], r["ap_name"], r["method"], r["film"], r["ablation"])
        groups.setdefault(key, []).append(r)
    agg = []
    for key, items in sorted(groups.items()):
        dataset, ap_name, method, film, ablation = key
        grid = items[0]["grid"]
        def _stack_mean_std(field):
            mats = [np.array(it[field]) for it in items if it.get(field)]
            if not mats:
                return [], []
            mean = np.mean(mats, axis=0)
            std  = np.std(mats, axis=0) if len(mats) > 1 else np.zeros_like(mean)
            return mean.tolist(), std.tolist()
        m_all, s_all = _stack_mean_std("mat_all")
        m_v,   s_v   = _stack_mean_std("mat_v")
        m_t,   s_t   = _stack_mean_std("mat_t")
        curvs = [it["curvature"] for it in items if it.get("curvature") is not None]
        agg.append({
            "dataset": dataset, "ap_name": ap_name, "method": method,
            "film": film, "ablation": ablation, "grid": grid,
            "n_seeds": len(items),
            "mat_all": m_all, "mat_all_std": s_all,
            "mat_v":   m_v,   "mat_v_std":   s_v,
            "mat_t":   m_t,   "mat_t_std":   s_t,
            "curvature": float(np.mean(curvs)) if curvs else None,
            "curvature_std": float(np.std(curvs)) if len(curvs) > 1 else None,
        })
    return agg


def _build_final_table_rows(val_rows, fixed_rows, cka_matrix_rows):
    import numpy as np
    rows = []

    # --- approach 4 LoRA-curve: from val_rows + cka_matrix_rows ---
    lora_groups = {}
    for r in val_rows:
        key = (r["Dataset"], r["Encoder"], r["Method"], r["Film"], r["Ablation"], r["Mode"])
        try:
            lora_groups.setdefault(key, []).append(float(r["Test Acc (%)"]))
        except (TypeError, ValueError):
            pass

    cka_z0z1_groups = {}
    for r in cka_matrix_rows:
        key = (r["dataset"], r["ap_name"], r["method"], r["film"], r["ablation"])
        mat = r.get("mat_all", [])
        if mat and len(mat) > 0 and len(mat[0]) > 0:
            cka_z0z1_groups.setdefault(key, []).append(float(mat[0][-1]))

    for key, accs in sorted(lora_groups.items()):
        dataset, encoder, method, film, ablation, mode = key
        cka_key = (dataset, encoder, method, film, ablation)
        mean_acc = float(np.mean(accs))
        std_acc  = float(np.std(accs))
        cka_vals = cka_z0z1_groups.get(cka_key, [])
        if cka_vals:
            mc = float(np.mean(cka_vals))
            sc = float(np.std(cka_vals))
            cka_str = f"{mc:.3f}±{sc:.3f}" if len(cka_vals) > 1 else f"{mc:.3f}"
        else:
            cka_str = "—"
        rows.append({
            "Dataset":      dataset,
            "Method":       f"{encoder}/{method} film={film} {ablation} mode={mode}",
            "N":            len(accs),
            "Test Acc (%)": f"{mean_acc:.2f}±{std_acc:.2f}",
            "CKA":          cka_str,
        })

    # --- approach 2 fixed: from fixed_rows ---
    fixed_groups = {}
    for r in fixed_rows:
        key = (r["Dataset"], r["Method"])
        acc = r.get("_test_acc_f")
        if acc is not None:
            g = fixed_groups.setdefault(key, {"accs": [], "cka_vals": []})
            g["accs"].append(float(acc))
            cka_ru = r.get("_cka_r_u")
            if cka_ru is not None:
                g["cka_vals"].append(float(cka_ru))

    for key, data in sorted(fixed_groups.items()):
        dataset, method = key
        accs = data["accs"]
        mean_acc = float(np.mean(accs))
        std_acc  = float(np.std(accs))
        cka_vals = data["cka_vals"]
        if cka_vals:
            mc = float(np.mean(cka_vals))
            sc = float(np.std(cka_vals))
            cka_str = f"{mc:.3f}±{sc:.3f}" if len(cka_vals) > 1 else f"{mc:.3f}"
        else:
            cka_str = "—"
        rows.append({
            "Dataset":      dataset,
            "Method":       method,
            "N":            len(accs),
            "Test Acc (%)": f"{mean_acc:.2f}±{std_acc:.2f}",
            "CKA":          cka_str,
        })

    return rows


def _save_csv(fname, headers, rows):
    with open(fname, "w") as f:
        f.write(",".join(headers) + "\n")
        for r in rows:
            f.write(",".join(str(c) for c in r) + "\n")
    print(f"  Saved → {fname}")


def main():
    p = argparse.ArgumentParser(formatter_class=argparse.ArgumentDefaultsHelpFormatter)
    _default_results = (os.path.join(os.environ["SCRATCH"], "Output/probe/multibench")
                        if "SCRATCH" in os.environ else "pareto_ssl/multibench/results/probe")
    p.add_argument("--results_dir", default=_default_results,
                   help="Root directory containing probe_*.json files (searched recursively)")
    p.add_argument("--save_csv", action="store_true", help="Also save tables as CSV files")
    p.add_argument("--film_mode", default=None, choices=["none", "token", "full", "proj"],
                   help="Filter results by film_mode")
    p.add_argument("--dataset", default=None,
                   choices=["mosi", "humor", "mustard", "mosei", "avmnist", "enrico"],
                   help="Filter results by dataset")
    p.add_argument("--method", default=None, choices=["simclr_single_per_batch", "factorcl_warmup", "factorcl", "gmc", "comm"],
                   help="Filter results by method")
    p.add_argument("--ablation", default=None, help="Filter by ablation tag: base | fix2 | wv2_hlr5 | ...")
    p.add_argument("--approach", type=int, default=None, choices=[1, 2, 3, 4, 5],
                   help="Filter results by approach number")
    p.add_argument("--arch", default="all", choices=["all", "factorcl_based", "comm_based"],
                   help="Filter results by architecture: all | factorcl_based | comm_based")
    p.add_argument("--modality_only", action="store_true",
                   help="Show only the modality probe table (useful with --dataset)")
    p.add_argument("--sections", nargs="+", default=None,
                   choices=["modality", "validation", "pareto", "cka_curve", "cka_diag", "cka_matrix", "fixed", "fewshot", "final_table"],
                   help="Show only these sections (default: all)")
    p.add_argument("--aggregate_seeds", action="store_true",
                   help="Group results by (dataset, method, ablation) and show mean±std across seeds")
    p.add_argument("--per_seed", action="store_true",
                   help="Show pareto curves for every seed individually (no deduplication)")
    p.add_argument("--branch", default=None, choices=["linear", "curve", "all"],
                   help="Filter approach 4/5 (LoRA) results by branch: linear | curve | all (default: no filter, show both)")
    args = p.parse_args()
    summarize(args.results_dir, args.save_csv, film_filter=args.film_mode,
              dataset_filter=args.dataset, modality_only=args.modality_only,
              method_filter=args.method, approach_filter=args.approach, ablation_filter=args.ablation,
              arch_filter=args.arch, sections=set(args.sections) if args.sections else None,
              aggregate_seeds=args.aggregate_seeds, per_seed=args.per_seed, branch_filter=args.branch)


if __name__ == "__main__":
    main()

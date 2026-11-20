#!/usr/bin/env python3
"""Ablation table in the EXACT protocol of the reported Trifeature table.

Reproduction gate (2026-10-29): the `full` arm of results_ablation_mech matches
the reported STEER row within one s.d. on all three tasks --
R 99.90+-0.23 vs 99.98+-0.05, U1 27.59+-3.90 vs 29.16+-2.66,
U2 40.79+-4.07 vs 37.46+-3.96 -- so the other three arms, trained under
identical conditions, are directly comparable to the published row.

PROTOCOL, unchanged from the paper: probe_shots=1, the fixed exemplar draw, and
each task reported at the preference it SELECTS (argmax over the 15-point grid),
in percent, with that preference printed underneath. This is `best_U1` /
`best_U2` in pareto_metrics; the U1 comparison above confirms argmax rather than
the fixed vertex is the published convention.

Usage:
    python3 pareto_ssl/trifeature/ablation_paper_protocol.py
"""
import argparse
import glob
import json
import os
import statistics as st

ARMS = ["neither", "loss_only", "lora_only", "full"]
NICE = {"neither": "Neither", "loss_only": "Loss-only",
        "lora_only": "LoRA-only", "full": "Full STEER"}
TASKS = [("R", "share"), ("U1", "unique1"), ("U2", "unique2")]


def _pearson(x, y):
    """None when either side is constant -- a correlation is undefined there,
    and reporting 0.0 would hide the reason (for the lambda-blind arms the
    accuracy is literally invariant along the encoder axis)."""
    n = len(x)
    if n < 2:
        return None
    mx, my = st.mean(x), st.mean(y)
    sx = sum((a - mx) ** 2 for a in x)
    sy = sum((b - my) ** 2 for b in y)
    if sx <= 1e-12 or sy <= 1e-12:
        return None
    return sum((a - mx) * (b - my) for a, b in zip(x, y)) / (sx * sy) ** 0.5


def alignment_matched(curve):
    """rho between lambda_t and task t's accuracy, across the 15 preferences.

    CAVEAT, and it is the whole reason the encoder-axis version below exists:
    under the `dim` read-out, lambda_t also sets how many DIMENSIONS of block t
    the probe receives. So a high rho here is produced even by an encoder that
    never saw lambda -- it measures the read-out as much as the model.
    """
    prefs = curve["preferences"]
    out = {}
    for j, (name, col) in enumerate(TASKS):
        out[name] = _pearson([p[j] for p in prefs], curve[col])
    vals = [v for v in out.values() if v is not None]
    out["mean"] = st.mean(vals) if vals else None
    return out


def alignment_encoder(cross_path):
    """rho along the ENCODER axis, at fixed read-out.

    Pins the encoder's preference while the read-out stays put, so the probe's
    input dimensionality is constant and the read-out cannot manufacture the
    correlation. Computed over the pinned rows at each of the 15 read-out
    columns, then averaged. This is the measurement that supports the claim
    that injecting lambda into the encoder changes the representation.

    n_rows matters for whether the signed value is reportable at all: over the
    4 vertex+centroid rows the per-seed rho_U1 ranged -0.66..+0.25, which is a
    4-point Pearson, not a measurement. Run crosslambda_probe.py with
    --enc_rows grid for 15 rows before quoting a sign.
    """
    if not os.path.exists(cross_path):
        return None
    mat = json.load(open(cross_path))["matrix"]
    rows = [r for r in mat if r != "matched"]
    lam = {r: [float(v) for v in r.strip("()").split(",")] for r in rows}
    n = len(mat[rows[0]]["preferences"])
    out = {}
    for j, (name, col) in enumerate(TASKS):
        per_col = []
        for i in range(n):
            r = _pearson([lam[r_][j] for r_ in rows], [mat[r_][col][i] for r_ in rows])
            if r is not None:
                per_col.append(r)
        out[name] = st.mean(per_col) if per_col else None
        out[f"_ncols_{name}"] = len(per_col)
    vals = [out[n] for n, _ in TASKS if out[n] is not None]
    out["mean"] = st.mean(vals) if vals else None
    out["_nrows"] = len(rows)
    return out


def curves(parts_root, arm):
    out = []
    for p in sorted(glob.glob(os.path.join(parts_root, f"{arm}_s*", "results.json"))):
        r = json.load(open(p))
        for v in r.values():
            if isinstance(v, dict) and "curve" in v:
                out.append(v["curve"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--parts_root", default="pareto_ssl/results_ablation_mech/_parts")
    ap.add_argument("--out", default="pareto_ssl/results_ablation_mech/paper_protocol")
    ap.add_argument("--cross_root", default="reprobe_20261028_crosslambda",
                    help="cross-lambda matrices, for the encoder-axis correlation")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    data = {a: curves(args.parts_root, a) for a in ARMS}
    print("protocol: probe_shots=1, accuracy at each task's selected lambda (argmax)\n")
    print(f"  {'arm':<12}{'n':>3}" + "".join(f"{n:>26}" for n, _ in TASKS))
    rows, tex = {}, []
    for a in ARMS:
        cs = data[a]
        if not cs:
            continue
        prefs = [tuple(p) for p in cs[0]["preferences"]]
        rows[a] = {}
        cells, texcells = [], []
        for name, col in TASKS:
            acc = [max(c[col]) for c in cs]
            lams = [prefs[c[col].index(max(c[col]))] for c in cs]
            modal = max(set(lams), key=lams.count)
            m, sd = 100 * st.mean(acc), 100 * st.stdev(acc)
            agree = lams.count(modal)
            rows[a][name] = {"mean": m, "sd": sd, "lambda": list(modal),
                             "seeds_at_modal": agree, "n": len(acc),
                             "per_seed": [100 * x for x in acc]}
            star = "" if agree == len(acc) else "*"
            lam = "(" + ",".join(f"{v:g}" for v in modal) + ")"
            cells.append(f"{m:7.2f}±{sd:<5.2f} {lam}{star}")
            texcells.append("\\begin{tabular}{c}\n%.2f \\tiny{$\\pm$%.2f}\\\\\n$%s$\n"
                            "\\end{tabular}" % (m, sd, lam))
        print(f"  {NICE[a]:<12}{len(cs):>3}" + "".join(f"{c:>26}" for c in cells))
        label = "\\textbf{%s}" % NICE[a] if a == "full" else NICE[a]
        tex.append(label + "\n&\n" + "\n&\n".join(texcells) + "\n\\\\")

    # ---- preference-alignment correlations --------------------------------
    print("\n=== preference alignment: rho(lambda_t, accuracy_t) ===")
    print("  MATCHED = the ordinary sweep. lambda moves the encoder AND the `dim`")
    print("            read-out together, so this is NOT evidence about the encoder.")
    print("  ENCODER = encoder preference pinned, read-out held fixed. Undefined (--)")
    print("            for the lambda-blind arms because accuracy is invariant there,")
    print("            which is exactly what makes a finite value meaningful.\n")
    print(f"  {'arm':<12}{'':<3}" + "".join(f"{'rho_'+n:>10}" for n, _ in TASKS)
          + f"{'rho_mean':>11}")
    align = {}
    for a in ARMS:
        if a not in rows:
            continue
        align[a] = {"matched": [alignment_matched(c) for c in data[a]], "encoder": []}
        seeds = [int(os.path.basename(os.path.dirname(p)).split("_s")[-1])
                 for p in sorted(glob.glob(os.path.join(args.parts_root,
                                                        f"{a}_s*", "results.json")))]
        for sd_ in seeds:
            align[a]["encoder"].append(
                alignment_encoder(os.path.join(args.cross_root, f"{a}_s{sd_}.json")))
        for kind in ("matched", "encoder"):
            per = [r for r in align[a][kind] if r]
            cells = []
            for n, _ in TASKS + [("mean", None)]:
                v = [r[n] for r in per if r.get(n) is not None]
                cells.append(f"{st.mean(v):>7.3f}±{st.stdev(v):<4.2f}" if len(v) > 1
                             else (f"{v[0]:>10.3f}" if v else f"{'--':>10}"))
            tag = "mat" if kind == "matched" else "ENC"
            print(f"  {NICE[a]:<12}{tag:<3}" + "".join(f"{c:>11}" for c in cells))
    _nr = sorted({r["_nrows"] for a in align for r in align[a]["encoder"] if r})
    if _nr:
        print(f"\n  pinned encoder rows behind each ENC row: {_nr}  "
              f"(from {args.cross_root})")
        if max(_nr) < 15:
            print("  WARNING: a Pearson rho over fewer than ~10 points is not a "
                  "reportable signed value. Re-run crosslambda_probe.py with "
                  "--enc_rows grid and point --cross_root at its output.")

    # paired contrasts, same protocol
    print("\n=== paired contrasts (per seed), percentage points ===")
    QS = [("Q1", "loss_only", "neither", "loss weighting alone"),
          ("Q2", "lora_only", "neither", "encoder conditioning alone"),
          ("Q3", "full", "loss_only", "+encoder, given weighted loss"),
          ("Q4", "full", "lora_only", "+loss weights, given encoder"),
          ("Q5", "full", "neither", "complete mechanism")]
    contrasts = {}
    for q, hi, lo, txt in QS:
        if hi not in rows or lo not in rows:
            continue
        contrasts[q] = {}
        cells = []
        for name, _ in TASKS:
            a_, b_ = rows[hi][name]["per_seed"], rows[lo][name]["per_seed"]
            d = [x - y for x, y in zip(a_, b_)]
            contrasts[q][name] = {"mean": st.mean(d), "sd": st.stdev(d),
                                  "seeds_positive": sum(x > 0 for x in d), "n": len(d)}
            cells.append(f"{name}={st.mean(d):+6.2f}±{st.stdev(d):<5.2f}"
                         f"({sum(x > 0 for x in d)}/{len(d)})")
        print(f"  {q} {NICE[hi]:>11} − {NICE[lo]:<11} {txt:<32} " + "  ".join(cells))

    open(os.path.join(args.out, "table.tex"), "w").write("\n".join(tex) + "\n")
    json.dump({"protocol": "probe_shots=1, argmax over 15-point grid, percent",
               "rows": rows, "contrasts": contrasts, "alignment": align},
              open(os.path.join(args.out, "table.json"), "w"), indent=2)
    print("\n=== LaTeX ===")
    print("\n".join(tex))
    print(f"\nwrote {args.out}/table.tex and table.json")


if __name__ == "__main__":
    main()

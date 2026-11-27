"""Exp09 analysis: does training-time capacity reduction give the conditional STEER encoder intrinsic steering?

Every table is reported on both test sets: the held-out 3000 and the small 200-record test split.
Reads exp09_training_capacity/<date>_probes (probe.py --exp exp09; Exp09 checkpoints at every size plus the
Exp08 checkpoints re-probed as the 512/256 reference) and the checkpoints' config.json / train_log.json.
Primary representations, identical dimension at every lambda (no adaptive read-out):
  enc   encoder output h (latent-d per modality): R<-M1, U1<-M1, U2<-M2
  none  fused heads [R^; u1; u2] (3 x d_head), R/U1/U2 from the bimodal z
`cat4` (4 x d_head) and `dim` (adaptive read-out) are reported separately as diagnostics.
Effects are paired on (seed, draw) -- the same labelled examples -- with seed sd, draw sd, a hierarchical
bootstrap 95% CI and the count of seeds with a positive effect (helpers from Exp08 analyze_budget).

    python3 steer_v2/exp09_training_capacity/analyze_capacity.py --probes <...>/<date>_probes --ckpts <...>/checkpoints
"""
import argparse
import glob
import json
import os
import sys

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp08_steer_preference"))
from analyze_budget import stats, paired, fmt_abs, fmt_eff     # noqa: E402
from common import PREFS, lam_key                              # noqa: E402
from lib.paths import out_dir                                  # noqa: E402

VERT, NAMES = ["R", "U1", "U2"], ["R", "U1", "U2", "C"]
METRICS = [("R", 1), ("R", 25), ("R", 0), ("U1", 25), ("U1", 0), ("U2", 25), ("U2", 0)]
ENC = {"R": ("m1", "R"), "U1": ("m1", "U1"), "U2": ("m2", "U2")}
FLAB = {"R": "R←M1", "U1": "U1←M1", "U2": "U2←M2"}
SPLITS = [("heldout", "Held-out test set (3000 records, every (R,U1,U2) combination twice)"),
          ("test", "Small test set (200 records, records[2600:2800], the V1/CoMM test split)")]


def kl(k):
    return "all" if k == 0 else f"k={k}"


class Data:
    def __init__(self, pdir):
        rows = []
        for f in sorted(glob.glob(os.path.join(pdir, "*", "probes.json"))):
            rows += json.load(open(f))
        d = pd.DataFrame(rows)
        self.split = "heldout"
        d["readout"] = d["readout"].fillna("enc")
        d["draw"] = d["draw"].fillna(-1).astype(int)
        d["size"] = d["latent_dim"].astype(int).astype(str) + "x" + d["proj_dim"].astype(int).astype(str)
        self.all = d
        self.d = d[d.which == "best"]
        self.final = d[d.which == "final"]
        self.sizes = sorted(d["size"].unique(), key=lambda s: -int(s.split("x")[0]))
        self.diag = {}
        for f in glob.glob(os.path.join(pdir, "*", "diag.json")):
            g = json.load(open(f)); self.diag[f"{g['tag']}_{g['which']}"] = g

    def M(self, size, arm, level, name, factor, k, d=None):
        """matrix [seed, draw] of accuracy (%) on self.split for one condition."""
        d = self.d if d is None else d
        q = d[(d["size"] == size) & (d.arm == arm) & (d.readout == level)]
        if arm == "fixed":
            q = q[q.train_lam.apply(lambda v: v is not None and tuple(v) == tuple(PREFS[name]))]
        elif arm == "cond" or (arm == "off" and level == "dim"):
            q = q[q.lam == (name if name == "adapter_off" else lam_key(PREFS[name]))]
        rep, f = ENC[factor] if level == "enc" else ("z", factor)
        q = q[(q.rep == rep) & (q.factor == f) & (q.k == k)]
        if len(q) == 0:
            return None
        return q.pivot_table(index="seed", columns="draw", values=self.split, aggfunc="mean") * 100


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", required=True)
    ap.add_argument("--ckpts", default=None, help="checkpoints dir with exp09_*/ and exp08_*/ config + train_log")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    D = Data(a.probes)
    out = out_dir("exp09", "summary") if a.out is None else __import__("pathlib").Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    L, J = [], {}
    L += ["# EXP09 tables — capacity vs preference response (held-out 3000 and small test 200)", "",
          "Best-validation checkpoints; every table is given twice, on the held-out 3000 and on the small test 200 (same fitted probes). Cells: mean (s = training-seed sd, d = label-draw sd). "
          "Same labelled subsets for every model at a given (k, draw). `enc` = encoder output h (latent-d); "
          "`none` = fused heads [R^;u1;u2] (3 x d_head). Both have the same dimension at every λ; no adaptive read-out. "
          "512x256 = Exp08 checkpoints re-probed with the same protocol.", ""]

    # architecture
    L += ["## Architecture and parameter counts", "", "| size | arm | enc_m1 | each head | CLUB critic | total excl. CLUB | fused z dim | 4-head dim |", "|---|---|---|---|---|---|---|---|"]
    seen = set()
    for t, g in sorted(D.diag.items()):
        key = (f"{g['latent_dim']}x{g['proj_dim']}", g["arm"] if g["arm"] == "off" else "cond/fixed")
        if key in seen or g["which"] != "best":
            continue
        seen.add(key); n = g["n_params"]
        L.append(f"| {key[0]} | {key[1]} | {n['enc_m1']:,} | {n['proj_r1']:,} | {n['club_1']:,} | "
                 f"{sum(v for k, v in n.items() if not k.startswith('club')):,} | {3 * g['proj_dim']} | {4 * g['proj_dim']} |")
    L += ["", "## Restoration (max abs diff of reference embeddings; must be < 1e-4)", ""]
    worst = max((g.get("restore_max_abs_diff", 0) for g in D.diag.values()), default=None)
    L += [f"worst over {len(D.diag)} probe runs: {worst:.1e}" if worst is not None else "–", ""]

    # training diagnostics + curves
    if a.ckpts:
        runs = sorted(glob.glob(os.path.join(a.ckpts, "exp09_*"))) + [r for r in sorted(glob.glob(os.path.join(a.ckpts, "exp08_*")))
                                                                     if any(t in r for t in ("_cond_", "_off_", "_fixed_R_", "_fixed_U1_", "_fixed_U2_", "_fixed_C_"))]
        L += ["## Training diagnostics", "", "| run | size | best epoch | val@best | val@final | train-eval@final | gap | min |", "|---|---|---|---|---|---|---|---|"]
        fig, ax = plt.subplots(1, 3, figsize=(16, 4.5))
        for r in runs:
            try:
                cfg = json.load(open(os.path.join(r, "config.json"))); log = json.load(open(os.path.join(r, "train_log.json")))
            except FileNotFoundError:
                continue
            size = f"{cfg.get('latent_dim', 512)}x{cfg.get('proj_dim', 256)}"
            v = [x["val"]["total"] for x in log]; te = log[-1]["train_eval"]["total"]
            L.append(f"| {cfg['name']} | {size} | {cfg['best_epoch']} | {cfg['best_val']:.3f} | {v[-1]:.3f} | {te:.3f} | {v[-1] - te:+.3f} | {cfg['minutes']:.0f} |")
            i = {"cond": 0, "off": 1}.get(cfg["arm"], 2)
            ax[i].plot(v, lw=0.8, label=cfg["name"].replace("exp09_", "").replace("exp08_", "512x256_"))
        for i, t in enumerate(("conditional (val objective, 15-pt grid)", "preference off (uniform)", "fixed λ (own λ)")):
            ax[i].set_title(t); ax[i].set_xlabel("epoch"); ax[i].legend(fontsize=5)
        fig.tight_layout(); fig.savefig(out / "training_curves.png", dpi=130); plt.close(fig)
        L.append("")

    # every table and the preference figure, once per evaluation split
    for split, title in SPLITS:
        D.split = split
        L += [f"# {title}", ""]
        # absolute values
        for level in ("enc", "none"):
            L += [f"## Absolute accuracy — {'encoder output h' if level == 'enc' else 'fused heads (3 x d_head)'}", "",
                  "| size | model | λ | " + " | ".join(f"{FLAB[f] if level == 'enc' else f + '←z'} {kl(k)}" for f, k in METRICS) + " |",
                  "|---|---|---|" + "---|" * len(METRICS)]
            for size in D.sizes:
                conds = [("fixed", n) for n in NAMES] + [("cond", n) for n in NAMES] + \
                        ([("cond", "adapter_off")] if level == "enc" else []) + [("off", "–")]
                for arm, n in conds:
                    cells = [fmt_abs(stats(D.M(size, arm, level, n, f, k))) for f, k in METRICS]
                    if all(c == "–" for c in cells):
                        continue
                    L.append(f"| {size} | {arm} | {n} | " + " | ".join(cells) + " |")
            L.append("")

        # preference response: vertex - centroid, paired
        L += ["## Preference response: vertex − centroid (same model family, same seed and draws)", "",
              "Δ [95% CI] seeds>0. **Bold** = targeted factor. `cond` = one conditional model evaluated at λ; `fixed` = separate models.", ""]
        resp = {}
        for level in ("enc", "none"):
            for k in (1, 25, 0):
                L += [f"**{'encoder h' if level == 'enc' else 'fused heads'}, {kl(k)}**", "",
                      "| size | family | vertex | Δ R | Δ U1 | Δ U2 |", "|---|---|---|---|---|---|"]
                for size in D.sizes:
                    for arm in ("cond", "fixed"):
                        for v in VERT:
                            cells = []
                            for f in VERT:
                                e = paired(D.M(size, arm, level, v, f, k), D.M(size, arm, level, "C", f, k), rng)
                                resp[(level, k, size, arm, v, f)] = e
                                c = fmt_eff(e)
                                cells.append(f"**{c}**" if f == v and e is not None else c)
                            if any(c != "–" for c in cells):
                                L.append(f"| {size} | {arm} | {v} | " + " | ".join(cells) + " |")
                L.append("")

        # compact cross-size comparison of the targeted response of the conditional model
        L += ["## Targeted response of the conditional model by capacity (the Exp09 question)", "",
              "Δ_v = acc(λ = vertex v) − acc(λ = centroid) on factor v, conditional model. Compare rows to 512x256 (Exp08).", "",
              "| representation | budget | size | Δ R | Δ U1 | Δ U2 |", "|---|---|---|---|---|---|"]
        for level in ("enc", "none"):
            for k in (1, 25, 0):
                for size in D.sizes:
                    cells = [fmt_eff(resp.get((level, k, size, "cond", v, v))) for v in VERT]
                    if any(c != "–" for c in cells):
                        L.append(f"| {level} | {kl(k)} | {size} | " + " | ".join(cells) + " |")
        L.append("")
        J.setdefault(split, {})["targeted_cond"] = {f"{lv}|{kl(k)}|{s}|{v}": resp.get((lv, k, s, "cond", v, v)) for lv in ("enc", "none") for k in (1, 25, 0) for s in D.sizes for v in VERT}

        # cond vs off at the same size
        L += ["## Conditioning vs preference-independent model at the same capacity: cond(λ) − off", "",
              "| representation | size | λ | factor | k=1 | k=25 | all |", "|---|---|---|---|---|---|---|"]
        for level in ("enc", "none"):
            for size in D.sizes:
                for n in NAMES:
                    for f in (VERT if n == "C" else [n]):
                        cells = [fmt_eff(paired(D.M(size, "cond", level, n, f, k), D.M(size, "off", level, "–", f, k), rng)) for k in (1, 25, 0)]
                        if any(c != "–" for c in cells):
                            L.append(f"| {level} | {size} | {n} | {f}{' (targeted)' if n == f else ''} | " + " | ".join(cells) + " |")
        L.append("")

        # capacity vs quality: size − 512 for the preference-independent model and the cond centroid
        ref = D.sizes[0]
        L += [f"## Does reducing capacity damage representation quality? (size − {ref}, unpaired models, same draws)", "",
              "| representation | model | size | " + " | ".join(f"{f} {kl(k)}" for f, k in METRICS) + " |", "|---|---|---|" + "---|" * len(METRICS)]
        for level in ("enc", "none"):
            for arm, n in (("off", "–"), ("cond", "C"), ("fixed", "C")):
                for size in D.sizes[1:]:
                    cells = []
                    for f, k in METRICS:
                        A, B0 = D.M(size, arm, level, n, f, k), D.M(ref, arm, level, n, f, k)
                        cells.append("–" if A is None or B0 is None else f"{A.values.mean() - B0.values.mean():+.1f}")
                    L.append(f"| {level} | {arm} {n if n != '–' else ''} | {size} | " + " | ".join(cells) + " |")
        L.append("")

        # U1 benefits from R? fixed C vs fixed U1 on U1
        L += ["## Does the U1 objective still benefit from R? fixed C − fixed U1 on U1 (encoder h)", "",
              "| size | k=25 | all |", "|---|---|---|"]
        for size in D.sizes:
            L.append(f"| {size} | " + " | ".join(fmt_eff(paired(D.M(size, "fixed", "enc", "C", "U1", k), D.M(size, "fixed", "enc", "U1", "U1", k), rng)) for k in (25, 0)) + " |")
        L.append("")

        # diagnostics: dim read-out and 4-head concat, vertex - centroid targeted
        L += ["## Diagnostics (not primary): adaptive `dim` read-out and 4-head concat, targeted vertex − centroid", "",
              "| size | model | read-out | budget | Δ R | Δ U1 | Δ U2 |", "|---|---|---|---|---|---|---|"]
        for size in D.sizes:
            for arm, ro in (("cond", "dim"), ("off", "dim"), ("cond", "cat4")):
                for k in (1, 25, 0):
                    cells = [fmt_eff(paired(D.M(size, arm, ro, v, v, k), D.M(size, arm, ro, "C", v, k), rng)) for v in VERT]
                    if any(c != "–" for c in cells):
                        L.append(f"| {size} | {arm} | {ro} | {kl(k)} | " + " | ".join(cells) + " |")
        L.append("")

        # final checkpoints
        L += ["## Final-epoch checkpoints (conditional model, encoder h, targeted vertex − centroid)", "", "| size | budget | Δ R | Δ U1 | Δ U2 |", "|---|---|---|---|---|"]
        for size in D.sizes:
            for k in (1, 25, 0):
                cells = [fmt_eff(paired(D.M(size, "cond", "enc", v, v, k, D.final), D.M(size, "cond", "enc", "C", v, k, D.final), rng)) for v in VERT]
                if any(c != "–" for c in cells):
                    L.append(f"| {size} | {kl(k)} | " + " | ".join(cells) + " |")
        L.append("")

        # preference-response figure
        fig, axes = plt.subplots(2, 3, figsize=(15, 8), sharey=False)
        for r, level in enumerate(("enc", "none")):
            for c, f in enumerate(VERT):
                ax = axes[r, c]
                for j, size in enumerate(D.sizes):
                    for arm, mk in (("cond", "o-"), ("fixed", "s--")):
                        ys, es = [], []
                        for n in NAMES:
                            M = D.M(size, arm, level, n, f, 0)
                            ys.append(np.nan if M is None else M.values.mean()); es.append(0 if M is None or len(M) < 2 else M.mean(1).std(ddof=1))
                        if not all(np.isnan(ys)):
                            ax.errorbar(np.arange(4) + 0.06 * j, ys, yerr=es, fmt=mk, ms=4, lw=1, capsize=2, color=f"C{j}",
                                        alpha=1 if arm == "cond" else 0.5, label=f"{size} {arm}")
                    M = D.M(size, "off", level, "–", f, 0)
                    if M is not None:
                        ax.axhline(M.values.mean(), color=f"C{j}", ls=":", lw=0.8)
                ax.set_xticks(range(4)); ax.set_xticklabels(["λ=R", "λ=U1", "λ=U2", "λ=C"])
                ax.set_title(f"{FLAB[f] if level == 'enc' else f + ' ← fused z'} (full supervision)")
                if r == 0 and c == 0:
                    ax.legend(fontsize=6)
        fig.suptitle(f"[{split}] Accuracy vs preference (solid = one conditional model, dashed = fixed-λ models, dotted = preference off); ±seed sd")
        fig.tight_layout(); fig.savefig(out / f"preference_response_{split}.png", dpi=130); plt.close(fig)

    open(out / "EXP09_tables_capacity_vs_preference_response_heldout_and_test.md", "w").write("\n".join(L) + "\n")
    json.dump(J, open(out / "summary.json", "w"), indent=1, default=float)
    print("\n".join(L[:12])); print("->", out)


if __name__ == "__main__":
    main()

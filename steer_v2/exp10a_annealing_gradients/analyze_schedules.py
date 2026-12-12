"""Exp10a steps 4-6: do the preference schedule and its gradient aggregation change intrinsic STEER steering?

Families (512/256, best-validation checkpoints; probe.py --exp exp10a, Exp09 protocol over the named preferences and
the R-U1 / R-U2 / U1-U2 path points; fixed-dimension encoder output h and fused heads `none`, never the adaptive read-out):
    steer   exp10a_cond_steer_s*   current STEER schedule (retrained here with gradient diagnostics)
    fixed   exp10a_cond_fixed_s*   the raw 15-point grid at every step
    palora  exp10a_cond_palora_s*  official PaLoRA annealing (exponent 5t)
references from the Exp09 re-probe (same protocol, vertices + centroid): exp08 cond (original STEER, replication
check), exp08 fixed-preference models (specialisation ceiling), exp08 off (preference-independent STEER).
Every table on the held-out 3000 and the small test 200. Within-model effects (vertex - centroid) are paired on
(seed, draw); between-model differences are unpaired over training seeds and matched over label draws.

DECISION RULE (fixed before any Exp10a result exists; held-out decides, small test confirms; encoder h, full
supervision primary; k=25 and fused heads secondary; R 1-shot supplementary). A schedule S in {fixed, palora}
RESTORES intrinsic steering of factor v (U2 first, then U1, then R) iff
    (1) S's targeted response acc(lam = v) - acc(lam = C) on factor v is >= +2.0, CI > 0, positive in 3/3 seeds;
    (2) it exceeds the retrained steer schedule's response: S - steer CI > 0;
    (3) specificity: targeted response > mean off-target response at that vertex;
    (4) centroid accuracy within 2.0 points of steer on every factor;
    (5) monotone path: along the path that ends at v (R-U2 for U2 and R, R-U1 for U1), the Spearman correlation
        between the weight of v and the accuracy on v is > 0 in 3/3 seeds.
Gradient diagnostics are reported against semantic steering, not used as a success criterion.

    python3 steer_v2/exp10a_annealing_gradients/analyze_schedules.py --probes <exp09 20261127_probes> <exp10a probes> --ckpts <checkpoints> --out <dir>
"""
import argparse
import glob
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp08_steer_preference"))
from analyze_budget import stats, paired, fmt_abs, fmt_eff     # noqa: E402
from common import PREFS, PATHS, TS, lam_key                   # noqa: E402

VERT, NAMES = ["R", "U1", "U2"], ["R", "U1", "U2", "C", "RU1", "RU2", "U1U2"]
SCHED = ["steer", "fixed", "palora"]
PREFIX = {f: f"exp10a_cond_{f}_s" for f in SCHED}          # family -> checkpoint/tag prefix (seed follows)
BASE, CANDS, REF = "steer", ["fixed", "palora"], "exp08_cond"
WHICH = {}                                                  # family -> checkpoint probed (best | final | cwes); default best
TITLE = "preference schedule vs intrinsic steering (steer / fixed grid / PaLoRA annealing)"
OUTNAME = "EXP10a_tables_schedule_vs_intrinsic_steering_heldout_and_test.md"
ENC = {"R": ("m1", "R"), "U1": ("m1", "U1"), "U2": ("m2", "U2")}
FLAB = {"R": "R←M1", "U1": "U1←M1", "U2": "U2←M2"}
METRICS = [("R", 0), ("U1", 0), ("U2", 0), ("R", 25), ("U1", 25), ("U2", 25), ("R", 1)]
SPLITS = [("heldout", "Held-out test set (3000 records) — decision set"), ("test", "Small test set (200 records) — confirmation only")]
PATH_FOR = {"U2": ("R-U2", 2), "R": ("R-U2", 0), "U1": ("R-U1", 1)}       # path ending at v, coordinate of v
GROUPS = ["backbone", "W", "lora_R", "lora_U1", "lora_U2", "heads"]
TOL, MIN_RESP, B = 2.0, 2.0, 4000


def kl(k):
    return "all" if k == 0 else f"k={k}"


def family(tag, which="best"):
    for s in sorted(SCHED, key=lambda f: -len(PREFIX[f])):
        if tag.startswith(PREFIX[s]) and tag[len(PREFIX[s]):].split("_")[0].isdigit() and WHICH.get(s, "best") == which:
            return s
    if which != "best":
        return None
    for p, f in (("exp08_cond", "exp08_cond"), ("exp08_fixed", "fixed_models"), ("exp08_off", "off")):
        if tag.startswith(p):
            return f
    return None


class Data:
    def __init__(self, dirs):
        rows, self.dirs = [], {}
        for p in dirs:
            for f in sorted(glob.glob(os.path.join(p, "*", "probes.json"))):
                rows += json.load(open(f))
                self.dirs[os.path.basename(os.path.dirname(f))] = os.path.dirname(f)
        d = pd.DataFrame(rows)
        d = d[(d.latent_dim.astype(int) == 512) & (d.proj_dim.astype(int) == 256)].copy()
        if "probe_train" in d:                              # exp14: probes fitted on the expanded labels are a separate table
            d = d[d.probe_train.fillna("orig") == "orig"].copy()
        d["fam"] = [family(t, w) for t, w in zip(d.tag, d.which)]
        d = d[d.fam.notna()]
        d["readout"] = d["readout"].fillna("enc")
        d["draw"] = d["draw"].fillna(-1).astype(int)
        self.d, self.split = d, "heldout"

    def M(self, fam, level, lam, factor, k):
        """lam: a name in PREFS, 'adapter_off', or a tuple."""
        q = self.d[(self.d.fam == fam) & (self.d.readout == level)]
        key = lam if lam == "adapter_off" else lam_key(PREFS[lam] if isinstance(lam, str) else lam)
        if fam == "fixed_models":
            q = q[q.train_lam.apply(lambda v: v is not None and lam_key(v) == key)]
        elif fam != "off":
            q = q[q.lam == key]
        elif level == "none":
            q = q[q.lam == lam_key(PREFS["C"])]
        rep, f = ENC[factor] if level == "enc" else ("z", factor)
        q = q[(q.rep == rep) & (q.factor == f) & (q.k == k)]
        if len(q) == 0:
            return None
        return q.pivot_table(index="seed", columns="draw", values=self.split, aggfunc="mean") * 100


def unpaired(A, Bm, rng):
    if A is None or Bm is None:
        return None
    dr = A.columns.intersection(Bm.columns)
    a, b = A[dr].values, Bm[dr].values
    ia = rng.integers(0, a.shape[0], (B, a.shape[0])); ib = rng.integers(0, b.shape[0], (B, b.shape[0]))
    di = rng.integers(0, len(dr), (B, len(dr)))
    v = np.array([a[ia[i]][:, di[i]].mean() - b[ib[i]][:, di[i]].mean() for i in range(B)])
    lo, hi = np.percentile(v, [2.5, 97.5])
    return dict(mean=float(a.mean() - b.mean()), lo=float(lo), hi=float(hi))


def resp(D, fam, level, v, f, k):
    a, c = D.M(fam, level, v, f, k), D.M(fam, level, "C", f, k)
    if a is None or c is None:
        return None
    s, dr = a.index.intersection(c.index), a.columns.intersection(c.columns)
    return a.loc[s, dr] - c.loc[s, dr]


def efmt(e):
    return "–" if e is None else f"{e['mean']:+.1f} [{e['lo']:+.1f}, {e['hi']:+.1f}]"


def path_curve(D, fam, level, path, f, k):
    """[seed, t] accuracy (draw-averaged) along a path."""
    cols = []
    for t, lam in zip(TS, PATHS[path]):
        M = D.M(fam, level, tuple(lam), f, k)
        cols.append(None if M is None else M.mean(axis=1).rename(t))
    if any(c is None for c in cols):
        return None
    return pd.concat(cols, axis=1)


def load_diag(ckpts, fam):
    runs = {}
    for s in (42, 43, 44):
        p = os.path.join(ckpts, f"{PREFIX[fam]}{s}", "grad_diag.json")
        if os.path.exists(p):
            runs[s] = json.load(open(p))
    return runs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", nargs="+", required=True)
    ap.add_argument("--ckpts", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    D = Data(a.probes)
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    fams = [f for f in SCHED + [REF, "fixed_models", "off"] if (D.d.fam == f).any()]
    L = [f"# {OUTNAME[:-3].replace('_', ' ')} — {TITLE}", "",
         "512/256, best-validation checkpoints, fixed-dimension representations only. Cells: mean (s = seed sd, d = draw sd). "
         "Vertex − centroid paired on (seed, draw); schedule differences unpaired over seeds, matched draws.", "",
         "Seeds: " + ", ".join(f"{f}: {sorted(D.d[D.d.fam == f].seed.unique().tolist())}" for f in fams), ""]
    J = {}
    for split, title in SPLITS:
        D.split = split
        H = J.setdefault(split, {})
        L += [f"# {title}", ""]
        for level, lname in (("enc", "encoder output h"), ("none", "fused heads [R^;u1;u2] (768-d)")):
            L += [f"## Absolute accuracy — {lname}", "",
                  "| family | λ | " + " | ".join(f"{(FLAB[f] if level == 'enc' else f + '←z')} {kl(k)}" for f, k in METRICS) + " |",
                  "|---|---|" + "---|" * len(METRICS)]
            rows = [("fixed_models", n) for n in ("R", "U1", "U2", "C")] + \
                   [(f, n) for f in SCHED + [REF] for n in NAMES + (["adapter_off"] if level == "enc" else [])] + [("off", "C")]
            for fam, n in rows:
                cells = [fmt_abs(stats(D.M(fam, level, n, f, k))) for f, k in METRICS]
                if any(c != "–" for c in cells):
                    L.append(f"| {fam} | {n if fam != 'off' else '–'} | " + " | ".join(cells) + " |")
            L.append("")
            for k in (0, 25, 1):
                L += [f"## Preference response (vertex − centroid), {lname}, {kl(k)}", "", "Δ [95% CI] seeds>0; **bold** = targeted factor.", "",
                      "| family | vertex | Δ R | Δ U1 | Δ U2 | specificity |", "|---|---|---|---|---|---|"]
                for fam in SCHED + [REF, "fixed_models"]:
                    for v in VERT:
                        effs = {f: paired(D.M(fam, level, v, f, k), D.M(fam, level, "C", f, k), rng) for f in VERT}
                        H[f"resp|{level}|{kl(k)}|{fam}|{v}"] = effs
                        spec = None
                        if effs[v] is not None and all(effs[f] is not None for f in VERT if f != v):
                            spec = effs[v]["mean"] - np.mean([effs[f]["mean"] for f in VERT if f != v])
                        H[f"spec|{level}|{kl(k)}|{fam}|{v}"] = spec
                        cells = [(f"**{fmt_eff(effs[f])}**" if f == v and effs[f] else fmt_eff(effs[f])) for f in VERT]
                        if any(c != "–" for c in cells):
                            L.append(f"| {fam} | {v} | " + " | ".join(cells) + f" | {'–' if spec is None else f'{spec:+.1f}'} |")
                L.append("")
            L += [f"## Family − {BASE}, {lname}", "", "| quantity | schedule | " + " | ".join(f"{f} {kl(k)}" for f, k in METRICS) + " |",
                  "|---|---|" + "---|" * len(METRICS)]
            for s in CANDS + [REF]:
                for v in VERT:
                    cells = []
                    for f, k in METRICS:
                        if f != v:
                            cells.append("·"); continue
                        e = unpaired(resp(D, s, level, v, f, k), resp(D, BASE, level, v, f, k), rng)
                        H[f"diff_resp|{level}|{kl(k)}|{s}|{v}"] = e
                        cells.append(efmt(e))
                    L.append(f"| targeted response at λ={v} | {s} | " + " | ".join(cells) + " |")
                for n in ("C", "R", "U1", "U2"):
                    cells = []
                    for f, k in METRICS:
                        e = unpaired(D.M(s, level, n, f, k), D.M(BASE, level, n, f, k), rng)
                        H[f"diff_abs|{level}|{kl(k)}|{s}|{n}|{f}"] = e
                        cells.append(efmt(e))
                    L.append(f"| accuracy at λ={n} | {s} | " + " | ".join(cells) + " |")
            L.append("")
            L += [f"## Conditional model at its vertex vs preference-independent STEER (off), {lname}", "",
                  "| schedule | " + " | ".join(f"acc(λ={v}) − off on {v}, {kl(k)}" for v in VERT for k in (0, 25)) + " |", "|---|" + "---|" * 6]
            for s in SCHED:
                L.append(f"| {s} | " + " | ".join(efmt(unpaired(D.M(s, level, v, v, k), D.M("off", level, "C", v, k), rng)) for v in VERT for k in (0, 25)) + " |")
            L.append("")
            # path monotonicity
            L += [f"## Monotonicity along preference paths, {lname}, full supervision", "",
                  "mean accuracy at t = 0, .25, .5, .75, 1 (λ moves from the first to the second end); ρ = per-seed Spearman(t, accuracy), seeds with ρ > 0", "",
                  "| family | path | factor | curve | ρ per seed | seeds ρ>0 |", "|---|---|---|---|---|---|"]
            for fam in SCHED + [REF]:
                for path in PATHS:
                    for f in VERT:
                        C = path_curve(D, fam, level, path, f, 0)
                        if C is None:
                            continue
                        rho = [spearmanr(TS, C.loc[s].values)[0] for s in C.index]
                        H[f"path|{level}|{fam}|{path}|{f}"] = dict(curve=C.mean().tolist(), rho=rho)
                        L.append(f"| {fam} | {path} | {f} | " + " → ".join(f"{x:.1f}" for x in C.mean().values) + " | "
                                 + ", ".join(f"{r:+.2f}" for r in rho) + f" | {sum(r > 0 for r in rho)}/{len(rho)} |")
            L.append("")
        L += ["## Seed variability (seed sd, encoder h, full supervision)", "", "| family | λ | R | U1 | U2 |", "|---|---|---|---|---|"]
        for fam in SCHED:
            for n in ("R", "U1", "U2", "C"):
                L.append(f"| {fam} | {n} | " + " | ".join("–" if stats(D.M(fam, "enc", n, f, 0)) is None else f"{stats(D.M(fam, 'enc', n, f, 0))['seed_sd']:.1f}" for f in VERT) + " |")
        L.append("")
    D.split = "heldout"
    H = J["heldout"]
    # parameters and compute
    if a.ckpts:
        L += ["# Parameters and compute (per run, mean over seeds)", "",
              "| family | total parameters (excl. CLUB) | adapter parameters | head evaluations | training minutes | best epoch |", "|---|---|---|---|---|---|"]
        for f in SCHED:
            cf = [json.load(open(os.path.join(a.ckpts, f"{PREFIX[f]}{s}", "config.json"))) for s in (42, 43, 44)
                  if os.path.exists(os.path.join(a.ckpts, f"{PREFIX[f]}{s}", "config.json"))]
            if not cf:
                continue
            tot = np.mean([sum(v for k, v in c["n_params"].items() if not k.startswith("club")) for c in cf])
            nad = [c.get("n_adapter_params") for c in cf if c.get("n_adapter_params") is not None]
            L.append(f"| {f} | {tot:,.0f} | {'–' if not nad else f'{np.mean(nad):,.0f}'} | {np.mean([c.get('head_evals', 0) for c in cf]):,.0f} | "
                     f"{np.mean([c['minutes'] for c in cf]):.0f} | {', '.join(str(c['best_epoch']) for c in cf)} |")
        L.append("")
    # gradient diagnostics during training
    if a.ckpts:
        L += ["# Training-time gradient diagnostics (matched diagnostic minibatches, before the update at each milestone)", ""]
        diags = {s: load_diag(a.ckpts, s) for s in SCHED}
        for which, title in (("current", "the schedule's own preference set (what the optimiser averaged)"), ("grid", "the raw grid (common yardstick)")):
            for key, sub, ttl in (("mean_vs_centroid", None, "cos(mean preference gradient, centroid gradient)"),
                                  ("dir_share", None, "preference-dependent share of gradient direction"),
                                  ("shared_unique_ratio", None, "shared / unique gradient magnitude"),
                                  ("gbar_norm", None, "mean-gradient norm"),
                                  ("adam", "cos_update_centroid", "cos(actual AdamW update, centroid gradient)"),
                                  ("adam", "pre_dir_share", "preference-dependent direction share after Adam preconditioning")):
                L += [f"## {ttl} — {title}", "", "| schedule | milestone | " + " | ".join(GROUPS) + " |", "|---|---|" + "---|" * len(GROUPS)]
                for s in SCHED:
                    runs = diags[s]
                    if not runs:
                        continue
                    n_m = min(len(r) for r in runs.values())
                    for i in range(n_m):
                        cells = []
                        for g in GROUPS:
                            vals = []
                            for r in runs.values():
                                x = r[i].get(which if which in r[i] else "current", {}).get(g)
                                if x is None:
                                    continue
                                x = x.get(key) if sub is None else (x.get(key) or {}).get(sub)
                                if x is not None and np.isfinite(x):
                                    vals.append(x)
                            cells.append("–" if not vals else f"{np.mean(vals):.3f}")
                        frac = int(round(list(runs.values())[0][i]["frac"] * 100))
                        L.append(f"| {s} | {frac}% | " + " | ".join(cells) + " |")
                L.append("")
        L += ["## Adapter contribution ||ΔW(λ)h|| / ||Wh|| at λ = R / U1 / U2 / C (16 fixed validation images) and ||ΔW_r||/||W||, ||ΔW_u||/||W||", "",
              "| schedule | milestone | enc_m1 R / U1 / U2 / C | enc_m1 ΔW_r, ΔW_u | enc_m2 R / U1 / U2 / C | enc_m2 ΔW_r, ΔW_u |", "|---|---|---|---|---|---|"]
        for s in SCHED:
            runs = diags[s]
            if not runs:
                continue
            for i in range(min(len(r) for r in runs.values())):
                cell = []
                for e in ("enc_m1", "enc_m2"):
                    av = {k: np.mean([r[i]["adapter"][e][k] for r in runs.values()]) for k in ("R", "U1", "U2", "C", "dW_r_over_W", "dW_u_over_W")}
                    cell += [" / ".join(f"{av[k]:.3f}" for k in ("R", "U1", "U2", "C")), f"{av['dW_r_over_W']:.2f}, {av['dW_u_over_W']:.2f}"]
                L.append(f"| {s} | {int(round(list(runs.values())[0][i]['frac'] * 100))}% | " + " | ".join(cell) + " |")
        L.append("")
        # gradient vs semantics across the 9 runs
        pts = []
        for s in SCHED:
            for seed, r in diags[s].items():
                last = r[-1]["grid" if "grid" in r[-1] else "current"]
                R2 = resp(D, s, "enc", "U2", "U2", 0)
                R1 = resp(D, s, "enc", "U1", "U1", 0)
                pr = H.get(f"path|enc|{s}|R-U2|U2", {}).get("rho")
                if R2 is None or seed not in R2.index:
                    continue
                idx = sorted(diags[s]).index(seed)
                pts.append(dict(schedule=s, seed=seed, **{f"cos_{g}": (last.get(g) or {}).get("mean_vs_centroid") for g in GROUPS},
                                **{f"dir_{g}": (last.get(g) or {}).get("dir_share") for g in GROUPS},
                                resp_U2=float(R2.loc[seed].mean()), resp_U1=float(R1.loc[seed].mean()) if R1 is not None and seed in R1.index else None,
                                rho_RU2=pr[idx] if pr and idx < len(pr) else None))
        if len(pts) >= 4:
            P = pd.DataFrame(pts)
            L += ["## Does lower centroid alignment go with better conditional factor accessibility? (per run, final milestone, raw grid)", "",
                  f"Spearman over {len(P)} runs (3 schedules × seeds).", "",
                  "| gradient statistic | ρ with U2 targeted response | ρ with U1 targeted response | ρ with R–U2 path monotonicity (U2) |", "|---|---|---|---|"]
            for g in GROUPS:
                for pre in ("cos", "dir"):
                    c = f"{pre}_{g}"
                    row = []
                    for y in ("resp_U2", "resp_U1", "rho_RU2"):
                        q = P[[c, y]].dropna()
                        row.append("–" if len(q) < 4 else f"{spearmanr(q[c], q[y])[0]:+.2f}")
                    L.append(f"| {'centroid alignment' if pre == 'cos' else 'direction share'} {g} | " + " | ".join(row) + " |")
            L.append("")
            P.to_csv(out / "gradient_vs_steering_per_run.csv", index=False)
    # figure: R-U2 path curves
    fig, ax = plt.subplots(2, 3, figsize=(14, 7.5))
    for r_, level in enumerate(("enc", "none")):
        for c_, (path, f) in enumerate((("R-U2", "U2"), ("R-U2", "R"), ("R-U1", "U1"))):
            for j, fam in enumerate(SCHED + [REF]):
                C = path_curve(D, fam, level, path, f, 0)
                if C is None:
                    continue
                ax[r_, c_].errorbar(TS, C.mean().values, yerr=C.std(ddof=1).values if len(C) > 1 else None, marker="o", ms=3,
                                    capsize=2, color=f"C{j}", ls="--" if fam == REF else "-", label=fam)
            ax[r_, c_].set_title(f"{f} along {path} ({'encoder h' if level == 'enc' else 'fused heads'}, held-out, full)")
            ax[r_, c_].set_xlabel(f"t (λ moves from {path.split('-')[0]} to {path.split('-')[1]})")
    ax[0, 0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(out / "preference_paths.png", dpi=130); plt.close(fig)
    # decision
    L += ["# Decision (prespecified rule, held-out, encoder h, full supervision)", ""]
    verdict = {}
    for s in CANDS:
        for v in ("U2", "U1", "R"):
            r_ = (H.get(f"resp|enc|all|{s}|{v}") or {}).get(v)
            dif = H.get(f"diff_resp|enc|all|{s}|{v}")
            spec = H.get(f"spec|enc|all|{s}|{v}")
            q = [H.get(f"diff_abs|enc|all|{s}|C|{f}") for f in VERT]
            path, _ = PATH_FOR[v]
            pr = (H.get(f"path|enc|{s}|{path}|{v}") or {}).get("rho")
            if r_ is None or dif is None or pr is None or any(x is None for x in q):
                L.append(f"- {s} / {v}: incomplete — no decision"); continue
            if v == "R":
                pr = [-x for x in pr]                      # along R-U2 the weight of R falls as t grows
            c = [r_["mean"] >= MIN_RESP and r_["lo"] > 0 and r_["pos_seeds"] == r_["n_seeds"], dif["lo"] > 0,
                 spec is not None and spec > 0, all(x["mean"] >= -TOL for x in q), all(x > 0 for x in pr)]
            verdict[f"{s}|{v}"] = all(c)
            qs = ", ".join(f"{x['mean']:+.1f}" for x in q)
            ps = ", ".join(f"{x:+.2f}" for x in pr)
            L.append(f"- {s} / {v}: (1) response {efmt(r_)} {r_['pos_seeds']}/{r_['n_seeds']} {'✓' if c[0] else '✗'}; (2) vs {BASE} {efmt(dif)} {'✓' if c[1] else '✗'}; "
                     f"(3) specificity {spec:+.1f} {'✓' if c[2] else '✗'}; (4) centroid vs {BASE} {qs} {'✓' if c[3] else '✗'}; "
                     f"(5) path ρ {ps} {'✓' if c[4] else '✗'} → **{'RESTORES' if all(c) else 'does not restore'}**")
    if verdict:
        L.append(f"- **Any schedule restores intrinsic U1/U2 steering: {'YES' if any(v for k, v in verdict.items() if not k.endswith('|R')) else 'NO'}**")
    J["decision"] = verdict
    open(out / OUTNAME, "w").write("\n".join(L) + "\n")
    json.dump(J, open(out / "summary.json", "w"), indent=1, default=float)
    print("\n".join(L[-8:])); print("->", out)


if __name__ == "__main__":
    main()

"""Exp28 analysis of simplex_diagnostics.py outputs (one JSON per checkpoint). Reads only; writes tables + figures.

PROSPECTIVE EXPLORATORY CRITERIA (fixed 2026-12-15 before any Exp28 result; SEPARATE from the Exp27 decision, which stays
"no improvement"). Primary measures (held-out, encoder h): R = R<-M1 and R<-M2 at k = 1 (full labels saturate at ~98 %),
U1 = U1<-M1 full, U2 = U2<-M2 full; information = MLP-decoder I_LB of the same (factor, modality). Seed level, 3 seeds.
  P1 preferred improvement   own vertex - adapters off >= +2 pp, positive in 3/3 seeds
  P2 nonpreferred suppression mean over the two nonpreferred vertices of (accuracy - adapters off) <= -2 pp, 3/3 seeds
  P3 selectivity             own - max(nonpreferred vertices) >= +5 pp AND own - centroid >= +2 pp (seed mean)
  P4 monotone                along the ratio path of f (l_f = 0 .. 1, others equal) and the two edges into f's vertex:
                             mean Spearman(acc, l_f) >= 0.8 and no consecutive drop > 2 pp (seed mean)
  P5 information-supported   Spearman(I_LB MLP, l_f) over the 22 preference points >= 0.6 in 3/3 seeds AND own-vertex
                             I_LB > every nonpreferred-vertex I_LB with non-overlapping held-out bootstrap intervals, 3/3
  P6 quality / mixed         own vertex >= unrestricted counterpart (C for D, A for B) - 2 pp; and at every preference
                             point with l_f >= 0.5, accuracy >= 0.9 x own-vertex accuracy (full-label measures)
  Category per factor: ENHANCED (P1 & P3), SUPPRESSIVE (P2 & P3, not P1), NOT STEERED (not P3); DEGRADED if P6 fails.
  Suppression mechanism at a nonpreferred vertex (where linear accuracy is >= 5 pp below adapters off):
    INFORMATION REDUCED   MLP I_LB below adapters off by > 0.1 H(Y) with non-overlapping intervals
    ACCESSIBILITY ONLY    otherwise (MLP I_LB within 0.1 H(Y) of adapters off) -- geometry changed, information kept
  Adapter roles (ablations, coefficient 1, not renormalised): R adapters improve R iff Ronly@1 - off >= +5 pp (R k = 1);
  R adapters suppress U iff Ronly@1 - off <= -5 pp (U1, U2 full); U adapters improve U iff Uonly@1 - off >= +2 pp;
  U adapters suppress R iff Uonly@1 - off <= -5 pp (R k = 1). All in 3/3 seeds.
  Layers: specialisation of f EMERGES at the first stage where |acc(own vertex) - acc(off)| >= 5 pp (full linear probe on
  pooled features); PROGRESSIVE iff that gap is non-decreasing over conv1 -> h (Spearman >= 0.8).

    python3 steer_v2/exp28_steer_v2_reference/analyze_exp28.py --dir <jsons> --out <dir>
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np
from scipy.stats import spearmanr

FAM = {"A": "exp14_cond_d9600", "B": "exp27_cond_d9600excl", "C": "exp27_cond_d9600unifull", "D": "exp27_cond_d9600unifullexcl"}
REF = {"B": "A", "D": "C"}
V = {"R": "(1.000,0.000,0.000)", "U1": "(0.000,1.000,0.000)", "U2": "(0.000,0.000,1.000)", "C": "(0.333,0.333,0.333)", "off": "adapter_off"}
FI = {"R": 0, "U1": 1, "U2": 2}
PRIMARY = [("R", "m1", 1), ("R", "m2", 1), ("U1", "m1", 0), ("U2", "m2", 0)]
SEEDS = (42, 43, 44)


def lk(l):
    return "(" + ",".join(f"{x:.3f}" for x in l) + ")"


def load(d):
    D = defaultdict(dict)
    for f, pre in FAM.items():
        for s in SEEDS:
            p = os.path.join(d, f"{pre}_s{s}_cwes.json")
            if os.path.exists(p):
                D[f][s] = json.load(open(p))
    return D


def name_of(res, target):
    """resolve a point name through aliases."""
    if target in res["acc"]:
        return target
    for k, v in res["points"].items():
        if target in v.get("aliases", []):
            return k
    return None


def acc(res, point, rep, fac, k, split="heldout"):
    n = name_of(res, point)
    if n is None or n not in res["acc"]:
        return np.nan
    v = [r[split] for r in res["acc"][n] if r["rep"] == rep and r["factor"] == fac and r["k"] == k]
    return 100 * float(np.mean(v)) if v else np.nan


def info(res, point, rep, fac, cond=None, dec="mlp", field="I_LB"):
    n = name_of(res, point)
    if n is None or n not in res["info"]:
        return np.nan
    v = [r[field] for r in res["info"][n] if r["rep"] == rep and r["factor"] == fac and r["cond"] == cond and r["decoder"] == dec]
    return float(v[0]) if v else np.nan


def pref_points(res):
    return {k: tuple(v["lam"]) for k, v in res["points"].items() if v["kind"] == "pref"}


def ms(x):
    x = np.asarray(x, float)
    return f"{np.nanmean(x):.1f}" + (f" (sd {np.nanstd(x, ddof=1):.1f})" if np.sum(~np.isnan(x)) > 1 else "")


def ternary_xy(l):
    return l[1] + 0.5 * l[2], (np.sqrt(3) / 2) * l[2]


def figures(D, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import matplotlib.tri as mtri
    meas = [("R", "m1", 1, "acc", "R←M1 one-shot"), ("R", "m2", 1, "acc", "R←M2 one-shot"), ("R", "fusedR", 0, "acc", "R←fused full"),
            ("U1", "m1", 0, "acc", "U1←M1 full"), ("U2", "m2", 0, "acc", "U2←M2 full"),
            ("R", "m1", None, "info", "I_LB(R; h1) MLP"), ("U1", "m1", None, "info", "I_LB(U1; h1) MLP"), ("U2", "m2", None, "info", "I_LB(U2; h2) MLP")]
    fams = [f for f in FAM if D.get(f)]
    fig, ax = plt.subplots(len(fams), len(meas), figsize=(3.0 * len(meas), 2.8 * len(fams)), squeeze=False)
    for i, f in enumerate(fams):
        res0 = next(iter(D[f].values()))
        P = pref_points(res0)
        xs, ys, zs = [], [], []
        for nm, l in P.items():
            x, y = ternary_xy(l); xs.append(x); ys.append(y)
        for j, (fac, rep, k, kind, title) in enumerate(meas):
            z = [np.nanmean([acc(D[f][s], nm, rep, fac, k) if kind == "acc" else info(D[f][s], nm, rep, fac) for s in D[f]]) for nm in P]
            t = mtri.Triangulation(xs, ys)
            c = ax[i][j].tricontourf(t, z, levels=12, cmap="viridis")
            ax[i][j].scatter(xs, ys, s=6, c="w")
            fig.colorbar(c, ax=ax[i][j], shrink=0.7)
            ax[i][j].set_aspect("equal"); ax[i][j].axis("off")
            ax[i][j].set_title(f"{f}: {title}", fontsize=8)
            ax[i][j].text(-0.05, -0.06, "R", fontsize=8); ax[i][j].text(1.0, -0.06, "U1", fontsize=8); ax[i][j].text(0.47, 0.9, "U2", fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "EXP28_ternary_heatmaps.png"), dpi=130); plt.close(fig)
    # information-response curves along the ratio paths
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for j, (fac, rep) in enumerate((("R", "m1"), ("U1", "m1"), ("U2", "m2"))):
        for f in fams:
            ts = (0, 0.25, 0.5, 0.75, 1.0)
            pts = [lk(tuple(t if g == FI[fac] else (1 - t) / 2 for g in range(3))) for t in ts]
            for dec, ls in (("mlp", "-"), ("linear", "--")):
                y = [np.nanmean([info(D[f][s], p, rep, fac, dec=dec) for s in D[f]]) for p in pts]
                ax[j].plot(ts, y, ls, marker="o", label=f"{f} {dec}")
        ax[j].set_xlabel(f"λ_{fac} (others equal)"); ax[j].set_ylabel("I_LB (bits)"); ax[j].set_title(f"I_LB({fac}; h_{rep[-1]})")
    ax[0].legend(fontsize=6, ncol=2); fig.tight_layout(); fig.savefig(os.path.join(out, "EXP28_information_response_curves.png"), dpi=130); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    D = load(a.dir)
    L = ["# EXP28 — STEER V2 reference: complete preference simplex, information bounds, adapter roles, layers (A, B, C, D)", "",
         "Frozen cwes checkpoints of Exp27; held-out 3000 unless marked [test 200]; mean (sd) over seeds. Exploratory criteria "
         "P1–P6 were fixed before results and are SEPARATE from the Exp27 decision (which stands: no improvement by its rule).", "",
         "Seeds found: " + ", ".join(f"{f} {sorted(D[f])}" for f in FAM), ""]
    any_res = next(iter(next(iter(D.values())).values()))
    L += ["## Restoration", "", "| model | seed | restore |Δ| | our-forward |Δ| | adapter scale (cfg / loaded) | loaded epoch |", "|---|---|---|---|---|---|"]
    for f in FAM:
        for s, r in sorted(D[f].items()):
            g = r["diag"]
            L.append(f"| {f} | {s} | {g.get('restore_max_abs_diff', float('nan')):.1e} | {g['forward_vs_model_max_abs_diff']:.1e} | {g['lora_scale_cfg']} / {g['lora_scale_loaded']} | {g['loaded_epoch']} |")
    # 1. full matrix
    P = pref_points(any_res)
    order = sorted(P, key=lambda k: (-P[k][0], -P[k][1])) + ["adapter_off"]
    cols = [("R", "m1", 1), ("R", "m1", 25), ("R", "m1", 0), ("R", "m2", 1), ("R", "m2", 0), ("R", "cat", 1), ("R", "fusedR", 1), ("R", "fusedR", 0),
            ("U1", "m1", 1), ("U1", "m1", 25), ("U1", "m1", 0), ("U2", "m2", 1), ("U2", "m2", 25), ("U2", "m2", 0)]
    cname = lambda c: f"{c[0]}←{c[1]} {('k=' + str(c[2])) if c[2] else 'full'}"   # noqa: E731
    for split in ("heldout", "test"):
        L += ["", f"## Preference-response matrix ({'held-out 3000' if split == 'heldout' else 'small test 200'}; encoder h / fused head; mean over seeds)", ""]
        for f in FAM:
            if not D[f]:
                continue
            L += [f"### {f}", "", "| λ (R, U1, U2) | " + " | ".join(cname(c) for c in cols) + " |", "|---|" + "---|" * len(cols)]
            for p in order:
                L.append(f"| {p} | " + " | ".join(f"{np.nanmean([acc(D[f][s], p, c[1], c[0], c[2], split) for s in D[f]]):.1f}" for c in cols) + " |")
            L.append("")
    # 2. per-factor response metrics
    L += ["## Per-factor response metrics (held-out; seed mean (sd))", "",
          "| model | measure | own vertex | own − off | own − centroid | own − vertex a | own − vertex b | max − min (22 points) | Spearman ratio path / edges | max consecutive drop | t50 / t90 (ratio path) |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    MEAS = [("R", "m1", 1), ("R", "m2", 1), ("R", "fusedR", 1), ("R", "m1", 0), ("R", "m2", 0), ("U1", "m1", 0), ("U1", "m1", 25), ("U2", "m2", 0), ("U2", "m2", 25)]
    J = {}
    for f in FAM:
        for fac, rep, k in MEAS:
            if not D[f]:
                continue
            others = [g for g in ("R", "U1", "U2") if g != fac]
            sv = defaultdict(list)
            for s, r in D[f].items():
                own = acc(r, V[fac], rep, fac, k)
                sv["own"].append(own); sv["off"].append(own - acc(r, V["off"], rep, fac, k)); sv["C"].append(own - acc(r, V["C"], rep, fac, k))
                for i, g in enumerate(others):
                    sv[f"v{i}"].append(own - acc(r, V[g], rep, fac, k))
                vals = [acc(r, p, rep, fac, k) for p in P]
                sv["range"].append(np.nanmax(vals) - np.nanmin(vals))
                ts = (0, 0.25, 0.5, 0.75, 1.0)
                paths = [[tuple(t if g == FI[fac] else (1 - t) / 2 for g in range(3)) for t in ts]]
                for g in others:
                    paths.append([tuple(t if h == FI[fac] else (1 - t if h == FI[g] else 0.0) for h in range(3)) for t in ts])
                rhos, drops = [], []
                for pth in paths:
                    y = [acc(r, lk(l), rep, fac, k) for l in pth]
                    rhos.append(spearmanr(ts, y).correlation); drops.append(max(0, max(y[i] - y[i + 1] for i in range(4))))
                sv["rho_ratio"].append(rhos[0]); sv["rho_edges"].append(np.mean(rhos[1:])); sv["drop"].append(max(drops))
                y = np.array([acc(r, lk(l), rep, fac, k) for l in paths[0]])
                gain = y[-1] - y[0]
                def tq(q):
                    if gain <= 0:
                        return np.nan
                    tgt = y[0] + q * gain
                    for i in range(4):
                        if y[i + 1] >= tgt:
                            return ts[i] + (ts[i + 1] - ts[i]) * ((tgt - y[i]) / (y[i + 1] - y[i]) if y[i + 1] != y[i] else 0)
                    return 1.0
                sv["t50"].append(tq(0.5)); sv["t90"].append(tq(0.9))
            J[(f, fac, rep, k)] = sv
            L.append(f"| {f} | {fac}←{rep} {('k=' + str(k)) if k else 'full'} | {ms(sv['own'])} | {ms(sv['off'])} | {ms(sv['C'])} | {ms(sv['v0'])} ({others[0]}) | "
                     f"{ms(sv['v1'])} ({others[1]}) | {ms(sv['range'])} | {np.nanmean(sv['rho_ratio']):.2f} / {np.nanmean(sv['rho_edges']):.2f} | "
                     f"{np.nanmean(sv['drop']):.1f} | {np.nanmean(sv['t50']):.2f} / {np.nanmean(sv['t90']):.2f} |")
    # 3. information
    TG = [("m1", "R", None), ("m2", "R", None), ("cat", "R", None), ("m1", "U1", None), ("m2", "U2", None), ("m1", "U1", "R"), ("m2", "U2", "R"),
          ("m1", "R", "U1"), ("m2", "R", "U2")]
    tname = lambda t: f"I({t[1]}; {t[0]}" + (f" | {t[2]})" if t[2] else ")")   # noqa: E731
    for dec in ("mlp", "linear"):
        L += ["", f"## Information lower bounds (bits; {dec} decoder; held-out; mean over seeds). H(R) = 3.91, H(U1) = H(U2) = 3.32", ""]
        for f in FAM:
            if not D[f]:
                continue
            L += [f"### {f}", "", "| λ | " + " | ".join(tname(t) for t in TG) + " |", "|---|" + "---|" * len(TG)]
            for p in order:
                L.append(f"| {p} | " + " | ".join(f"{np.nanmean([info(D[f][s], p, t[0], t[1], t[2], dec) for s in D[f]]):.2f}" for t in TG) + " |")
            L.append("")
    L += ["## Information response: Spearman(I_LB, λ_f) over the 22 preference points, own vertex vs nonpreferred vertices (MLP)", "",
          "| model | target | ρ per seed | I_LB own / nonpreferred a / nonpreferred b / centroid / off (bits) | own interval above both nonpreferred (seeds) |", "|---|---|---|---|---|"]
    for f in FAM:
        for fac, rep in (("R", "m1"), ("R", "m2"), ("U1", "m1"), ("U2", "m2")):
            if not D[f]:
                continue
            others = [g for g in ("R", "U1", "U2") if g != fac]
            rh, sep, vals = [], 0, defaultdict(list)
            for s, r in D[f].items():
                rh.append(spearmanr([P[p][FI[fac]] for p in P], [info(r, p, rep, fac) for p in P]).correlation)
                lo_own = info(r, V[fac], rep, fac, field="lo")
                sep += all(lo_own > info(r, V[g], rep, fac, field="hi") for g in others)
                for nm in [fac] + others + ["C", "off"]:
                    vals[nm].append(info(r, V[nm], rep, fac))
            J[(f, "info", fac, rep)] = dict(rho=rh, sep=sep, n=len(D[f]))
            L.append(f"| {f} | I({fac}; {rep}) | {', '.join(f'{x:+.2f}' for x in rh)} | " + " / ".join(f"{np.mean(vals[nm]):.2f}" for nm in [fac] + others + ["C", "off"]) + f" | {sep}/{len(D[f])} |")
    # 4. ablations
    L += ["", "## Adapter-family ablations (held-out; mean over seeds). Not renormalised unless _rn. Ronly@s = R adapters at s, U adapters 0", ""]
    ab_names = ["adapter_off"] + [f"{fam}@{s:g}" for fam in ("Ronly", "Uonly", "both") for s in (0.25, 0.5, 1.0, 1.5)] + \
               [f"{x}@{lk(l)}" for l in ((1 / 3, 1 / 3, 1 / 3), (0.5, 0.25, 0.25), (0.25, 0.5, 0.25), (0.25, 0.25, 0.5)) for x in ("", "noU", "noR", "noU_rn", "noR_rn")]
    ab_names = [n.lstrip("@") for n in ab_names]
    for f in FAM:
        if not D[f]:
            continue
        L += [f"### {f}", "", "| configuration | R←M1 k=1 | R←M2 k=1 | U1←M1 | U2←M2 | I(R;h1) | I(R;h2) | I(U1;h1) | I(U2;h2) | erank m1 / m2 | CKA to off m1 / m2 | cos to off m1 / m2 | prenorm ‖·‖ m1 / m2 | R margin m1 | U1 margin m1 | U2 margin m2 |",
              "|---|" + "---|" * 15]
        for nm in ab_names:
            rs = list(D[f].values())
            if name_of(rs[0], nm) is None:
                continue
            g = lambda fn: np.nanmean([fn(r) for r in rs])   # noqa: E731
            G = lambda r, mod: r["geom"][name_of(r, nm)][mod]   # noqa: E731
            L.append(f"| {nm} | {g(lambda r: acc(r, nm, 'm1', 'R', 1)):.1f} | {g(lambda r: acc(r, nm, 'm2', 'R', 1)):.1f} | {g(lambda r: acc(r, nm, 'm1', 'U1', 0)):.1f} | "
                     f"{g(lambda r: acc(r, nm, 'm2', 'U2', 0)):.1f} | {g(lambda r: info(r, nm, 'm1', 'R')):.2f} | {g(lambda r: info(r, nm, 'm2', 'R')):.2f} | "
                     f"{g(lambda r: info(r, nm, 'm1', 'U1')):.2f} | {g(lambda r: info(r, nm, 'm2', 'U2')):.2f} | "
                     f"{g(lambda r: G(r, 'm1')['erank']):.1f} / {g(lambda r: G(r, 'm2')['erank']):.1f} | {g(lambda r: G(r, 'm1')['cka_to_off']):.2f} / {g(lambda r: G(r, 'm2')['cka_to_off']):.2f} | "
                     f"{g(lambda r: G(r, 'm1')['cos_to_off']):.2f} / {g(lambda r: G(r, 'm2')['cos_to_off']):.2f} | {g(lambda r: G(r, 'm1')['prenorm_mean']):.2f} / {g(lambda r: G(r, 'm2')['prenorm_mean']):.2f} | "
                     f"{g(lambda r: G(r, 'm1')['classes']['R']['margin']):.3f} | {g(lambda r: G(r, 'm1')['classes']['U1']['margin']):.3f} | {g(lambda r: G(r, 'm2')['classes']['U2']['margin']):.3f} |")
        L.append("")
    # 5. transfer
    L += ["## Cross-preference probe transfer (full linear probe fitted at row, evaluated at column; held-out; mean over seeds)", ""]
    TP = ["R", "U1", "U2", "C", "off"]
    for f in FAM:
        if not D[f]:
            continue
        for rep, fac in (("m1", "R"), ("m2", "R"), ("m1", "U1"), ("m2", "U2")):
            L += [f"**{f}: {fac}←{rep}**", "", "| fit \\ eval | " + " | ".join(TP) + " |", "|---|" + "---|" * len(TP)]
            for p in TP:
                L.append(f"| {p} | " + " | ".join(f"{100*np.nanmean([r['transfer'].get(f'{rep}|{fac}|{V[p]}|{V[q]}', np.nan) for r in D[f].values()]):.1f}" for q in TP) + " |")
            L.append("")
    # 6. layers
    STG = ["conv1", "conv2", "conv3", "conv4", "conv5", "pre", "h", "head"]
    def lay_key(mod, st, fac):
        if st == "pre":
            return f"pre_{mod}"
        if st == "h":
            return mod
        if st == "head":
            return ({"m1": {"R": "r1", "U1": "u1"}, "m2": {"R": "r2", "U2": "u2"}})[mod][fac]
        return f"{mod}_{st}"
    L += ["## Layer-wise specialisation (full linear probe on pooled features, held-out; mean over seeds): accuracy at R / U1 / U2 vertex / centroid / off; CKA to off at the own vertex", ""]
    for f in FAM:
        if not D[f]:
            continue
        L += [f"### {f}", "", "| modality | factor | " + " | ".join(STG) + " | emerges | progressive |", "|---|---|" + "---|" * (len(STG) + 2)]
        for mod, facs in (("m1", ("R", "U1")), ("m2", ("R", "U2"))):
            for fac in facs:
                cells, gaps = [], []
                for st in STG:
                    k_ = lay_key(mod, st, fac)
                    def la(p, field=None):
                        vs = []
                        for r in D[f].values():
                            e = r["layers"].get(V[p], {}).get(k_)
                            if e is not None:
                                vs.append(e[field] if field else 100 * e[fac]["heldout"])
                        return np.mean(vs) if vs else np.nan
                    gaps.append(la(fac) - la("off"))
                    cells.append(f"{la('R'):.0f}/{la('U1'):.0f}/{la('U2'):.0f}/{la('C'):.0f}/{la('off'):.0f} ({la(fac, 'cka_to_off'):.2f})")
                em = next((STG[i] for i, gp in enumerate(gaps) if abs(gp) >= 5), "none")
                g7 = gaps[:7]
                prog = spearmanr(range(len(g7)), np.abs(g7)).correlation if np.all(~np.isnan(g7)) else np.nan
                L.append(f"| {mod} | {fac} | " + " | ".join(cells) + f" | {em} | {prog:.2f} |")
        L.append("")
    L += ["## Adapter update size per layer (‖scale·A B‖_F / ‖W‖_F; mean over seeds)", "", "| model | layer | R family | U family |", "|---|---|---|---|"]
    for f in FAM:
        if D[f]:
            for lay in next(iter(D[f].values()))["adapter_norms"]:
                L.append(f"| {f} | {lay} | {np.mean([r['adapter_norms'][lay]['r'] for r in D[f].values()]):.4f} | {np.mean([r['adapter_norms'][lay]['u'] for r in D[f].values()]):.4f} |")
    # 7. prospective criteria
    L += ["", "## Prospective exploratory criteria P1–P6 (fixed before results)", "",
          "| model | factor (measure) | P1 own − off ≥ +2 (3/3) | P2 nonpreferred − off ≤ −2 (3/3) | P3 selectivity | P4 monotone | P5 information | P6 quality / mixed | category |",
          "|---|---|---|---|---|---|---|---|---|"]
    for f in FAM:
        if not D[f]:
            continue
        for fac, rep, k in PRIMARY:
            sv = J.get((f, fac, rep, k))
            if sv is None:
                continue
            p1 = all(x >= 2 for x in sv["off"])
            supp = []
            for s, r in D[f].items():
                others = [g for g in ("R", "U1", "U2") if g != fac]
                supp.append(np.mean([acc(r, V[g], rep, fac, k) - acc(r, V["off"], rep, fac, k) for g in others]))
            p2 = all(x <= -2 for x in supp)
            p3 = np.mean([min(a_, b_) for a_, b_ in zip(sv["v0"], sv["v1"])]) >= 5 and np.mean(sv["C"]) >= 2
            p4 = np.nanmean(sv["rho_ratio"] + sv["rho_edges"]) >= 0.8 and np.nanmean(sv["drop"]) <= 2
            inf = J.get((f, "info", fac, rep))
            p5 = inf is not None and all(x >= 0.6 for x in inf["rho"]) and inf["sep"] == inf["n"]
            p6 = True
            if f in REF and D.get(REF[f]):
                p6 = np.mean(sv["own"]) >= np.mean(J[(REF[f], fac, rep, k)]["own"]) - 2
            if k == 0:
                for r in D[f].values():
                    own = acc(r, V[fac], rep, fac, k)
                    for p, l in P.items():
                        if l[FI[fac]] >= 0.5 - 1e-9 and acc(r, p, rep, fac, k) < 0.9 * own:
                            p6 = False
            cat = ("ENHANCED" if p1 and p3 else "SUPPRESSIVE" if p2 and p3 else "NOT STEERED") + ("" if p6 else " + DEGRADED")
            L.append(f"| {f} | {fac}←{rep} {('k=' + str(k)) if k else 'full'} | {'YES' if p1 else 'no'} ({ms(sv['off'])}) | {'YES' if p2 else 'no'} ({ms(supp)}) | "
                     f"{'YES' if p3 else 'no'} | {'YES' if p4 else 'no'} | {'YES' if p5 else 'no'} | {'YES' if p6 else 'NO'} | **{cat}** |")
    L += ["", "### Suppression mechanism at nonpreferred vertices (linear accuracy ≥ 5 pp below adapters off)", "",
          "| model | factor | at vertex | Δ accuracy vs off | Δ I_LB MLP vs off (bits) | intervals separate | 0.1·H | mechanism |", "|---|---|---|---|---|---|---|---|"]
    H = {"R": 3.907, "U1": 3.322, "U2": 3.322}
    for f in FAM:
        if not D[f]:
            continue
        for fac, rep, k in PRIMARY:
            for g in [x for x in ("R", "U1", "U2") if x != fac]:
                da = np.mean([acc(r, V[g], rep, fac, k) - acc(r, V["off"], rep, fac, k) for r in D[f].values()])
                if da > -5:
                    continue
                di = np.mean([info(r, V[g], rep, fac) - info(r, V["off"], rep, fac) for r in D[f].values()])
                sepn = sum(info(r, V[g], rep, fac, field="hi") < info(r, V["off"], rep, fac, field="lo") for r in D[f].values())
                mech = "INFORMATION REDUCED" if (di < -0.1 * H[fac] and sepn == len(D[f])) else "ACCESSIBILITY ONLY"
                L.append(f"| {f} | {fac}←{rep} | {g} | {da:+.1f} | {di:+.2f} | {sepn}/{len(D[f])} | {0.1*H[fac]:.2f} | {mech} |")
    L += ["", "### Adapter roles (coefficient 1, not renormalised; 3/3 seeds)", "", "| model | R adapters improve R | R adapters suppress U1 / U2 | U adapters improve U1 / U2 | U adapters suppress R |", "|---|---|---|---|---|"]
    for f in FAM:
        if not D[f]:
            continue
        rs = list(D[f].values())
        d = lambda nm, rep, fac, k: [acc(r, nm, rep, fac, k) - acc(r, "adapter_off", rep, fac, k) for r in rs]   # noqa: E731
        rr = [min(x, y) for x, y in zip(d("Ronly@1", "m1", "R", 1), d("Ronly@1", "m2", "R", 1))]
        su1, su2 = d("Ronly@1", "m1", "U1", 0), d("Ronly@1", "m2", "U2", 0)
        uu1, uu2 = d("Uonly@1", "m1", "U1", 0), d("Uonly@1", "m2", "U2", 0)
        ur = [max(x, y) for x, y in zip(d("Uonly@1", "m1", "R", 1), d("Uonly@1", "m2", "R", 1))]
        yn = lambda c: "YES" if c else "no"   # noqa: E731
        L.append(f"| {f} | {yn(all(x >= 5 for x in rr))} ({ms(rr)}) | {yn(all(x <= -5 for x in su1))} ({ms(su1)}) / {yn(all(x <= -5 for x in su2))} ({ms(su2)}) | "
                 f"{yn(all(x >= 2 for x in uu1))} ({ms(uu1)}) / {yn(all(x >= 2 for x in uu2))} ({ms(uu2)}) | {yn(all(x <= -5 for x in ur))} ({ms(ur)}) |")
    open(os.path.join(a.out, "EXP28_tables_simplex_information_adapters_layers.md"), "w").write("\n".join(L) + "\n")
    try:
        figures(D, a.out)
    except Exception as e:                       # figures are secondary; tables are the record
        print("figures failed:", e)
    print("\n".join(L[-60:]))
    print("->", a.out)


if __name__ == "__main__":
    main()

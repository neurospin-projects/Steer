"""Experiment 33 -- analysis. Reads downstream/, encoder/, routing/, protocol/ outputs; writes tables + figures.

PRESPECIFIED CRITERIA (written 2026-12-17, before any Experiment 33 result existed). Per dataset (and task):
  selection     the paper's consensus_pick rule on VALIDATION (eps = mean seed sd; most seeds within eps; ties on worst
                rank then mean rank). Test is read at that preference only. Near-optimal region = preferences whose
                validation score is not separable from the best by a paired bootstrap over validation examples (1000
                resamples, per seed; separable = the best's advantage has a 95% interval excluding 0 in >= 2/3 seeds).
  CASE A weak conditioning   median CKA(final encoder output) over preference pairs > 0.95 in both modalities AND no
                objective improves by >= 2% (relative) from centroid to its own vertex AND median adapter relative
                functional output < 0.05
  CASE B objective steering without downstream steering   >= 2 of {L_R, L_U1, L_U2} improve by >= 2% relative from the
                centroid to their own vertex in every seed AND are monotone along their own coordinate (Spearman <= -0.8
                on the dense grid) AND the fused fixed representation's consensus test is within 1 seed-sd of plain
  CASE C hidden by fusion   some single component (r1, r2, R, u1, u2, raw M1/M2) has a validation range >= 3 pp with the
                same best region in >= 2/3 seeds while the fused fixed range < 1.5 pp
  CASE D low-label advantage   STEER V2 (fused fixed, protocol A selection) beats plain by >= 2 pp at >= 2 budgets of
                <= 10 per class, with the paired-draw 95% interval excluding 0
  CASE E adaptive-readout explanation   plain + adaptive read-out reaches >= 70% of STEER V2 + adaptive's validation
                range AND its consensus test is >= STEER V2 + adaptive's minus one seed-sd
  CASE F evaluation inconsistency   any Phase-1 discrepancy between the V1 and V2 pipelines (protocol, ordering,
                selection, restoration, routing, optimiser)
Several cases may hold at once; none is forced.

    python3 steer_v2/exp33_real_world_audit/analyze_exp33.py --root <exp33 output dir>
"""
import argparse
import collections
import glob
import json
import os
import statistics as st
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.environ.get("STEER_V1_ROOT", os.path.join(HERE, "..", "..")), "pareto_ssl", "multibench"))   # V1 code: repo locally, v1_snapshot on clusters
from consensus_pick import consensus                     # noqa: E402  (the paper's own rule, unchanged)

GRID = [(i / 4, j / 4, (4 - i - j) / 4) for i in range(5) for j in range(5 - i)]
GRID = sorted(GRID, key=lambda l: (l[0], l[1]))
CEN = (1 / 3, 1 / 3, 1 / 3)
K = lambda l: tuple(round(x, 4) for x in l)              # noqa: E731
fmt = lambda l: "(" + ", ".join(f"{x:g}" for x in l) + ")" if isinstance(l, (tuple, list)) else str(l)   # noqa: E731
MODELS = ["V1_paper", "V1_blind_neither", "V1_blind_loss_only", "V2_exclusive", "V2_unrestricted", "V2_matched", "V2_plain"]


def ms(x):
    x = [v for v in x if v is not None and not np.isnan(v)]
    return (f"{np.mean(x):.2f} ± {np.std(x, ddof=1):.2f}" if len(x) > 1 else (f"{x[0]:.2f}" if x else "—"))


def load_dir(d):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "*.json")))]


def bootstrap_region(corr, lams, B=1000, seed=0):
    """corr[lam] = bool vector on the SAME validation rows. Returns (argmax, set of lambdas not separable from it)."""
    rng = np.random.default_rng(seed)
    acc = {l: c.mean() for l, c in corr.items()}
    best = max(acc, key=acc.get)
    n = len(corr[best]); idx = rng.integers(0, n, size=(B, n))
    region = []
    for l in lams:
        diff = corr[best][idx].mean(1) - corr[l][idx].mean(1)
        lo = np.percentile(diff, 2.5)
        if lo <= 0:
            region.append(l)
    return best, region


def landscape_tables(DS, root, out):
    L = []
    by = collections.defaultdict(dict)
    for r in DS:
        by[(r["dataset"], r["task"], r["model"])][r["seed"]] = r
    summary = {}
    for (ds, task, model), seeds in sorted(by.items()):
        for ro in ("fixed", "adaptive", "pinned"):
            blk, rep = ("pinned", "adaptive") if ro == "pinned" else ("landscape", ro)
            cur, tst = {}, {}
            for s, r in seeds.items():
                cells = {K(c["lam"]): c for c in r["cells"] if c["block"] == blk and c["rep"] == rep}
                if not cells:
                    continue
                key = "val_bacc" if r["select_on"] == "bacc" else "val_acc"
                cur[s] = {l: v[key] for l, v in cells.items() if l != K(CEN) or len(cells) == 1}
                tst[s] = {l: v for l, v in cells.items()}
            if not cur:
                continue
            S = sorted(cur)
            lams = sorted(cur[S[0]])
            if len(lams) == 1:          # one representation (blind fixed): nothing to select
                l0 = lams[0]
                summary[(ds, task, model, ro)] = dict(pick=l0, test=[tst[s][l0]["test_acc"] for s in S], test_nn=[tst[s][l0].get("test_nn_sameprobe") for s in S],
                                                      val=[cur[s][l0] for s in S], range=0.0, seeds=len(S))
                continue
            pick, eps, accn, wr, mr = consensus(cur, lams, S) if len(S) >= 2 else (max(cur[S[0]], key=cur[S[0]].get), 0, 1, 1, 1)
            mean_val = {l: np.mean([cur[s][l] for s in S]) for l in lams}
            mean_test = {l: np.mean([tst[s][l]["test_acc"] for s in S]) for l in lams}
            srt = sorted(lams, key=lambda l: -mean_val[l])
            ranks = np.array([[sorted(lams, key=lambda l: -cur[s][l]).index(l) for l in lams] for s in S])
            m = len(S); kw = None
            if m > 1:     # Kendall's W across seeds
                R = ranks.sum(0); kw = float(12 * ((R - R.mean()) ** 2).sum() / (m ** 2 * (len(lams) ** 3 - len(lams))))
            reg = {}
            for s in S:      # bootstrap near-optimal region from stored per-sample correctness
                f = os.path.join(root, "downstream", f"{ds}__{model}__s{s}__{task}__valcorrect.npz")
                if ro != "pinned" and os.path.exists(f):
                    z = np.load(f)
                    corr = {K(tuple(float(x) for x in k.split("|")[1].split(","))): z[k] for k in z.files if k.split("|")[0] == rep}
                    corr = {l: c for l, c in corr.items() if l in lams}
                    if corr:
                        reg[s] = bootstrap_region(corr, lams)[1]
            summary[(ds, task, model, ro)] = dict(
                pick=pick, accept=f"{accn}/{len(S)}", worst_rank=wr, eps=eps, seeds=len(S),
                own=[max(cur[s], key=cur[s].get) for s in S], val=[cur[s][pick] for s in S],
                test=[tst[s][pick]["test_acc"] for s in S], test_nn=[tst[s][pick].get("test_nn_sameprobe") for s in S],
                range=max(mean_val.values()) - min(mean_val.values()), best_second=mean_val[srt[0]] - mean_val[srt[1]],
                best_centroid=(mean_val[srt[0]] - np.mean([tst[s][K(CEN)]["val_bacc" if seeds[s]["select_on"] == "bacc" else "val_acc"] for s in S])
                               if K(CEN) in tst[S[0]] else None),
                kendall_w=kw, region_size=[len(v) for v in reg.values()], mean_val=mean_val, mean_test=mean_test,
                test_range=max(mean_test.values()) - min(mean_test.values()))
    lines = ["# Downstream landscapes -- consensus (paper rule) on validation, test read at the pick\n",
             "| dataset | task | model | read-out | consensus λ | accept | worst rank | seed argmaxes | val range | best−2nd | best−centroid | Kendall W | near-optimal region size (per seed) | test at pick | non-neutral (same probe) |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for (ds, task, model, ro), v in sorted(summary.items()):
        bc = "" if v.get("best_centroid") is None else f"{v['best_centroid']:.2f}"
        kw = "" if v.get("kendall_w") is None else f"{v['kendall_w']:.2f}"
        lines.append(f"| {ds} | {task} | {model} | {ro} | {fmt(v['pick'])} | {v.get('accept', '—')} | {v.get('worst_rank', '—')} | "
                     f"{' '.join(fmt(x) for x in v.get('own', []))} | {v['range']:.2f} | {v.get('best_second', 0):.2f} | {bc} | {kw} | "
                     f"{v.get('region_size', '')} | {ms(v['test'])} | {ms(v['test_nn'])} |")
    # full 15-point tables (mean validation / mean test) for every conditioned landscape
    lines.append("\n## Mean validation / test at every preference (fixed and adaptive)\n")
    for (ds, task, model, ro), v in sorted(summary.items()):
        if "mean_val" not in v:
            continue
        lines.append(f"\n**{ds} {task} {model} {ro}** (consensus {fmt(v['pick'])})\n\n| λ | mean val | mean test |\n|---|---|---|")
        for l in sorted(v["mean_val"], key=lambda l: (l[0], l[1])):
            lines.append(f"| {fmt(l)}{' ★' if l == v['pick'] else ''} | {v['mean_val'][l]:.2f} | {v['mean_test'][l]:.2f} |")
    # section 5: each family read at the OTHER family's consensus preference (test is stored at every preference)
    lines.append("\n## V1 vs V2 at each other's consensus preference (test, mean over seeds)\n")
    lines.append("| dataset | task | read-out | V1 at V1 pick | V1 at V2 pick | V2 (exclusive) at V1 pick | V2 at V2 pick |\n|---|---|---|---|---|---|---|")
    for ds, task in sorted({(k[0], k[1]) for k in summary}):
        for ro in ("adaptive", "fixed"):
            v1, v2 = summary.get((ds, task, "V1_paper", ro)), summary.get((ds, task, "V2_exclusive", ro))
            if v1 and v2 and "mean_test" in v1 and "mean_test" in v2:
                lines.append(f"| {ds} | {task} | {ro} | {v1['mean_test'][v1['pick']]:.2f} {fmt(v1['pick'])} | {v1['mean_test'][v2['pick']]:.2f} | "
                             f"{v2['mean_test'][v1['pick']]:.2f} | {v2['mean_test'][v2['pick']]:.2f} {fmt(v2['pick'])} |")
    open(os.path.join(out, "EXP33_tables_downstream_landscapes_and_consensus.md"), "w").write("\n".join(lines))
    return summary


def config_table(summary, out):
    """section 6 configurations A-J."""
    CFG = [("A", "V1_paper", "adaptive"), ("B", "V1_paper", "fixed"), ("C", "V2_exclusive", "adaptive"), ("D", "V2_exclusive", "fixed"),
           ("E", "V2_unrestricted", "fixed"), ("F", "V2_unrestricted", "adaptive"), ("G", "V2_plain", "fixed"), ("H", "V2_plain", "adaptive"),
           ("I", "V2_matched", "fixed"), ("J", "V2_matched", "adaptive"),
           ("V1 blind (neither)", "V1_blind_neither", "adaptive"), ("V1 blind (loss_only)", "V1_blind_loss_only", "adaptive"),
           ("D' V2 excl., encoder pinned at centroid + adaptive", "V2_exclusive", "pinned")]
    dt = sorted({(k[0], k[1]) for k in summary})
    lines = ["# Section 6 -- encoder conditioning x read-out (consensus test accuracy, mean ± sd over seeds; val range over λ)\n",
             "| config | " + " | ".join(f"{d} {t}" for d, t in dt) + " |", "|---|" + "---|" * len(dt)]
    for name, model, ro in CFG:
        row = [name + f" ({model}, {ro})"]
        for d, t in dt:
            v = summary.get((d, t, model, ro))
            row.append("missing" if v is None else f"{ms(v['test'])} [{v['range']:.1f}] {fmt(v['pick'])}")
        lines.append("| " + " | ".join(row) + " |")
    open(os.path.join(out, "EXP33_tables_encoder_x_readout_configurations.md"), "w").write("\n".join(lines))


def components_table(DS, out):
    by = collections.defaultdict(lambda: collections.defaultdict(dict))
    for r in DS:
        for c in r["cells"]:
            if c["block"] in ("components", "landscape") and (c["block"] == "components" or c["rep"] == "fixed"):
                rep = "fused_fixed" if c["block"] == "landscape" else c["rep"]
                by[(r["dataset"], r["task"], r["model"], rep)][r["seed"]][K(c["lam"])] = (c["val_acc"], c["test_acc"], c.get("dim"))
    lines = ["# Section 11 -- individual components: validation range over encoder preferences, best region, consensus test\n",
             "| dataset | task | model | component | dim | val range (mean curve) | seed argmaxes | consensus λ | test at consensus | test at centroid |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for (ds, task, model, rep), seeds in sorted(by.items()):
        S = sorted(seeds)
        lams = sorted(set.intersection(*[set(seeds[s]) for s in S]) - ({K(CEN)} if len(seeds[S[0]]) > 1 else set()))
        if not lams:
            continue
        cur = {s: {l: seeds[s][l][0] for l in lams} for s in S}
        mv = {l: np.mean([cur[s][l] for s in S]) for l in lams}
        pick = consensus(cur, lams, S)[0] if len(S) > 1 and len(lams) > 1 else lams[0]
        cen = [seeds[s][K(CEN)][1] for s in S if K(CEN) in seeds[s]]
        lines.append(f"| {ds} | {task} | {model} | {rep} | {seeds[S[0]][lams[0]][2]} | {max(mv.values()) - min(mv.values()):.2f} | "
                     f"{' '.join(fmt(max(cur[s], key=cur[s].get)) for s in S)} | {fmt(pick)} | {ms([seeds[s][pick][1] for s in S])} | {ms(cen)} |")
    open(os.path.join(out, "EXP33_tables_individual_components.md"), "w").write("\n".join(lines))


def transfer_table(DS, out):
    lines = ["# Section 14 -- frozen-probe transfer (fused fixed): mean accuracy of a probe fitted at λ_a and applied at λ_b\n",
             "| dataset | task | model | separately fitted (mean diag, test) | transferred, mean off-diagonal (test) | worst cell | from centroid (mean) | from adapters-off (mean) |",
             "|---|---|---|---|---|---|---|---|"]
    agg = collections.defaultdict(list)
    for r in DS:
        if "transfer" in r:
            agg[(r["dataset"], r["task"], r["model"])].append(np.array(r["transfer"]["test"], dtype=float))
    for k, Ms in sorted(agg.items()):
        Mm = np.mean(Ms, 0)
        n = len(GRID)
        sq = Mm[:n, :n]
        off = sq[~np.eye(n, dtype=bool)]
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {np.diag(sq).mean():.2f} | {off.mean():.2f} | {off.min():.2f} | {Mm[n].mean():.2f} | "
                     f"{Mm[n + 1].mean():.2f} |" if Mm.shape[0] > n + 1 else
                     f"| {k[0]} | {k[1]} | {k[2]} | {np.diag(sq).mean():.2f} | {off.mean():.2f} | {off.min():.2f} | {Mm[n].mean():.2f} | — |")
    open(os.path.join(out, "EXP33_tables_cross_preference_probe_transfer.md"), "w").write("\n".join(lines))


def lowlabel_table(DS, out):
    """protocol A: preference chosen on the k-per-class validation subset of the same draw; B: full validation (diagnostic)."""
    by = collections.defaultdict(list)
    for r in DS:
        for row in r.get("lowlabel", []):
            by[(r["dataset"], r["task"], r["model"], row["rep"])].append(dict(seed=r["seed"], **row))
    res = {}
    for key, rows in by.items():
        for k in sorted({x["k"] for x in rows}):
            A, B = [], []
            for s in sorted({x["seed"] for x in rows}):
                for dr in sorted({x["draw"] for x in rows}):
                    cells = [x for x in rows if x["k"] == k and x["seed"] == s and x["draw"] == dr]
                    if not cells:
                        continue
                    A.append((s, dr, max(cells, key=lambda x: x["val_limited"])["test"]))
                    B.append((s, dr, max(cells, key=lambda x: x["val_full"])["test"]))
            res[key + (k,)] = (A, B)
    lines = ["# Section 15 -- low-label test accuracy (fixed C = 1; matched label draws across models)\n",
             "A = preference selected on the k-per-class validation subset of the same draw; B = on the full validation split "
             "(diagnostic, uses more labels). Mean over training seeds x draws.\n",
             "| dataset | task | model | read-out | " + " | ".join(f"k={k} A / B" for k in (1, 5, 10, 25, 50, 100)) + " |",
             "|---|---|---|---|" + "---|" * 6]
    keys = sorted({k[:4] for k in res})
    for key in keys:
        cells = []
        for k in (1, 5, 10, 25, 50, 100):
            if key + (k,) in res:
                A, B = res[key + (k,)]
                cells.append(f"{np.mean([x[2] for x in A]):.2f} / {np.mean([x[2] for x in B]):.2f}")
            else:
                cells.append("—")
        lines.append(f"| {key[0]} | {key[1]} | {key[2]} | {key[3]} | " + " | ".join(cells) + " |")
    # paired comparison vs plain (same seed index pairing is not meaningful across models -> pair on draw, average seeds)
    lines.append("\n## STEER V2 (fused fixed, protocol A) minus plain (fused fixed), paired on the label draw\n")
    lines.append("| dataset | task | k | Δ mean | 95% interval (draw bootstrap) |\n|---|---|---|---|---|")
    D = {}
    for (ds, task, model, rep, k), (A, _) in res.items():
        if rep == "fused_fixed" and model in ("V2_exclusive", "V2_plain"):
            D.setdefault((ds, task, k), {})[model] = {dr: np.mean([x[2] for x in A if x[1] == dr]) for dr in {x[1] for x in A}}
    rng = np.random.default_rng(0)
    for (ds, task, k), v in sorted(D.items()):
        if len(v) < 2:
            continue
        drs = sorted(set(v["V2_exclusive"]) & set(v["V2_plain"]))
        dif = np.array([v["V2_exclusive"][d] - v["V2_plain"][d] for d in drs])
        bs = [rng.choice(dif, len(dif)).mean() for _ in range(2000)]
        lines.append(f"| {ds} | {task} | {k} | {dif.mean():+.2f} | [{np.percentile(bs, 2.5):+.2f}, {np.percentile(bs, 97.5):+.2f}] |")
    open(os.path.join(out, "EXP33_tables_low_label.md"), "w").write("\n".join(lines))
    return res


def spearman(x, y):
    from scipy.stats import spearmanr
    return float(spearmanr(x, y)[0])


def encoder_tables(EN, out):
    lines = ["# Section 8 -- unweighted validation SSL objectives (same cached views at every preference; CLUB = re-fitted critic)\n",
             "Relative improvement = (value at centroid − value at own vertex) / value at centroid (positive = the vertex is better).\n",
             "| dataset | model | seed | L_R own / centroid / other vertices | L_U1 own / centroid / others | L_U2 own / centroid / others | rel. impr. R / U1 / U2 (%) | Spearman along own coordinate R / U1 / U2 | range R / U1 / U2 | nondominated / points |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    per = {}
    for r in EN:
        O = {K(o["lam"]): o for o in r["objectives"]}
        if len(O) < 3:
            per[(r["dataset"], r["model"], r["seed"])] = dict(single=O[K(CEN)]); continue
        V = {"L_R": (1.0, 0.0, 0.0), "L_U1": (0.0, 1.0, 0.0), "L_U2": (0.0, 0.0, 1.0)}
        cells, rel, rho, rng_ = [], [], [], []
        for i, (t, v) in enumerate(V.items()):
            own, cen = O[K(v)][t], O[K(CEN)][t]
            oth = [O[K(w)][t] for u, w in V.items() if u != t]
            cells.append(f"{own:.3f} / {cen:.3f} / {oth[0]:.3f}, {oth[1]:.3f}")
            rel.append(100 * (cen - own) / cen)
            pts = [l for l in O if l != K(CEN)]
            rho.append(spearman([l[i] for l in pts], [O[l][t] for l in pts]))
            vals = [O[l][t] for l in pts]; rng_.append(max(vals) - min(vals))
        pts = [l for l in O if l != K(CEN)]
        Y = np.array([[O[l]["L_R"], O[l]["L_U1"], O[l]["L_U2"]] for l in pts])
        nd = sum(1 for i in range(len(Y)) if not any((Y[j] <= Y[i]).all() and (Y[j] < Y[i]).any() for j in range(len(Y))))
        per[(r["dataset"], r["model"], r["seed"])] = dict(rel=rel, rho=rho, rng=rng_, nd=nd, n=len(Y), O=O)
        lines.append(f"| {r['dataset']} | {r['model']} | {r['seed']} | {cells[0]} | {cells[1]} | {cells[2]} | "
                     f"{rel[0]:+.2f} / {rel[1]:+.2f} / {rel[2]:+.2f} | {rho[0]:+.2f} / {rho[1]:+.2f} / {rho[2]:+.2f} | "
                     f"{rng_[0]:.3f} / {rng_[1]:.3f} / {rng_[2]:.3f} | {nd} / {len(Y)} |")
    lines.append("\n## Preference-independent references (centroid / only point)\n\n| dataset | model | seed | L_R | L_U1 | L_U2 | CLUB_v | CLUB_t |\n|---|---|---|---|---|---|---|---|")
    for r in EN:
        o = {K(x["lam"]): x for x in r["objectives"]}[K(CEN)]
        lines.append(f"| {r['dataset']} | {r['model']} | {r['seed']} | {o['L_R']:.3f} | {o['L_U1']:.3f} | {o['L_U2']:.3f} | {o.get('CLUB_v', float('nan')):.3f} | {o.get('CLUB_t', float('nan')):.3f} |")
    # ablations
    lines.append("\n# Section 12 -- adapter ablations (unweighted objectives; CKA of the ablated vs full representation)\n")
    lines.append("| dataset | model | seed | λ | ablation | L_R | L_U1 | L_U2 | CKA M1 final | CKA M2 final | CKA fused |\n|---|---|---|---|---|---|---|---|---|---|---|")
    for r in EN:
        for x in r.get("ablations", []):
            vf = x["vs_full"]
            lines.append(f"| {r['dataset']} | {r['model']} | {r['seed']} | {fmt(x['lam'])} | {x['ablation']} | {x['L_R']:.3f} | {x['L_U1']:.3f} | {x['L_U2']:.3f} | "
                         f"{vf['M1_final']['cka']:.3f} | {vf['M2_final']['cka']:.3f} | {vf['fused_fixed']['cka']:.3f} |")
    # representations
    lines.append("\n# Section 10 -- representation sensitivity: over all pairs of the 15 grid preferences (+ centroid), median / min\n")
    lines.append("| dataset | model | seed | representation | CKA median / min | cosine median / min | 10-NN overlap median | dist-corr median | erank range |\n|---|---|---|---|---|---|---|---|---|")
    for r in EN:
        if "rep_pairs" not in r:
            continue
        for n, M in r["rep_pairs"].items():
            vals = [c for row in M for c in row if c is not None]
            ck = [c["cka"] for c in vals]; cs = [c["cos"] for c in vals if c["cos"] is not None]
            er = [x["erank"] for x in r["rep_single"][n]]
            lines.append(f"| {r['dataset']} | {r['model']} | {r['seed']} | {n} | {np.median(ck):.3f} / {min(ck):.3f} | "
                         f"{(np.median(cs) if cs else float('nan')):.3f} / {(min(cs) if cs else float('nan')):.3f} | "
                         f"{np.median([c['knn10'] for c in vals]):.3f} | {np.median([c['dist_corr'] for c in vals]):.3f} | {min(er):.1f}–{max(er):.1f} |")
    # functional influence
    lines.append("\n# Section 13 -- adapter weights and functional influence\n")
    lines.append("| dataset | model | seed | modality | layer | ‖W‖ | ‖ΔW_R‖/‖W‖ | ‖ΔW_U‖/‖W‖ | cos(ΔW_R, ΔW_U) | rel. adapter output at R / U1 / U2 vertex / centroid |\n|---|---|---|---|---|---|---|---|---|---|")
    for r in EN:
        F = collections.defaultdict(dict)
        for f in r.get("functional", []):
            F[(f["modality"], f["layer"])][K(f["lam"])] = f["rel"]
        for mod in ("M1", "M2"):
            for w in r["weights"][mod]:
                fr = F.get((mod, w["layer"]), {})
                rel = " / ".join(f"{fr.get(K(l), float('nan')):.3f}" for l in ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.), CEN))
                lines.append(f"| {r['dataset']} | {r['model']} | {r['seed']} | {mod} | {w['layer']} | {w['W']:.2f} | {w['ratio_R']:.4f} | {w['ratio_U']:.4f} | {w['cos_R_U']:+.2f} | {rel} |")
    open(os.path.join(out, "EXP33_tables_objectives_representations_adapters.md"), "w").write("\n".join(lines))
    return per


def routing_tables(RT, out):
    lines = ["# Section 16 -- routing audit (trained STEER V2 checkpoints; raw gradients, no updates)\n",
             "| dataset | model | seed | routing trained | params in one group | lr by family | routed − expected (max) | CLUB → R heads (max) |",
             "|---|---|---|---|---|---|---|---|"]
    for r in RT:
        o = r["optimiser"]
        lines.append(f"| {r['dataset']} | {r['model']} | {r['seed']} | {r['routing']} | {o['n_in_exactly_one_group']}/{o['n_trainable']} | "
                     f"{', '.join(f'{k}: {v}' for k, v in o['lr_by_family'].items())} | {max(r['routed_minus_expected_maxabs'].values()):.1e} | "
                     f"{max(r['club_on_R_heads'].values()):.1e} |")
    lines.append("\n## Same-objective gradients across preferences (own adapter family): cos to own-vertex gradient\n")
    lines.append("| dataset | model | seed | objective | mean cos | min cos | frac negative | cos(aggregate, vertex) |\n|---|---|---|---|---|---|---|---|")
    for r in RT:
        for t, s in r["same_objective"].items():
            c = [x for x, p in zip(s["cos_to_vertex"], s["points"]) if max(p) < 1]
            if c:
                lines.append(f"| {r['dataset']} | {r['model']} | {r['seed']} | {t} | {np.mean(c):+.2f} | {min(c):+.2f} | {np.mean(np.array(c) < 0):.2f} | {s['cos_aggregate_to_vertex']:+.2f} |")
    lines.append("\n## Unrouted gradient reach (mean norm over batches) at the centroid\n")
    lines.append("| dataset | model | seed | term | " + " | ".join(("v_base", "t_base", "v_R", "t_R", "v_U", "t_U", "head_v_r", "head_t_r", "head_v_u", "head_t_u")) + " |\n|---|---|---|---|" + "---|" * 10)
    for r in RT:
        for t, f in r["reach_unrouted_grad_norm"]["centroid"].items():
            lines.append(f"| {r['dataset']} | {r['model']} | {r['seed']} | {t} | " + " | ".join(f"{f[x]:.2e}" for x in f) + " |")
    open(os.path.join(out, "EXP33_tables_routing_audit.md"), "w").write("\n".join(lines))


def ternary(summary, out):
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return
    os.makedirs(os.path.join(out, "figures"), exist_ok=True)
    xy = lambda l: (l[1] + 0.5 * l[2], (np.sqrt(3) / 2) * l[2])            # noqa: E731
    for (ds, task, model, ro), v in summary.items():
        if "mean_val" not in v:
            continue
        fig, axs = plt.subplots(1, 2, figsize=(9, 4))
        for ax, (nm, d) in zip(axs, (("validation", v["mean_val"]), ("test (analysis only)", v["mean_test"]))):
            P = np.array([xy(l) for l in d]); c = np.array(list(d.values()))
            sc = ax.scatter(P[:, 0], P[:, 1], c=c, s=420, cmap="viridis", edgecolors="k")
            for l, (x, y) in zip(d, P):
                ax.text(x, y, f"{d[l]:.1f}", ha="center", va="center", fontsize=6, color="w")
            px, py = xy(v["pick"]); ax.scatter([px], [py], s=900, facecolors="none", edgecolors="r", linewidths=2)
            ax.plot([0, 1, 0.5, 0], [0, 0, np.sqrt(3) / 2, 0], "k-", lw=0.5)
            ax.text(-0.05, -0.06, "R"); ax.text(1.0, -0.06, "U1"); ax.text(0.48, 0.9, "U2")
            ax.set_title(f"{nm}  range {max(c) - min(c):.2f}"); ax.axis("off"); plt.colorbar(sc, ax=ax, fraction=0.04)
        fig.suptitle(f"{ds} {task} {model} {ro} (consensus circled)")
        fig.savefig(os.path.join(out, "figures", f"ternary_{ds}_{task}_{model}_{ro}.png"), dpi=110, bbox_inches="tight"); plt.close(fig)


def decisions(summary, per, LL, EN, out):
    lines = ["# Prespecified diagnostic decision matrix (criteria in the header of analyze_exp33.py)\n",
             "| dataset | task | A weak conditioning | B objective steering w/o downstream | C hidden by fusion | D low-label advantage | E adaptive-readout explanation |",
             "|---|---|---|---|---|---|---|"]
    for ds, task in sorted({(k[0], k[1]) for k in summary}):
        # A / B from the encoder diagnostics of V2_exclusive
        E = [r for r in EN if r["dataset"] == ds and r["model"] == "V2_exclusive"]
        Pk = [per[(ds, "V2_exclusive", r["seed"])] for r in E if (ds, "V2_exclusive", r["seed"]) in per and "rel" in per[(ds, "V2_exclusive", r["seed"])]]
        A = B = "n/a"
        if E and Pk:
            cka = [np.median([c["cka"] for row in r["rep_pairs"][n] for c in row if c is not None]) for r in E for n in ("M1_final", "M2_final")]
            relf = [f["rel"] for r in E for f in r.get("functional", [])]
            imp = [max(p["rel"]) for p in Pk]
            A = "YES" if (min(cka) > 0.95 and max(imp) < 2 and (np.median(relf) if relf else 0) < 0.05) else "no"
            okobj = sum(all(p["rel"][i] >= 2 and p["rho"][i] <= -0.8 for p in Pk) for i in range(3))
            v2, pl = summary.get((ds, task, "V2_exclusive", "fixed")), summary.get((ds, task, "V2_plain", "fixed"))
            within = v2 and pl and abs(np.mean(v2["test"]) - np.mean(pl["test"])) <= np.std(pl["test"], ddof=1)
            B = f"{'YES' if okobj >= 2 and within else 'no'} ({okobj}/3 objectives steer)"
        # C
        C = "see components table"
        # D
        D = "n/a"
        rows = [(k, LL[(ds, task, m, "fused_fixed", k)]) for k in (1, 5, 10) for m in ("V2_exclusive", "V2_plain") if (ds, task, m, "fused_fixed", k) in LL]
        if rows:
            wins = 0
            for k in (1, 5, 10):
                if (ds, task, "V2_exclusive", "fused_fixed", k) in LL and (ds, task, "V2_plain", "fused_fixed", k) in LL:
                    a_ = np.mean([x[2] for x in LL[(ds, task, "V2_exclusive", "fused_fixed", k)][0]])
                    b_ = np.mean([x[2] for x in LL[(ds, task, "V2_plain", "fused_fixed", k)][0]])
                    wins += (a_ - b_) >= 2
            D = f"{'YES' if wins >= 2 else 'no'} ({wins} budgets ≥ +2 pp; interval in low-label table)"
        # E
        Ec = "n/a"
        c_, h_ = summary.get((ds, task, "V2_exclusive", "adaptive")), summary.get((ds, task, "V2_plain", "adaptive"))
        if c_ and h_:
            ok = h_["range"] >= 0.7 * c_["range"] and np.mean(h_["test"]) >= np.mean(c_["test"]) - np.std(c_["test"], ddof=1)
            Ec = f"{'YES' if ok else 'no'} (plain+adaptive range {h_['range']:.1f} vs {c_['range']:.1f}; test {np.mean(h_['test']):.2f} vs {np.mean(c_['test']):.2f})"
        lines.append(f"| {ds} | {task} | {A} | {B} | {C} | {D} | {Ec} |")
    lines.append("\nCASE F (evaluation inconsistency) is decided in Phase 1 (EXP33_report_phase1_...md), not from these numbers.")
    open(os.path.join(out, "EXP33_tables_decision_matrix.md"), "w").write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(a.root, "summary"); os.makedirs(out, exist_ok=True)
    DS = load_dir(os.path.join(a.root, "downstream")); EN = load_dir(os.path.join(a.root, "encoder")); RT = load_dir(os.path.join(a.root, "routing"))
    print(f"downstream {len(DS)}, encoder {len(EN)}, routing {len(RT)}")
    summary = landscape_tables(DS, a.root, out) if DS else {}
    if DS:
        config_table(summary, out); components_table(DS, out); transfer_table(DS, out); ternary(summary, out)
    LL = lowlabel_table(DS, out) if DS else {}
    per = encoder_tables(EN, out) if EN else {}
    if RT:
        routing_tables(RT, out)
    decisions(summary, per, LL, EN, out)
    print("->", out)


if __name__ == "__main__":
    main()

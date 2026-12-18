"""Experiment 34 -- analysis (MOSEI multitask, AV-MNIST).

PRESPECIFIED CRITERIA (written 2026-12-18, before any Exp34 specialist was trained). Per dataset, k in {R, U1, U2}:
  objective specialisation  L_k (raw, unweighted, identical validation views) of the fixed-k specialist is lower than that
                            of the same family's centroid model by >= 2 % (relative) in 3/3 seeds; judged separately for
                            B1 (plain) and B2 (matched capacity). An objective "specialises" if it does so in B1 OR B2.
  conditional recovery      r_k = [L_k(cond @ centroid) - L_k(cond @ k)] / [L_k(B2 centroid) - L_k(B2 k)], seed-paired;
                            recovered if the median r_k >= 0.5 (only defined where the B2 effect specialises)
  downstream preference     task t prefers specialist k if the full-supervision linear test accuracy of k's fused fixed
                            representation (or of its best component) exceeds the centroid model of the same family by
                            >= 1 pp in 3/3 paired seeds
  Case A  >= 2 objectives specialise AND recovery fails (r_k < 0.5) for >= 2 of them
  Case B  < 2 objectives specialise (problem precedes conditioning)
  Case C  >= 2 objectives specialise AND no task prefers any vertex specialist (losses specialise, tasks do not see it)
  Case D  vertex specialists' best quality within 1 pp of the centroid on every task AND no selectivity (no task prefers k)
  Case E  >= 2 objectives specialise AND recovery holds (r_k >= 0.5) AND >= 1 task prefers a specialist that the
          conditional model at that vertex reproduces within 1 pp
Several may hold; none is forced. The adaptive read-out is never used here.

    python3 steer_v2/exp34_real_specialists/analyze34.py --root <exp34 output dir>
"""
import argparse
import collections
import glob
import json
import os

import numpy as np

K = lambda l: tuple(round(x, 4) for x in l)                       # noqa: E731
CEN = K((1 / 3, 1 / 3, 1 / 3)); V = {"R": K((1, 0, 0)), "U1": K((0, 1, 0)), "U2": K((0, 0, 1))}
OBJ = {"R": "L_R", "U1": "L_U1", "U2": "L_U2"}
FAM = {"B1": ("B1_plain_R", "B1_plain_U1", "B1_plain_U2", "B1_plain_C"), "B2": ("B2_matched_R", "B2_matched_U1", "B2_matched_U2", "B2_matched_C")}
COND = ("V2_exclusive", "V2_unrestricted")


def ms(x):
    x = [v for v in x if v is not None and not (isinstance(v, float) and np.isnan(v))]
    return "—" if not x else (f"{np.mean(x):.2f} ± {np.std(x, ddof=1):.2f}" if len(x) > 1 else f"{x[0]:.2f}")


def load(d):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "*.json")))]


def objective_matrix(EN, out):
    """section 8 / Phase E: raw objectives per training configuration and seed."""
    T = collections.defaultdict(lambda: collections.defaultdict(dict))     # T[ds][config][seed] = dict(L_R,...)
    for r in EN:
        O = {K(o["lam"]): o for o in r["objectives"]}
        if r["model"] in COND:
            for nm, l in (("R", V["R"]), ("U1", V["U1"]), ("U2", V["U2"]), ("C", CEN)):
                if l in O:
                    T[r["dataset"]][f"{r['model']} @ {nm}"][r["seed"]] = O[l]
        else:
            T[r["dataset"]][r["model"]][r["seed"]] = next(iter(O.values()))
    lines = ["# Phase E -- raw, unweighted validation objectives (identical cached views; CLUB = re-fitted critic)\n"]
    order = list(FAM["B1"]) + ["B1_plain_U1_noCLUB", "B1_plain_U2_noCLUB"] + list(FAM["B2"]) + [f"{m} @ {p}" for m in COND for p in ("R", "U1", "U2", "C")]
    for ds, cfg in sorted(T.items()):
        lines += [f"\n## {ds}\n", "| training configuration | L_R | L_U1 | L_U2 | CLUB_v | CLUB_t |", "|---|---|---|---|---|---|"]
        for c in order:
            if c in cfg:
                v = cfg[c]
                lines.append(f"| {c} | " + " | ".join(ms([v[s].get(k) for s in v]) for k in ("L_R", "L_U1", "L_U2", "CLUB_v", "CLUB_t")) + " |")
    spec, rec = {}, {}
    for ds, cfg in T.items():
        for fam, names in FAM.items():
            cen = cfg.get(names[3], {})
            for k, nm in zip(("R", "U1", "U2"), names[:3]):
                sp = cfg.get(nm, {}); seeds = sorted(set(sp) & set(cen))
                rel = [(cen[s][OBJ[k]] - sp[s][OBJ[k]]) / cen[s][OBJ[k]] * 100 for s in seeds]
                spec[(ds, fam, k)] = dict(rel=rel, ok=len(rel) == 3 and all(x >= 2 for x in rel))
        for m in COND:
            for k in ("R", "U1", "U2"):
                c_at, c_c = cfg.get(f"{m} @ {k}", {}), cfg.get(f"{m} @ C", {})
                b2k, b2c = cfg.get(FAM["B2"][("R", "U1", "U2").index(k)], {}), cfg.get(FAM["B2"][3], {})
                seeds = sorted(set(c_at) & set(c_c) & set(b2k) & set(b2c))
                rr = [(c_c[s][OBJ[k]] - c_at[s][OBJ[k]]) / (b2c[s][OBJ[k]] - b2k[s][OBJ[k]]) for s in seeds
                      if abs(b2c[s][OBJ[k]] - b2k[s][OBJ[k]]) > 1e-9]
                rec[(ds, m, k)] = dict(r=rr, median=float(np.median(rr)) if rr else None)
    lines.append("\n## Objective specialisation (fixed-k specialist vs same-family centroid; % lower = better; criterion >= 2 % in 3/3 seeds)\n")
    lines.append("| dataset | family | objective | improvement per seed (%) | specialises |\n|---|---|---|---|---|")
    for (ds, fam, k), v in sorted(spec.items()):
        lines.append(f"| {ds} | {fam} | {OBJ[k]} | {' '.join(f'{x:+.1f}' for x in v['rel'])} | {'YES' if v['ok'] else 'no'} |")
    lines.append("\n## Conditional recovery r_k (1 = conditional reproduces the B2 specialist effect; 0 = none; < 0 = wrong direction)\n")
    lines.append("| dataset | model | objective | r per seed | median |\n|---|---|---|---|---|")
    for (ds, m, k), v in sorted(rec.items()):
        med = "—" if v["median"] is None else f"{v['median']:+.2f}"
        lines.append(f"| {ds} | {m} | {OBJ[k]} | {' '.join(f'{x:+.2f}' for x in v['r'])} | {med} |")
    open(os.path.join(out, "EXP34_tables_objective_specialisation.md"), "w").write("\n".join(lines))
    return spec, rec


def downstream_tables(DS, out):
    """Phase D / G: full-supervision linear test accuracy per representation; label budgets."""
    A = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(dict)))   # A[(ds,task)][model][rep][seed]
    LL = collections.defaultdict(lambda: collections.defaultdict(lambda: collections.defaultdict(dict)))
    for r in DS:
        cond = r["kind"] == "conditioned"
        for c in r["cells"]:
            if c["block"] == "components" or (c["block"] == "landscape" and c["rep"] == "fixed"):
                rep = "fused" if c["block"] == "landscape" else c["rep"]
                key = r["model"] if not cond else None
                if cond:
                    l = K(c["lam"])
                    nm = next((n for n, v in list(V.items()) + [("C", CEN)] if v == l), None)
                    if nm is None:
                        continue
                    key = f"{r['model']} @ {nm}"
                A[(r["dataset"], r["task"])][key][rep][r["seed"]] = c["test_acc"]
        for row in r.get("lowlabel", []):
            if r["kind"] == "conditioned":
                nm = next((n for n, v in list(V.items()) + [("C", CEN)] if v == K(row["lam"])), None)
                if nm is None:
                    continue
                key = f"{r['model']} @ {nm}"
            else:
                key = r["model"]
            LL[(r["dataset"], r["task"])][(key, row["rep"], row["k"])].setdefault(r["seed"], []).append(row["test"])
    reps = ("fused", "h1+h2", "raw_M1", "raw_M2", "R_fused", "u1", "u2")
    order = list(FAM["B1"]) + ["B1_plain_U1_noCLUB", "B1_plain_U2_noCLUB"] + list(FAM["B2"]) + [f"{m} @ {p}" for m in COND for p in ("R", "U1", "U2", "C")] + ["V1_paper"]
    lines = ["# Phase D -- full-supervision linear probe, test accuracy (train-fit, C on validation), mean ± sd over seeds\n"]
    for (ds, t), M in sorted(A.items()):
        lines += [f"\n## {ds} {t}\n", "| model | " + " | ".join(reps) + " |", "|---|" + "---|" * len(reps)]
        for m in order:
            if m in M:
                lines.append(f"| {m} | " + " | ".join(ms(list(M[m][rp].values())) for rp in reps) + " |")
    lines.append("\n# Label budgets (fixed C = 1; matched draws; test accuracy, mean over seeds x draws)\n")
    for (ds, t), D in sorted(LL.items()):
        lines += [f"\n## {ds} {t}\n", "| model | rep | 1 | 5 | 10 | 25 | 50 | 100 |", "|---|---|---|---|---|---|---|---|"]
        for m in order:
            for rp in ("fused_fixed", "h1+h2", "R_fused", "u1", "u2"):
                if any((m, rp, k) in D for k in (1, 5, 10, 25, 50, 100)):
                    lines.append(f"| {m} | {rp} | " + " | ".join(f"{np.mean([x for v in D[(m, rp, k)].values() for x in v]):.2f}" if (m, rp, k) in D else "—"
                                                                 for k in (1, 5, 10, 25, 50, 100)) + " |")
    open(os.path.join(out, "EXP34_tables_downstream_specialists.md"), "w").write("\n".join(lines))
    # downstream preference criterion
    prefers = {}
    for (ds, t), M in A.items():
        for fam, names in FAM.items():
            cen = M.get(names[3], {})
            for k, nm in zip(("R", "U1", "U2"), names[:3]):
                sp = M.get(nm, {})
                best = None
                for rp in reps:
                    seeds = sorted(set(sp.get(rp, {})) & set(cen.get("fused", {})))
                    d = [sp[rp][s] - cen["fused"][s] for s in seeds]
                    if len(d) == 3 and all(x >= 1 for x in d):
                        best = (rp, float(np.mean(d)))
                prefers[(ds, t, fam, k)] = best
    return A, prefers


def accessibility(SUP, DG, out):
    """Phase C: task x modality matrix (supervised end-to-end + frozen SSL lower bounds)."""
    S = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in SUP:
        for t, v in r["tasks"].items():
            S[(r["dataset"], t)][r["inputs"]].append((v["test"]["acc"], v["test"]["I_lb_bits"]))
    F = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in DG:
        if r["model"] not in ("B1_plain_C", "V2_plain"):
            continue
        for p in r["points"].values():
            for t, reps in p["probes"].items():
                for rp in ("h1", "h2", "h1+h2"):
                    F[(r["dataset"], t)][rp].append((reps[rp]["linear"]["acc"], reps[rp]["linear"]["I_lb_bits"], reps[rp]["mlp"]["I_lb_bits"]))
    lines = ["# Phase C -- task x modality accessibility\n",
             "Supervised = same encoder architecture trained end-to-end with labels. Frozen SSL = plain preference-independent SSL encoder "
             "(B1 centroid = Exp31 plain), linear / MLP probe. I_lb = H(Y) − CE in bits (a lower bound, not exact MI). "
             "'gain of both' = both − best single modality.\n",
             "| dataset | task | sup M1 acc / I_lb | sup M2 | sup both | gain of both (acc) | frozen h1 acc / I_lb(lin) / I_lb(MLP) | frozen h2 | frozen h1+h2 |",
             "|---|---|---|---|---|---|---|---|---|"]
    for key in sorted(set(S) | set(F)):
        s, f = S.get(key, {}), F.get(key, {})
        cell = lambda v: "—" if not v else f"{np.mean([x[0] for x in v]):.2f} / {np.mean([x[1] for x in v]):.3f}"          # noqa: E731
        cellf = lambda v: "—" if not v else f"{np.mean([x[0] for x in v]):.2f} / {np.mean([x[1] for x in v]):.3f} / {np.mean([x[2] for x in v]):.3f}"   # noqa: E731
        g = (np.mean([x[0] for x in s["both"]]) - max(np.mean([x[0] for x in s[m]]) for m in ("M1", "M2"))) if all(m in s for m in ("M1", "M2", "both")) else None
        lines.append(f"| {key[0]} | {key[1]} | {cell(s.get('M1'))} | {cell(s.get('M2'))} | {cell(s.get('both'))} | {'—' if g is None else f'{g:+.2f}'} | "
                     f"{cellf(f.get('h1'))} | {cellf(f.get('h2'))} | {cellf(f.get('h1+h2'))} |")
    open(os.path.join(out, "EXP34_tables_task_modality_accessibility.md"), "w").write("\n".join(lines))


def diagnostics_tables(DG, root, out):
    """Phase F: geometry, retrieval, leakage, information lower bounds; cross-model CKA from the feature dumps."""
    lines = ["# Phase F -- representation and information diagnostics (mean over seeds)\n",
             "| dataset | model @ point | erank fused | retrieval r1->r2 top1 / R@10 | leakage R2 u1->r1 / u2->r2 | CKA u1~r1 / u2~r2 / h1~h2 |",
             "|---|---|---|---|---|---|"]
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in DG:
        for pn, p in r["points"].items():
            k = (r["dataset"], f"{r['model']} @ {pn}")
            agg[k]["er"].append(p["erank"]["fused"]); agg[k]["t1"].append(p["retrieval_r1_r2"]["top1"]); agg[k]["r10"].append(p["retrieval_r1_r2"]["r10"])
            agg[k]["l1"].append(p["leakage_R2"]["u1->r1"]); agg[k]["l2"].append(p["leakage_R2"]["u2->r2"])
            agg[k]["c1"].append(p["cka"]["u1~r1"]); agg[k]["c2"].append(p["cka"]["u2~r2"]); agg[k]["ch"].append(p["cka"]["h1~h2"])
    for k, v in sorted(agg.items()):
        m = lambda x: np.mean(v[x])                                   # noqa: E731
        lines.append(f"| {k[0]} | {k[1]} | {m('er'):.1f} | {m('t1'):.1f} / {m('r10'):.1f} | {m('l1'):.2f} / {m('l2'):.2f} | {m('c1'):.2f} / {m('c2'):.2f} / {m('ch'):.2f} |")
    lines.append("\n## Information lower bounds I(Y;Z) >= H(Y) − CE (bits), linear / MLP probe, full supervision\n")
    lines.append("| dataset | task | model @ point | h1 | h2 | R | u1 | u2 | fused |\n|---|---|---|---|---|---|---|---|---|")
    I = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in DG:
        for pn, p in r["points"].items():
            for t, reps in p["probes"].items():
                for rp in ("h1", "h2", "R", "u1", "u2", "fused"):
                    I[(r["dataset"], t, f"{r['model']} @ {pn}")][rp].append((reps[rp]["linear"]["I_lb_bits"], reps[rp]["mlp"]["I_lb_bits"]))
    for k, v in sorted(I.items()):
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | " + " | ".join(f"{np.mean([x[0] for x in v[rp]]):.3f} / {np.mean([x[1] for x in v[rp]]):.3f}" for rp in ("h1", "h2", "R", "u1", "u2", "fused")) + " |")
    # cross-model CKA of the fused / h1 / h2 representations, seed 42, same fixed test samples
    lines.append("\n## Cross-model linear CKA (seed 42, 2000 fixed test samples)\n")
    for ds in sorted({r["dataset"] for r in DG}):
        feats = {}
        for f in sorted(glob.glob(os.path.join(root, "diag", f"{ds}__*__s42__features.npz"))):
            m = os.path.basename(f).split("__")[1]; z = np.load(f)
            for key in z.files:
                if "|" in key:
                    pn, rp = key.split("|"); feats[(f"{m} @ {pn}", rp)] = z[key]
        for rp in ("fused", "h1", "h2"):
            names = sorted({n for n, r_ in feats if r_ == rp})
            if len(names) < 2:
                continue
            def cka(X, Y):
                X = X - X.mean(0); Y = Y - Y.mean(0)
                return float(np.linalg.norm(X.T @ Y) ** 2 / (np.linalg.norm(X.T @ X) * np.linalg.norm(Y.T @ Y) + 1e-12))
            lines += [f"\n**{ds} {rp}**\n", "| | " + " | ".join(names) + " |", "|---|" + "---|" * len(names)]
            for a_ in names:
                lines.append(f"| {a_} | " + " | ".join(f"{cka(feats[(a_, rp)], feats[(b_, rp)]):.2f}" for b_ in names) + " |")
    open(os.path.join(out, "EXP34_tables_representation_information.md"), "w").write("\n".join(lines))


def gradient_tables(GD, out):
    lines = ["# Section 11 -- layer-wise gradients (raw; weighted as trained). Median over groups of each kind, mean over seeds\n",
             "| dataset | model | point | group kind | cos R~U1 | cos R~U2 | cos U1~U2 | cos to centroid L_R / L_U1 / L_U2 | share L_R / L_U1 / L_U2 | norm routed away (L_R / L_U1 / L_U2) |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    agg = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in GD:
        for pn, p in r["points"].items():
            for g, v in p["groups"].items():
                kind = g.split(":")[-1] if ":" in g else ("head" if g.startswith("head") else g)
                k = (r["dataset"], r["model"], pn, kind)
                for c in ("R~U1", "R~U2", "U1~U2"):
                    if v["cos"][c] is not None:
                        agg[k][c].append(v["cos"][c])
                for t in ("L_R", "L_U1", "L_U2"):
                    if v["cos_to_centroid"][t] is not None:
                        agg[k]["cc_" + t].append(v["cos_to_centroid"][t])
                    agg[k]["sh_" + t].append(v["share"][t]); agg[k]["ra_" + t].append(v["routed_away_norm"][t])
    f = lambda x: "—" if not x else f"{np.median(x):+.2f}"                           # noqa: E731
    for k, v in sorted(agg.items()):
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {f(v['R~U1'])} | {f(v['R~U2'])} | {f(v['U1~U2'])} | "
                     f"{f(v['cc_L_R'])} / {f(v['cc_L_U1'])} / {f(v['cc_L_U2'])} | "
                     f"{np.mean(v['sh_L_R']):.2f} / {np.mean(v['sh_L_U1']):.2f} / {np.mean(v['sh_L_U2']):.2f} | "
                     f"{np.sum(v['ra_L_R']):.2e} / {np.sum(v['ra_L_U1']):.2e} / {np.sum(v['ra_L_U2']):.2e} |")
    lines.append("\n## Alignment of the conditional own-objective gradient at vertex k with the B2 specialist k (median over groups)\n")
    lines.append("| dataset | model | seed | R | U1 | U2 |\n|---|---|---|---|---|---|")
    for r in GD:
        sa = r.get("specialist_alignment", {})
        cell = lambda x: x if isinstance(x, str) else f(list(v for v in x.values() if v is not None))       # noqa: E731
        lines.append(f"| {r['dataset']} | {r['model']} | {r['seed']} | " + " | ".join(cell(sa.get(k, {})) for k in ("R", "U1", "U2")) + " |")
    open(os.path.join(out, "EXP34_tables_gradients.md"), "w").write("\n".join(lines))


def decisions(spec, rec, prefers, A, out):
    lines = ["# Prespecified decision (criteria in the header of analyze34.py)\n",
             "| dataset | objectives that specialise (B1 or B2) | conditional recovery (exclusive) | tasks preferring a vertex specialist | cases |",
             "|---|---|---|---|---|"]
    for ds in sorted({k[0] for k in spec}):
        sp = [k for k in ("R", "U1", "U2") if spec.get((ds, "B1", k), {}).get("ok") or spec.get((ds, "B2", k), {}).get("ok")]
        rc = {k: rec.get((ds, "V2_exclusive", k), {}).get("median") for k in sp}
        pref = sorted({(t, fam, k, v[0]) for (d, t, fam, k), v in prefers.items() if d == ds and v})
        rec_fail = sum(1 for k in sp if rc[k] is None or rc[k] < 0.5); rec_ok = sum(1 for k in sp if rc[k] is not None and rc[k] >= 0.5)
        cases = []
        if len(sp) >= 2 and rec_fail >= 2:
            cases.append("A")
        if len(sp) < 2:
            cases.append("B")
        if len(sp) >= 2 and not pref:
            cases.append("C")
        if not pref:
            # D: specialists' best quality within 1 pp of the centroid on every task
            close = True
            for (d, t), M in A.items():
                if d != ds:
                    continue
                for fam, names in FAM.items():
                    cen = np.mean(list(M.get(names[3], {}).get("fused", {}).values()) or [np.nan])
                    for nm in names[:3]:
                        best = max((np.mean(list(v.values())) for v in M.get(nm, {}).values() if v), default=np.nan)
                        if not np.isnan(best) and not np.isnan(cen) and abs(best - cen) > 1:
                            close = False
            if close:
                cases.append("D")
        if len(sp) >= 2 and rec_ok >= 1 and pref:
            cases.append("E (check the reproduction at that vertex in the downstream table)")
        lines.append(f"| {ds} | {', '.join(sp) or 'none'} | {', '.join(f'{k}: {rc[k]:+.2f}' if rc[k] is not None else f'{k}: n/a' for k in sp) or '—'} | "
                     f"{'; '.join(f'{t} ← {fam} {k} ({rp})' for t, fam, k, rp in pref) or 'none'} | {', '.join(cases) or '—'} |")
    open(os.path.join(out, "EXP34_tables_decision.md"), "w").write("\n".join(lines))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); ap.add_argument("--out", default=None)
    a = ap.parse_args()
    out = a.out or os.path.join(a.root, "summary"); os.makedirs(out, exist_ok=True)
    DS, EN, DG = load(os.path.join(a.root, "downstream")), load(os.path.join(a.root, "encoder")), load(os.path.join(a.root, "diag"))
    SUP, GD = load(os.path.join(a.root, "supervised")), load(os.path.join(a.root, "gradients"))
    print(f"downstream {len(DS)} encoder {len(EN)} diag {len(DG)} supervised {len(SUP)} gradients {len(GD)}")
    spec, rec = objective_matrix(EN, out) if EN else ({}, {})
    A, prefers = downstream_tables(DS, out) if DS else ({}, {})
    accessibility(SUP, DG, out)
    if DG:
        diagnostics_tables(DG, a.root, out)
    if GD:
        gradient_tables(GD, out)
    decisions(spec, rec, prefers, A, out)
    print("->", out)


if __name__ == "__main__":
    main()

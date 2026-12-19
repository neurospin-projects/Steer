"""Experiment 36 -- analysis of the DIAGNOSTIC phases (A, B, E) on frozen checkpoints. Writes tables into <root>/summary_diag.

PRESPECIFIED READINGS (written 2026-12-19, before any Exp36 result):
  UNDERTRAINED (Trifeature, where the original critic A exists): further updates on frozen representations lower the
      VALIDATION InfoNCE loss of A by >= 0.5 nats per 128-sample chunk AND raise the pair AUC by >= 0.05 within 100 updates
      (validation, not training, decides).  On MultiBench the original critic is not stored -> not decidable from Exp31/35
      checkpoints; decided later from the Exp36 runs, which save their critics.
  FAST_LEARNER: a fresh critic reaches >= 90 % of its converged validation improvement within <= 25 updates.
  WEAK_BUT_RIGHT / WRONG_DIRECTION (gradients): median cos(CLUB gradient of critic X, of the converged critic) over the
      U-adapter and base groups at mixed preferences >= 0.7 (direction right) or < 0.3 (direction wrong); magnitude
      ratio = norm(X) / norm(converged).
  OVERFIT: converged critic's generalisation gap (validation - training InfoNCE) > 1 nat.
  PREF_SPECIFIC: at some preference the pooled converged critic's validation loss is >= 0.5 nats worse than a critic fitted
      at that preference (the pooled critic misses preference-specific dependence), reported separately for U-heavy points.
  CENTROID_COMPROMISE (annealing): median cos(aggregate update, centroid gradient) over groups >= 0.9 while
      median cos(objective-k aggregate, its vertex gradient) < 0.7, under the v1 schedule.
    python3 steer_v2/exp36_critic_annealing/analyze36_diag.py --root <exp36 output dir>
"""
import argparse
import collections
import glob
import json
import os

import numpy as np


def load(d):
    return [json.load(open(f)) for f in sorted(glob.glob(os.path.join(d, "*.json")))]


def at(curve, k):
    return next((c for c in curve if c["k"] == k), None)


def upto(curve, k):
    """the last recorded point with at most k updates (the smoke runs stop before 100)."""
    return [c for c in curve if c["k"] <= k][-1]


def critic_tables(CR, out):
    L = ["# Phase A / B -- critics on frozen representations\n",
         "Validation InfoNCE per 128-sample chunk (lower = better conditional likelihood; floor -ln 128 = -4.85), CLUB estimate, paired-vs-shuffled AUC.\n",
         "## Pooled critic (15 preferences, as trained): A = original, A+k = further updates, C = fresh\n",
         "| source | checkpoint | mod | original stored | A: val loss / AUC / CLUB | A+100 | A+1000 | C+1 | C+10 | C+25 | C+100 | C+1000 | gen. gap C+1000 | updates to 90 % (C) |",
         "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    verdict = collections.defaultdict(dict)
    f = lambda c: "—" if c is None else f"{c['val_infonce']:.2f} / {c['pair_auc']:.2f} / {c['club']:.2f}"     # noqa: E731
    for r in CR:
        for mod, R in r["modalities"].items():
            P = R["pooled"]; C = P["C_fresh"]; A = P.get("A_then_B")
            c0, cend = at(C, 0), C[-1]
            target = c0["val_infonce"] - 0.9 * (c0["val_infonce"] - cend["val_infonce"])
            k90 = next((c["k"] for c in C if c["val_infonce"] <= target), None)
            gap = cend.get("gen_gap")
            L.append(f"| {r['source']} | {r['tag']} | {mod} | {r['original_critic_available'][mod]} | {f(at(A, 0)) if A else 'not stored'} | {f(at(A, 100)) if A else '—'} | "
                     f"{f(at(A, 1000)) if A else '—'} | {f(at(C, 1))} | {f(at(C, 10))} | {f(at(C, 25))} | {f(at(C, 100))} | {f(at(C, 1000))} | "
                     f"{'—' if gap is None else f'{gap:+.2f}'} | {k90} |")
            v = verdict[(r["source"], r["tag"].split("__s")[0] if "__s" in r["tag"] else r["tag"].rsplit("_s", 1)[0])].setdefault(mod, [])
            e = dict(fast=(k90 is not None and k90 <= 25), overfit=(gap is not None and gap > 1.0))
            if A:
                a0, a100 = at(A, 0), upto(A, 100)
                e["undertrained"] = (a0["val_infonce"] - a100["val_infonce"] >= 0.5 and a100["pair_auc"] - a0["pair_auc"] >= 0.05)
                e["A_gain_loss"] = a0["val_infonce"] - a100["val_infonce"]; e["A_gain_auc"] = a100["pair_auc"] - a0["pair_auc"]
            v.append(e)
    L.append("\n## Preference tracking (section 9): pooled converged critic vs a critic fitted at that preference (C+300), validation loss / AUC\n")
    L.append("| source | checkpoint | mod | point | pooled-converged @ point | fitted @ point | difference (pooled - fitted) | A @ point (k = 0) |\n|---|---|---|---|---|---|---|---|")
    pref = collections.defaultdict(list)
    for r in CR:
        for mod, R in r["modalities"].items():
            for pn, e in R["per_preference"].items():
                pc, fc = e["pooled_converged_at_this_pref"], e["C_fresh"][-1]
                d = pc["val_infonce"] - fc["val_infonce"]; pref[(r["source"], mod, pn)].append(d)
                a0 = at(e["A_then_B"], 0) if "A_then_B" in e else None
                L.append(f"| {r['source']} | {r['tag']} | {mod} | {pn} | {pc['val_infonce']:.2f} / {pc['pair_auc']:.2f} | {fc['val_infonce']:.2f} / {fc['pair_auc']:.2f} | {d:+.2f} | {f(a0) if a0 else 'not stored'} |")
    L.append("\n## Critic learning rate (section 10): fresh pooled critic, validation loss / AUC after 25 / 100 / 300 updates\n")
    L.append("| source | checkpoint | mod | 0.1x | 1x | 3x | 10x |\n|---|---|---|---|---|---|---|")
    for r in CR:
        for mod, R in r["modalities"].items():
            L.append(f"| {r['source']} | {r['tag']} | {mod} | " + " | ".join(" ; ".join(f"{at(R['lr'][m], k)['val_infonce']:.2f}/{at(R['lr'][m], k)['pair_auc']:.2f}" for k in (25, 100, 300) if at(R['lr'][m], k))
                                                                 for m in ("0.1", "1.0", "3.0", "10.0")) + " |")
    L.append("\n## Section 7 -- CLUB gradients from different critics (routed; median over U-adapter + base groups at mixed preferences)\n")
    L.append("| source | checkpoint | mod | critic | magnitude vs converged | cos with converged | cos with original A | beta x norm / SSL norm | cos with SSL |\n|---|---|---|---|---|---|---|---|---|")
    gdir = collections.defaultdict(list)
    for r in CR:
        for mod, R in r["modalities"].items():
            acc = collections.defaultdict(lambda: collections.defaultdict(list))
            for pn, rows in R["gradients"].items():
                if pn not in ("C", "R-heavy", "U1-heavy", "U2-heavy"):
                    continue
                for g, v in rows.items():
                    if g == "ssl_norm" or not (g.endswith(":Uadapter") or g.endswith(":W")):
                        continue
                    ref = v.get("C_conv", {}).get("norm") or 0
                    for name, x in v.items():
                        if not isinstance(x, dict):
                            continue
                        if ref > 0:
                            acc[name]["mag"].append(x["norm"] / ref)
                        for kk, key in (("cosC", "cos_C_conv"), ("cosA", "cos_A"), ("ratio", "ratio_to_ssl"), ("cosS", "cos_ssl")):
                            if x.get(key) is not None:
                                acc[name][kk].append(x[key])
            for name, d in acc.items():
                med = lambda k: "—" if not d[k] else f"{np.median(d[k]):.2f}"          # noqa: E731
                L.append(f"| {r['source']} | {r['tag']} | {mod} | {name} | {med('mag')} | {med('cosC')} | {med('cosA')} | {med('ratio')} | {med('cosS')} |")
                if d["cosC"]:
                    gdir[(r["source"], name)].append(float(np.median(d["cosC"])))
    open(os.path.join(out, "EXP36_tables_critics.md"), "w").write("\n".join(L))
    return verdict, pref, gdir


def anneal_tables(AN, SC, out):
    L = ["# Phase E -- annealing\n"]
    if SC:
        L += ["## Schedules (exact preference vectors supplied; per-epoch summaries at start / 10 % / 50 % / end)\n",
              "| dataset | schedule | mean max coordinate (start / 10 % / 50 % / end) | near-vertex >= 0.9 (same) | U1-vertex share of U1 adapter signal (end) |", "|---|---|---|---|---|"]
        for ds, S in SC.items():
            for nm, rows in S.items():
                n = len(rows); pick = [rows[0], rows[n // 10], rows[n // 2], rows[-1]]
                L.append(f"| {ds} | {nm} | {' / '.join(format(x['mean_max_coord'], '.2f') for x in pick)} | "
                         f"{' / '.join(format(x['near_vertex_09'], '.2f') for x in pick)} | {rows[-1]['u1_vertex_share']:.3f} |")
    L += ["\n## Gradient-level comparison (median over parameter groups; aggregate = mean update over the 15 preferences the schedule supplies)\n",
          "Note: every schedule's 15-point set is symmetric (mean lambda_k = 1/3), so the aggregate DIRECTION differs from the centroid gradient only through the "
          "lambda-dependence of the adapted forward; the schedules differ mainly in MAGNITUDE per family (adapter signal ~ lambda_k^2): see 'norm vs v1'.\n",
          "| dataset | checkpoint | frac | critic | schedule | cos(agg, centroid) | cos(agg, R / U1 / U2 vertex) | obj R: cos(vertex) / cos(specialist) | obj U1 | obj U2 | norm vs v1: R adapters / U adapters / base W |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    comp = {}
    for r in AN:
        V1 = r["schedules"]["v1"]["groups"]
        for nm, S in r["schedules"].items():
            G = S["groups"].values()
            nr = {fam: [S["groups"][g]["norm_aggregate"] / V1[g]["norm_aggregate"] for g in S["groups"] if g.endswith(fam) and V1[g]["norm_aggregate"] > 0]
                  for fam in (":Radapter", ":Uadapter", ":W")}
            med = lambda xs: "—" if not xs else f"{np.median(xs):.2f}"                     # noqa: E731
            cc = [g["cos_centroid"] for g in G if g["cos_centroid"] is not None]
            cv = {k: [g["cos_vertex"][k] for g in G if g["cos_vertex"][k] is not None] for k in ("R", "U1", "U2")}
            ob = {k: ([g[f"obj_{k}"]["cos_vertex"] for g in G if f"obj_{k}" in g and g[f"obj_{k}"]["cos_vertex"] is not None],
                      [g[f"obj_{k}"]["cos_specialist"] for g in G if f"obj_{k}" in g and g[f"obj_{k}"]["cos_specialist"] is not None]) for k in ("R", "U1", "U2")}
            L.append(f"| {r['dataset']} | {r['model']} s{r['seed']} | {r['frac']} | {r['critic'][:8]} | {nm} | {med(cc)} | {med(cv['R'])} / {med(cv['U1'])} / {med(cv['U2'])} | "
                     + " | ".join(f"{med(ob[k][0])} / {med(ob[k][1])}" for k in ("R", "U1", "U2")) + " | "
                     + " / ".join(med(nr[f]) for f in (":Radapter", ":Uadapter", ":W")) + " |")
            comp[(r["dataset"], r["model"], r["seed"], nm)] = dict(cc=np.median(cc) if cc else None, ob={k: np.median(ob[k][0]) if ob[k][0] else None for k in ob})
    open(os.path.join(out, "EXP36_tables_annealing.md"), "w").write("\n".join(L))
    return comp


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--root", required=True); a = ap.parse_args()
    out = os.path.join(a.root, "summary_diag"); os.makedirs(out, exist_ok=True)
    CR, AN = load(os.path.join(a.root, "critic")), load(os.path.join(a.root, "anneal"))
    sf = os.path.join(a.root, "schedules", "annealing_schedules.json"); SC = json.load(open(sf)) if os.path.exists(sf) else None
    print(f"critic {len(CR)} anneal {len(AN)} schedules {'yes' if SC else 'no'}")
    verdict, pref, gdir = critic_tables(CR, out) if CR else ({}, {}, {})
    comp = anneal_tables(AN, SC, out) if (AN or SC) else {}
    lines = ["# Prespecified diagnostic readings (header of analyze36_diag.py)\n"]
    for k, v in verdict.items():
        for mod, es in v.items():
            ut = [e["undertrained"] for e in es if "undertrained" in e]
            lines.append(f"- {k[0]} {k[1]} {mod}: UNDERTRAINED {'n/a (original not stored)' if not ut else f'{sum(ut)}/{len(ut)} seeds'}; "
                         f"FAST_LEARNER {sum(e['fast'] for e in es)}/{len(es)}; OVERFIT {sum(e['overfit'] for e in es)}/{len(es)}")
    for (src, mod, pn), ds_ in sorted(pref.items()):
        lines.append(f"- {src} {mod} {pn}: pooled - per-preference validation loss {np.mean(ds_):+.2f} (PREF_SPECIFIC if >= 0.5)")
    for (src, name), cs in sorted(gdir.items()):
        lines.append(f"- gradients {src} critic {name}: median cos with the converged critic {np.mean(cs):.2f} (>= 0.7 direction right, < 0.3 wrong)")
    for k, v in sorted(comp.items(), key=lambda t: (t[0][0], str(t[0][1]), t[0][3])):
        if v["cc"] is not None:
            cmp_ = v["cc"] >= 0.9 and any(x is not None and x < 0.7 for x in v["ob"].values())
            lines.append(f"- annealing {k[0]} {k[1]} s{k[2]} {k[3]}: cos(agg, centroid) {v['cc']:.2f}; own-vertex cos " + ", ".join(f"{o} {x:.2f}" for o, x in v["ob"].items() if x is not None)
                         + (" -> CENTROID_COMPROMISE" if cmp_ and k[3] == "v1" else ""))
    open(os.path.join(out, "EXP36_diagnostic_readings.md"), "w").write("\n".join(lines))
    print("->", out)


if __name__ == "__main__":
    main()

"""Experiment 32 analysis (Parts A and B). Reads adapter_strength.py and preference_gradients.py JSONs; writes tables,
heatmaps and the decisions.

PRESPECIFIED CRITERIA (2026-12-16, before any Experiment 32 result; held-out 3000 unless stated; 3 seeds)
Part A (adapter strength, D at cwes):
  PROMISING arm  = its validation-selected alpha != 1  AND  held-out U2 (linear, full labels, at h) >= reference + 2 pp
                   (seed mean, same sign in 3/3 seeds)  AND  MLP accuracy at h >= reference - 1 pp.
  ACCEPTABLE     = for that arm's selected alpha (Stage 2): own-vertex R<-M1 and R<-M2 one-shot >= reference - 3,
                   U1 >= reference - 2; mean over centroid + the three heavy mixtures of every factor >= reference - 2;
                   maximum vertex contrast (own - worst other vertex) >= reference - 3 (U) / - 5 (R).
  DEGRADATION-ONLY flag: U2 own - worst other vertex increases by >= 2 while own-vertex U2 does not improve by >= 2.
  RECOVERY       = U2 at h of the intervention >= the reference's conv3 accuracy - 1 pp.
  FAMILY-SPECIFIC = the same arm moves the control family's own factor (U1 at U1 vertex / R one-shot at R vertex) by < 2 pp.
Part B (inter-preference gradients, D cwes unless stated):
  INTERFERENCE in a branch = in conv5 or the final layer (or all layers pooled), the mean cos(own vertex, active mixed
     preference) < 0 in 3/3 seeds, OR the fraction of negative preference pairs >= 0.30 with mean negative cosine <= -0.10
     in 3/3 seeds, with the per-batch median cos-to-vertex < 0 (consistency across batches).
  AGGREGATE MISALIGNMENT = cos(own vertex, aggregated 15-preference training gradient) < 0.5 in 3/3 seeds
     (< 0 = the training aggregate opposes the vertex direction).
  U2-SPECIFIC   = U2-M2 meets INTERFERENCE or AGGREGATE MISALIGNMENT and neither U1-M1 nor R-M1 / R-M2 does.
  FORWARD INTERACTION (R adapter alters the U2 signal) = cos(U2 branch gradient with vs without the M2 R adapter) < 0.7 at
     a mixed preference in 3/3 seeds; accessibility effect reported separately (>= 2 pp = material).
Recommendation rule: layer-specific adapter scaling is justified only by a PROMISING and ACCEPTABLE arm; vertex-focused
  optimisation only by U2-M2 INTERFERENCE or AGGREGATE MISALIGNMENT that is U2-SPECIFIC; sharper loss weighting only if
  weighted norms at the U vertex are small relative to mixed preferences (insufficient emphasis) -- otherwise retain V2.0.

    python3 steer_v2/exp32_adapter_strength_and_interference/analyze_exp32.py --a <dir> --b <dir> --out <dir>
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

SEEDS = (42, 43, 44)


def mean(v):
    v = [x for x in v if x is not None and not (isinstance(x, float) and np.isnan(x))]
    return float(np.mean(v)) if v else float("nan")


def a_val(st, key, rep, k=0, field="heldout"):
    e = st.get(key)
    if e is None:
        return np.nan
    v = [r[field] for r in e["rows"] if r["rep"] == rep and r["k"] == k]
    return 100 * float(np.mean(v)) if v else np.nan


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--a", required=True); ap.add_argument("--b", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(); os.makedirs(a.out, exist_ok=True)
    A = {s: json.load(open(os.path.join(a.a, f"D_s{s}.json"))) for s in SEEDS if os.path.exists(os.path.join(a.a, f"D_s{s}.json"))}
    B = {s: json.load(open(os.path.join(a.b, f"exp27_cond_d9600unifullexcl_s{s}.json"))) for s in SEEDS
         if os.path.exists(os.path.join(a.b, f"exp27_cond_d9600unifullexcl_s{s}.json"))}
    L = ["# EXPERIMENT 32 — adapter strength (Part A) and inter-preference gradient interference (Part B), STEER V2.0 (Exp27 D)", "",
         f"Seeds: Part A {sorted(A)}, Part B {sorted(B)}. Held-out 3000 [test 200]; inference / gradients only; criteria fixed before results (script header).", ""]
    J = {}
    # ------------------------------------------------------------------ Part A
    if A:
        stages = ["m2_conv1", "m2_conv2", "m2_conv3", "m2_conv4", "m2_conv5", "m2_pre", "m2_h", "m2_head_u", "fused"]
        arms = ["B_all", "C_conv5", "D_final", "E_conv5+final", "conv3", "conv4"]
        L += ["## Part A — U2 at the U2 vertex: linear full-label accuracy per stage (seed mean) under U2-adapter multipliers", "",
              "| arm | alpha | " + " | ".join(s.replace("m2_", "") for s in stages) + " | h k=1 | h k=25 | MLP h | I_LB h | cos(h, ref h) | erank h | U2 margin |",
              "|---|---|" + "---|" * (len(stages) + 7)]
        def row(key, nm, al):
            cells = [f"{mean([a_val(A[s]['stage1'], key, st) for s in A]):.1f}" for st in stages]
            k1 = mean([a_val(A[s]["stage1"], key, "m2_h", 1) for s in A]); k25 = mean([a_val(A[s]["stage1"], key, "m2_h", 25) for s in A])
            ml = mean([100 * A[s]["stage1"][key]["mlp"]["m2_h"]["mlp_heldout"] for s in A if key in A[s]["stage1"]])
            il = mean([A[s]["stage1"][key]["mlp"]["m2_h"]["I_LB"] for s in A if key in A[s]["stage1"]])
            g = {f: mean([A[s]["stage1"][key]["geom"][f] for s in A if key in A[s]["stage1"]]) for f in ("cos_to_reference", "erank", "margin")}
            return f"| {nm} | {al} | " + " | ".join(cells) + f" | {k1:.1f} | {k25:.1f} | {ml:.1f} | {il:.2f} | {g['cos_to_reference']:.3f} | {g['erank']:.1f} | {g['margin']:.3f} |"
        L.append(row("U2|reference|1.0", "reference", 1.0))
        for arm in arms:
            for al in (0.0, 0.25, 0.5, 0.75, 1.5):
                if any(f"U2|{arm}|{al}" in A[s]["stage1"] for s in A):
                    L.append(row(f"U2|{arm}|{al}", arm, al))
        ref_h = [a_val(A[s]["stage1"], "U2|reference|1.0", "m2_h") for s in A]
        ref_c3 = mean([a_val(A[s]["stage1"], "U2|reference|1.0", "m2_conv3") for s in A])
        ref_mlp = mean([100 * A[s]["stage1"]["U2|reference|1.0"]["mlp"]["m2_h"]["mlp_heldout"] for s in A])
        L += ["", f"MLP-probe I_LB validity (clipped training-range standardisation): " +
              ", ".join(f"{st}: {sum(1 for s in A for k_, e in A[s]['stage1'].items() if st in e['mlp'] and e['mlp'][st]['I_LB_valid'])}/"
                        f"{sum(1 for s in A for k_, e in A[s]['stage1'].items() if st in e['mlp'])} valid" for st in ('m2_conv3', 'm2_conv4', 'm2_conv5', 'm2_pre', 'm2_h')), ""]
        L += ["### Validation-selected alpha per arm and the prespecified decision", "", "| arm | selected alpha per seed | held-out U2 at h: selected − reference (per seed) | MLP h Δ | PROMISING | recovers conv3 level |", "|---|---|---|---|---|---|"]
        promising = {}
        for arm in arms:
            sels = [A[s].get("selected_alpha_validation", {}).get(arm) for s in A]
            d, dm = [], []
            for s, al in zip(A, sels):
                if al is None:
                    continue
                key = "U2|reference|1.0" if al == 1.0 else f"U2|{arm}|{al}"
                d.append(a_val(A[s]["stage1"], key, "m2_h") - a_val(A[s]["stage1"], "U2|reference|1.0", "m2_h"))
                dm.append(100 * (A[s]["stage1"][key]["mlp"]["m2_h"]["mlp_heldout"] - A[s]["stage1"]["U2|reference|1.0"]["mlp"]["m2_h"]["mlp_heldout"]))
            prom = all(x != 1.0 for x in sels if x is not None) and len(d) == len(A) and np.mean(d) >= 2 and all(x > 0 for x in d) and np.mean(dm) >= -1
            rec = np.mean(ref_h) + np.mean(d) >= ref_c3 - 1 if d else False
            promising[arm] = prom
            L.append(f"| {arm} | {sels} | {np.mean(d):+.1f} ({', '.join(f'{x:+.1f}' for x in d)}) | {np.mean(dm):+.1f} | {'YES' if prom else 'no'} | {'yes' if rec else 'no'} |")
        J["A_promising"] = promising
        # controls
        L += ["", "### Control families (own factor at own vertex, h; linear full for U1, one-shot for R)", "", "| family | arm | alpha 0 | 0.5 | reference | 1.5 |", "|---|---|---|---|---|---|"]
        for fam, rep, k in (("U1", "m1_h", 0), ("R", "m1_h", 1)):
            for arm in ("B_all", "C_conv5", "D_final", "E_conv5+final"):
                ref = mean([a_val(A[s]["stage1"], f"{fam}|reference|1.0", rep, k) for s in A])
                L.append(f"| {fam} | {arm} | " + " | ".join(f"{mean([a_val(A[s]['stage1'], f'{fam}|{arm}|{al}', rep, k) for s in A]):.1f}" for al in (0.0, 0.5)) +
                         f" | {ref:.1f} | {mean([a_val(A[s]['stage1'], f'{fam}|{arm}|1.5', rep, k) for s in A]):.1f} |")
        # stage 2
        L += ["", "### Stage 2 — preference responses of the validation-selected interventions (held-out; seed means)", ""]
        pts = ["R", "U1", "U2", "C", "Rh", "U1h", "U2h", "R->U2@0.25", "R->U2@0.5", "R->U2@0.75", "U1->U2@0.25", "U1->U2@0.5", "U1->U2@0.75", "off"]
        keys = sorted({k_ for s in A for k_ in A[s].get("stage2", {})})
        for k_ in keys:
            L += [f"**{k_}**", "", "| measure | " + " | ".join(pts) + " | own−C | own−off | own−worst other vertex |", "|---|" + "---|" * (len(pts) + 3)]
            for meas, own in (("R<-m1", "R"), ("R<-m2", "R"), ("U1<-m1", "U1"), ("U2<-m2", "U2")):
                v = {p: mean([100 * A[s]["stage2"][k_][p][meas]["heldout"] for s in A if k_ in A[s].get("stage2", {})]) for p in pts}
                others = [v[x] for x in ("R", "U1", "U2") if x != own]
                L.append(f"| {meas} | " + " | ".join(f"{v[p]:.1f}" for p in pts) + f" | {v[own] - v['C']:+.1f} | {v[own] - v['off']:+.1f} | {v[own] - min(others):+.1f} |")
            L.append("")
    # ------------------------------------------------------------------ Part B
    if B:
        layers = ["conv1", "conv2", "conv3", "conv4", "conv5", "final", "all_layers"]
        L += ["## Part B — same-objective gradients across preferences (cwes; cos to own-vertex gradient over ACTIVE mixed preferences)", "",
              "| branch | " + " | ".join(layers) + " | frac negative pairs (all layers) | cos(vertex, 15-pref aggregate) | projection |", "|---|" + "---|" * (len(layers) + 3)]
        decisions = {}
        for b in ("R-M1", "R-M2", "U1-M1", "U2-M2"):
            cells, interf, misal = [], [], []
            for l in layers:
                ms = [mean(list(B[s]["cwes"]["branches"][b][l]["cos_to_vertex"].values())) for s in B]
                cells.append(f"{np.mean(ms):+.2f} [{min(ms):+.2f}]")
                if l in ("conv5", "final", "all_layers"):
                    fn = [B[s]["cwes"]["branches"][b][l]["frac_negative_pairs"] for s in B]
                    mn = [B[s]["cwes"]["branches"][b][l]["mean_negative"] for s in B]
                    pb = [np.median(B[s]["cwes"]["branches"][b][l].get("per_batch_cos_to_vertex", [np.nan]) or [np.nan]) for s in B] if l != "all_layers" else [np.nan]
                    c1 = all(x < 0 for x in ms)
                    c2 = all(f is not None and f >= 0.30 for f in fn) and all(x is not None and x <= -0.10 for x in mn) and (l == "all_layers" or all(x < 0 for x in pb))
                    interf.append(c1 or c2)
            al = [B[s]["cwes"]["branches"][b]["all_layers"]["cos_vertex_aggregate"] for s in B]
            pr = [B[s]["cwes"]["branches"][b]["all_layers"]["projection_aggregate_on_vertex"] for s in B]
            fneg = [B[s]["cwes"]["branches"][b]["all_layers"]["frac_negative_pairs"] for s in B]
            decisions[b] = dict(interference=any(interf), misalignment=all(x is not None and x < 0.5 for x in al), cos_agg=al)
            L.append(f"| {b} | " + " | ".join(cells) + f" | {mean(fneg):.2f} | {mean(al):+.2f} ({', '.join(f'{x:+.2f}' for x in al)}) | {mean(pr):+.2f} |")
        L += ["", "### Weighted vs unweighted vs intrinsic norms (all layers; seed mean) — where does a weak contribution come from?", "",
              "| branch | vertex: unweighted / weighted | mixed (λ_k = 0.5) mean | mixed (λ_k = 0.25) mean | intrinsic at λ_k = 0.25 / vertex |", "|---|---|---|---|---|"]
        for b in decisions:
            def nm(field, sel):
                v = []
                for s in B:
                    d = B[s]["cwes"]["branches"][b]["all_layers"][field]
                    k = {"R-M1": 0, "R-M2": 0, "U1-M1": 1, "U2-M2": 2}[b]
                    v += [x for p, x in d.items() if abs(float(p.strip("()").split(",")[k]) - sel) < 1e-3]
                return mean(v)
            L.append(f"| {b} | {nm('norm_unweighted', 1.0):.3g} / {nm('norm_weighted', 1.0):.3g} | {nm('norm_weighted', 0.5):.3g} | {nm('norm_weighted', 0.25):.3g} | "
                     f"{nm('norm_intrinsic', 0.25) / max(nm('norm_intrinsic', 1.0), 1e-30):.2f} |")
        L += ["", "### CLUB vs contrastive (U branches, all layers pooled per seed): cos(contrastive-only gradient, total) at mixed preferences", ""]
        for b in ("U1-M1", "U2-M2"):
            v = [x["cos_contrastive_vs_total"] for s in B for l in layers[:-1] for x in B[s]["cwes"]["branches"][b][l].get("club", {}).values()]
            L.append(f"- {b}: mean {mean(v):+.3f}, min {min([x for x in v if x is not None] or [np.nan]):+.3f}")
        L += ["", "### Training stages (all layers): mean cos to own vertex — best / cwes / final", ""]
        for b in decisions:
            L.append(f"- {b}: " + " / ".join(f"{mean([mean(list(B[s][w]['branches'][b]['all_layers']['cos_to_vertex'].values())) for s in B if w in B[s]]):+.2f}" for w in ("best", "cwes", "final")))
        # forward interaction
        fi = [B[s]["cwes"].get("forward_interaction") for s in B if B[s]["cwes"].get("forward_interaction")]
        if fi:
            L += ["", "### Forward interaction (own coefficient fixed; non-corresponding / corresponding family disabled; held-out linear full accuracy, loss, gradient cos)", "",
                  "| objective @ mixture | acc own vertex | acc all active | acc w/o non-corresponding | acc w/o own | loss all / w/o non-corr / w/o own | cos(grad all, w/o non-corr) |", "|---|---|---|---|---|---|---|"]
            fwd = {}
            for k_ in fi[0]:
                if k_.endswith("own_vertex"):
                    continue
                obj = k_.split("|")[0]
                ov = mean([100 * f[f"{obj}|own_vertex"]["heldout"] for f in fi])
                g = lambda c, fld: mean([(100 if fld == "heldout" else 1) * f[k_][c][fld] for f in fi])   # noqa: E731
                cs = [f[k_]["cos_grad_all_vs_no_noncorr"] for f in fi]
                fwd[k_] = all(x is not None and x < 0.7 for x in cs)
                L.append(f"| {k_} | {ov:.1f} | {g('all', 'heldout'):.1f} | {g('no_noncorr', 'heldout'):.1f} | {g('no_own', 'heldout'):.1f} | "
                         f"{g('all', 'loss'):.3f} / {g('no_noncorr', 'loss'):.3f} / {g('no_own', 'loss'):.3f} | {mean(cs):+.2f} ({min(cs):+.2f}) |")
            J["B_forward_interaction"] = fwd
        u2 = decisions["U2-M2"]; others = [decisions[x] for x in ("R-M1", "R-M2", "U1-M1")]
        specific = (u2["interference"] or u2["misalignment"]) and not any(o["interference"] or o["misalignment"] for o in others)
        J["B"] = dict(decisions, u2_specific=specific)
        L += ["", "### Part B decisions", ""] + [f"- {b}: INTERFERENCE {'YES' if d['interference'] else 'no'}; AGGREGATE MISALIGNMENT {'YES' if d['misalignment'] else 'no'}" for b, d in decisions.items()] + \
             [f"- U2-SPECIFIC: {'YES' if specific else 'no'}"]
        try:
            heatmaps(B, a.out)
        except Exception as e:
            print("heatmaps failed:", e)
    # ------------------------------------------------------------------ recommendation
    rec = []
    if J.get("A_promising") and any(J["A_promising"].values()):
        rec.append("a PROMISING layer-specific adapter-strength arm exists -> check ACCEPTABLE in Stage 2 before considering layer-specific scaling")
    if J.get("B", {}).get("u2_specific"):
        rec.append("U2-specific inter-preference interference / misalignment -> vertex-focused optimisation is the indicated candidate")
    L += ["", "## Recommendation (prespecified rule)", "", "- " + ("; ".join(rec) if rec else "no diagnostic meets its criterion -> **retain STEER V2.0**")]
    open(os.path.join(a.out, "EXP32_tables_adapter_strength_and_preference_gradients.md"), "w").write("\n".join(L) + "\n")
    json.dump(J, open(os.path.join(a.out, "decisions.json"), "w"), indent=1, default=str)
    print("\n".join(L[-25:])); print("->", a.out)


def heatmaps(B, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    branches = ("R-M1", "R-M2", "U1-M1", "U2-M2")
    for lay in ("all_layers", "conv5", "final"):
        fig, ax = plt.subplots(1, 4, figsize=(18, 4.4))
        for j, b in enumerate(branches):
            mats = [np.array([[np.nan if x is None else x for x in r] for r in B[s]["cwes"]["branches"][b][lay]["pairwise"]]) for s in B]
            M = np.nanmean(mats, 0); ks = B[next(iter(B))]["cwes"]["branches"][b][lay]["active"]
            im = ax[j].imshow(M, vmin=-1, vmax=1, cmap="RdBu_r"); ax[j].set_title(f"{b} — {lay}", fontsize=9)
            ax[j].set_xticks(range(len(ks))); ax[j].set_xticklabels(ks, rotation=90, fontsize=5); ax[j].set_yticks(range(len(ks))); ax[j].set_yticklabels(ks, fontsize=5)
        fig.colorbar(im, ax=ax, shrink=0.7); fig.savefig(os.path.join(out, f"EXP32_gradient_cosine_heatmaps_{lay}.png"), dpi=130, bbox_inches="tight"); plt.close(fig)


if __name__ == "__main__":
    main()

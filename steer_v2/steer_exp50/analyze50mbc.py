"""steer_exp50 on real data, variants A, B, C (D when it exists): tables and prespecified reading (protocol STEER_EXP50_CD, section 5).    python3 steer_v2/steer_exp50/analyze50mbc.py      -> STEER_EXP50MB_CD_tables.md, STEER_EXP50MB_CD_reading.json"""
import argparse
import glob
import json
import os

import numpy as np
from scipy.stats import spearmanr

J = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "icml_outputs", "jeanzay"); ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=os.path.join(J, "steer_exp50mb")); ap.add_argument("--ref", default=os.path.join(J, "exp39_club_steering", "20261220")); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--tag", default=""); a = ap.parse_args()
V = {"R": (1, 0, 0), "U1": (0, 1, 0), "U2": (0, 0, 1), "C": (1 / 3,) * 3}; NM = {"A": "A, control", "B": "B, removal, k-means groups", "C": "C, removal, continuous", "D": "D, C + equal head weights", "E": "Exp39 B, same model without conditional negatives"}; near = lambda x, y: max(abs(p - q) for p, q in zip(x, y)) < 1e-3; L, read = ["# STEER_EXP50 A, B, C, D on real data: tables", "", "M1 = vision, M2 = text. L_R, L_U1, L_U2 are ordinary contrastive losses on held-out views (lower = the information is easier to recover). No factor labels exist here.", ""], {}      # noqa: E731


def js(root, kind, ds, model, seed, end=""):
    p = os.path.join(root, kind, f"{ds}__{model}__s{seed}{end}.json"); return json.load(open(p)) if os.path.exists(p) else None


def table(t, head, rows):
    if rows:
        L.extend([f"## {t}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows] + [""])


PAIRS = (("A", "B"), ("B", "C"), ("C", "D"))
for ds in ("mosei_multitask", "humor"):
    src = {**{c: (os.path.join(a.dir, "eval"), f"V2_s50{c}") for c in "ABCD"}, "E": (a.ref, "V2_e39B")}; enc = {c: js(r, "encoder", ds, m, a.seed) for c, (r, m) in src.items()}; dep = {c: js(r, "dep", ds, m, a.seed) for c, (r, m) in src.items()}
    diag = {c: js(os.path.join(a.dir, "eval"), "diag", ds, m, a.seed) for c, (_, m) in src.items()}; down = {c: [json.load(open(f)) for f in sorted(glob.glob(os.path.join(r, "downstream", f"{ds}__{m}__s{a.seed}__*.json")))] for c, (r, m) in src.items()}
    if not enc["C"] and not enc["D"]:
        continue
    at = lambda e, p: next(o for o in e["objectives"] if near(o["lam"], V[p])); refs = [e for e in (js(a.ref, "encoder", ds, "V2_e39B", s) for s in (42, 43, 44)) if e]; sd = {k: float(np.std([at(e, "C")[f"L_{k}"] for e in refs], ddof=1)) if len(refs) > 1 else float("nan") for k in ("R", "U1", "U2")}; out = read[ds] = dict(seed_sd_at_centroid=sd)      # noqa: E731
    rows = []
    for c, e in enc.items():
        for j, k in enumerate(("R", "U1", "U2")):
            if e:
                g = at(e, "C")[f"L_{k}"] - at(e, k)[f"L_{k}"]; r = float(spearmanr([o["lam"][j] for o in e["objectives"]], [-o[f"L_{k}"] for o in e["objectives"]])[0]); s = bool(g > 2 * sd[k] and r > 0.5); out.setdefault("steering", {}).setdefault(c, {})[k] = dict(gain=g, order=r, steers=s); rows.append([NM[c], k] + [f"{at(e, p)[f'L_{k}']:.3f}" for p in V] + [f"{g:+.3f}", f"{2 * sd[k]:.3f}", f"{r:+.2f}", s])
    table(f"{ds}: does each preference improve its own objective?", ["run", "objective", "at R", "at U1", "at U2", "at centroid", "gain of the own vertex", "2 seed SD", "rank correlation with its preference", "steers"], rows)

    def cka(e, r, p, q):
        ix = {n: next(i for i, l_ in enumerate(e["rep_points"]) if near(l_, V[n])) for n in (p, q)}; x = e["rep_pairs"][r]; i, j = ix[p], ix[q]; x = x["cka"] if isinstance(x, dict) else x; x = x[i][j] if x[i][j] is not None else x[j][i]; return x["cka"] if isinstance(x, dict) else x
    try:
        table(f"{ds}: similarity of the encoders between vertices (linear CKA)", ["run", "pair", "vision h1", "text h2"], [[NM[c], f"{p} - {q}", f"{cka(e, 'M1_final', p, q):.3f}", f"{cka(e, 'M2_final', p, q):.3f}"] for c, e in enc.items() if e for p, q in (("R", "U1"), ("R", "U2"), ("U1", "U2"), ("R", "C"), ("U1", "C"), ("U2", "C"))])
    except (KeyError, StopIteration, TypeError, IndexError) as x:
        L.append(f"(CKA table not available: {x!r})")
    rows = []
    for c, d in dep.items():
        if d:
            for p in ("C", "U1", "U2", "R"):
                q = d["points"][p]; rows.append([NM[c], p] + [f"{q['cross'][k]['ridge_r2']:.3f} / {q['cross'][k]['mlp_r2']:.3f}" for k in ("u1<-r2", "u2<-r1")] + [f"{q['pairs'][k]['rbf_cka']:.3f}" for k in ("r1~u1", "r2~u2", "r1~r2")] + [f"{q['collapse'][k]['erank']:.1f}" for k in ("h1", "h2", "r1", "r2", "u1", "u2")])
    table(f"{ds}: shared information left in the unique heads (R2 of predicting u from the other modality's r, linear / MLP; test)", ["run", "preference", "u1 from r2", "u2 from r1", "similarity r1-u1", "r2-u2", "r1-r2"] + [f"rank {k}" for k in ("h1", "h2", "r1", "r2", "u1", "u2")], rows)
    for x, y in PAIRS:
        if dep[x] and dep[y]:
            cl = {}; f = lambda c, p, k, w: max(dep[c]["points"][p]["cross"][k][w], 0.0)      # noqa: E731
            for k, own in (("u1<-r2", "U1"), ("u2<-r1", "U2")):
                for p in ("C", own):
                    cl[f"{k[:2]} at {p}"] = dict(**{c: [round(f(c, p, k, w), 3) for w in ("ridge_r2", "mlp_r2")] for c in (x, y)}, reduced=all(f(y, p, k, w) <= .75 * f(x, p, k, w) for w in ("ridge_r2", "mlp_r2")) and max(f(x, p, k, w) for w in ("ridge_r2", "mlp_r2")) >= .02, increased=any(f(y, p, k, w) >= f(x, p, k, w) / .75 + .01 for w in ("ridge_r2", "mlp_r2")))
            out.setdefault(f"{x}_vs_{y}", {})["shared_information_in_unique_heads"] = cl
    rows = []
    for c in "ABCD":
        for w in ("pcafull", "pca"):
            e = js(os.path.join(a.dir, "eval"), "dep", ds, f"V2_s50{c}_{w}", a.seed); t = js(os.path.join(a.dir, "eval"), "diag", ds, f"V2_s50{c}_{w}", a.seed); mp = os.path.join(a.dir, "checkpoints", ds, f"steer_exp50mb{a.tag}_{c}_seed{a.seed}_pca", "train_meta.json"); k_ = json.load(open(mp))["pca"] if os.path.exists(mp) else {}
            for p in ("C", "U1", "U2", "R") if e else ():
                q = e["points"][p]["cross"]; rows.append([NM[c], "before" if w == "pcafull" else "after", ", ".join(f"{h} {k_[h]['k']}" for h in ("r1", "r2", "u1", "u2") if h in k_), p] + [f"{q[k]['ridge_r2']:.3f} / {q[k]['mlp_r2']:.3f}" for k in ("u1<-r2", "u2<-r1")] + ([" / ".join(f"{np.mean([z['fused'][b]['bacc'] for z in t['points'][p]['probes'].values()]):.1f}" for b in ("linear", "mlp"))] if t else ["-"]))
    table(f"{ds}: adaptive PCA (99.5 %), before and after", ["run", "", "components of 64", "preference", "u1 from r2", "u2 from r1", "tasks, mean balanced accuracy, fused"], rows)
    rows = []
    for c, d in diag.items():
        for p in ("R", "U1", "U2", "C") if d else ():
            for t, q in d["points"][p]["probes"].items():
                rows.append([NM[c], t, p] + [f"{q[r]['linear']['bacc']:.1f} / {q[r]['mlp']['bacc']:.1f}" for r in ("h1", "h2", "r1", "r2", "u1", "u2", "fused")])
    table(f"{ds}: tasks, balanced accuracy on test, linear / MLP", ["run", "task", "preference", "h1", "h2", "r1", "r2", "u1", "u2", "fused"], rows)
    rows, best = [], {}
    for c, D in down.items():
        for d in D:
            x = [e for e in d["cells"] if e["block"] == "landscape" and e["rep"] in ("fixed", "fused_fixed")]
            if x:
                n = d["n"]["test"] if isinstance(d["n"], dict) else 0; n = n if isinstance(n, int) else sum(n.values()) if isinstance(n, dict) else 0; b = max(x, key=lambda e: e["val_bacc"]); acc = [e["test_bacc"] for e in x]; se = 100 * np.sqrt(.25 / n) if n else float("nan"); best[c, d["task"]] = b["test_bacc"]; rows.append([NM[c], d["task"], f"{b['test_bacc']:.1f}", str([round(v, 2) for v in b["lam"]]), f"{max(acc) - min(acc):.1f}", f"{2 * se:.1f}"])
    table(f"{ds}: fixed representation, preference chosen on validation", ["run", "task", "test balanced accuracy", "chosen preference", "span over preferences", "2 standard errors"], rows)
    for x, y in PAIRS:
        if enc[x] and enc[y]:
            o = out.setdefault(f"{x}_vs_{y}", {}); o["own_objective_ratio"] = {k: at(enc[y], k)[f"L_{k}"] / at(enc[x], k)[f"L_{k}"] for k in ("R", "U1", "U2")}; o["best_task_change"] = {t: v - best[x, t] for (c, t), v in best.items() if c == y and (x, t) in best}; o["kept"] = max(o["own_objective_ratio"].values()) <= 1.05 and all(v >= -1 for v in o["best_task_change"].values())
            cl = o.get("shared_information_in_unique_heads", {}); o["helps"] = bool(cl and any(q["reduced"] for q in cl.values()) and not any(q["increased"] for q in cl.values()) and o["kept"])
            try:
                o["CKA_U1_U2"] = {c: [round(cka(enc[c], r, "U1", "U2"), 3) for r in ("M1_final", "M2_final")] for c in (x, y)}
            except (KeyError, StopIteration, TypeError, IndexError):
                pass
    rows = []
    for c in "ABCD":
        d = os.path.join(a.dir, "checkpoints", ds, f"steer_exp50mb{a.tag}_{c}_seed{a.seed}", "train_log.json")
        if os.path.exists(d):
            log = json.load(open(d)); G = [e for e in log if e["kind"] == "groups"]; S = [e for e in log if e["kind"] == "step"]; S = S[int(.8 * len(S)):]; md = lambda k: np.median([e[k] for e in S if k in e]) if any(k in e for e in S) else float("nan")      # noqa: E731
            if G:
                rows.append([NM[c], "groups: agreement r1-r2, first / last", f"{G[0]['agreement_r1_r2']:.2f} / {G[-1]['agreement_r1_r2']:.2f}"])
            else:
                out.setdefault("neighbourhood_overlap_between_modalities", {})[c] = dict(value=float(md("neighbourhood/overlap_modalities")), chance=float(md("neighbourhood/overlap_modalities_chance")))
            rows += [[NM[c], k, f"{md(k):+.3f}"] for k in sorted({k for e in S for k in e if k.split("/")[0] in ("penalty", "neighbourhood", "penalty_centroid", "penalty_centroid_shuffled", "removal_over_acquisition_head", "removal_over_acquisition_encoder", "conflict_base", "conflict_adapters")})]
            pe = [e for e in log if e["kind"] == "preference"]; pe = pe[int(.75 * len(pe)):]; mp = lambda h, q, k: (lambda z: f"{np.median(z):.3g}" if z else "-")([e[k] for e in pe if e["head"] == h and e["preference"] == q])      # noqa: E731
            if pe:
                table(f"{ds}, {c}: strength of the removal at each active preference (head removal / acquisition; encoder removal / acquisition), end of training", ["grid preference", "r1", "r2", "u1", "u2"], [[q] + ["; ".join(mp(h, q, k) for k in ("head_ratio", "encoder_ratio")) for h in ("r1", "r2", "u1", "u2")] for q in dict.fromkeys(e["preference"] for e in pe)])
    table(f"{ds}: conditioning, penalties and gradients (median over the last 20 % of training)", ["run", "quantity", "value"], rows)
L += ["## Reading", "", "```", json.dumps(read, indent=1), "```"]; open(os.path.join(a.dir, "STEER_EXP50MB_CD_tables.md"), "w").write("\n".join(L) + "\n"); json.dump(read, open(os.path.join(a.dir, "STEER_EXP50MB_CD_reading.json"), "w"), indent=1); print("\n".join(L))

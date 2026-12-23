"""steer_exp50 on real data: tables and prespecified reading.    python3 steer_v2/steer_exp50/analyze50mb.py      -> STEER_EXP50MB_tables.md, STEER_EXP50MB_reading.json"""
import argparse
import glob
import json
import os

import numpy as np
from scipy.stats import spearmanr

J = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "icml_outputs", "jeanzay"); ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=os.path.join(J, "steer_exp50mb")); ap.add_argument("--ref", default=os.path.join(J, "exp39_club_steering", "20261220")); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--tag", default=""); a = ap.parse_args()
V = {"R": (1, 0, 0), "U1": (0, 1, 0), "U2": (0, 0, 1), "C": (1 / 3,) * 3}; NM = {"A": "A, control", "B": "B, removal", "E": "Exp39 B, same model without conditional negatives"}; near = lambda x, y: max(abs(p - q) for p, q in zip(x, y)) < 1e-3; L, read = ["# STEER_EXP50 on real data: tables", "", "M1 = vision, M2 = text. L_R, L_U1, L_U2 are ordinary contrastive losses on held-out views (lower = the information is easier to recover). No factor labels exist here.", ""], {}      # noqa: E731


def js(root, kind, ds, model, seed, end=""):
    p = os.path.join(root, kind, f"{ds}__{model}__s{seed}{end}.json"); return json.load(open(p)) if os.path.exists(p) else None


def table(t, head, rows):
    if rows:
        L.extend([f"## {t}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows] + [""])


for ds in ("mosei_multitask", "humor"):
    src = {"A": (os.path.join(a.dir, "eval"), "V2_s50A"), "B": (os.path.join(a.dir, "eval"), "V2_s50B"), "E": (a.ref, "V2_e39B")}; enc = {c: js(r, "encoder", ds, m, a.seed) for c, (r, m) in src.items()}; dep = {c: js(r, "dep", ds, m, a.seed) for c, (r, m) in src.items()}
    diag = {c: js(os.path.join(a.dir, "eval"), "diag", ds, m, a.seed) for c, (_, m) in src.items()}; down = {c: [json.load(open(f)) for f in sorted(glob.glob(os.path.join(r, "downstream", f"{ds}__{m}__s{a.seed}__*.json")))] for c, (r, m) in src.items()}
    if not enc["A"] and not enc["B"]:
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
        table(f"{ds}: similarity of the encoders between vertices (linear CKA)", ["run", "pair", "vision h1", "text h2"], [[NM[c], f"{p} - {q}", f"{cka(e, 'M1_final', p, q):.3f}", f"{cka(e, 'M2_final', p, q):.3f}"] for c, e in enc.items() if e for p, q in (("R", "U1"), ("R", "U2"), ("U1", "U2"), ("R", "C"))])
    except (KeyError, StopIteration, TypeError, IndexError) as x:
        L.append(f"(CKA table not available: {x!r})")
    rows = []
    for c, d in dep.items():
        if d:
            for p in ("C", "U1", "U2", "R"):
                q = d["points"][p]; rows.append([NM[c], p] + [f"{q['cross'][k]['ridge_r2']:.3f} / {q['cross'][k]['mlp_r2']:.3f}" for k in ("u1<-r2", "u2<-r1")] + [f"{q['pairs'][k]['rbf_cka']:.3f}" for k in ("r1~u1", "r2~u2", "r1~r2")] + [f"{q['collapse'][k]['erank']:.1f}" for k in ("h1", "h2", "r1", "r2", "u1", "u2")])
    table(f"{ds}: shared information left in the unique heads (R2 of predicting u from the other modality's r, linear / MLP; test)", ["run", "preference", "u1 from r2", "u2 from r1", "similarity r1-u1", "r2-u2", "r1-r2"] + [f"rank {k}" for k in ("h1", "h2", "r1", "r2", "u1", "u2")], rows)
    if dep["A"] and dep["B"]:
        cl = {}
        for k, own in (("u1<-r2", "U1"), ("u2<-r1", "U2")):
            f = lambda c, p, w: max(dep[c]["points"][p]["cross"][k][w], 0.0); cl[k[:2]] = all(f("B", p, w) <= 0.75 * f("A", p, w) for p in ("C", own) for w in ("ridge_r2", "mlp_r2"))      # noqa: E731
        out["shared_information_reduced_in"] = cl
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
    if enc["A"] and enc["B"]:
        out["own_objective_B_over_A"] = {k: at(enc["B"], k)[f"L_{k}"] / at(enc["A"], k)[f"L_{k}"] for k in ("R", "U1", "U2")}; out["best_task_B_minus_A"] = {t: v - best["A", t] for (c, t), v in best.items() if c == "B" and ("A", t) in best}; out["kept"] = max(out["own_objective_B_over_A"].values()) <= 1.05 and all(v >= -1 for v in out["best_task_B_minus_A"].values())
    rows = []
    for c in "AB":
        d = os.path.join(a.dir, "checkpoints", ds, f"steer_exp50mb{a.tag}_{c}_seed{a.seed}", "train_log.json")
        if os.path.exists(d):
            log = json.load(open(d)); G = [e for e in log if e["kind"] == "groups"]; S = [e for e in log if e["kind"] == "step"]; S = S[int(.8 * len(S)):]; md = lambda k: np.median([e[k] for e in S if k in e]) if any(k in e for e in S) else float("nan"); out.setdefault("group_agreement_r1_r2", {})[c] = [round(e["agreement_r1_r2"], 3) for e in G]      # noqa: E731
            rows += [[NM[c], "groups: agreement r1-r2, first / last", f"{G[0]['agreement_r1_r2']:.2f} / {G[-1]['agreement_r1_r2']:.2f}"], [NM[c], "number of groups for M1 / M2, last", f"{G[-1]['K_for_1']} / {G[-1]['K_for_2']}"]] + [[NM[c], k, f"{md(k):+.3f}"] for k in sorted({k for e in S for k in e if k.split("/")[0] in ("penalty", "removal_over_acquisition_head", "removal_over_acquisition_encoder", "conflict_base")})]
    table(f"{ds}: groups, penalties and gradients (median over the last 20 % of training)", ["run", "quantity", "value"], rows)
L += ["## Reading", "", "```", json.dumps(read, indent=1), "```"]; open(os.path.join(a.dir, "STEER_EXP50MB_tables.md"), "w").write("\n".join(L) + "\n"); json.dump(read, open(os.path.join(a.dir, "STEER_EXP50MB_reading.json"), "w"), indent=1); print("\n".join(L))

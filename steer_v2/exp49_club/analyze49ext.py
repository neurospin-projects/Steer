"""Exp49 extension: mining x CLUB on u1, u2 continued to 300 updates, trained encoders with one gate per direction. Rules: EXP49EXT_protocol_*.md
    python3 steer_v2/exp49_club/analyze49ext.py             tables (Neurospin, after the pull)
    ... --tb-run <run name>                                 write the probes of one run into its TensorBoard folder (done once, by the job)"""
import argparse
import glob
import json
import os
import re

import numpy as np

P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); JZ = os.path.join(P, "icml_outputs", "jeanzay")
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=os.path.join(JZ, "exp49_club")); ap.add_argument("--ck", default=os.path.join(JZ, "checkpoints")); ap.add_argument("--new", default="exp49e"); ap.add_argument("--old", default="exp49c"); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--before", default=os.path.join(JZ, "exp48_conditional", "eval", "exp48_red128_condmine_s42.json")); ap.add_argument("--counts", type=int, nargs="+", default=[0, 50, 100, 165, 300]); ap.add_argument("--tb-run", default=""); a = ap.parse_args()
J = lambda f: json.load(open(f)) if os.path.exists(f) else None      # noqa: E731
FAC = {"h1": "U1", "r1": "U1", "u1": "U1", "h2": "U2", "r2": "U2", "u2": "U2"}; NAME = {"R": "shape", "U1": "deformation", "U2": "texture"}; KK = ("linear", "mlp"); F0 = J(a.before)["points"]["C"]["0"]


def points(name):
    """{update: evaluation} of one run"""
    e = {}
    for f in glob.glob(os.path.join(a.dir, "eval", name + "_at*.json")):
        e[int(re.search(r"_at(\d+)\.json", f)[1])] = J(f)["points"]["C"]["0"]
    c, f = J(os.path.join(a.ck, name, "config.json")), J(os.path.join(a.dir, "eval", name + ".json"))
    if c and f:
        e[c["steps_done"]] = f["points"]["C"]["0"]
    return e, c


if a.tb_run:
    from torch.utils.tensorboard import SummaryWriter
    w = SummaryWriter(os.path.join(a.dir, "tb", a.tb_run), filename_suffix=".probes")
    for n, e in points(a.tb_run)[0].items():
        for q, v in e["probes"].items():
            r, f, k = q.split("|"); [w.add_scalar(f"probe_{k}_{t}/{NAME[f]}_from_{r}", 100 * v[t], n) for t in ("heldout", "test")]
        [w.add_scalar(f"probe_fresh_critic_auc/{q}", v["auc"], n) for q, v in e["dependence"].items()]
    w.close(); raise SystemExit
o, n = (lambda c: f"{a.old}_{c}_s{a.seed}"), (lambda c: f"{a.new}_{c}_s{a.seed}")      # noqa: E731
# label -> chain of runs (a continuation follows the run it resumes)
RUN = {"A": ("mining, no CLUB", [o("A")]), "B": ("mining, CLUB (continued from 165)", [o("B"), n("b_cont")]), "C": ("no mining, no CLUB", [n("nomine_ctrl")]), "D": ("no mining, CLUB", [n("nomine_club")]),
       "EC": ("trained encoders, no CLUB", [n("enc_ctrl")]), "EB": ("trained encoders, CLUB", [n("enc_club")])}
E, CF, SC = {}, {}, {}
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator      # noqa: E402
for k, (_, ch) in RUN.items():
    E[k], CF[k], SC[k] = {0: F0}, [], {}
    for r in ch:
        e, c = points(r); E[k] |= e; CF[k] += [c] if c else []; t = os.path.join(a.dir, "tb", r)
        if os.path.isdir(t):
            ev = EventAccumulator(t, size_guidance={"scalars": 0}); ev.Reload()
            for tag in ev.Tags()["scalars"]:
                if tag.split("/")[0] in ("loss", "club", "grad_ratio_club_over_contrastive", "grad_cos_contrastive_club"):
                    SC[k].setdefault(tag, {}).update({x.step: x.value for x in ev.Scalars(tag)})
    print(k, "updates evaluated:", sorted(E[k])) if len(E[k]) > 1 else print(k, "MISSING")
E = {k: v for k, v in E.items() if len(v) > 1}; g = lambda e, r, f, k, t="heldout": 100 * e["probes"][f"{r}|{f}|{k}"][t]      # noqa: E731
pr = lambda e, r, f: " / ".join(f"{g(e, r, f, k):.1f}" for k in KK) + " [" + " / ".join(f"{g(e, r, f, k, 'test'):.1f}" for k in KK) + "]"      # noqa: E731
L = [f"# EXP49 extension tables (seed {a.seed})", "", "Linear / MLP, held-out 3,000 [test 200], %. Linear = primary. Chance: shape 6.7, deformation and texture 10. Update 0 = Exp48 F.", "", "| code | run | updates | events |", "|---|---|---|---|"]
for k, (t, _) in RUN.items():
    ev = [f"{'u1' if x['direction'] == '12' else 'u2'} {x['event']} at {x['step']}" for c in CF[k] for x in c.get("events", [])]; L.append(f"| {k} | {t} | {CF[k][-1]['steps_done'] if CF[k] else 'missing'} | {'; '.join(ev) or '-'} |")
for ttl, rs in (("Unique heads", (("u1", "R"), ("u1", "U1"), ("u2", "R"), ("u2", "U2"))), ("Shared heads", (("r1", "R"), ("r1", "U1"), ("r2", "R"), ("r2", "U2"))), ("Encoders", (("h1", "R"), ("h1", "U1"), ("h2", "R"), ("h2", "U2")))):
    L += ["", f"## {ttl}", "", "| run | update | " + " | ".join(f"{NAME[f]} <- {r}" for r, f in rs) + " |", "|---" * 6 + "|"]
    for k in E:
        L += [f"| {k} | {s} | " + " | ".join(pr(e, r, f) for r, f in rs) + " |" for s, e in sorted(E[k].items()) if (ttl == "Unique heads" or k[0] == "E" or s == 0) and (s or k == list(E)[0] or ttl == "Unique heads")]
L += ["", "## Fresh independent critics (AUC, held-out) and geometry", "", "| run | update | AUC u1, r2 | AUC u2, r1 | effective rank u1 / u2 | mean cosine u1 / u2 | effective rank r1 / r2 / h1 / h2 |", "|---" * 7 + "|"]
for k in E:
    L += [f"| {k} | {s} | {e['dependence']['u1|r2']['auc']:.3f} | {e['dependence']['u2|r1']['auc']:.3f} | {e['geometry']['u1']['erank']:.0f} / {e['geometry']['u2']['erank']:.0f} | {e['geometry']['u1']['mean_cos']:.2f} / {e['geometry']['u2']['mean_cos']:.2f} | " + " / ".join(f"{e['geometry'][r]['erank']:.0f}" for r in ("r1", "r2", "h1", "h2")) + " |" for s, e in sorted(E[k].items())]
L += ["", "## Training quantities (mean of the 10 updates before each count)", "", "CLUB = signed mean of the two critics in use, on training batches. Ratio and cosine: CLUB gradient against the contrastive gradient on the unique head. A suspended direction has ratio 0.", "", "| run | update | L_R | L_U1 | L_U2 | CLUB u1 | CLUB u2 | ratio u1 / u2 | cosine u1 / u2 |", "|---" * 9 + "|"]
for k in E:
    w = lambda tag, s: (lambda v: f"{np.mean(v):.2f}" if v else "-")([SC[k].get(tag, {})[x] for x in range(max(1, s - 9), max(s, 10) + 1) if x in SC[k].get(tag, {})])      # noqa: E731
    L += [f"| {k} | {s if s else '1-10'} | " + " | ".join(w(t, s) for t in ("loss/L_R", "loss/L_U1", "loss/L_U2", "club/12_mean_signed", "club/21_mean_signed")) + f" | {w('grad_ratio_club_over_contrastive/proj_u1', s)} / {w('grad_ratio_club_over_contrastive/proj_u2', s)} | {w('grad_cos_contrastive_club/proj_u1', s)} / {w('grad_cos_contrastive_club/proj_u2', s)} |" for s in a.counts if s in E[k]]
L += ["", "L_U1 is not comparable between runs with and without mining: they are different losses.", "", "## Critic reliability and repairs", "", "| run | direction | checks | failed checks | repair attempts | audits passed | updates with CLUB active | critic updates per refresh, median | dependence seen by scratch critics: CLUB, AUC, first -> last |", "|---" * 9 + "|"]
for k in E:
    q = [x for c in CF[k] for x in c["critics"]]
    for d, u in (("12", "u1"), ("21", "u2")):
        y = [x[d] for x in q if d in x]; au = [z["audit_ok"] for z in y if "audit_ok" in z]; sc = [z for z in y if z["from_scratch"]]; act = SC[k].get(f"club/{d}_active", {}); tot = len(SC[k].get(f"club/{d}_mean_signed", {})); on = int(sum(act.values())) + tot - len(act); z_ = lambda z: f"{(z['club_signed_val_1'] + z['club_signed_val_2']) / 2:.2f}, {(z['auc_1'] + z['auc_2']) / 2:.3f}"      # noqa: E731
        L.append(f"| {k} | {u} | {len(y)} | {sum(z['reliable_before_recovery'] == 0 for z in y)} | {sum(z['attempts'] for z in y)} | {f'{sum(au):.0f} / {len(au)}' if au else '-'} | {f'{on} / {tot}' if tot else '-'} | {np.median([z['updates_total'] for z in y]):.0f} | {z_(sc[0])} -> {z_(sc[-1])} |")
R = {}; d_ = lambda x, y, r, f: [g(x, r, f, k) - g(y, r, f, k) for k in KK] + [g(x, r, f, "linear", "test") - g(y, r, f, "linear", "test")]; ff = lambda v: f"{v[0]:+.1f} / {v[1]:+.1f} [{v[2]:+.1f}]"      # noqa: E731


def head(b, c, s, u):
    """Exp49 rule for one unique head at update s: against F and against the matched control"""
    o_, x, y = ("r2" if u == "u1" else "r1"), E[b][s], E[c][s]; sF, sC, wF, wC = d_(x, F0, u, "R"), d_(x, y, u, "R"), d_(x, F0, u, FAC[u]), d_(x, y, u, FAC[u]); auc = x["dependence"][f"{u}|{o_}"]["auc"] - F0["dependence"][f"{u}|{o_}"]["auc"]
    lin, conf, keep, sh = max(sF[0], sC[0]) <= -15, max(sF[1], sC[1]) <= -10 and auc <= -.05, wF[0] >= -3, min(g(x, r, "R", "linear") for r in ("r1", "r2")) >= 95; col = x["geometry"][u]["erank"] < .5 * y["geometry"][u]["erank"] or x["geometry"][u]["mean_cos"] > .9
    v = "collapse" if col else ("no removal" if not lin else "hidden from the linear probe, not confirmed" if not conf else "removed" if keep and sh else "removed, but wanted factor lost" if not keep else "removed, but shared heads below 95") + (", wanted factor lost" if not lin and not keep else "")
    R[f"{b}|{u}|{s}"] = dict(shape_vs_F=sF, shape_vs_control=sC, wanted_vs_F=wF, wanted_vs_control=wC, auc_change=auc, verdict=v); return f"| {b} vs {c} | {u} | {s} | {ff(sF)} | {ff(sC)} | {ff(wF)} | {ff(wC)} | {auc:+.3f} | {v} |"


L += ["", "## Prespecified reading: unique heads", "", "Changes in points, linear / MLP held-out [linear test].", "", "| comparison | head | update | shape vs F | shape vs control | wanted factor vs F | wanted factor vs control | AUC change vs F | verdict |", "|---" * 9 + "|"]
for b, c in (("B", "A"), ("D", "C"), ("EB", "EC")):
    if b in E and c in E:
        L += [head(b, c, s, u) for u in ("u1", "u2") for s in a.counts if s and s in E[b] and s in E[c]]
if all(k in E for k in "ABCD"):
    L += ["", "**Mining x CLUB on u1:** effect of CLUB without mining (D - C) minus its effect with mining (B - A), points, linear / MLP. Negative = CLUB removes more shape once mining is off.", "", "| update | shape in u1 | deformation in u1 | effect of switching mining off alone, C - A: shape; deformation |", "|---|---|---|---|"]
    for s in a.counts:
        if s and all(s in E[k] for k in "ABCD"):
            z = {f: [(g(E["D"][s], "u1", f, k) - g(E["C"][s], "u1", f, k)) - (g(E["B"][s], "u1", f, k) - g(E["A"][s], "u1", f, k)) for k in KK] for f in ("R", "U1")}; R[f"interaction|{s}"] = z; L.append(f"| {s} | {z['R'][0]:+.1f} / {z['R'][1]:+.1f} | {z['U1'][0]:+.1f} / {z['U1'][1]:+.1f} | {ff(d_(E['C'][s], E['A'][s], 'u1', 'R'))}; {ff(d_(E['C'][s], E['A'][s], 'u1', 'U1'))} |")
if "EB" in E and "EC" in E:
    L += ["", "**Encoders:** CLUB (EB) against the control (EC), points, linear / MLP held-out [linear test].", "", "| update | shape <- h1 | deformation <- h1 | shape <- h2 | texture <- h2 |", "|---" * 5 + "|"]
    for s in a.counts:
        if s and s in E["EB"] and s in E["EC"]:
            v = {q: d_(E["EB"][s], E["EC"][s], *q) for q in (("h1", "R"), ("h1", "U1"), ("h2", "R"), ("h2", "U2"))}; L.append(f"| {s} | " + " | ".join(ff(x) for x in v.values()) + " |"); R[f"encoder|{s}"] = {h: dict(shape=v[h, "R"], removed=bool(v[h, "R"][0] <= -15 and v[h, "R"][1] <= -10)) for h in ("h1", "h2")}
open(os.path.join(a.dir, "EXP49EXT_tables.md"), "w").write("\n".join(L) + "\n"); json.dump(R, open(os.path.join(a.dir, "EXP49EXT_reading.json"), "w"), indent=1); print("\n".join(L))

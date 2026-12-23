"""Exp49 tables and prespecified reading (EXP49_protocol_*.md).   python3 steer_v2/exp49_club/analyze49.py [--dir <exp49_club dir>] [--ck <checkpoints dir>] [--before <eval json of Exp48 F>]"""
import argparse
import json
import os

P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); JZ = os.path.join(P, "icml_outputs", "jeanzay")
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=os.path.join(JZ, "exp49_club")); ap.add_argument("--ck", default=os.path.join(JZ, "checkpoints")); ap.add_argument("--tag", default=""); ap.add_argument("--seed", type=int, default=42)
ap.add_argument("--before", default=os.path.join(JZ, "exp48_conditional", "eval", "exp48_red128_condmine_s42.json")); a = ap.parse_args()
J = lambda f: json.load(open(f)) if os.path.exists(f) else None      # noqa: E731
FAC = {"h1": "U1", "r1": "U1", "u1": "U1", "h2": "U2", "r2": "U2", "u2": "U2"}; NAME = {"R": "shape", "U1": "deformation", "U2": "texture"}; KK = ("linear", "mlp")
E, C = {"F": J(a.before)}, {}
for c in "ABCD":
    n = f"exp49{a.tag}_{c}_s{a.seed}"; C[c] = J(os.path.join(a.ck, n, "config.json")); E[c] = J(os.path.join(a.dir, "eval", n + ".json"))
for c, b in (("A", "B"), ("C", "D")):                              # matched control = same number of updates as the CLUB run
    n = C[b]["steps_done"] if C[b] else 0; E[c + "*"] = J(os.path.join(a.dir, "eval", f"exp49{a.tag}_{c}_s{a.seed}_at{n}.json"))
E = {k: v["points"]["C"]["0"] for k, v in E.items() if v}; cs = [c for c in ("F", "A*", "A", "B", "C*", "C", "D") if c in E]
g = lambda c, r, f, k, t="heldout": 100 * E[c]["probes"][f"{r}|{f}|{k}"][t]      # noqa: E731
row = lambda n, f: f"| {n} | " + " | ".join(f(c) for c in cs) + " |"; head = ["| | " + " | ".join(cs) + " |", "|---" * (1 + len(cs)) + "|"]      # noqa: E731
L = [f"# EXP49 tables: cross-modal CLUB from Exp48 F (seed {a.seed})", "", "F = before. A / B = frozen encoders and shared heads, without / with CLUB. C / D = everything trainable, without / with CLUB. * = control saved at the step where its CLUB run stopped.",
     "Held-out 3,000 [test 200], %. Linear probe = primary, MLP = secondary. Chance: shape 6.7, deformation and texture 10.", "", "## Runs", "", "| config | updates | status | minutes |", "|---|---|---|---|"]
L += [f"| {c} | {v['steps_done']} | {v['status']} | {v['minutes']:.0f} |" if v else f"| {c} | - | missing | - |" for c, v in C.items()]
for k, t in zip(KK, ("Linear probe (primary)", "MLP probe (secondary)")):
    L += ["", f"## {t}", ""] + head + [row(f"{NAME[f]} <- {r}", lambda c: f"{g(c, r, f, k):.1f} [{g(c, r, f, k, 'test'):.1f}]") for r in FAC for f in ("R", FAC[r])]
L += ["", "## Fresh evaluation critics (AUC, held-out), effective rank, mean cosine", ""] + head
L += [row(f"AUC {q}", lambda c: f"{E[c]['dependence'][q]['auc']:.3f}") for q in E["F"]["dependence"]] + [row(f"{r} effective rank, mean cos", lambda c: f"{E[c]['geometry'][r]['erank']:.0f}, {E[c]['geometry'][r]['mean_cos']:.2f}") for r in FAC]
L += ["", "## Critic reliability during training", "", "cos = agreement of the two critics on d CLUB / d u and on the head-parameter gradient (>= 0.7 required). stale - fresh = extra held-out loss of the critics in use against newly fitted ones, in nats (large = the heads evade the critics in use).", ""]
for c, v in C.items():
    if v:
        L += [f"**{c}**", "", "| step | direction | from scratch | cos u / parameters | norm ratio | held-out loss 1 / 2 | CLUB 1 / 2 | AUC | stale - fresh | reliable |", "|---|---|---|---|---|---|---|---|---|---|"]
        L += [f"| {q['step']} | {d} | {'yes' if s['from_scratch'] else ''} | {s['agree_cos_u']:.2f} / {s['agree_cos_param']:.2f} | {s['agree_ratio_param']:.2f} | {s['val_loss_1']:.2f} / {s['val_loss_2']:.2f} | {s['club_signed_val_1']:.2f} / {s['club_signed_val_2']:.2f} | {(s['auc_1'] + s['auc_2']) / 2:.3f} | "
              + (f"{s['stale_minus_fresh_val_loss']:+.2f}" if "stale_minus_fresh_val_loss" in s else "-") + f" | {'yes' if s['reliable'] else '**NO**'} |" for q in v["critics"] for d in ("12", "21") for s in [q[d]]] + [""]
R = {}
L += ["## Prespecified reading", "", "Changes in points: against F (before) and against the matched control; linear / MLP, held-out [test linear].", "", "| run | head | shape vs F | shape vs control | wanted factor vs F | wanted factor vs control | AUC change vs F | verdict |", "|---|---|---|---|---|---|---|---|"]
for b, c in (("B", "A"), ("D", "C")):
    c = c + "*" if c + "*" in E else c
    if b in E and c in E and "F" in E:
        for u, o in (("u1", "r2"), ("u2", "r1")):
            d = lambda f, y: [g(b, u, f, k) - g(y, u, f, k) for k in KK]; t = lambda f, y: g(b, u, f, "linear", "test") - g(y, u, f, "linear", "test")      # noqa: E731
            sF, sC, wF, wC = d("R", "F"), d("R", c), d(FAC[u], "F"), d(FAC[u], c); auc = E[b]["dependence"][f"{u}|{o}"]["auc"] - E["F"]["dependence"][f"{u}|{o}"]["auc"]; geo = E[b]["geometry"][u]
            lin, conf, keep, shared = max(sF[0], sC[0]) <= -15, max(sF[1], sC[1]) <= -10 and auc <= -.05, min(wF[0], wC[0]) >= -3, min(g(b, r, "R", "linear") for r in ("r1", "r2")) >= 95
            col = geo["erank"] < .5 * E[c]["geometry"][u]["erank"] or geo["mean_cos"] > .9
            v = "collapse" if col else "no removal" if not lin else "hidden from the linear probe, not confirmed" if not conf else "removed, but wanted factor lost" if not keep else "removed, but shared heads below 95" if not shared else "SUCCESS"
            if col is False and not lin and not keep:
                v = "no removal, wanted factor lost"
            R[f"{b}|{u}"] = dict(shape_vs_F=sF, shape_vs_control=sC, wanted_vs_F=wF, wanted_vs_control=wC, auc_change=auc, linear=bool(lin), confirmed=bool(conf), kept=bool(keep), shared=bool(shared), collapse=bool(col), verdict=v)
            f2 = lambda x, z: f"{x[0]:+.1f} / {x[1]:+.1f} [{z:+.1f}]"; L.append(f"| {b} | {u} | {f2(sF, t('R', 'F'))} | {f2(sC, t('R', c))} | {f2(wF, t(FAC[u], 'F'))} | {f2(wC, t(FAC[u], c))} | {auc:+.3f} | {v} |")      # noqa: E731
        L += [f"| {b} | {h}, encoder shape vs control | {g(b, h, 'R', 'linear') - g(c, h, 'R', 'linear'):+.1f} / {g(b, h, 'R', 'mlp') - g(c, h, 'R', 'mlp'):+.1f} | | | | | |" for h in ("h1", "h2")]
open(os.path.join(a.dir, "EXP49_tables.md"), "w").write("\n".join(L) + "\n"); json.dump(R, open(os.path.join(a.dir, "EXP49_reading.json"), "w"), indent=1); print("\n".join(L))

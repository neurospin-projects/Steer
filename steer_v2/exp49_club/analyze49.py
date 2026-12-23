"""Exp49 tables and prespecified reading (EXP49_protocol_*.md).   python3 steer_v2/exp49_club/analyze49.py [--dir <exp49_club dir>] [--ck <checkpoints dir>] [--before <eval json of Exp48 F>]"""
import argparse
import json
import os

P = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", ".."); JZ = os.path.join(P, "icml_outputs", "jeanzay")
ap = argparse.ArgumentParser(); ap.add_argument("--dir", default=os.path.join(JZ, "exp49_club")); ap.add_argument("--ck", default=os.path.join(JZ, "checkpoints")); ap.add_argument("--tag", default=""); ap.add_argument("--seed", type=int, default=42); ap.add_argument("--tb", action="store_true", help="also write the probe results into TensorBoard (done once, by the job)")
ap.add_argument("--before", default=os.path.join(JZ, "exp48_conditional", "eval", "exp48_red128_condmine_s42.json")); a = ap.parse_args()
J = lambda f: json.load(open(f)) if os.path.exists(f) else None      # noqa: E731
FAC = {"h1": "U1", "r1": "U1", "u1": "U1", "h2": "U2", "r2": "U2", "u2": "U2"}; NAME = {"R": "shape", "U1": "deformation", "U2": "texture"}; KK = ("linear", "mlp")
E, C = {"F": J(a.before)}, {}
for c in "ABCD":
    n = f"exp49c{a.tag}_{c}_s{a.seed}"; C[c] = J(os.path.join(a.ck, n, "config.json")); E[c] = J(os.path.join(a.dir, "eval", n + ".json"))
for c, b in (("A", "B"), ("C", "D")):                              # matched control = same number of updates as the CLUB run
    n = C[b]["steps_done"] if C[b] else 0; E[c + "*"] = J(os.path.join(a.dir, "eval", f"exp49c{a.tag}_{c}_s{a.seed}_at{n}.json"))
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
L += ["", "## Critic reliability during training", "", "Both critics must agree: cos >= 0.7 on d CLUB / d u and on the head-parameter gradient, norm ratio in [0.5, 2], held-out losses within 0.1 nats. stale = held-out loss lost by the critics in use since their last refresh, in nats. audit = independent critic fitted from scratch.", "",
      "| run | direction | refreshes | failures (recovery attempts) | critic updates per refresh, median (max) | updates between refreshes, median (max) | lowest cos after refresh | largest stale loss | audits passed | lowest audit cos | fresh AUC: first -> last audit |", "|---" * 11 + "|"]
for c, v in C.items():
    for d in ("12", "21") if v else ():
        q = [(x, x[d]) for x in v["critics"]]; w = [y for x, y in q if x["mode"] != "scratch"]; au = [y for x, y in q if x["mode"] == "audit"]; med = lambda z: f"{sorted(z)[len(z) // 2]:.0f} ({max(z):.0f})" if z else "-"      # noqa: E731
        L.append(f"| {c} | {d} | {len(q)} | {sum(y['reliable_before_recovery'] == 0 for _, y in q)} ({sum(y['attempts'] for _, y in q)}) | {med([y['updates_total'] for y in w])} | {med([x['block'] for x, _ in q[1:]])} | {min(min(y['agree_cos_u'], y['agree_cos_param']) for _, y in q):.2f} | " + (f"{max(y['stale_loss'] for y in w):+.2f}" if w else "-")
                 + (f" | {sum(y['audit_ok'] for y in au):.0f} / {len(au)} | {min(min(y[f'audit{j}_{k}'] for j in (1, 2) for k in ('cos_u', 'cos_param')) for y in au):.2f} | {au[0]['audit_auc']:.3f} -> {au[-1]['audit_auc']:.3f} |" if au else f" | - | - | {(q[0][1]['auc_1'] + q[0][1]['auc_2']) / 2:.3f} -> {(q[-1][1]['auc_1'] + q[-1][1]['auc_2']) / 2:.3f} |"))
import glob, re                                                    # noqa: E401, E402
TR = {c: {0: E["F"]} for c in "ABCD"}
for c in "ABCD":
    for f in glob.glob(os.path.join(a.dir, "eval", f"exp49c{a.tag}_{c}_s{a.seed}_at*.json")):
        TR[c][int(re.search(r"_at(\d+)", f)[1])] = J(f)["points"]["C"]["0"]
    if c in E and C[c]:
        TR[c][C[c]["steps_done"]] = E[c]
L += ["", "## Trajectory at the evaluation checkpoints (linear / MLP, held-out)", "", "| run | update | shape <- u1 | deformation <- u1 | shape <- u2 | texture <- u2 | AUC u1, r2 | AUC u2, r1 |", "|---" * 8 + "|"]
for c in "ABCD":
    for n, e in sorted(TR[c].items()):
        z = lambda r, f: " / ".join(f"{100 * e['probes'][f'{r}|{f}|{k}']['heldout']:.1f}" for k in KK); L.append(f"| {c} | {n} | {z('u1', 'R')} | {z('u1', 'U1')} | {z('u2', 'R')} | {z('u2', 'U2')} | {e['dependence']['u1|r2']['auc']:.3f} | {e['dependence']['u2|r1']['auc']:.3f} |")      # noqa: E731
if a.tb:
    from torch.utils.tensorboard import SummaryWriter
    for c in "ABCD":
        w = SummaryWriter(os.path.join(a.dir, "tb", f"exp49c{a.tag}_{c}_s{a.seed}"), filename_suffix=".probes")
        for n, e in TR[c].items():
            for q, v in e["probes"].items():
                r_, f_, k_ = q.split("|"); [w.add_scalar(f"probe_{k_}_{t}/{NAME[f_]}_from_{r_}", 100 * v[t], n) for t in ("heldout", "test")]
            [w.add_scalar(f"probe_fresh_critic_auc/{q}", v["auc"], n) for q, v in e["dependence"].items()]
        w.close()
L.append("")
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

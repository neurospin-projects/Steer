"""Tables and the prespecified reading of diag50.py.      python3 steer_v2/steer_exp50/analyze_diag50.py --dir <dir>"""
import argparse
import glob
import json
import os

ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); a = ap.parse_args(); D = {os.path.basename(f)[:-5]: json.load(open(f)) for f in sorted(glob.glob(os.path.join(a.dir, "steer_exp50*.json")))}; assert D, "no result"
L = ["# STEER_EXP50 diagnostic of the removal penalty: tables", "", "Mean over 75 training batches (batch SD). D_B for u1, u2; D_W for r1, r2. Probes: linear / MLP, held-out 3,000 [test 200]. Labels are used for diagnosis only.", ""]; out = {}
f = lambda d: f"{d['mean']:.4f} ({d['sd']:.4f})"      # noqa: E731
pr = lambda q, k: f"{100 * q[k + '|linear']['heldout']:.1f}/{100 * q[k + '|mlp']['heldout']:.1f} [{100 * q[k + '|linear']['test']:.1f}/{100 * q[k + '|mlp']['test']:.1f}]"      # noqa: E731


def table(t, head, rows):
    L.extend([f"## {t}", "", "| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(map(str, r)) + " |" for r in rows] + [""])


REF = ("learned", "oracle", "shuffled")
table("1. Penalty per preference and reference", ["run", "head", "preference"] + list(REF), [[r, h, p] + [f(d["penalty"][h][p][q]) for q in REF] for r, d in D.items() for h in ("u1", "u2", "r1", "r2") for p in ("C", "R", "U1", "U2")])
table("2. After removing the shape class means (centroid)", ["run", "head"] + list(REF) + ["shape before", "shape after"], [[r, u] + [f(d["residual"][u][q]) for q in REF] + [pr(d["probes"][u]["start"], "R"), pr(d["probes"][u]["residual"], "R")] for r, d in D.items() for u in ("u1", "u2")])
table("3. Penalty gradient on the head (centroid): cosine of the descent step with the direction that raises the loss of a fixed probe", ["run", "head", "reference", "gradient norm", "agreement between batches", "shape, linear", "shape, MLP", "wanted, MLP"], [[r, u, q] + [f"{d['gradient'][u][q][k]:+.3f}" for k in ("norm", "agreement_between_batches", "raises_loss_of_shape_linear", "raises_loss_of_shape_mlp", "raises_loss_of_wanted_mlp")] for r, d in D.items() for u in ("u1", "u2") for q in REF])
rows = []
for r, d in D.items():
    for u, w in (("u1", "U1"), ("u2", "U2")):
        P, G, Z, S = d["penalty"][u]["C"], d["probes"][u], d["descent"][u], d["residual"][u]; hi = lambda q, k="R": {t: 100 * q[f"{k}|{t}"]["heldout"] for t in ("linear", "mlp")}      # noqa: E731
        s0, sl, so, sr = (hi(G[x]) for x in ("start", "descent_learned", "descent_oracle", "residual")); floor = lambda x: x["mean"] - P["shuffled"]["mean"]      # noqa: E731
        rows += [[r, u, q, f(P["learned"]), f(Z[q]["learned"]), f(Z[q]["oracle"]), pr(G["start"], "R"), pr(G["descent_" + q], "R"), pr(G["start"], w), pr(G["descent_" + q], w)] for q in REF]
        left, fell = floor(Z["learned"]["learned"]) / max(floor(P["learned"]), 1e-9), s0["mlp"] - sl["mlp"]; seen = floor(P["learned"]) >= 2 * P["shuffled"]["sd"]
        out[f"{r} {u}"] = dict(visible=seen, reference_limits=floor(P["oracle"]) >= 2 * floor(P["learned"]) or sl["mlp"] - so["mlp"] >= 10, nonlinear_part_seen=None if sr["linear"] > 30 or sr["mlp"] < 30 else S["oracle"]["mean"] - S["shuffled"]["mean"] >= 2 * S["shuffled"]["sd"],
                               penalty_left=left, shape_mlp_fall=fell, wanted_mlp_fall=hi(G["start"], w)["mlp"] - hi(G["descent_learned"], w)["mlp"], shape_after=sl, reading="nothing to explain" if max(s0.values()) <= 20 else "penalty does not see the shape" if not seen else "insensitive: penalty falls, shape stays" if left <= .25 and fell < 10 else "responds: following the penalty lowers shape" if fell >= 10 else "undecided: the head alone cannot lower the penalty")
table("4. A copy of the head follows only the penalty (centroid, frozen encoder)", ["run", "head", "reference followed", "penalty at start", "penalty after, learned", "penalty after, oracle", "shape at start", "shape after", "wanted at start", "wanted after"], rows)
L += ["## Reading", "", "```", json.dumps(out, indent=1), "```"]; open(os.path.join(a.dir, "STEER_EXP50_DIAG_tables.md"), "w").write("\n".join(L) + "\n"); json.dump(out, open(os.path.join(a.dir, "STEER_EXP50_DIAG_reading.json"), "w"), indent=1)
for k, v in out.items():
    print(k, "|", v["reading"], f"| penalty left {100 * v['penalty_left']:.0f} %, shape MLP -{v['shape_mlp_fall']:.1f}, wanted MLP -{v['wanted_mlp_fall']:.1f} | reference limits: {v['reference_limits']} | nonlinear part seen: {v['nonlinear_part_seen']}")

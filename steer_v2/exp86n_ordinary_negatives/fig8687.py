"""Figures of Exp86-N and Exp87-D from tables/json.   python3 fig8687.py 86|87"""
import json, os, sys      # noqa: E401

import numpy as np

W = sys.argv[1]; HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "exp88_standardisation")); import fig88 as F, an88 as A      # noqa: E402,E401,E702
plt, INK, MUT, ax_, M = F.plt, F.INK, F.MUT, F.ax_, np.mean; H = HERE if W == "86" else os.path.join(HERE, "..", "exp87d_delayed_steering"); os.makedirs(os.path.join(H, "figures"), exist_ok=True); S = json.load(open(os.path.join(H, "tables", "json", "summary.json"))); BL, OR, VI = F.FC["A1"], F.FC["54E"], F.FC["P"]; P = "exp86n" if W == "86" else "exp87d"
def save(f, n): [f.savefig(os.path.join(H, "figures", f"{P}_{n}.{e}"), dpi=200, bbox_inches="tight") for e in ("pdf", "png")]; plt.close(f)      # noqa: E302,E702


TK = [("deformation", "TriFeature\ndeformation"), ("texture", "TriFeature\ntexture"), ("weighted F1, 23 genres", "MM-IMDb\nweighted F1"), ("mean over genres", "MM-IMDb\nmean AP")] + ([("digit", "AV-MNIST\ndigit")] if W == "86" else [])
E1, E2 = ("without penalty", "with penalty") if W == "86" else ("A1-delayed - A1", "54E-delayed - 54E"); LG = ("conditional minus ordinary negatives, without penalty (A1)", "the same with penalty (54E)") if W == "86" else ("delayed minus from the start, A1", "the same, 54E")


def effects():
    f, X = plt.subplots(2, len(TK), figsize=(7.8, 4.0), gridspec_kw=dict(wspace=.5, hspace=.45))
    for r, (h, yl) in enumerate((("v1", "effect on the selected score"), ("span", "effect on the span"))):
        for a, (t, n) in zip(X[r], TK):
            for i, b in enumerate(("100 %", "5 %")):
                q = S.get(f"{t}|{b}|{h}")
                if not q: a.text(1.0, .72, "not\nmeasured", transform=a.transAxes, ha="right", va="center", color=MUT, fontsize=6.5); continue      # noqa: E701,E702
                for j, (e, c) in enumerate(((E1, BL), (E2, OR))): y = q[e]["seeds"]; x = i * 1.1 + j * .4; a.scatter([x - .07, x, x + .07], y, s=13, color=c, zorder=3); a.plot([x - .15, x + .15], [M(y)] * 2, color=c, lw=2)      # noqa: E702
            a.axhline(0, color=INK, lw=.8); ax_(a, "", yl if t == "deformation" else "", n if r == 0 else "", "y"); a.set_xticks([.2, 1.3], ["100 %", "5 %"]); a.set_xlim(-.3, 1.8); k = max(abs(v) for v in a.get_ylim()); a.set_ylim(-1.08 * k, 1.08 * k)
    f.legend([plt.Line2D([], [], color=c, marker="o", ms=4) for c in (BL, OR)], LG, loc="lower center", ncol=2, bbox_to_anchor=(.5, -.05)); save(f, "fig1_effects")


def land():
    V = (("54Estd", "54E-standard"), ("54E", "54E")) if W == "86" else (("54E", "54E"), ("54Edelayed", "54E-delayed")); T = (("tri", 1, "deformation", (35, 80), ".0f"), ("tri", 2, "texture", (20, 70), ".0f"), ("mm", -1, "MM-IMDb, mean AP", (56.5, 61), ".1f")); f, X = plt.subplots(2, 3, figsize=(7, 4.4), gridspec_kw=dict(wspace=.05, hspace=.38))
    for i, (v, n) in enumerate(V):
        for a, (s, t, tn, lim, fm) in zip(X[i], T): y = np.array(json.load(open(os.path.join(H, "tables", "json", s + ".json")))["budgets"]["all"]["models"][v]["test"])[:, :, t].mean(0); F.simplex(a, y, fm, lim); a.set_title(f"{n}\n{tn}", pad=9)      # noqa: E702
    save(f, "fig2_landscapes")


def shape():
    MD = (("P", "P"), ("A1std", "A1-standard"), ("A1", "A1"), ("54Estd", "54E-standard"), ("54E", "54E")) if W == "86" else (("P", "P"), ("A1", "A1"), ("A1delayed", "A1-delayed"), ("54E", "54E"), ("54Edelayed", "54E-delayed")); f, X = plt.subplots(1, 4, figsize=(7.8, 2.3), sharey=True, gridspec_kw=dict(wspace=.12))
    for a, (u, p, n) in zip(X, (("u1", "C", "u1 at the centroid"), ("u1", "U1", "u1 at U1"), ("u2", "C", "u2 at the centroid"), ("u2", "U2", "u2 at U2"))):
        for i, (v, _) in enumerate(MD):
            for pb, dx in (("linear", -.13), ("mlp", .13)): y = np.array(S[f"shape|{u}|{p}|{pb}"][v])[:, 0]; c = VI if v == "P" else BL if v[0] == "A" else OR; a.scatter([i + dx] * 3, y, s=16, edgecolor=c, facecolor=c if pb == "linear" else "white", lw=1, zorder=3)      # noqa: E702
        a.axhline(6.7, color=MUT, lw=.8, ls=":"); ax_(a, "", "shape accuracy, 3,000 images" if a is X[0] else "", n, "y"); a.set_xticks(range(5), [n for _, n in MD], rotation=50, ha="right"); a.set_ylim(0, 104)
    f.legend([plt.Line2D([], [], ls="", marker="o", color=INK, ms=4), plt.Line2D([], [], ls="", marker="o", color=INK, mfc="white", ms=4), plt.Line2D([], [], color=MUT, ls=":", lw=.8)], ["linear probe", "MLP probe", "chance 6.7"], loc="lower center", ncol=3, bbox_to_anchor=(.5, -.42)); save(f, "fig3_shape_in_unique_heads")


def dyn():
    f, X = plt.subplots(1, 3, figsize=(7.6, 2.3), gridspec_kw=dict(wspace=.42)); SM = ((A.IO, "A1", BL, "-", "A1"), (os.path.join(A.IO, "exp87d"), "A1", BL, (0, (4, 2)), "A1-delayed"), (A.IO, "54E", OR, "-", "54E"), (os.path.join(A.IO, "exp87d"), "54E", OR, (0, (4, 2)), "54E-delayed"))
    for a, k, t in zip(X, ("R", "U1", "U2"), ("L_R", "L_U1", "L_U2")):
        for root, c, cl, ls, _ in SM:
            y = []
            for s in A.SD: L = [x for x in json.load(open(os.path.join(root, "exp67", "exp58", "runs", "mmimdb", f"{c}_s{s}", "train_log.json"))) if x["kind"] == "validation"]; e = [x["epoch"] for x in L]; y.append([x["validation_loss_centroid"][k] for x in L])      # noqa: E701,E702
            y = np.array(y); a.plot(e, y.mean(0), color=cl, ls=ls, lw=1.6, marker="o", ms=3); [a.plot(e, q, color=cl, ls=ls, lw=.5, alpha=.45) for q in y]
        ax_(a, "epoch", "validation loss, centroid" if k == "R" else "", f"MM-IMDb, {t}"); a.axvline(15, color=MUT, lw=.8, ls=":"); a.axvline(20, color=MUT, lw=.8, ls="-.")
    f.legend([plt.Line2D([], [], color=c, ls=ls, lw=1.6) for _, _, c, ls, _ in SM] + [plt.Line2D([], [], color=MUT, ls=":", lw=.8), plt.Line2D([], [], color=MUT, ls="-.", lw=.8)], [n for *_, n in SM] + ["end of blind phase", "penalty starts"], loc="lower center", ncol=6, bbox_to_anchor=(.5, -.24), handlelength=2.4, columnspacing=1.2); save(f, "fig4_validation_losses")


effects(); land(); shape()
if W == "87": dyn()      # noqa: E701

"""Collect exp06 results into the comparison table + detailed tables (markdown) and
confusion-matrix figures. Reads the latest dated directory of each kind.

    python steer_v2/exp06_m1_deformation/summarize.py
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "steer_v2"))
sys.path.insert(0, HERE)
from lib.paths import PHASES, out_dir      # noqa: E402
from deformations import GENERATORS        # noqa: E402

P = PHASES["exp06"]
CANDS = "ABC"
EVALS = ["clean", "simclr", "crop", "flip", "jitter", "grey", "translate", "cutout", "m1safe"]


def latest(what):
    d = sorted(glob.glob(str(P / f"*_{what}")))
    return d[-1] if d else None


def ms(v, pct=True):
    v = np.asarray([x for x in v if x is not None], float)
    if not len(v):
        return "--"
    f = 100 if pct else 1
    return f"{v.mean()*f:.1f} ± {v.std(ddof=1)*f if len(v) > 1 else 0:.1f}"


def sup(c, arch, aug, target):
    d = latest("supervised")
    f = d and os.path.join(d, c, f"{arch}_{aug}_M1_{target}.json")
    return json.load(open(f)) if f and os.path.exists(f) else None


def col(rows, k):
    return ms([r.get(k) for r in rows]) if rows else "--"


def main():
    out = out_dir("exp06", "summary")
    L, S = [], {}
    # ---------------- random AlexNet
    rnd = {}
    for c in CANDS:
        for kind in ("1shot", "full"):
            d = latest(f"random_alexnet_{kind}_{c}")
            if d and os.path.exists(os.path.join(d, "summary.json")):
                s = json.load(open(os.path.join(d, "summary.json")))
                for fac, key in (("U1", "deformation/m1"), ("R", "shape/m1")):
                    rnd[(c, kind, fac)] = f"{s[key]['mean']*100:.1f} ± {s[key]['sd_seeds']*100:.1f}"
    # ---------------- geometric shortcuts
    geo = {}
    gd = latest("geom_baselines")
    for c in CANDS:
        f = gd and os.path.join(gd, c, "geom_baselines.json")
        if f and os.path.exists(f):
            geo[c] = json.load(open(f))
    def best_geo(c, task, exclude=("pixels32", "all", "spectrum")):
        g = {k.split("/")[1]: v for k, v in geo.get(c, {}).items() if k.startswith(task + "/") and k.split("/")[1] not in exclude}
        if not g:
            return "--"
        n = max(g, key=lambda k: g[k]["full"])
        return f"{n} {g[n]['full']*100:.1f}"
    # ---------------- audit
    aud = {}
    ad = latest("audit")
    for c in list(CANDS) + ["original"]:
        f = ad and os.path.join(ad, c, "audit.json")
        if f and os.path.exists(f):
            aud[c] = json.load(open(f))
    def audit_cell(c):
        a = aud.get(c)
        if not a:
            return "--"
        return (f"{a['n_distinct_images']}/{a['n_images']} distinct; test∈train {a.get('exact_test_in_train')}; "
                f"near-dup {a['nn_iou_test_to_train'][f'near_dup_rate(iou>=0.97)']*100:.1f}%")
    def diversity(c):
        a = aud.get(c)
        if not a:
            return "--"
        r = a["train_realizations_per_(R,U1)"]
        return f"{r['median']:.0f} indep./cell (min {r['min']}); test NN-IoU p50 {a['nn_iou_test_to_train']['p50']:.3f}"
    # ---------------- comparison table
    def sv(c, arch, aug, t, k):
        r = sup(c, arch, aug, t)
        return col(r, k)
    def preserved(c):
        out_ = []
        for arch in ("alexnet", "resnet18"):
            r = sup(c, arch, "simclr", "U1")
            if r:
                drop = np.mean([x["test_clean"] - x["test_simclr"] for x in r]) * 100
                out_.append(f"{arch[:4]} −{drop:.1f}")
        return ", ".join(out_) or "--"
    rows = [("Random AlexNet U1 one-shot", lambda c: rnd.get((c, "1shot", "U1"), "--")),
            ("Random AlexNet U1 full supervision", lambda c: rnd.get((c, "full", "U1"), "--")),
            ("Supervised AlexNet U1 clean", lambda c: sv(c, "alexnet", "simclr", "U1", "test_clean")),
            ("Supervised AlexNet U1 augmented", lambda c: sv(c, "alexnet", "simclr", "U1", "test_simclr")),
            ("Supervised ResNet-18 U1 clean", lambda c: sv(c, "resnet18", "simclr", "U1", "test_clean")),
            ("Supervised ResNet-18 U1 augmented", lambda c: sv(c, "resnet18", "simclr", "U1", "test_simclr")),
            ("Supervised U1, held-out 2000 (AlexNet / ResNet)", lambda c: sv(c, "alexnet", "simclr", "U1", "heldout_clean") + " / " + sv(c, "resnet18", "simclr", "U1", "heldout_clean")),
            ("Best geometric shortcut U1 (full sup.)", lambda c: best_geo(c, "unique1")),
            ("Spectrum / pixels32 U1 (full sup.)", lambda c: (f"{geo[c]['unique1/spectrum']['full']*100:.1f} / {geo[c]['unique1/pixels32']['full']*100:.1f}" if c in geo else "--")),
            ("Random AlexNet R one-shot (M1)", lambda c: rnd.get((c, "1shot", "R"), "--")),
            ("Supervised shape R (AlexNet / ResNet, clean)", lambda c: sv(c, "alexnet", "simclr", "R", "test_clean") + " / " + sv(c, "resnet18", "simclr", "R", "test_clean")),
            ("Duplicate / overlap audit", audit_cell),
            ("U1 drop clean→SSL aug (aug-trained)", preserved),
            ("Within-class diversity", diversity)]
    L.append("## Comparison (mean ± sd; test = 200 protocol images unless stated)\n")
    L.append("| Metric | Candidate A | Candidate B | Candidate C |\n|---|---|---|---|")
    for name, fn in rows:
        L.append(f"| {name} | " + " | ".join(fn(c) for c in CANDS) + " |")
    # ---------------- supervised detail
    L.append("\n## Supervised detail (3 seeds; columns = test accuracy under each evaluation transform)\n")
    L.append("| cand | target | arch | train aug | train | " + " | ".join(EVALS) + " | held-out clean | held-out simclr |")
    L.append("|" + "---|" * (6 + len(EVALS) + 1))
    for c in CANDS:
        for t in ("U1", "R"):
            for arch in ("alexnet", "resnet18"):
                for aug in ("simclr", "none", "m1safe"):
                    r = sup(c, arch, aug, t)
                    if r:
                        L.append(f"| {c} | {t} | {arch} | {aug} | {col(r, 'train_clean')} | " +
                                 " | ".join(col(r, f"test_{k}") for k in EVALS) +
                                 f" | {col(r, 'heldout_clean')} | {col(r, 'heldout_simclr')} |")
    # ---------------- per-class U1 and R-by-U1
    L.append("\n## Per-class U1 accuracy, held-out, simclr-trained, clean images (mean of 3 seeds)\n")
    for c in CANDS:
        names = GENERATORS[c][1]
        L.append(f"\n**{c}**\n\n| U1 class | " + " | ".join(f"{a} {m}" for a in ("alexnet", "resnet18") for m in ("clean", "simclr")) + " | R acc given U1 (ResNet, clean) |")
        L.append("|---|---|---|---|---|---|")
        pc = {}
        for arch in ("alexnet", "resnet18"):
            r = sup(c, arch, "simclr", "U1")
            for m in ("clean", "simclr"):
                pc[(arch, m)] = np.mean([x[f"heldout_{m}_per_class"] for x in r], 0) if r else None
        rbu = None
        d = latest("supervised")
        f = d and os.path.join(d, c, "resnet18_simclr_M1_R_heldout_preds.npz")
        if f and os.path.exists(f):
            z = np.load(f)
            acc = [(z[k] == z["label_R"]) for k in z.files if k.endswith("_clean")]
            acc = np.mean(acc, 0)
            rbu = [acc[z["label_U1"] == u].mean() for u in range(10)]
            S[f"{c}_R_acc_by_U1"] = rbu
        for u in range(10):
            cells = [f"{pc[(a, m)][u]*100:.1f}" if pc[(a, m)] is not None else "--" for a in ("alexnet", "resnet18") for m in ("clean", "simclr")]
            L.append(f"| {u} {names[u]} | " + " | ".join(cells) + f" | {rbu[u]*100:.1f} |" if rbu else f"| {u} {names[u]} | " + " | ".join(cells) + " | -- |")
    # ---------------- geometric detail
    L.append("\n## Shortcut baselines (1-shot mean ± sd over 10 draws / full supervision)\n")
    L.append("| feature | " + " | ".join(f"{c} U1" for c in CANDS) + " | " + " | ".join(f"{c} R" for c in CANDS) + " |")
    L.append("|---|" + "---|" * 6)
    if geo:
        feats = [k.split("/")[1] for k in next(iter(geo.values())) if k.startswith("unique1/")]
        for n in feats:
            cells = []
            for task in ("unique1", "share"):
                for c in CANDS:
                    v = geo.get(c, {}).get(f"{task}/{n}")
                    cells.append("--" if not v else (f"{v['k1_mean']*100:.1f} / {v['full']*100:.1f}" if v["k1_mean"] is not None else f"{v['full']*100:.1f}"))
            L.append(f"| {n} | " + " | ".join(cells) + " |")
    # ---------------- audit detail
    L.append("\n## Audit\n\n```\n" + json.dumps(aud, indent=1) + "\n```")
    open(out / "tables.md", "w").write("\n".join(L) + "\n")
    # ---------------- confusion figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(2, 3, figsize=(15, 10))
        for j, c in enumerate(CANDS):
            for i, arch in enumerate(("alexnet", "resnet18")):
                r = sup(c, arch, "simclr", "U1")
                if not r:
                    continue
                cm = np.sum([x["heldout_clean_confusion"] for x in r], 0).astype(float)
                cm /= cm.sum(1, keepdims=True)
                ax[i, j].imshow(cm, vmin=0, vmax=1, cmap="Blues")
                for (a, b), v in np.ndenumerate(cm):
                    if v >= 0.05:
                        ax[i, j].text(b, a, f"{v*100:.0f}", ha="center", va="center", fontsize=7, color="w" if v > .5 else "k")
                ax[i, j].set_title(f"{c} {arch} (U1, held-out clean)")
                ax[i, j].set_yticks(range(10)); ax[i, j].set_yticklabels([f"{u} {n}" for u, n in enumerate(GENERATORS[c][1])], fontsize=7)
                ax[i, j].set_xticks(range(10))
        fig.tight_layout(); fig.savefig(out / "confusion_U1.png", dpi=110)
    except Exception as e:  # noqa: BLE001
        print("figure failed:", e)
    json.dump(S, open(out / "summary.json", "w"), indent=1)
    print("\n".join(L))
    print("->", out)


if __name__ == "__main__":
    main()

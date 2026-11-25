"""Exp07 Phase 6: consolidate audit, augmentation (supervised), random and SSL probes.

Writes icml_outputs/exp07_final_benchmark_ssl/<date>_summary/{tables.md, summary.json,
curves.png, confusion_full_probe.png}. Numbers are on the 3000-record held-out set unless
marked; mean +- sd across seeds (random: 5 init seeds; SSL: training seeds); one-shot =
mean over 10 matched draws within a seed first.

    python steer_v2/exp07_final_benchmark/summarize.py
"""
import glob
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "steer_v2"))
from lib.paths import PHASES, out_dir, ICML    # noqa: E402

P = PHASES["exp07"]
MAIN = [("m1", "R"), ("m1", "U1"), ("m2", "R"), ("m2", "U2")]
FUSED = [("cat", "R"), ("cat", "U1"), ("cat", "U2")]
NEG = [("m1", "U2"), ("m2", "U1")]
MODELS = [("random_alexnet", "Random AlexNet", "None"), ("simclr", "SimCLR-M1 / SimCLR-M2", "Intra-modal SSL"),
          ("clip", "Multimodal contrastive (CLIP)", "Cross-modal SSL"),
          ("steer_fixed", "STEER objective, preference off", "SSL, no steering")]
COLNAME = {("m1", "R"): "R from M1", ("m1", "U1"): "U1 from M1", ("m2", "R"): "R from M2", ("m2", "U2"): "U2 from M2",
           ("cat", "R"): "R (fused)", ("cat", "U1"): "U1 (fused)", ("cat", "U2"): "U2 (fused)",
           ("m1", "U2"): "U2 from M1 (control)", ("m2", "U1"): "U1 from M2 (control)"}


def latest(what):
    d = sorted(glob.glob(str(P / f"*_{what}")))
    return d[-1] if d else None


def probe_rows(model):
    d = latest("probes")
    if not d:
        return []
    rows = []
    for f in glob.glob(os.path.join(d, f"{model}*", "probes.json")):
        rows += json.load(open(f))
    return rows


def per_seed(rows, rep, fac, k, split="heldout", permuted=False):
    out = {}
    for r in rows:
        if r["rep"] == rep and r["factor"] == fac and r["k"] == k and bool(r.get("permuted")) == permuted:
            out.setdefault((r["tag"], r["seed"]), []).append(r[split])
    return np.array([np.mean(v) for v in out.values()])


def fmt(v):
    return "--" if not len(v) else f"{v.mean()*100:.1f} ± {v.std(ddof=1)*100 if len(v) > 1 else 0:.1f}"


def main():
    out = out_dir("exp07", "summary")
    L, S = ["# Exp07 summary\n"], {}
    rows = {m: probe_rows(m) for m, _, _ in MODELS}
    rnd = rows["random_alexnet"]
    for k, kn in ((1, "One-shot (1 example per class, 10 matched draws)"), (0, "Full-supervision linear probe")):
        for cols, title in ((MAIN, "factor probes"), (FUSED, "fused representation [enc_m1(M1), enc_m2(M2)]"),
                            (NEG, "negative controls (must be at chance)")):
            L.append(f"\n## {kn} — {title} (held-out 3000; Δ = SSL − random, points)\n")
            L.append("| Encoder | Training | " + " | ".join(COLNAME[c] for c in cols) + " |")
            L.append("|---|---|" + "---|" * len(cols))
            for m, name, tr in MODELS:
                cells = []
                for c in cols:
                    v = per_seed(rows[m], *c, k)
                    if m == "simclr" and c in MAIN:
                        pass
                    cell = fmt(v)
                    if m != "random_alexnet" and len(v):
                        rv = per_seed(rnd, *c, k)
                        if len(rv):
                            cell += f" (Δ {(v.mean() - rv.mean())*100:+.1f})"
                    cells.append(cell)
                    S[f"k{k}/{m}/{c[0]}_{c[1]}"] = [float(x) for x in v]
                L.append(f"| {name} | {tr} | " + " | ".join(cells) + " |")
            if cols == NEG and k == 0:
                L.append("| label-permutation null | -- | " + " | ".join(
                    fmt(np.concatenate([per_seed(rows[m], *c, 0, permuted=True) for m, _, _ in MODELS])) for c in cols) + " |")
    L.append("\nchance: R 6.7, U1/U2 10.0. SimCLR-M1 and SimCLR-M2 are separate encoders trained in one run: "
             "'R from M1'/'U1 from M1' are SimCLR-M1, 'R from M2'/'U2 from M2' are SimCLR-M2.")
    # protocol-test (200) for reference
    L.append("\n## Same probes on the 200-record protocol test split (reference)\n")
    L.append("| Encoder | k | " + " | ".join(COLNAME[c] for c in MAIN) + " |\n|---|---|" + "---|" * len(MAIN))
    for m, name, _ in MODELS:
        for k in (1, 0):
            L.append(f"| {name} | {k or 'full'} | " + " | ".join(fmt(per_seed(rows[m], *c, k, split="test")) for c in MAIN) + " |")
    # ---- supervised / augmentation
    sd = latest("supervised")
    if sd:
        EV = ["clean", "simclr", "crop", "flip", "jitter", "grey", "translate", "cutout", "m1safe"]
        L.append("\n## Augmentation compatibility: supervised probes trained from scratch (3 seeds)\n")
        L.append("columns = accuracy on the 200 test images under each transform (simclr = the full STEER pipeline "
                 "datasets._AUG; translate/cutout = stress tests not in the pipeline; m1safe = exp06 proposal); "
                 "held-out = 3000 images.\n")
        L.append("| image → label | arch | train aug | train | " + " | ".join(EV) + " | held-out clean | held-out simclr |")
        L.append("|---|---|---|---|" + "---|" * (len(EV) + 2))
        for f in sorted(glob.glob(os.path.join(sd, "*", "*.json"))):
            r = json.load(open(f))
            g = lambda k: fmt(np.array([x[k] for x in r if k in x]))
            L.append(f"| {r[0]['mod']} → {r[0]['target']} | {r[0]['arch']} | {r[0]['train_aug']} | {g('train_clean')} | "
                     + " | ".join(g(f"test_{e}") for e in EV) + f" | {g('heldout_clean')} | {g('heldout_simclr')} |")
    # ---- training logs
    L.append("\n## SSL training: final-epoch losses (mean over seeds)\n")
    L.append("| arm | seeds | minutes | train (running) | train (eval, 200 rec) | val (eval, 200 rec) | gap val − train-eval |")
    L.append("|---|---|---|---|---|---|---|")
    logs = {}
    for arm in ("simclr", "clip", "steer_fixed"):
        for ck in sorted(glob.glob(str(ICML / "checkpoints" / f"exp07_{arm}_s*"))):
            if os.path.exists(os.path.join(ck, "config.json")):
                logs.setdefault(arm, []).append((json.load(open(os.path.join(ck, "train_log.json"))),
                                                 json.load(open(os.path.join(ck, "config.json")))))
        if arm in logs:
            last = [l[-1] for l, _ in logs[arm]]
            t = np.array([x["train_running"]["total"] for x in last]); te = np.array([x["train_eval"]["total"] for x in last])
            v = np.array([x["val"]["total"] for x in last])
            L.append(f"| {arm} | {len(last)} | {np.mean([c['minutes'] for _, c in logs[arm]]):.0f} | {t.mean():.3f} | "
                     f"{te.mean():.3f} | {v.mean():.3f} | {(v - te).mean():+.3f} |")
    # ---- audit
    ad = latest("audit")
    if ad:
        L.append("\n## Dataset audit\n\n```json\n" + open(os.path.join(ad, "audit.json")).read() + "\n```")
    open(out / "tables.md", "w").write("\n".join(L) + "\n")
    json.dump(S, open(out / "summary.json", "w"), indent=1)
    # ---- figures
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        if logs:
            fig, ax = plt.subplots(1, len(logs), figsize=(5 * len(logs), 4), squeeze=False)
            for j, (arm, ll) in enumerate(logs.items()):
                for l, c in ll:
                    e = [x["epoch"] for x in l]
                    ax[0, j].plot(e, [x["train_running"]["total"] for x in l], "C0", alpha=.6, label="train (running)")
                    ax[0, j].plot(e, [x["train_eval"]["total"] for x in l], "C1", alpha=.6, label="train (eval)")
                    ax[0, j].plot(e, [x["val"]["total"] for x in l], "C2", alpha=.6, label="val (eval)")
                h, lab = ax[0, j].get_legend_handles_labels()
                ax[0, j].legend(h[:3], lab[:3]); ax[0, j].set_title(arm); ax[0, j].set_xlabel("epoch")
            fig.tight_layout(); fig.savefig(out / "curves.png", dpi=110)
        fig, ax = plt.subplots(len(MODELS), 4, figsize=(18, 4.3 * len(MODELS)), squeeze=False)
        for i, (m, name, _) in enumerate(MODELS):
            for j, c in enumerate(MAIN):
                cms = [np.array(r["confusion"], float) for r in rows[m]
                       if (r["rep"], r["factor"]) == c and r["k"] == 0 and not r.get("permuted") and "confusion" in r]
                if not cms:
                    continue
                cm = np.sum(cms, 0); cm /= cm.sum(1, keepdims=True)
                ax[i, j].imshow(cm, vmin=0, vmax=1, cmap="Blues")
                ax[i, j].set_title(f"{name}\n{COLNAME[c]} (full probe, held-out)", fontsize=9)
                ax[i, j].set_xlabel("predicted"); ax[i, j].set_ylabel("true")
        fig.tight_layout(); fig.savefig(out / "confusion_full_probe.png", dpi=90)
    except Exception as e:  # noqa: BLE001
        print("figure failed:", e)
    print("\n".join(L[:80]))
    print("->", out)


if __name__ == "__main__":
    main()

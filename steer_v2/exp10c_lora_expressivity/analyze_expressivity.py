"""Exp10c analysis: does training only the LoRA pathway at a vertex reach the fixed-preference specialist?

Rows (512/256, best-validation checkpoints, probe.py Exp09 protocol, matched label draws):
    start        exp08_cond_s<seed>        original conditional STEER (the start state of every Exp10c run)
    lora         exp10c_<v>_lora_s<seed>   only the LoRA branches trained at vertex v
    lora_heads   exp10c_<v>_lora_heads_s   LoRA + the four heads
    all          exp10c_<v>_all_s<seed>    every encoder / head parameter (control)
    specialist   exp08_fixed_<v>_s<seed>   separately trained fixed-preference model
Primary: factor v from its modality (U2<-M2 for v = U2) on the encoder output h at lambda = v, full supervision,
held-out 3000; secondary k=25 and the fused heads `none`; both test sets reported. Objective level: the validation
loss at v (train.eval_objective, same 200 records and augmentation draw for every model; validation data only).
Improvement over the start is paired on (seed, draw) (each run starts from the same-seed conditional model);
the gap to the specialist is unpaired over seeds. Closure = improvement / gap.

DECISION RULE (fixed before any Exp10c result; held-out decides):
  the test is INFORMATIVE only if the `all` control closes >= 50 % of the validation-loss gap;
  the LoRA pathway is EXPRESSIVE if `lora` closes >= 50 % of the validation-loss gap AND >= 50 % of the accuracy gap
    (encoder h, full supervision) with its accuracy improvement CI > 0  -> the failure is in multi-preference training;
  it is the BOTTLENECK if `lora` closes < 25 % of both gaps  -> adapter placement / expressivity;
  otherwise PARTIAL. `lora_heads` attributes any extra closure to the heads.
Declared change (2026-12-11): the first `lora` run diverged at LoRA lr x10; the rerun arms `lora_lr1` and
`lora_heads_lr1` (adapter lr x1) are judged with the SAME thresholds, with `lora_lr1` as the primary arm
(--variants / --primary); the `all` control is unchanged.
Side effects: accuracy at the other vertices and the centroid after tuning (the same branch serves every lambda with
a non-zero coefficient).

    python3 steer_v2/exp10c_lora_expressivity/analyze_expressivity.py --probes <exp09 20261127_probes> <exp10c probes> --ckpts <checkpoints> --vertex U2 --out <dir>
"""
import argparse
import glob
import json
import os
import pathlib
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp08_steer_preference"))
from analyze_budget import stats, paired, fmt_abs, fmt_eff     # noqa: E402
from common import PREFS, lam_key                              # noqa: E402

ENC = {"R": ("m1", "R"), "U1": ("m1", "U1"), "U2": ("m2", "U2")}
FLAB = {"R": "R←M1", "U1": "U1←M1", "U2": "U2←M2"}
VARIANTS = ["lora", "lora_heads", "all"]
SPLITS = [("heldout", "Held-out test set (3000 records) — decision set"), ("test", "Small test set (200 records) — confirmation only")]
B = 4000


def kl(k):
    return "all" if k == 0 else f"k={k}"


class Data:
    def __init__(self, dirs, v):
        rows = []
        for p in dirs:
            for f in sorted(glob.glob(os.path.join(p, "*", "probes.json"))):
                rows += json.load(open(f))
        d = pd.DataFrame(rows)
        d = d[(d.which == "best") & (d.latent_dim.astype(int) == 512) & (d.proj_dim.astype(int) == 256)].copy()
        d["readout"] = d["readout"].fillna("enc")
        d["draw"] = d["draw"].fillna(-1).astype(int)

        def fam(t):
            if t.startswith("exp08_cond_s"):
                return "start"
            if t.startswith(f"exp08_fixed_{v}_s"):
                return "specialist"
            for x in sorted(VARIANTS, key=len, reverse=True):
                if t.startswith(f"exp10c_{v}_{x}_s"):
                    return x
            return None
        d["fam"] = d.tag.map(fam)
        self.d, self.split = d[d.fam.notna()], "heldout"

    def M(self, fam, level, lam, f, k):
        q = self.d[(self.d.fam == fam) & (self.d.readout == level)]
        if fam != "specialist":
            q = q[q.lam == lam_key(PREFS[lam])]
        rep, ff = ENC[f] if level == "enc" else ("z", f)
        q = q[(q.rep == rep) & (q.factor == ff) & (q.k == k)]
        if len(q) == 0:
            return None
        return q.pivot_table(index="seed", columns="draw", values=self.split, aggfunc="mean") * 100


def unpaired(A, Bm, rng):
    if A is None or Bm is None:
        return None
    dr = A.columns.intersection(Bm.columns)
    a, b = A[dr].values, Bm[dr].values
    ia = rng.integers(0, a.shape[0], (B, a.shape[0])); ib = rng.integers(0, b.shape[0], (B, b.shape[0]))
    di = rng.integers(0, len(dr), (B, len(dr)))
    v = np.array([a[ia[i]][:, di[i]].mean() - b[ib[i]][:, di[i]].mean() for i in range(B)])
    lo, hi = np.percentile(v, [2.5, 97.5])
    return dict(mean=float(a.mean() - b.mean()), lo=float(lo), hi=float(hi))


def efmt(e):
    return "–" if e is None else f"{e['mean']:+.1f} [{e['lo']:+.1f}, {e['hi']:+.1f}]"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--probes", nargs="+", required=True)
    ap.add_argument("--ckpts", required=True)
    ap.add_argument("--vertex", default="U2", choices=["R", "U1", "U2"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--variants", nargs="+", default=["lora", "lora_heads", "all"])
    ap.add_argument("--primary", default="lora", help="the adapter-only arm the decision is taken on")
    a = ap.parse_args()
    global VARIANTS
    VARIANTS = a.variants
    v = a.vertex
    D = Data(a.probes, v)
    out = pathlib.Path(a.out); out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(0)
    L = [f"# EXP10c tables — can the LoRA pathway alone reach the {v} specialist?", "",
         f"Start = original conditional STEER (Exp08 cond best); each run trains at λ = {v} from the same-seed start. "
         "Improvement over the start paired on (seed, draw); gap to the specialist unpaired over seeds.", ""]
    J = {}
    # objective level (validation, from the training logs)
    K = lam_key(PREFS[v])
    obj = {}
    L += [f"## Validation loss at λ = {v} (best epoch; same 200 records and augmentation draw)", "",
          "| seed | start (cond) | " + " | ".join(VARIANTS) + " | specialist | " + " | ".join(f"closure {x}" for x in VARIANTS) + " |",
          "|---|---|" + "---|" * (2 * len(VARIANTS) + 1)]
    for s in (42, 43, 44):
        try:
            la = json.load(open(os.path.join(a.ckpts, f"exp08_cond_s{s}", "train_log.json")))
            ca = json.load(open(os.path.join(a.ckpts, f"exp08_cond_s{s}", "config.json")))
            lf = json.load(open(os.path.join(a.ckpts, f"exp08_fixed_{v}_s{s}", "config.json")))["best_val"]
        except FileNotFoundError:
            continue
        l0 = la[ca["best_epoch"] - 1]["val"][K]
        vals = {}
        for x in VARIANTS:
            p = os.path.join(a.ckpts, f"exp10c_{v}_{x}_s{s}", "config.json")
            vals[x] = json.load(open(p))["best_val"] if os.path.exists(p) else None
        obj[s] = dict(start=l0, specialist=lf, **vals)
        cl = ["–" if vals[x] is None else f"{(l0 - vals[x]) / (l0 - lf) * 100:.0f}%" for x in VARIANTS]
        L.append(f"| {s} | {l0:.3f} | " + " | ".join("–" if vals[x] is None else f"{vals[x]:.3f}" for x in VARIANTS) + f" | {lf:.3f} | " + " | ".join(cl) + " |")
    closure_obj = {}
    if obj:
        g = np.mean([o["start"] - o["specialist"] for o in obj.values()])
        for x in VARIANTS:
            vv = [o["start"] - o[x] for o in obj.values() if o[x] is not None]
            closure_obj[x] = float(np.mean(vv) / g) if vv and g > 0 else None
        L.append("| mean | " + f"{np.mean([o['start'] for o in obj.values()]):.3f} | " + " | ".join(
            "–" if not [o[x] for o in obj.values() if o[x] is not None] else f"{np.mean([o[x] for o in obj.values() if o[x] is not None]):.3f}" for x in VARIANTS)
            + f" | {np.mean([o['specialist'] for o in obj.values()]):.3f} | " + " | ".join("–" if closure_obj[x] is None else f"{closure_obj[x] * 100:.0f}%" for x in VARIANTS) + " |")
    L.append("")
    J["objective"] = dict(per_seed=obj, closure=closure_obj)
    for split, title in SPLITS:
        D.split = split
        H = J.setdefault(split, {})
        L += [f"# {title}", ""]
        for level, lname in (("enc", "encoder output h"), ("none", "fused heads (768-d)")):
            mets = [(v, 0), (v, 25)] + [(f, 0) for f in ("R", "U1", "U2") if f != v]
            L += [f"## Accuracy at λ = {v} — {lname}", "",
                  "| model | " + " | ".join(f"{(FLAB[f] if level == 'enc' else f + '←z')} {kl(k)}" for f, k in mets) + " |", "|---|" + "---|" * len(mets)]
            for fam in ["start"] + VARIANTS + ["specialist"]:
                L.append(f"| {fam} | " + " | ".join(fmt_abs(stats(D.M(fam, level, v, f, k))) for f, k in mets) + " |")
            L += ["", f"## Improvement over the start and closure of the gap to the specialist — {lname}", "",
                  "| model | " + " | ".join(f"Δ vs start {f} {kl(k)} | closure" for f, k in mets) + " |", "|---|" + "---|" * (2 * len(mets))]
            for fam in VARIANTS:
                cells = []
                for f, k in mets:
                    e = paired(D.M(fam, level, v, f, k), D.M("start", level, v, f, k), rng)
                    gap = unpaired(D.M("specialist", level, v, f, k), D.M("start", level, v, f, k), rng)
                    H[f"imp|{level}|{kl(k)}|{fam}|{f}"] = e
                    H[f"gap|{level}|{kl(k)}|{f}"] = gap
                    cl = "–" if e is None or gap is None or abs(gap["mean"]) < 0.5 else f"{e['mean'] / gap['mean'] * 100:.0f}%"
                    H[f"closure|{level}|{kl(k)}|{fam}|{f}"] = None if cl == "–" else e["mean"] / gap["mean"]
                    cells += [fmt_eff(e), cl]
                L.append(f"| {fam} | " + " | ".join(cells) + " |")
            L += ["", "gap (specialist − start): " + ", ".join(f"{f} {kl(k)} {efmt(H.get(f'gap|{level}|{kl(k)}|{f}'))}" for f, k in mets), ""]
            # side effects at the other preferences
            L += [f"## Side effects at the other preferences — {lname}, full supervision (tuned − start, paired)", "",
                  "| model | λ | Δ R | Δ U1 | Δ U2 |", "|---|---|---|---|---|"]
            for fam in VARIANTS:
                for lam in ("R", "U1", "U2", "C"):
                    if lam == v:
                        continue
                    L.append(f"| {fam} | {lam} | " + " | ".join(fmt_eff(paired(D.M(fam, level, lam, f, 0), D.M("start", level, lam, f, 0), rng)) for f in ("R", "U1", "U2")) + " |")
            L.append("")
    # decision
    H = J["heldout"]
    L += ["# Decision (prespecified rule, held-out, encoder h, full supervision + validation loss)", ""]
    P_, PH_ = a.primary, a.primary.replace("lora", "lora_heads", 1)
    co_all, co_lora = closure_obj.get("all"), closure_obj.get(P_)
    ca, e_lora = H.get(f"closure|enc|all|{P_}|{v}"), H.get(f"imp|enc|all|{P_}|{v}")
    if co_all is None or co_lora is None or ca is None or e_lora is None:
        L.append("- incomplete — no decision"); verdict = None
    else:
        informative = co_all >= 0.5
        if not informative:
            verdict = "UNINFORMATIVE (the all-parameter control does not reach the specialist from this start in this budget)"
        elif co_lora >= 0.5 and ca >= 0.5 and e_lora["lo"] > 0:
            verdict = "EXPRESSIVE — the LoRA pathway can represent the specialist; the failure lies in multi-preference training"
        elif co_lora < 0.25 and ca < 0.25:
            verdict = "BOTTLENECK — the last-layer rank-4 LoRA pathway cannot represent the specialist (adapter placement / expressivity)"
        else:
            verdict = "PARTIAL — the pathway closes part of the gap"
        ch = H.get(f"closure|enc|all|{PH_}|{v}")
        L += [f"- control `all`: validation-loss closure {co_all * 100:.0f}% → {'informative' if informative else 'NOT informative'}",
              f"- `{P_}`: validation-loss closure {co_lora * 100:.0f}%, accuracy closure {ca * 100:.0f}%, improvement {efmt(e_lora)}",
              f"- `{PH_}`: validation-loss closure " + ("–" if closure_obj.get(PH_) is None else f"{closure_obj[PH_] * 100:.0f}%") + ("" if ch is None else f", accuracy closure {ch * 100:.0f}%"),
              f"- **{verdict}**"]
    J["decision"] = verdict
    open(out / f"EXP10c_tables_lora_expressivity_at_{v}{'' if a.primary == 'lora' else '_' + a.primary}_heldout_and_test.md", "w").write("\n".join(L) + "\n")
    json.dump(J, open(out / "summary.json", "w"), indent=1, default=float)
    print("\n".join(L[-6:])); print("->", out)


if __name__ == "__main__":
    main()

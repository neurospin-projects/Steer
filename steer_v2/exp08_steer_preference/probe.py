"""Exp08 probing: one fixed representation per measurement, identical protocol at every preference.

ENCODER level (primary, fixed dimension at every lambda): h = AlexNet encoder output (512-d,
L2-normalised, the Exp07 location) with the LoRA mix of lambda applied; m1 -> R, U1; m2 -> R, U2;
cat = [h1, h2] (1024-d) -> R, U1, U2; controls m1 -> U2, m2 -> U1.
    cond  : every named preference + path points + `adapter_off` (LoRA coefficients 0 = base W)
    fixed : its own training preference ; off : one pass (no lambda anywhere)
HEAD level (Table C, cond and off only): head blocks R^ = norm((r1(h1) + r2(h2)) / 2), u1(h1), u2(h2)
through the V1 read-outs: `dim` (lambda-dependent allocation of 256 coordinates, V1 default) and
`none` (fixed 768-d concat). Tasks R, U1, U2 from the bimodal z.
Probe = probe_encoders.probe (StandardScaler + logistic regression, C on VALIDATION, fit on train,
reported on the 3000 held-out records and the 200 test records); k = 1 on matched draws 42..51 and
full; U1 from M1 also at k = 5, 10, 25, 50 (draws 42.. , 10/10/5/5). `--which final` runs the reduced
primary set only. Transfer (cond): a full probe fit at lambda_a is applied to held-out h at lambda_b.

--protocol v2 (default; written to <date>_probes_v2, so v1 outputs are never overwritten), after the
Exp07 label-budget curves: R<-M1, U1<-M1 and U2<-M2 at k = 1, 5, 10, 25, 50 (10 draws each, seeds 42..51)
and full; secondary tasks k = 1 and full; head-level read-out ablation k = 1, 25 and full; final
checkpoint primary tasks at k = 1, 25 and full. Subsets come from benchmark._kshot_subsample(labels, k,
seed=draw), which depends only on the (shared) training labels, so every model and every lambda sees the
SAME labelled examples for a given (k, draw). --protocol v1 reproduces the original schedule exactly.

    python steer_v2/exp08_steer_preference/probe.py --ckpt icml_outputs/checkpoints/exp08_cond_s42 --which best

--exp exp09 (training-time capacity; written to exp09_training_capacity/<date>_probes): the three vertices and
the centroid only (cond also `adapter_off`), primary factors R<-M1, U1<-M1, U2<-M2 at k = 1 and 25 (10 matched
draws) and full, at the ENCODER (h, latent-d) and at the FUSED HEADS for every arm: `none` = V1 fixed
[R^;u1;u2] concat, 3 x d_head, the primary head-level representation, identical at every lambda; `cat4` =
[r1;r2;u1;u2], 4 x d_head, diagnostic only; `dim` (cond/off, secondary, for comparison with Exp08 only).
Final checkpoint: encoder + `none`, same budgets. Works on Exp08 checkpoints (512/256 reference) unchanged.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "exp07_final_benchmark"))
from common import DATA, PREFS, PRIORITY, load, trunk, head, mix, readout, fuse, reference_embeddings, eval_lams, lam_key  # noqa: E402
from probe_encoders import Imgs, probe, CS, N_TRAIN, N_TEST, out_dir                                     # noqa: E402
from pareto_ssl.benchmark import _kshot_subsample                                                         # noqa: E402
from torch.utils.data import DataLoader                                                                   # noqa: E402
from PIL import Image                                                                                     # noqa: E402
from pareto_ssl.datasets import _EVAL                                                                     # noqa: E402

TASKS = [("m1", "R"), ("m1", "U1"), ("m2", "R"), ("m2", "U2"), ("cat", "R"), ("cat", "U1"), ("cat", "U2"),
         ("m1", "U2"), ("m2", "U1")]
NEG = {("m1", "U2"), ("m2", "U1")}
PRIMARY = [("m1", "R"), ("m1", "U1"), ("m2", "U2")]
BUDGET = {5: 10, 10: 10, 25: 5, 50: 5}                 # v1: U1 from M1 only
V2_FULL_CURVE = {1: 10, 5: 10, 10: 10, 25: 10, 50: 10}  # v2: every primary factor
V2_COMMON = {1: 10, 25: 10}                             # v2: head level and final checkpoint


def schedule(protocol, level, reduced):
    """{(rep, factor): {k: n_draws}} plus the default for unlisted tasks (k > 0 only; full is always run)."""
    if protocol == "exp09":
        return {}, V2_COMMON
    if protocol == "v1":
        return ({} if reduced else {("m1", "U1"): {1: 10, **BUDGET}}), {1: 10}
    if level == "head":
        return {}, V2_COMMON
    if reduced:
        return {}, V2_COMMON
    return {t: V2_FULL_CURVE for t in PRIMARY}, {1: 10}
OFF = "adapter_off"


@torch.no_grad()
def trunk_feats(enc, recs, key, device):
    return torch.cat([trunk(enc, x.to(device)) for x in
                      DataLoader(Imgs(DATA, recs, key), batch_size=250, num_workers=8)])


@torch.no_grad()
def enc_out(m, T, lam, device):
    """h1, h2 per split at preference lam (None -> adapter off)."""
    (a, b), (c, d) = ((0.0, 0.0), (0.0, 0.0)) if lam is None else mix(lam)
    return {s: (head(m["enc_m1"], T[s][0], a, b), head(m["enc_m2"], T[s][1], c, d)) for s in T}


def fit_full(Xtr, ytr, Xva, yva):
    sc = StandardScaler().fit(Xtr)
    best = None
    for C in CS:
        clf = LogisticRegression(C=C, max_iter=1000, random_state=42).fit(sc.transform(Xtr), ytr)
        v = clf.score(sc.transform(Xva), yva)
        if best is None or v > best[0]:
            best = (v, sc, clf)
    return best[1], best[2]


def run_probes(F, lab, tasks, base, sched, rows):
    """sched = (per-task {k: n_draws}, default {k: n_draws}); full supervision is always added."""
    per_task, default = sched
    for rep, f in tasks:
        n_cls = 15 if f == "R" else 10
        tests = {s: (F[s][rep], lab[s][f]) for s in ("test", "heldout")}
        args = (F["train"][rep], lab["train"][f], F["val"][rep], lab["val"][f], tests)
        b = dict(base, rep=rep, factor=f, chance=1 / n_cls, dim=int(F["train"][rep].shape[1]), control=(rep, f) in NEG)
        msg = []
        for k, nd in per_task.get((rep, f), default).items():
            res = [probe(*args, k=k, draw=d) for d in range(42, 42 + nd)]
            rows += [dict(b, k=k, draw=d, **r) for d, r in zip(range(42, 42 + nd), res)]
            msg.append(f"k{k} {np.mean([r['heldout'] for r in res])*100:5.1f}")
        full = probe(*args, k=0, n_cls=n_cls)
        rows.append(dict(b, k=0, draw=None, **full))
        print(f"  {base['level']:4s} {str(base.get('readout') or ''):4s} {base['lam']:22s} {rep:3s} {f:2s}  "
              + "  ".join(msg) + f"  full {full['heldout']*100:5.1f}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--which", default="best",
                    help="best | final | cwes (component-wise early stopping) | epNNN (exp14 milestone, train.py --save-epochs)")
    ap.add_argument("--probe-train", choices=["orig", "expanded"], default="orig",
                    help="exp14: fit probes on the original 2,400 training labels (default, matched budget) or on the "
                         "expanded 9,600 (adds the exp14 extra pairs to the probe-training split only)")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--date", default=None, help="output dir date (default today)")
    ap.add_argument("--protocol", choices=["v1", "v2"], default="v2")
    ap.add_argument("--exp", choices=["exp08", "exp09", "exp10", "exp10a", "exp10c", "exp11", "exp13", "exp14", "exp17", "exp18", "exp19", "exp20", "exp22", "exp24", "exp25", "exp26", "exp27", "exp29"], default="exp08",
                    help="exp10 = the Exp09 protocol written to exp10_conditional_training_diagnosis/; exp10a = the same "
                         "protocol over the 7 named preferences and the R-U1 / R-U2 / U1-U2 path points (encoder h and "
                         "the fixed fused heads `none` only), written to exp10a_annealing_gradients/")
    a = ap.parse_args()
    assert a.which in ("best", "final", "cwes") or (a.which.startswith("ep") and a.which[2:].isdigit()), a.which
    x9 = a.exp in ("exp09", "exp10", "exp10a", "exp10c", "exp11", "exp13", "exp14", "exp17", "exp18", "exp19", "exp20", "exp22", "exp24", "exp25", "exp26", "exp27", "exp29")
    x10a = a.exp in ("exp10a", "exp11", "exp14", "exp24", "exp25", "exp27", "exp29")             # exp11 = the Exp10a path protocol, written to exp11_adapter_placement/
    if x9:
        a.protocol = "exp09"
    t0 = time.time()
    m, cfg = load(a.ckpt, a.which, a.device)
    x10a = x10a or (a.exp == "exp20" and cfg["arm"] == "cond")     # exp20 conditional runs: the Exp14 path protocol
    arm, tag = cfg["arm"], cfg["name"]
    out = (out_dir(a.exp, "probes", date=a.date) if x9 else
           out_dir("exp08", "probes" if a.protocol == "v1" else "probes_v2", date=a.date)) / (f"{tag}_{a.which}" + ("_probeX" if a.probe_train == "expanded" else ""))
    (out / "feats").mkdir(parents=True, exist_ok=True)
    diag = {"tag": tag, "which": a.which, "arm": arm, "best_epoch": cfg["best_epoch"], "protocol": a.protocol,
            "latent_dim": cfg.get("latent_dim", 512), "proj_dim": cfg.get("proj_dim", 256),
            "head_hidden": cfg.get("head_hidden") or cfg.get("latent_dim", 512),
            "n_params": {k: sum(p.numel() for p in v.parameters()) for k, v in m.items()}}

    # 1. restoration: re-computed reference embeddings must equal the ones written at training
    recs = json.load(open(os.path.join(DATA, "metadata.json")))
    held = json.load(open(os.path.join(DATA, "metadata_heldout.json")))
    r16 = recs[N_TRAIN:N_TRAIN + 16]
    x1 = torch.stack([_EVAL(Image.open(os.path.join(DATA, r["M1_path"])).convert("RGB")) for r in r16]).to(a.device)
    x2 = torch.stack([_EVAL(Image.open(os.path.join(DATA, r["M2_path"])).convert("RGB")) for r in r16]).to(a.device)
    ref = torch.load(os.path.join(a.ckpt, f"ref_{a.which}.pt"))
    now = reference_embeddings(m, x1, x2)
    diag["restore_max_abs_diff"] = max(float((ref[k][i] - now[k][i]).abs().max()) for k in ref for i in (0, 1))
    assert diag["restore_max_abs_diff"] < 1e-4, f"checkpoint restoration mismatch {diag['restore_max_abs_diff']}"
    # V1 probe-loader scale (alpha omitted -> 1.0): how far its h is from the trained model's h
    if hasattr(getattr(m["enc_m1"], "classifier", None), "scale"):
        sc0 = m["enc_m1"].classifier.scale
        for e in ("enc_m1", "enc_m2"):
            m[e].classifier.scale = 1.0
        v1 = reference_embeddings(m, x1, x2)
        for e in ("enc_m1", "enc_m2"):
            m[e].classifier.scale = sc0
        diag["v1_loader_scale"] = {"trained_scale": sc0, "cos_h_v1_vs_trained": {
            k: [float(torch.nn.functional.cosine_similarity(v1[k][i], now[k][i]).mean()) for i in (0, 1)] for k in now}}
    print(json.dumps(diag), flush=True)

    tr_recs = recs[:N_TRAIN]
    if a.probe_train == "expanded":
        from lib.paths import PHASES as _PH
        xd = _PH["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200"
        tr_recs = tr_recs + [dict(r, M1_path=str(xd / r["M1_path"]), M2_path=str(xd / r["M2_path"]))
                             for r in json.load(open(xd / "metadata_train_extra.json"))]
    split = {"train": tr_recs, "val": recs[N_TRAIN:N_TRAIN + N_TEST],
             "test": recs[N_TRAIN + N_TEST:N_TRAIN + 2 * N_TEST], "heldout": held}
    lab = {s: {f: np.array([r[f] for r in rr]) for f in ("R", "U1", "U2")} for s, rr in split.items()}
    T = {s: (trunk_feats(m["enc_m1"], rr, "M1_path", a.device), trunk_feats(m["enc_m2"], rr, "M2_path", a.device))
         for s, rr in split.items()}

    if arm == "cond" and x10a:
        lams = dict(eval_lams()); lams[OFF] = None
    elif arm == "cond" and x9:
        lams = {lam_key(PREFS[n]): PREFS[n] for n in PRIORITY}; lams[OFF] = None
    elif arm == "cond":
        lams = dict(eval_lams()); lams[OFF] = None
    elif arm == "fixed":
        lams = {lam_key(cfg["train_lam"]): tuple(cfg["train_lam"])}
    else:
        lams = {"none": PREFS["C"]}       # plain encoder: lambda does not reach h
    reduced = a.which == "final"
    base0 = dict(tag=tag, arm=arm, seed=cfg["seed"], which=a.which, probe_train=a.probe_train, train_lam=cfg.get("train_lam"), protocol=a.protocol,
                 latent_dim=diag["latent_dim"], proj_dim=diag["proj_dim"], head_hidden=diag["head_hidden"])
    rows, H = [], {}

    # 2. encoder level
    for key, lam in lams.items():
        if reduced and arm == "cond" and key not in {lam_key(v) for v in PREFS.values()}:
            continue
        H[key] = enc_out(m, T, lam, a.device)
        F = {s: {"m1": h1.cpu().numpy(), "m2": h2.cpu().numpy()} for s, (h1, h2) in H[key].items()}
        for s in F:
            F[s]["cat"] = np.concatenate([F[s]["m1"], F[s]["m2"]], 1)
        if not reduced or a.which.startswith("ep"):
            np.savez_compressed(out / "feats" / f"{key}.npz", m1=F["heldout"]["m1"].astype(np.float16),
                                m2=F["heldout"]["m2"].astype(np.float16))
        # LoRA share of the pre-normalisation output on held-out images
        if lam is not None and hasattr(getattr(m["enc_m1"], "classifier", None), "A_r") and not getattr(m["enc_m1"], "multilayer", False):
            with torch.no_grad():
                (pa, pb), (pc, pd) = mix(lam)
                rat = []
                for e, f, w in (("enc_m1", T["heldout"][0], (pa, pb)), ("enc_m2", T["heldout"][1], (pc, pd))):
                    c = m[e].classifier
                    base_out = c.linear(f)
                    rat.append(float(((c.forward_mix(f, *w) - base_out).norm(dim=1) / base_out.norm(dim=1)).mean()))
            diag.setdefault("lora_output_ratio", {})[key] = rat
        run_probes(F, lab, PRIMARY if (reduced or x9) else TASKS, dict(base0, level="enc", readout=None, lam=key,
                   lam_vec=lam), schedule(a.protocol, "enc", reduced), rows)
        json.dump(rows, open(out / "probes.json", "w"))

    # 3x. Exp09 head level: fixed fused representation for every arm (and the final checkpoint)
    if x9:
        names = PRIORITY if arm in ("cond", "off") else [n for n, v in PREFS.items() if tuple(v) == tuple(cfg["train_lam"])][:1]
        head_lams = [(n, PREFS[n]) for n in names]
        if x10a and arm == "cond":
            head_lams = list(eval_lams().items())
        zt = [("z", "R"), ("z", "U1"), ("z", "U2")]
        for name, lam in head_lams:
            name = "C" if tuple(lam) == tuple(PREFS["C"]) else name
            hh = enc_out(m, T, lam, a.device) if arm != "off" else T
            with torch.no_grad():
                blocks = {s: fuse(m, h1, h2) for s, (h1, h2) in hh.items()}
            ros = ["none"] if (reduced or x10a) else ["none", "cat4"] + (["dim"] if arm in ("cond", "off") else [])
            if a.exp in ("exp20", "exp22", "exp24", "exp25", "exp26", "exp27", "exp29"):
                ros = ros + ["u1"] + (["r1", "u2"] if a.exp in ("exp25", "exp26", "exp27", "exp29") else [])   # exp25: every individual head                            # exp20: the u1 head alone (256-d), where the CLUB penalty acts
            for ro in ros:
                if ro != "dim" and arm == "off" and name != "C":
                    continue                                  # lambda-free on both sides: one pass suffices
                if ro == "cat4":
                    F = {s: {"z": torch.nn.functional.normalize(torch.cat(b[3], -1), dim=-1).cpu().numpy()} for s, b in blocks.items()}
                elif ro in ("u1", "r1", "u2"):
                    blk = {"u1": lambda b: b[1], "u2": lambda b: b[2], "r1": lambda b: b[3][0]}[ro]
                    F = {s: {"z": torch.nn.functional.normalize(blk(b), dim=-1).cpu().numpy()} for s, b in blocks.items()}
                else:
                    F = {s: {"z": readout(*b[:3], lam, ro).cpu().numpy()} for s, b in blocks.items()}
                run_probes(F, lab, zt, dict(base0, level="head", readout=ro, lam=lam_key(lam), lam_vec=lam),
                           schedule(a.protocol, "head", reduced), rows)
        json.dump(rows, open(out / "probes.json", "w"))

    # 3. head level, V1 read-outs (cond and off; best checkpoint)
    if arm in ("cond", "off") and not reduced and not x9:
        for name, lam in PREFS.items():
            hh = enc_out(m, T, lam, a.device) if arm == "cond" else T      # off: T is already h
            with torch.no_grad():
                blocks = {s: (torch.nn.functional.normalize((m["proj_r1"](h1) + m["proj_r2"](h2)) / 2, dim=-1),
                              m["proj_u1"](h1), m["proj_u2"](h2)) for s, (h1, h2) in hh.items()}
            for ro in ("dim", "none"):
                if ro == "none" and arm == "off" and name != "C":
                    continue                                  # lambda-free on both sides: one pass suffices
                F = {s: {"z": readout(*b, lam, ro).cpu().numpy()} for s, b in blocks.items()}
                run_probes(F, lab, [("z", "R"), ("z", "U1"), ("z", "U2")],
                           dict(base0, level="head", readout=ro, lam=lam_key(lam), lam_vec=lam), schedule(a.protocol, "head", reduced), rows)
        json.dump(rows, open(out / "probes.json", "w"))

    # 4. cross-preference probe transfer (cond, best): fit at lambda_a, test at lambda_b
    if arm == "cond" and not reduced:
        keys = [lam_key(PREFS[n]) for n in (PRIORITY if x9 else PREFS)] + [OFF]
        tr = []
        for rep, f in PRIMARY:
            i = 0 if rep == "m1" else 1
            for ka in keys:
                sc, clf = fit_full(H[ka]["train"][i].cpu().numpy(), lab["train"][f], H[ka]["val"][i].cpu().numpy(), lab["val"][f])
                for kb in keys:
                    acc = float((clf.predict(sc.transform(H[kb]["heldout"][i].cpu().numpy())) == lab["heldout"][f]).mean())
                    tr.append(dict(rep=rep, factor=f, fit=ka, eval=kb, heldout=acc))
        json.dump(tr, open(out / "transfer.json", "w"))
    diag["minutes"] = (time.time() - t0) / 60
    json.dump(diag, open(out / "diag.json", "w"), indent=2)
    print("->", out, f"{diag['minutes']:.1f} min")


if __name__ == "__main__":
    main()

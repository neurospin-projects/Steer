"""Exp07 Phase 1 audit of the paired benchmark (no model training).

    duplicates   exact M1, M2 and (M1, M2) pair duplicates within and across train / val /
                 test / held-out; M1 near-duplicates = centroid-aligned silhouette IoU with the
                 nearest TRAIN image (exp06 audit, IoU >= 0.97); M2 near-duplicates = cosine of
                 the mean-centred in-mask texture with the nearest TRAIN image of the same R
                 (>= 0.95 = same texture realization up to noise)
    labels       counts of R, U1, U2, every pair and every triple per split; MI (bits) and
                 chi2 for every pair; I(U2; R,U1) and I(U1; R,U2) on train (the 1500-grid
                 + 900 design makes these small but non-zero: reported, with a shuffle null)
    ordering     MI of each label with id decile, per split (sample-order leakage)
    parameters   recorded rendering parameters of one modality -> the other modality's
                 unique label (and the shared label), multinomial logistic regression,
                 5-fold CV, against chance and a label-permutation null
                 M1 params: nuisance (scale, rotation, shift, shrink) only -- the deformation
                 parameters define U1 by construction; M2 params: bar length, width, count

    python steer_v2/exp07_final_benchmark/audit_pairs.py --data <ds>
"""
import argparse
import collections
import json
import os
import sys

import numpy as np
from PIL import Image
from scipy.stats import chi2_contingency
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mutual_info_score

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path.insert(0, os.path.join(ROOT, "steer_v2"))
sys.path.insert(0, os.path.join(ROOT, "steer_v2", "exp06_m1_deformation"))
from audit import load_masks, nn_iou          # noqa: E402  (exp06)
from lib.paths import out_dir                  # noqa: E402

MASKS = np.load(os.path.join(ROOT, "steer_v2/exp03_texture_redesign/shape_masks_tri15.npz"))["masks"]


def bits(x, y):
    return float(mutual_info_score(x, y) / np.log(2))


def m2_vectors(data, recs):
    out = []
    for r in recs:
        g = np.array(Image.open(os.path.join(data, r["M2_path"])).convert("L").resize((64, 64), Image.BILINEAR), float)
        v = g[MASKS[r["R"]]]
        v = v - v.mean()
        out.append(v / (np.linalg.norm(v) + 1e-9))
    return out


def m2_nn(Q, Qr, B, Br):
    best = np.zeros(len(Q))
    for R in range(15):
        qi = [i for i, r in enumerate(Qr) if r == R]
        bi = [i for i, r in enumerate(Br) if r == R]
        if qi and bi:
            S = np.stack([Q[i] for i in qi]) @ np.stack([B[i] for i in bi]).T
            best[qi] = S.max(1)
    return best


def cv_acc(X, y, seed=0):
    clf = make_pipeline(StandardScaler(), LogisticRegression(max_iter=2000))
    return float(cross_val_score(clf, X, y, cv=5).mean())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    a = ap.parse_args()
    recs = json.load(open(os.path.join(a.data, "metadata.json")))
    held = json.load(open(os.path.join(a.data, "metadata_heldout.json")))
    split = {"train": recs[:2400], "val": recs[2400:2600], "test": recs[2600:2800], "heldout": held}
    P = {p["id"]: p for p in map(json.loads, open(os.path.join(a.data, "render_params.jsonl")))}
    rep = {"n_records": {k: len(v) for k, v in split.items()}}
    # ---- exact duplicates
    sha = {k: [(P[r["id"]]["sha_M1"], P[r["id"]]["sha_M2"]) for r in v] for k, v in split.items()}
    allp = sum(sha.values(), [])
    rep["distinct"] = {"M1": len({s[0] for s in allp}), "M2": len({s[1] for s in allp}), "pairs": len(set(allp)), "of": len(allp)}
    tr1, tr2 = {s[0] for s in sha["train"]}, {s[1] for s in sha["train"]}
    rep["exact_in_train"] = {k: {"M1": sum(s[0] in tr1 for s in v), "M2": sum(s[1] in tr2 for s in v)}
                             for k, v in sha.items() if k != "train"}
    # ---- near duplicates
    M = {k: load_masks(a.data, v)[0] for k, v in split.items()}
    V = {k: m2_vectors(a.data, v) for k, v in split.items()}
    rep["near_dup"] = {}
    for k in ("val", "test", "heldout"):
        iou, _ = nn_iou(M[k], M["train"], "cuda")
        cos = m2_nn(V[k], [r["R"] for r in split[k]], V["train"], [r["R"] for r in split["train"]])
        rep["near_dup"][k] = {"M1_nn_iou_p50": float(np.median(iou)), "M1_nn_iou_max": float(iou.max()),
                              "M1_rate_iou>=0.97": float((iou >= 0.97).mean()),
                              "M2_nn_cos_p50": float(np.median(cos)), "M2_nn_cos_max": float(cos.max()),
                              "M2_rate_cos>=0.95": float((cos >= 0.95).mean())}
    # ---- labels
    rep["labels"] = {}
    for k, v in split.items():
        L = {f: np.array([r[f] for r in v]) for f in ("R", "U1", "U2")}
        trip = collections.Counter(zip(L["R"], L["U1"], L["U2"]))
        d = {"R": sorted(set(collections.Counter(L["R"]).values())), "U1": sorted(set(collections.Counter(L["U1"]).values())),
             "U2": sorted(set(collections.Counter(L["U2"]).values())),
             "triples_covered": len(trip), "triple_count_hist": dict(collections.Counter(trip.values()))}
        for x, y in (("R", "U1"), ("R", "U2"), ("U1", "U2")):
            ct = np.zeros((L[x].max() + 1, L[y].max() + 1)); np.add.at(ct, (L[x], L[y]), 1)
            d[f"pair_{x}{y}_counts"] = [int(ct.min()), int(ct.max())]
            d[f"MI_bits_{x}_{y}"] = bits(L[x], L[y])
            d[f"chi2_p_{x}_{y}"] = float(chi2_contingency(ct)[1])
        if k == "train":
            ru1 = L["R"] * 10 + L["U1"]; ru2 = L["R"] * 10 + L["U2"]
            rng = np.random.default_rng(0)
            null = [bits(rng.permutation(L["U2"]), ru1) for _ in range(20)]
            d["I(U2;R,U1)_bits"] = bits(L["U2"], ru1)
            d["I(U1;R,U2)_bits"] = bits(L["U1"], ru2)
            d["I(U2;R,U1)_shuffle_null_mean"] = float(np.mean(null))
            d["max_P(U2|R,U1)"] = 2 / 16
        ids = np.array([r["id"] for r in v]); dec = np.argsort(np.argsort(ids)) * 10 // len(ids)
        d["MI_bits_with_id_decile"] = {f: bits(L[f], dec) for f in L}
        rep["labels"][k] = d
    # ---- rendering parameters -> labels of the other modality
    tr = split["train"] + split["val"] + split["test"]
    m1k = ["nu_s", "nu_rot", "nu_tx", "nu_ty", "shrink"]
    m2k = sorted(P[tr[0]["id"]]["m2"])
    X1 = np.array([[P[r["id"]]["m1"][k] for k in m1k] for r in tr])
    X2 = np.array([[P[r["id"]]["m2"][k] for k in m2k] for r in tr])
    rng = np.random.default_rng(0)
    rep["params"] = {"M1_nuisance_keys": m1k, "M2_keys": m2k}
    for name, X, f in (("M1_nuisance->U2", X1, "U2"), ("M1_nuisance->U1", X1, "U1"), ("M1_nuisance->R", X1, "R"),
                       ("M2_params->U1", X2, "U1"), ("M2_params->U2", X2, "U2"), ("M2_params->R", X2, "R")):
        y = np.array([r[f] for r in tr])
        rep["params"][name] = {"cv_acc": cv_acc(X, y), "perm_null": cv_acc(X, rng.permutation(y)),
                               "chance": 1 / len(np.unique(y))}
    out = out_dir("exp07", "audit")
    json.dump(rep, open(out / "audit.json", "w"), indent=2)
    print(json.dumps(rep, indent=1))
    print("->", out)


if __name__ == "__main__":
    main()

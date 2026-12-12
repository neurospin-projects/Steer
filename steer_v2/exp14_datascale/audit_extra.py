"""Exp14 audit of the 7,200 extra training pairs (and leakage checks of the sealed final evaluation set; no probing).

  exact duplicates   SHA-1 of every M1 / M2 image and (M1, M2) pair across original train / val / test / held-out,
                     extra train and sealed eval
  near duplicates    M1: centroid-aligned silhouette IoU with the nearest image (exp06 audit; >= 0.97 flagged);
                     M2: cosine of the mean-centred in-mask texture with the nearest same-R image (>= 0.95 flagged)
                     pairs checked: extra -> original val / test / held-out (leakage into evaluation),
                     extra -> original train (redundancy), sealed -> original train + extra (final-eval leakage);
                     reference: original val / test / held-out -> original train (the Exp07 audit values)
  labels             per-split label counts, pair counts, MI between labels (bits) for extra, expanded (9600) and sealed
Writes icml_outputs/exp14_datascale/<date>_audit/{audit.json, EXP14_audit_extra_training_pairs.md}.
"""
import collections
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(ROOT, "steer_v2"), os.path.join(ROOT, "steer_v2", "exp06_m1_deformation"),
                os.path.join(ROOT, "steer_v2", "exp07_final_benchmark")]
from audit import load_masks, nn_iou                     # noqa: E402  (exp06)
from audit_pairs import m2_vectors, m2_nn, bits          # noqa: E402  (exp07)
from lib.paths import PHASES, out_dir                    # noqa: E402

D0 = str(PHASES["exp07"] / "dataset" / "trifeature_v2_A_C")
DX = str(PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200")
DS = str(PHASES["exp14"] / "sealed_final_eval" / "trifeature_v2_A_C_final_eval3000")


def main():
    out = out_dir("exp14", "audit")
    recs = json.load(open(os.path.join(D0, "metadata.json"))); held = json.load(open(os.path.join(D0, "metadata_heldout.json")))
    S = {"train": (D0, recs[:2400]), "val": (D0, recs[2400:2600]), "test": (D0, recs[2600:2800]), "heldout": (D0, held),
         "extra": (DX, json.load(open(os.path.join(DX, "metadata_train_extra.json")))),
         "sealed": (DS, json.load(open(os.path.join(DS, "metadata_final_eval.json"))))}
    sha = {}
    for d in (D0, DX, DS):
        for p in map(json.loads, open(os.path.join(d, "render_params.jsonl"))):
            sha[p["id"]] = (p["sha_M1"], p["sha_M2"])
    rep = {"n": {k: len(v[1]) for k, v in S.items()}}
    allp = [sha[r["id"]] for _, rr in S.values() for r in rr]
    rep["exact"] = {"images": len(allp), "distinct_M1": len({x[0] for x in allp}), "distinct_M2": len({x[1] for x in allp}),
                    "distinct_pairs": len(set(allp))}
    M, V = {}, {}
    for k, (d, rr) in S.items():
        M[k] = load_masks(d, rr)[0]; V[k] = m2_vectors(d, rr)
    Rl = {k: [r["R"] for r in rr] for k, (_, rr) in S.items()}
    rep["near"] = {}
    for q, refs in (("val", ["train"]), ("test", ["train"]), ("heldout", ["train"]), ("val", ["extra"]), ("test", ["extra"]),
                    ("heldout", ["extra"]), ("extra", ["train"]), ("sealed", ["train", "extra"])):
        Bm = np.concatenate([M[r] for r in refs]); Bv = sum((V[r] for r in refs), []); Br = sum((Rl[r] for r in refs), [])
        iou, _ = nn_iou(M[q], Bm, "cuda")
        cos = m2_nn(V[q], Rl[q], Bv, Br)
        rep["near"][f"{q} -> {'+'.join(refs)}"] = dict(M1_iou_p50=float(np.median(iou)), M1_iou_max=float(iou.max()),
                                                       M1_rate_ge_097=float((iou >= 0.97).mean()), M2_cos_p50=float(np.median(cos)),
                                                       M2_cos_max=float(cos.max()), M2_rate_ge_095=float((cos >= 0.95).mean()))
    rep["labels"] = {}
    for k, rr in (("extra", S["extra"][1]), ("expanded_train_9600", S["train"][1] + S["extra"][1]), ("sealed", S["sealed"][1])):
        L = {f: np.array([r[f] for r in rr]) for f in ("R", "U1", "U2")}
        d_ = {f"{f}_counts": sorted(set(collections.Counter(L[f]).values())) for f in L}
        for x, y in (("R", "U1"), ("R", "U2"), ("U1", "U2")):
            ct = collections.Counter(zip(L[x], L[y])); d_[f"pair_{x}{y}_counts"] = [min(ct.values()), max(ct.values())]
            d_[f"MI_bits_{x}_{y}"] = bits(L[x], L[y])
        d_["triples_covered"] = len(set(zip(L["R"], L["U1"], L["U2"])))
        rep["labels"][k] = d_
    json.dump(rep, open(out / "audit.json", "w"), indent=2)
    Lm = ["# EXP14 audit — extra training pairs and sealed final evaluation set", "",
          f"Records: {rep['n']}", "",
          f"Exact duplicates: {rep['exact']['images']} images; distinct M1 {rep['exact']['distinct_M1']}, M2 {rep['exact']['distinct_M2']}, pairs {rep['exact']['distinct_pairs']}.", "",
          "## Near duplicates (nearest image in the reference set)", "",
          "| query → reference | M1 IoU median | M1 IoU max | share IoU ≥ 0.97 | M2 cos median | M2 cos max | share cos ≥ 0.95 |", "|---|---|---|---|---|---|---|"]
    for k, v in rep["near"].items():
        Lm.append(f"| {k} | {v['M1_iou_p50']:.3f} | {v['M1_iou_max']:.3f} | {v['M1_rate_ge_097']:.4f} | {v['M2_cos_p50']:.3f} | {v['M2_cos_max']:.3f} | {v['M2_rate_ge_095']:.4f} |")
    Lm += ["", "## Labels", ""]
    for k, v in rep["labels"].items():
        Lm.append(f"- {k}: " + ", ".join(f"{a}={b}" for a, b in v.items()))
    open(out / "EXP14_audit_extra_training_pairs.md", "w").write("\n".join(Lm) + "\n")
    print("\n".join(Lm)); print("->", out)


if __name__ == "__main__":
    main()

"""Build minimal trifeature subsets for the H2 correlation sweep.

The benchmark reads records[:2400] for train and [2400:2800] for val+test, and
only ever opens M1_path and M2_path -- M3_color is never loaded. So 2800 records
x 2 modalities is the complete working set; shipping the other 47,200 records
and the whole M3 tree would be ~145 MB of dead weight.
"""
import json, os, shutil, collections

N_KEEP = 2800   # N_TRAIN 2400 + 2 * N_TEST 200
SRC = {"tri_corr00_sub": "CoMM/data/trifeatures_corr00",
       "tri_corr50_sub": "trifeature_lupi_corr50"}

for name, src in SRC.items():
    dst = os.path.join("CoMM/data", name)
    recs = json.load(open(os.path.join(src, "metadata.json")))[:N_KEEP]
    out, nbytes = [], 0
    for r in recs:
        new = dict(r)
        for k in ("M1_path", "M2_path"):
            p = r[k]
            if not os.path.exists(p):
                p = os.path.join(src, os.path.basename(os.path.dirname(r[k])),
                                 os.path.basename(r[k]))
            sub = os.path.basename(os.path.dirname(p))
            os.makedirs(os.path.join(dst, sub), exist_ok=True)
            tgt = os.path.join(dst, sub, os.path.basename(p))
            if not os.path.exists(tgt):
                shutil.copy2(p, tgt)
            nbytes += os.path.getsize(tgt)
            # store RELATIVE so datasets._remap resolves it against --data_dir
            new[k] = os.path.join(sub, os.path.basename(p))
        new.pop("M3_path", None)          # never loaded by the bimodal benchmark
        out.append(new)
    json.dump(out, open(os.path.join(dst, "metadata.json"), "w"))
    card = {k: len({r[k] for r in out}) for k in ("R", "U1", "U2")}
    corr = out[0].get("corr_U2_with_R")
    print(f"{name:16s} n={len(out)}  |R|={card['R']} |U1|={card['U1']} |U2|={card['U2']}"
          f"  corr_U2_with_R={corr}  imgs={nbytes/1e6:.1f} MB")

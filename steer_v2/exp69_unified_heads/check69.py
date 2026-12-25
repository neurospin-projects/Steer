"""Exp69 checks: four heads recomputed at 100 % against the stored scores of Exp58/64; coverage of every source."""
import glob, json, os      # noqa: E401
import numpy as np
import lib69 as K
m = 0; n = 0
for p in sorted(glob.glob(os.path.join(K.X, "exp69", "real", "*", "*.npz"))):
    fam, ds = os.path.basename(os.path.dirname(p)).split("_", 1); src = f"{fam}:{ds.replace('_multitask', '')}"; name, s = os.path.basename(p)[:-4].split("@"); q = np.load(p, allow_pickle=True); r = json.loads(str(q["rows"])); d, T = K._real(src, name, int(s))
    for i, z in enumerate(r):
        if z["rep"] == "check_heads":
            for t, k in enumerate(T):
                v = d["heads", K.pref(z["pref"]), 1., 0, k]["at"]; m = max(m, abs(float(np.load(v[0])["test_bal"][v[1], t, v[3]]) - float(q["test_bal"][i, t, v[3]])) if n % 97 == 0 else 0); n += 1
print(f"{n} cells, about 1 in 97 compared; largest difference {m:.2e}")
for s in K.SRC:
    print(s, {b: [f"{a}/{r}" for a in ("P", "A1", "54E") for r in ("heads", "enc", "shared", "unique", "r1", "u1") if (q := K.L(s, a, r, b)) is None or len(q[0]) < 3] for b in ("few", "25 %", "all")})

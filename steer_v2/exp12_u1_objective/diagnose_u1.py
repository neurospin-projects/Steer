"""Exp12 diagnostic (no training, no new loss): why does the U1 SSL objective not specialise deformation?

Ground-truth labels and rendering parameters are used for DIAGNOSIS ONLY. Models: the existing Exp08 checkpoints
(512/256, best) -- fixed R / U1 / U2 / C / RU1 / RU2 / U1U2, preference-off, conditional (evaluated at the centroid)
-- and randomly initialised AlexNets (same seeds). Only the M1 encoder output h is analysed (the fixed-dimension
representation the U1 probes use); conditional / fixed encoders are evaluated at their own preference.

Per model (held-out 3000 = test of every probe; train 2400 = fit; validation 200 = probe C):
  probe_clean      U1 and R linear probes (probe_encoders.probe: StandardScaler + logistic, C on validation)
  probe_aug        the same clean-fitted probe applied to ONE augmented view of each held-out image (datasets._AUG),
                   and a probe fitted and tested on augmented views (how much U1 survives the SSL augmentation)
  instance         SSL-side quantities on held-out images, two independent augmented views: NT-Xent (t = 0.1) on h
                   in batches of 256, top-1 positive retrieval accuracy, and the U1-class purity of each view's nearest
                   non-self neighbour (is the positive pair closer than same-U1 images? do same-U1 images cluster?)
  nuisance         ridge-regression R^2 (fit on train, test on held-out) of the M1 rendering parameters: nuisance
                   rotation / area scale / x / y shift, deformation position on the contour c (sin, cos), deformation
                   amplitude a and handedness; a high R^2 for nuisance = the instance objective is solved by nuisance
  structure        mean cosine between held-out images sharing U1 only, R only, neither (U1 / R clustering margins)
Augmentation geometry (model-free): for 600 training records the deformed and undeformed polygons are re-rendered
(exp06 render.make, the exact Exp07 seeds), the deformation mask = XOR of the two rasters; RandomResizedCrop boxes
(scale 0.5-1, the _AUG parameters) are sampled on the 128 x 128 image and the visible share of the deformation mask
and of the shape is measured per U1 class, per view and per positive pair.
Writes icml_outputs/exp12_u1_objective_diagnosis/<date>_diagnosis/{diagnosis.json, EXP12_*.md}.

    python3 steer_v2/exp12_u1_objective/diagnose_u1.py --ckpts icml_outputs/jeanzay/checkpoints --probes <exp08 20261126_probes_v2>
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference"), os.path.join(HERE, "..", "exp07_final_benchmark"),
                os.path.join(ROOT, "steer_v2", "exp06_m1_deformation")]
from common import DATA, PREFS, load, trunk, head, mix                   # noqa: E402
from probe_encoders import probe                                          # noqa: E402
from pareto_ssl.datasets import _AUG, _EVAL, N_TRAIN, N_TEST              # noqa: E402
from pareto_ssl.networks import AlexNetEncoder                            # noqa: E402
from pareto_ssl.losses import nt_xent                                     # noqa: E402
from lib.paths import out_dir                                             # noqa: E402

ARMS = ["fixed_R", "fixed_U1", "fixed_U2", "fixed_C", "fixed_RU1", "fixed_RU2", "fixed_U1U2", "off", "cond"]


_CACHE = {}


def pil(path):
    if path not in _CACHE:
        _CACHE[path] = Image.open(path).convert("RGB")
    return _CACHE[path]


class M1Imgs(Dataset):
    def __init__(self, recs, tf, seed=None):
        self.im, self.tf, self.seed = [pil(os.path.join(DATA, r["M1_path"])) for r in recs], tf, seed

    def __len__(self):
        return len(self.im)

    def __getitem__(self, i):
        if self.seed is not None:
            torch.manual_seed(self.seed * 100003 + i)                    # one fixed augmentation draw per image
        return self.tf(self.im[i])


@torch.no_grad()
def encode(m, lam, recs, tf, device, seed=None):
    out = []
    for x in DataLoader(M1Imgs(recs, tf, seed), batch_size=250, num_workers=8):
        x = x.to(device)
        e = m["enc_m1"]
        if lam is None:
            out.append(e(x).cpu())
        else:
            (a, b), _ = mix(lam)
            out.append(head(e, trunk(e, x), a, b).cpu())
    return torch.cat(out).numpy()


def ridge_r2(Xtr, ytr, Xte, yte, alphas=(0.1, 1, 10, 100)):
    from sklearn.linear_model import RidgeCV
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Xtr)
    r = RidgeCV(alphas=alphas).fit(sc.transform(Xtr), ytr)
    p = r.predict(sc.transform(Xte))
    return float(1 - ((p - yte) ** 2).sum() / ((yte - yte.mean()) ** 2).sum())


def instance_stats(h1, h2, u1, bs=256):
    t1, t2 = torch.tensor(h1), torch.tensor(h2)
    t1 = torch.nn.functional.normalize(t1, dim=-1); t2 = torch.nn.functional.normalize(t2, dim=-1)
    loss, top1, pur, n = 0.0, 0.0, 0.0, 0
    for i in range(0, len(t1) - bs + 1, bs):
        a, b, lab = t1[i:i + bs], t2[i:i + bs], u1[i:i + bs]
        loss += float(nt_xent(a, b)); n += 1
        z = torch.cat([a, b]); s = z @ z.T; s.fill_diagonal_(-9)
        nn = s.argmax(1).numpy()
        pos = np.r_[np.arange(bs, 2 * bs), np.arange(bs)]
        top1 += float((nn == pos).mean())
        s2 = s.clone(); s2[np.arange(2 * bs), pos] = -9                 # nearest neighbour that is NOT the positive
        nn2 = s2.argmax(1).numpy() % bs
        pur += float((lab[nn2] == np.r_[lab, lab]).mean())
    return dict(ntxent=loss / n, top1=top1 / n, nn_U1_purity=pur / n)


def structure(h, R, U1, n=1500, seed=0):
    rng = np.random.default_rng(seed)
    i = rng.choice(len(h), n, replace=False)
    z = h[i] / np.linalg.norm(h[i], axis=1, keepdims=True)
    S = z @ z.T
    r, u = R[i], U1[i]
    iu = np.triu_indices(n, 1)
    sr, su = (r[:, None] == r[None])[iu], (u[:, None] == u[None])[iu]
    s = S[iu]
    m = lambda mask: float(s[mask].mean())                              # noqa: E731
    base = m(~sr & ~su)
    return dict(cos_sameU1_diffR=m(su & ~sr), cos_sameR_diffU1=m(sr & ~su), cos_neither=base,
                U1_margin=m(su & ~sr) - base, R_margin=m(sr & ~su) - base)


def aug_geometry(recs, n=600, seed=0):
    import render as RD
    from torchvision.transforms import RandomResizedCrop
    g = torch.Generator().manual_seed(seed)
    rows = []
    for r in recs[:n]:
        Q, Bp, _ = RD.make("A", r["R"], r["U1"], 100000 + r["id"], 2028)
        im_d, im_b = RD.raster(Q) < 128, RD.raster(Bp) < 128
        mask = im_d ^ im_b
        if mask.sum() == 0:
            continue
        vis, shp = [], []
        for _ in range(2):
            torch.manual_seed(int(torch.randint(0, 2 ** 31, (1,), generator=g)))
            i, j, hh, ww = RandomResizedCrop.get_params(Image.fromarray(np.zeros((128, 128), np.uint8)), (0.5, 1.0), (3 / 4, 4 / 3))
            box = np.zeros_like(mask); box[i:i + hh, j:j + ww] = True
            vis.append(float((mask & box).sum() / mask.sum())); shp.append(float((im_d & box).sum() / im_d.sum()))
        rows.append(dict(U1=r["U1"], def_share_of_shape=float(mask.sum() / im_d.sum()), vis=vis, shape_vis=shp))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", required=True)
    ap.add_argument("--probes", default=None, help="Exp08 v2 probe dir (U1 label-budget curves, reported alongside)")
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 43, 44])
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--date", default=None)
    ap.add_argument("--arms", nargs="+", default=["random"] + ARMS, help="subset to run (results merge into diagnosis.json)")
    ap.add_argument("--geometry", action="store_true", help="also run the model-free augmentation geometry")
    ap.add_argument("--extra", nargs="*", default=[], help="LABEL=CKPT_PREFIX: extra checkpoints <prefix>_s<seed> (e.g. Exp13)")
    ap.add_argument("--exp", default="exp12", help="output phase (exp12 | exp13 | exp17)")
    ap.add_argument("--random-arch", nargs="+", default=["alexnet"], choices=["alexnet", "resnet18"],
                    help="architectures of the random-init reference (exp17 adds resnet18)")
    a = ap.parse_args()
    out = out_dir(a.exp, "diagnosis", date=a.date)
    recs = json.load(open(os.path.join(DATA, "metadata.json")))
    held = json.load(open(os.path.join(DATA, "metadata_heldout.json")))
    P = {p["id"]: p for p in map(json.loads, open(os.path.join(DATA, "render_params.jsonl")))}
    S = {"train": recs[:N_TRAIN], "val": recs[N_TRAIN:N_TRAIN + N_TEST], "heldout": held}
    lab = {s: {f: np.array([r[f] for r in rr]) for f in ("R", "U1")} for s, rr in S.items()}

    def params(rr):
        out_ = {}
        for k in ("nu_rot", "nu_s", "nu_tx", "nu_ty", "a", "hand"):
            out_[k] = np.array([P[r["id"]]["m1"].get(k, np.nan) for r in rr], float)
        c = np.array([P[r["id"]]["m1"].get("c", np.nan) for r in rr], float)
        out_["c_sin"], out_["c_cos"] = np.sin(2 * np.pi * c), np.cos(2 * np.pi * c)
        return out_
    par = {s: params(rr) for s, rr in S.items()}
    for rr in S.values():                                   # decode every M1 image once; loader workers share it
        for r in rr:
            pil(os.path.join(DATA, r["M1_path"]))
    fp = out / "diagnosis.json"
    res = json.load(open(fp)) if fp.exists() else {"models": {}}
    jobs = [((f"random_s{s}" if ra == "alexnet" else f"random_{ra}_s{s}"), ra, s) for ra in a.random_arch for s in a.seeds] \
        if "random" in a.arms else []
    for arm in [x for x in ARMS if x in a.arms]:
        for s in a.seeds:
            ck = os.path.join(a.ckpts, f"exp08_{arm}_s{s}")
            if os.path.exists(os.path.join(ck, "config.json")):
                jobs.append((f"{arm}_s{s}", ck, s))
    for spec in a.extra:
        label, prefix = spec.split("=", 1)
        for s in a.seeds:
            ck = os.path.join(a.ckpts, f"{prefix}_s{s}")
            if os.path.exists(os.path.join(ck, "config.json")):
                jobs.append((f"{label}_s{s}", ck, s))
    for name, ck, s in jobs:
        if ck in ("alexnet", "resnet18"):
            torch.manual_seed(s)
            from common import ResNet18Encoder
            m = {"enc_m1": (AlexNetEncoder(512) if ck == "alexnet" else ResNet18Encoder(512)).to(a.device).eval()}
            lam = None
        else:
            m, cfg = load(ck, "best", a.device)
            lam = tuple(cfg["train_lam"]) if cfg["arm"] == "fixed" else (PREFS["C"] if cfg["arm"] == "cond" else None)
            for v in m.values():
                v.eval()
        F = {sp: encode(m, lam, rr, _EVAL, a.device) for sp, rr in S.items()}
        Fa = {sp: encode(m, lam, rr, _AUG, a.device, seed=1) for sp, rr in (("train", S["train"]), ("heldout", S["heldout"]))}
        Fa2 = encode(m, lam, S["heldout"], _AUG, a.device, seed=2)
        r = {}
        for f in ("U1", "R"):
            tests = {"heldout": (F["heldout"], lab["heldout"][f]), "heldout_aug": (Fa["heldout"], lab["heldout"][f])}
            r[f"probe_{f}"] = probe(F["train"], lab["train"][f], F["val"], lab["val"][f], tests, k=0, n_cls=15 if f == "R" else 10)
            r[f"probe_{f}_augfit"] = probe(Fa["train"], lab["train"][f], F["val"], lab["val"][f],
                                         {"heldout_aug": (Fa2, lab["heldout"][f])}, k=0, n_cls=15 if f == "R" else 10)
            r[f"probe_{f}_augfit"].pop("confusion", None)
            if f == "R":
                r["probe_R"].pop("confusion", None)
        r["instance"] = instance_stats(Fa["heldout"], Fa2, lab["heldout"]["U1"])
        r["nuisance_r2"] = {}
        for k in par["train"]:
            ok_tr, ok_te = ~np.isnan(par["train"][k]), ~np.isnan(par["heldout"][k])
            if ok_tr.sum() > 100:
                r["nuisance_r2"][k] = ridge_r2(F["train"][ok_tr], par["train"][k][ok_tr], F["heldout"][ok_te], par["heldout"][k][ok_te])
        r["structure"] = structure(F["heldout"], lab["heldout"]["R"], lab["heldout"]["U1"])
        res["models"][name] = r
        print(name, f"U1 {r['probe_U1']['heldout']*100:.1f} (aug {r['probe_U1']['heldout_aug']*100:.1f}, augfit {r['probe_U1_augfit']['heldout_aug']*100:.1f})",
              f"R {r['probe_R']['heldout']*100:.1f}", f"top1 {r['instance']['top1']:.3f} ntx {r['instance']['ntxent']:.3f} purity {r['instance']['nn_U1_purity']:.3f}",
              " ".join(f"{k} {v:.2f}" for k, v in r["nuisance_r2"].items()), flush=True)
        json.dump(res, open(out / "diagnosis.json", "w"), indent=1)
    if a.geometry:
        res["aug_geometry"] = aug_geometry(S["train"])
    json.dump(res, open(out / "diagnosis.json", "w"), indent=1)
    print("->", out)


if __name__ == "__main__":
    main()

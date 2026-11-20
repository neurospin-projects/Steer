#!/usr/bin/env python
"""Vision & Touch: does this dataset actually contain an R / U_V / U_F structure?

GATE, not an experiment. Before PRISM touches this dataset we need to know whether a
shared axis and two modality-unique axes exist in it at all. For each candidate target
T we fit a linear probe on vision features only, on touch features only, and on both:

    V(T)   vision-only        F(T)   touch-only        VF(T)  both

and read off the structure:

    T_R    : V and F both strong          -> redundant / shared
    T_U_V  : V >> F                       -> unique to vision
    T_U_F  : F >> V                       -> unique to touch

If contact_next comes back V >> F rather than both-strong, the R/U1/U2 mapping does not
exist here and we stop -- the same lesson AV-MNIST taught us, where the consensus
collapsing to a vertex showed the label was pure shared content and the preference
simplex had nothing to trade off.

TRIVIAL-READOUT GUARD. A target that is a deterministic function of one modality's own
input makes that modality's probe ~perfect for reasons unrelated to information
structure (predicting force from force). Every target here is therefore NEXT-step, and
the report flags any probe above --trivial_thresh so a degenerate target cannot be
mistaken for a genuine unique axis.

Splits are by TRAJECTORY, never by timestep or by FILE: adjacent
frames are near-duplicates and a random split would leak across them. NOTE one .h5 is
NOT one trajectory: the release stores 151 trajectories as ~20 chunk files of 50 steps
each (3001 files), so splitting by file would put chunks of the SAME trajectory on both
sides. Trajectory identity is the filename minus the trailing _<chunk>_<len>.h5.
MultiBench ships train/val only, so the test split is constructed here and reported.

Usage
  python pareto_ssl/multibench/vt_diagnostic.py --data_dir data/robotics \
      --n_per_traj 100 --out vt_diagnostic.json
"""
import argparse
import glob
import json
import os
import re

import h5py
import numpy as np
import torch
import torch.nn as nn
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import balanced_accuracy_score, r2_score, roc_auc_score
from sklearn.preprocessing import StandardScaler
from tqdm import tqdm

# Frozen ImageNet ResNet18 as the vision encoder. Deliberately NOT trained here: a weak
# vision encoder would show up as "V << F" and fake a touch-unique axis, so the gate
# needs a vision representation known to be reasonable a priori.
_LR_CS = (0.01, 0.1, 1.0, 10.0)


def _vision_encoder(device):
    import torchvision.models as M
    m = M.resnet18(weights=M.ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Identity()                       # -> 512-d
    return m.eval().to(device)


def _traj_id(path):
    """'..._journal_3_11_1000.h5' -> '..._journal_3'. Strips chunk index and length."""
    return re.sub(r"_\d+_\d+\.h5$", "", os.path.basename(path))


def _persistence(y, binary):
    """Can target[t+1] be predicted from target[t] alone, with no modality at all?

    If contact is slowly varying then force at time t reveals contact at time t, and a
    'touch-unique axis' is really just temporal persistence wearing a disguise. Same for
    ee_forces_continuous, whose (50, 6) history window at t+1 overlaps t's almost
    entirely. A target that scores highly here is uninformative no matter which modality
    wins, so this is reported BEFORE any probe.
    """
    a, b = y[:-1], y[1:]
    if binary:
        return dict(persistence_acc=100 * float((a == b).mean()),
                    base_rate=100 * float(np.mean(y)))
    if a.std() < 1e-12 or b.std() < 1e-12:
        return dict(lag1_autocorr=float("nan"))
    return dict(lag1_autocorr=float(np.corrcoef(a, b)[0, 1]))


def _targets(f, i):
    """Candidate targets at step i, all NEXT-step (see trivial-readout guard)."""
    out = {}
    out["contact_next"] = float(np.asarray(f["contact"][i + 1]).sum() > 0)
    out["ee_yaw_next"] = float(np.asarray(f["proprio"][i + 1])[3])
    out["force_next_mag"] = float(np.linalg.norm(np.asarray(f["ee_forces_continuous"][i + 1])))
    if "optical_flow" in f:
        out["flow_next_mag"] = float(np.abs(np.asarray(f["optical_flow"][i + 1])).mean())
    return out


def _pixel_feats(imgs, size=16):
    """Raw down-sampled greyscale pixels -- a CONTROL for the frozen CNN.

    If the ResNet probe reads chance while the pixel probe does not, the vision
    encoder is the problem, not the dataset: ImageNet features need not linearly
    encode whatever factor drives the target. Without this control a bad encoder is
    indistinguishable from a genuinely absent vision-unique axis, which is the one
    way this gate can silently give the wrong answer.
    """
    x = torch.from_numpy(np.stack(imgs)).float().permute(0, 3, 1, 2)
    if x.max() > 1.5:
        x = x / 255.0
    x = x.mean(1, keepdim=True)
    x = nn.functional.adaptive_avg_pool2d(x, size)
    return x.flatten(1).numpy()


@torch.no_grad()
def _extract(groups, chunks_per_traj, n_per_chunk, device, batch=64):
    enc = _vision_encoder(device)
    mean = torch.tensor([0.485, 0.456, 0.406], device=device).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=device).view(1, 3, 1, 1)
    V, P, F_, Y, TRAJ = [], [], [], {}, []
    for ti, (tid, paths) in enumerate(tqdm(sorted(groups.items()), desc="trajectories")):
      for path in paths[:chunks_per_traj]:
        with h5py.File(path, "r") as f:
            n = len(f["contact"]) - 1
            idx = np.linspace(0, n - 1, min(n_per_chunk, n)).astype(int)
            imgs = []
            for i in idx:
                im = np.asarray(f["image"][i])
                if im.shape[0] == 3:
                    im = np.transpose(im, (2, 1, 0))
                imgs.append(im)
                # touch = 6-axis force/torque history + 8-d proprioception
                F_.append(np.concatenate([np.asarray(f["ee_forces_continuous"][i]).ravel(),
                                          np.asarray(f["proprio"][i])[:8].ravel()]))
                for k, v in _targets(f, i).items():
                    Y.setdefault(k, []).append(v)
                TRAJ.append(ti)
            x = torch.from_numpy(np.stack(imgs)).float().permute(0, 3, 1, 2).to(device)
            if x.max() > 1.5:
                x = x / 255.0
            x = (x - mean) / std
            for b in range(0, len(x), batch):
                V.append(enc(x[b:b + batch]).cpu().numpy())
            P.append(_pixel_feats(imgs))
    return (np.concatenate(V), np.concatenate(P), np.stack(F_),
            {k: np.asarray(v) for k, v in Y.items()}, np.asarray(TRAJ))


def _probe(Xtr, ytr, Xte, yte, binary):
    sc = StandardScaler().fit(Xtr)
    Xtr, Xte = sc.transform(Xtr), sc.transform(Xte)
    if binary:
        best = (-np.inf, None)
        for C in _LR_CS:
            clf = LogisticRegression(C=C, max_iter=2000).fit(Xtr, ytr)
            s = balanced_accuracy_score(yte, clf.predict(Xte))
            if s > best[0]:
                best = (s, clf)
        p = best[1].predict_proba(Xte)[:, 1]
        return dict(balanced_acc=100 * best[0],
                    auc=100 * roc_auc_score(yte, p) if len(set(yte)) > 1 else None)
    best = -np.inf
    for a in (1e-3, 1e-1, 1.0, 10.0, 100.0):
        best = max(best, r2_score(yte, Ridge(alpha=a).fit(Xtr, ytr).predict(Xte)))
    return dict(r2=best)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--chunks_per_traj", type=int, default=4,
                    help="chunk files to read per trajectory (~20 exist, 50 steps each)")
    ap.add_argument("--n_per_chunk", type=int, default=10)
    ap.add_argument("--test_frac", type=float, default=0.25)
    ap.add_argument("--trivial_thresh", type=float, default=0.95,
                    help="flag a target whose single-modality probe exceeds this "
                         "(bal-acc/100 or R2) as a likely trivial read-out")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", default="vt_diagnostic.json")
    a = ap.parse_args()

    files = sorted(glob.glob(os.path.join(a.data_dir, "**", "*.h5"), recursive=True))
    if not files:
        raise SystemExit(f"no .h5 under {a.data_dir}")
    groups = {}
    for f_ in files:
        groups.setdefault(_traj_id(f_), []).append(f_)
    files = sorted(groups)
    print(f"{len(files)} trajectories from {sum(len(v) for v in groups.values())} chunk "
          f"files; {a.chunks_per_traj} chunks x {a.n_per_chunk} steps each -> "
          f"~{len(files) * a.chunks_per_traj * a.n_per_chunk} samples")

    V, P, F_, Y, TRAJ = _extract(groups, a.chunks_per_traj, a.n_per_chunk, a.device)
    print(f"vision(resnet) {V.shape}  vision(pixels) {P.shape}  touch {F_.shape}  targets {list(Y)}")

    # split by TRAJECTORY id, never by timestep
    rng = np.random.default_rng(a.seed)
    tr_ids = rng.permutation(len(files))
    n_te = max(1, int(len(files) * a.test_frac))
    te_ids = set(tr_ids[:n_te].tolist())
    te = np.isin(TRAJ, list(te_ids))
    print(f"split: {len(files) - n_te} train / {n_te} test trajectories "
          f"({(~te).sum()} / {te.sum()} samples)")

    print(f"\n{'target':18s} persistence / base-rate  (high => trivially predictable "
          f"from its own past, regardless of modality)")
    print("-" * 92)
    persist = {}
    for name, y in Y.items():
        persist[name] = _persistence(y, name == "contact_next")
        print(f"  {name:18s} " + "  ".join(f"{k}={v:.3f}" for k, v in persist[name].items()))

    res, flags = {}, []
    for name, y in Y.items():
        binary = name == "contact_next"
        row = {}
        for mod, X in (("V", V), ("Vpix", P), ("F", F_),
                       ("VF", np.concatenate([V, F_], 1))):
            row[mod] = _probe(X[~te], y[~te], X[te], y[te], binary)
        key = "balanced_acc" if binary else "r2"
        v, vp, f_, vf = (row[m][key] for m in ("V", "Vpix", "F", "VF"))
        norm = (lambda x: x / 100) if binary else (lambda x: x)
        if max(norm(v), norm(f_)) > a.trivial_thresh:
            flags.append(name)
        row["_summary"] = dict(metric=key, V=v, Vpix=vp, F=f_, VF=vf, gap=max(v, vp) - f_)
        res[name] = row

    print(f"\n{'target':18s} {'metric':12s} {'V':>8s} {'Vpix':>8s} {'F':>8s} {'VF':>8s} "
          f"{'V-F':>8s}  reading")
    print("-" * 88)
    for name, row in res.items():
        s = row["_summary"]
        g = s["gap"]
        thr = 5.0 if s["metric"] == "balanced_acc" else 0.10
        reading = "R (shared)" if abs(g) < thr else ("U_vision" if g > 0 else "U_touch")
        if name in flags:
            reading += "  [TRIVIAL?]"
        # the gap uses the BETTER of the two vision views, so a weak CNN cannot by
        # itself produce a spurious "U_touch" verdict
        enc_warn = "  [CNN<pixels]" if s["Vpix"] - s["V"] > (5.0 if binary else 0.10) else ""
        print(f"{name:18s} {s['metric']:12s} {s['V']:8.2f} {s['Vpix']:8.2f} {s['F']:8.2f} "
              f"{s['VF']:8.2f} {g:+8.2f}  {reading}{enc_warn}")
    if flags:
        print(f"\n  WARNING trivial read-out suspected for: {', '.join(flags)} -- a "
              f"single-modality probe above {a.trivial_thresh} usually means the target "
              f"is a function of that modality's own input, not a unique information axis.")

    json.dump(dict(config=vars(a), n_trajectories=len(files), persistence=persist,
                   test_trajectories=sorted(te_ids), results=res, trivial_flags=flags),
              open(a.out, "w"), indent=2)
    print(f"\nwrote {a.out}")


if __name__ == "__main__":
    main()

"""Exp45 (offline, no training): did the Exp42 stage-C CLUB perturbation REMOVE information from u_k, or only move u_k
off a FIXED probe? One frozen checkpoint per call; same runs, images, preferences and critic recipe as semgrad42.

Per preference, modality k and formulation (C0 u_k|sg r_k, C1 u_k|sg r_other, C2 u_k|sg h_other, C3 u_k|sg u_other):
  1 perturbing critic: fitted on TRAIN rows only, semgrad42 recipe and seeds (CLUBInfoNCECritic 512, Adam 3e-4, 600 steps, B 128,
    torch seed 7, sampler seed 3)
  2 g = d CLUB / d u per row, in blocks of B (semgrad42 partition; the remainder rows use one last overlapping block), on the train,
    val and held-out rows; u' = normalize(u - eps * g / ||g|| * ||u||)  (semgrad42 formula, applied to every split)
  3 accessibility of shape (R) / deformation (U1) / texture (U2) on held-out rows:
      before  linear (semgrad42 LBFGS probe, fitted on train u) and MLP (evalfast recipe: sklearn (256,), early stopping) on u
      after   FROZEN linear (fitted on u, applied to u')  = the Exp42 number
              REFIT linear and REFIT MLP (same recipes, fitted on perturbed train u', tested on perturbed held-out u')
  4 dependence on held-out rows: a FRESH independent critic (torch seed 11, Adam 1e-4, early stopping on val InfoNCE loss, at most
    --fresh-steps updates) fitted on train (u, y) and, separately, on train (u', y); y = the unchanged stop-gradient target.
    AUC / CLUB / InfoNCE with mon42.crit_metrics on identical row draws. Also the perturbing critic's own estimate on u'.
  Reproduction: the frozen-probe change on the first floor(n_held / B) * B held rows must equal semgrad42's "perturbation" field.
    python3 steer_v2/exp45_removal_check/removal45.py --run exp27_cond_d9600unifullexcl_s42 --out <dir>
"""
import argparse
import copy
import json
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp42_factorcl"), os.path.join(HERE, "..", "exp08_steer_preference"), os.path.join(HERE, "..", "exp07_final_benchmark"),
                os.path.join(HERE, "..", "exp40_fast_club"), os.path.join(HERE, "..", "exp11_adapter_placement")]
from common import load, DATA                                     # noqa: E402
from probe_encoders import Imgs, N_TRAIN, N_TEST                  # noqa: E402
from lib.paths import PHASES                                      # noqa: E402
from pareto_ssl.factorcl import CLUBInfoNCECritic                 # noqa: E402
import fast40 as F40                                              # noqa: E402
from semgrad42 import PTS, FACT, feats, fit_probe                 # noqa: E402  (identical feature extraction and linear probe)
from mon42 import crit_metrics                                    # noqa: E402


def mlp_probe(Ztr, ytr, Zte, yte):
    """= exp40_fast_club/evalfast.py mlp_probe (copied to avoid importing its eval38 dependencies)."""
    from sklearn.neural_network import MLPClassifier
    from sklearn.preprocessing import StandardScaler
    sc = StandardScaler().fit(Ztr)
    clf = MLPClassifier(hidden_layer_sizes=(256,), early_stopping=True, validation_fraction=0.1, max_iter=200, random_state=0).fit(sc.transform(Ztr), ytr)
    return float(clf.score(sc.transform(Zte), yte))

B = 128
FORMS = {"C0": "r{k}", "C1": "r{o}", "C2": "h{o}", "C3": "u{o}"}


def blocks(n):
    """semgrad42 partition (full blocks from 0) + one last block ending at n for the remainder rows."""
    out = [(s, s) for s in range(0, n - B + 1, B)]
    if n % B:
        out.append((n - B, (n // B) * B))                          # (block start, first row to write)
    return out


def grad_rows(c, U, Y):
    g = torch.zeros_like(U)
    for s0, w0 in blocks(len(U)):
        x = U[s0:s0 + B].clone().requires_grad_()
        gb, = torch.autograd.grad(F40.club_estimate(c, x, Y[s0:s0 + B], True), x)
        g[w0:s0 + B] = gb[w0 - s0:]
    return g


def perturb(U, g, eps):
    return F.normalize(U - eps * g / (g.norm(dim=1, keepdim=True) + 1e-12) * U.norm(dim=1, keepdim=True), dim=1)


def acc(p, Z, y):
    with torch.no_grad():
        return float((p(Z).argmax(1).cpu().numpy() == y).mean())


def fit_fresh(Xtr, Ytr, Xva, Yva, dev, steps, seed=11, lr=1e-4, every=100, patience=10):
    torch.manual_seed(seed); c = CLUBInfoNCECritic(Xtr.shape[1], Ytr.shape[1], 512, 1, "relu").to(dev); o = torch.optim.Adam(c.parameters(), lr=lr)
    g = torch.Generator().manual_seed(seed); best, bad, s = (float("inf"), None, 0), 0, 0
    for s in range(1, steps + 1):
        idx = torch.randint(0, len(Xtr), (B,), generator=g).to(dev); o.zero_grad(); F40.club_learning_loss(c, Xtr[idx], Ytr[idx], True).backward(); o.step()
        if s % every == 0:
            with torch.no_grad():
                v = float(np.mean([float(F40.club_learning_loss(c, Xva[s0:s0 + B], Yva[s0:s0 + B], True)) for s0, _ in blocks(len(Xva))]))
            if v < best[0] - 1e-4:
                best, bad = (v, copy.deepcopy(c.state_dict()), s), 0
            else:
                bad += 1
                if bad >= patience:
                    break
    c.load_state_dict(best[1])
    return c, dict(val_loss=best[0], best_step=best[2], steps_run=s)


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--run", required=True); ap.add_argument("--which", default="final"); ap.add_argument("--out", required=True)
    ap.add_argument("--forms", default="C0,C1,C2,C3"); ap.add_argument("--eps", default="0.05,0.1,0.2", help="frozen-probe changes")
    ap.add_argument("--eps-refit", default="0.1,0.2", help="refit probes + fresh critics"); ap.add_argument("--fresh-steps", type=int, default=6000)
    ap.add_argument("--n-train", type=int, default=2400); ap.add_argument("--n-held", type=int, default=1000)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--small", action="store_true"); a = ap.parse_args(); dev = a.device; t0 = time.time()
    if a.small:
        a.n_train, a.n_held, a.fresh_steps, a.forms, a.eps_refit = 512, 512, 200, "C1", "0.1"
    eps_all = sorted({float(e) for e in a.eps.split(",")} | {float(e) for e in a.eps_refit.split(",")}); eps_rf = [float(e) for e in a.eps_refit.split(",")]
    ck = os.path.join(str(PHASES["exp29"].parent / "checkpoints"), a.run)
    m, cfg = load(ck, a.which, dev)
    for v in m.values():
        v.eval()
    recs = json.load(open(os.path.join(DATA, "metadata.json"))); held = json.load(open(os.path.join(DATA, "metadata_heldout.json")))[:a.n_held]
    sp = {"train": recs[:a.n_train], "val": recs[N_TRAIN:N_TRAIN + N_TEST], "held": held}
    X = {s: tuple(torch.cat(list(torch.utils.data.DataLoader(Imgs(DATA, rr, k), batch_size=250, num_workers=8))) for k in ("M1_path", "M2_path")) for s, rr in sp.items()}
    L = {s: {f: np.array([r[f] for r in rr]) for f in FACT} for s, rr in sp.items()}
    ncls = {f: int(max(L[s][f].max() for s in L)) + 1 for f in FACT}
    nfull = (a.n_held // B) * B                                    # semgrad42 evaluation rows (reproduction)
    pts = PTS if cfg.get("arm") == "cond" else {"pinned": tuple(cfg.get("train_lam") or PTS["C"])}
    out = dict(run=a.run, which=a.which, B=B, n=dict(train=a.n_train, val=len(sp["val"]), held=a.n_held, repro_rows=nfull), eps=eps_all, eps_refit=eps_rf,
               fresh=dict(seed=11, lr=1e-4, max_steps=a.fresh_steps, early_stop="val InfoNCE loss, every 100, patience 10"), points={})
    for pn, lam in pts.items():
        Fs = {s: feats(m, *X[s], lam, dev) for s in sp}
        po = {}
        for k in (1, 2):
            o = 3 - k; U = {s: Fs[s][f"u{k}"] for s in sp}; Un = {s: U[s].cpu().numpy() for s in sp}
            lin = {f: fit_probe(U["train"], L["train"][f], ncls[f], dev) for f in FACT}
            before = {f: dict(linear=acc(lin[f], U["held"], L["held"][f]), linear_reprorows=acc(lin[f], U["held"][:nfull], L["held"][f][:nfull]),
                              mlp=mlp_probe(Un["train"], L["train"][f], Un["held"], L["held"][f])) for f in FACT}
            res = dict(before=before)
            for cn in a.forms.split(","):
                tk = FORMS[cn].format(k=k, o=o); Y = {s: Fs[s][tk] for s in sp}
                torch.manual_seed(7); c = CLUBInfoNCECritic(U["train"].shape[1], Y["train"].shape[1], 512, 1, "relu").to(dev); oc = torch.optim.Adam(c.parameters(), lr=3e-4)
                g_ = torch.Generator().manual_seed(3)
                for _ in range(600):
                    idx = torch.randint(0, len(U["train"]), (B,), generator=g_).to(dev); oc.zero_grad(); F40.club_learning_loss(c, U["train"][idx], Y["train"][idx], True).backward(); oc.step()
                G = {s: grad_rows(c, U[s], Y[s]) for s in sp}
                fc0, fi0 = fit_fresh(U["train"], Y["train"], U["val"], Y["val"], dev, a.fresh_steps)
                dep_before = crit_metrics(fc0, U["held"], Y["held"], B, torch.Generator().manual_seed(0), dev) | dict(fit=fi0)
                with torch.no_grad():
                    own0 = float(np.mean([float(F40.club_estimate(c, U["held"][s0:s0 + B], Y["held"][s0:s0 + B], True)) for s0 in range(0, nfull, B)]))
                rc = dict(target=tk, perturbing_critic_club_before=own0, fresh_before=dep_before, eps={})
                for eps in eps_all:
                    P = {s: perturb(U[s], G[s], eps) for s in sp}
                    ang = torch.rad2deg(torch.arccos((P["held"] * F.normalize(U["held"], dim=1)).sum(1).clamp(-1, 1)))
                    e = dict(frozen_linear={f: acc(lin[f], P["held"], L["held"][f]) for f in FACT},
                             frozen_delta_reprorows={f: acc(lin[f], P["held"][:nfull], L["held"][f][:nfull]) - before[f]["linear_reprorows"] for f in FACT},
                             angle_deg_mean=float(ang.mean()), l2_unit_mean=float((P["held"] - F.normalize(U["held"], dim=1)).norm(dim=1).mean()))
                    with torch.no_grad():
                        e["perturbing_critic_club_after"] = float(np.mean([float(F40.club_estimate(c, P["held"][s0:s0 + B], Y["held"][s0:s0 + B], True)) for s0 in range(0, nfull, B)]))
                    if eps in eps_rf:
                        Pn = {s: P[s].cpu().numpy() for s in sp}
                        e["refit_linear"] = {f: acc(fit_probe(P["train"], L["train"][f], ncls[f], dev), P["held"], L["held"][f]) for f in FACT}
                        e["refit_mlp"] = {f: mlp_probe(Pn["train"], L["train"][f], Pn["held"], L["held"][f]) for f in FACT}
                        fc1, fi1 = fit_fresh(P["train"], Y["train"], P["val"], Y["val"], dev, a.fresh_steps)
                        e["fresh_after"] = crit_metrics(fc1, P["held"], Y["held"], B, torch.Generator().manual_seed(0), dev) | dict(fit=fi1)
                    rc["eps"][str(eps)] = e
                res[cn] = rc
                e1 = rc["eps"].get("0.1") or rc["eps"][str(eps_rf[0])]
                print(f"  {a.run} {pn} m{k} {cn}: shape lin {100 * before['R']['linear']:.1f} -> frozen {100 * e1['frozen_linear']['R']:.1f} refit {100 * e1.get('refit_linear', {}).get('R', np.nan):.1f}"
                      f" | mlp {100 * before['R']['mlp']:.1f} -> {100 * e1.get('refit_mlp', {}).get('R', np.nan):.1f} | fresh AUC {dep_before['auc']:.3f} -> {e1.get('fresh_after', {}).get('auc', np.nan):.3f}"
                      f" | {time.time() - t0:.0f}s", flush=True)
            po[f"m{k}"] = res
        out["points"][pn] = dict(lam=list(lam), **po)
    out["minutes"] = (time.time() - t0) / 60
    os.makedirs(a.out, exist_ok=True); fp = os.path.join(a.out, f"removal45_{a.run}__{a.which}{'_small' if a.small else ''}.json")
    json.dump(out, open(fp, "w")); print("->", fp)


if __name__ == "__main__":
    main()

"""Exp10a gradient diagnostics shared by the standalone audit (step 2) and the in-training milestones (step 4).

Parameter groups (both modalities pooled unless named):
    backbone   AlexNet conv features of enc_m1 + enc_m2 (lambda-independent)
    W          final encoder linear 9216 -> latent (base weight + bias), both encoders
    lora_R     A_r, B_r of both encoders (coefficient lam_R)
    lora_U1    A_u, B_u of enc_m1 (coefficient lam_U1)
    lora_U2    A_u, B_u of enc_m2 (coefficient lam_U2)
    heads      proj_r1, proj_r2, proj_u1, proj_u2   (also split: heads_r, head_u1, head_u2)
For a preference set P (e.g. the 15 vectors a schedule trains on at some step) and fixed minibatches, with
dropout masks identical across preferences:
    g_p  = grad of sum_k lam_pk L_k(theta; lam_p)          (the per-preference training gradient)
    g_pk = grad of lam_pk L_k(theta; lam_p)                 (its SSL-loss components)
    gbar = mean_p g_p  (the gradient the optimiser receives: train.py averages over P)
    g_C  = gradient at the centroid (conditioning and weights 1/3)
Per group: norm per preference, 15 x 15 cosine matrix (mean / min / negative share), cos(gbar, g_C),
vertex gradients (norms, pairwise cosines, cosine with gbar), loss-component shares of gbar
(||gbar_k|| / ||gbar|| and cos(gbar_k, gbar), gbar_k = mean_p g_pk) and unweighted component cosines at C,
shared / unique ratio ||gbar|| / rms_p ||g_p - gbar||, preference-dependent direction share 1 - ||mean_p g_p/||g_p|| ||^2.
With an AdamW optimiser (training milestones only; checkpoints carry no optimiser state) the same quantities
are also computed after Adam's preconditioning P = 1 / (sqrt(v_hat) + eps) of the current state, and the
actual next update u = m_hat' / (sqrt(v_hat') + eps) + wd * theta (state advanced by gbar, not applied) is
compared with gbar and g_C; wd_share = ||wd theta|| / ||u||. Nothing is modified: no parameter, gradient
buffer, optimiser state or RNG state changes.
"""
import numpy as np
import torch

from common import PREFS, LAM_CLUB, trunk, head, mix
from pareto_ssl.losses import nt_xent, infonce_cross

GROUPS = ["backbone", "W", "lora_R", "lora_U1", "lora_U2", "heads", "heads_r", "head_u1", "head_u2"]


def param_groups(m):
    """Adapters of every layer (final linear and, for Exp11 multi-layer encoders, the convolutions) are pooled per branch."""
    c1, c2 = m["enc_m1"].classifier, m["enc_m2"].classifier
    ad = lambda n: any(n.endswith(k) for k in ("A_r", "B_r", "A_u", "B_u"))                      # noqa: E731
    tr = lambda e: [p for n, p in m[e].named_parameters() if not n.startswith("classifier") and not ad(n)]   # noqa: E731
    br = lambda e, b: [p for n, p in m[e].named_parameters() if n.endswith(f"A_{b}") or n.endswith(f"B_{b}")]  # noqa: E731
    g = {"backbone": tr("enc_m1") + tr("enc_m2"),
         "W": list(c1.linear.parameters()) + list(c2.linear.parameters()),
         "lora_R": br("enc_m1", "r") + br("enc_m2", "r"), "lora_U1": br("enc_m1", "u"), "lora_U2": br("enc_m2", "u"),
         "heads_r": list(m["proj_r1"].parameters()) + list(m["proj_r2"].parameters()),
         "head_u1": list(m["proj_u1"].parameters()), "head_u2": list(m["proj_u2"].parameters())}
    g["heads"] = g["heads_r"] + g["head_u1"] + g["head_u2"]
    return g


def components(m, views, lam, device):
    x = [views[0][0], views[0][1], views[1][0], views[1][1]]
    f1a, f1b, f2a, f2b = [trunk(m[e], v.to(device)) for e, v in zip(("enc_m1",) * 2 + ("enc_m2",) * 2, x)]
    (a, b), (c, d) = mix(lam)
    h1a, h1b = head(m["enc_m1"], f1a, a, b), head(m["enc_m1"], f1b, a, b)
    h2a, h2b = head(m["enc_m2"], f2a, c, d), head(m["enc_m2"], f2b, c, d)
    zr1, zu1, zu1b = m["proj_r1"](h1a), m["proj_u1"](h1a), m["proj_u1"](h1b)
    zr2, zu2, zu2b = m["proj_r2"](h2a), m["proj_u2"](h2a), m["proj_u2"](h2b)
    L_R = infonce_cross(zr1, zr2)
    L_U1 = nt_xent(zu1, zu1b) + LAM_CLUB * torch.clamp(m["club_1"](zu1, zr1.detach()), min=0.0)
    L_U2 = nt_xent(zu2, zu2b) + LAM_CLUB * torch.clamp(m["club_2"](zu2, zr2.detach()), min=0.0)
    return [L_R, L_U1, L_U2]


def _flat(params, grads):
    return torch.cat([(g if g is not None else torch.zeros_like(p)).reshape(-1) for p, g in zip(params, grads)]).float()


def _cos(a, b):
    na, nb = float(a.norm()), float(b.norm())
    return float(a @ b) / (na * nb) if na > 0 and nb > 0 else float("nan")


def _adam_state(opt, params):
    """(m, v, step, lr, wd, beta1, beta2, eps) flattened for `params` from an AdamW optimiser (zeros if no state)."""
    pid = {id(p): grp for grp in opt.param_groups for p in grp["params"]}
    ms, vs, steps = [], [], []
    for p in params:
        st = opt.state.get(p, {})
        ms.append(st["exp_avg"].reshape(-1).float() if "exp_avg" in st else torch.zeros(p.numel(), device=p.device))
        vs.append(st["exp_avg_sq"].reshape(-1).float() if "exp_avg_sq" in st else torch.zeros(p.numel(), device=p.device))
        steps.append(float(st["step"]) if "step" in st else 0.0)
    grp = pid[id(params[0])]
    b1, b2 = grp["betas"]
    return torch.cat(ms), torch.cat(vs), max(steps), grp["weight_decay"], b1, b2, grp["eps"]


def _cos_stats(G):
    """G: n x D -> (matrix, mean offdiag, min offdiag, negative share, direction share) over rows with norm > 0."""
    n = G.norm(dim=1)
    ok = n > 0
    if ok.sum() < 2:
        return None
    U = G[ok] / n[ok, None]
    C = (U @ U.T).cpu().numpy()
    off = C[~np.eye(len(C), dtype=bool)]
    return C, float(off.mean()), float(off.min()), float((off < 0).mean()), float(1 - U.mean(0).norm() ** 2)


def audit(m, batches, device, prefs, opt=None, seed=0):
    """Diagnostics of one model state over a preference set; returns {group: {...}} averaged over batches."""
    G = param_groups(m)
    allp = [p for k in ("backbone", "W", "lora_R", "lora_U1", "lora_U2", "heads") for p in G[k]]
    slices, o = {}, 0
    sizes = {id(p): p.numel() for p in allp}
    offs = {}
    for p in allp:
        offs[id(p)] = o; o += p.numel()
    for k, ps in G.items():
        slices[k] = torch.cat([torch.arange(offs[id(p)], offs[id(p)] + sizes[id(p)], device=device) for p in ps])
    was = {k: v.training for k, v in m.items()}
    for v in m.values():
        v.train()
    rng = (torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
    named = {"R": PREFS["R"], "U1": PREFS["U1"], "U2": PREFS["U2"], "C": PREFS["C"]}
    acc = []
    for views in batches:
        gp, gk = [], torch.zeros(3, o, device=device)
        for lam in prefs:
            torch.manual_seed(seed)
            L = components(m, views, lam, device)
            parts = []
            for k in range(3):
                if lam[k] == 0:
                    parts.append(torch.zeros(o, device=device)); continue
                gr = torch.autograd.grad(lam[k] * L[k], allp, retain_graph=True, allow_unused=True)
                parts.append(_flat(allp, gr))
            gp.append(sum(parts))
            for k in range(3):
                gk[k] += parts[k] / len(prefs)
        gp = torch.stack(gp)
        gn, cu = {}, []
        for n_, lam in named.items():
            torch.manual_seed(seed)
            L = components(m, views, lam, device)
            gn[n_] = _flat(allp, torch.autograd.grad(sum(w * l for w, l in zip(lam, L)), allp, retain_graph=n_ == "C", allow_unused=True))
            if n_ == "C":
                cu = [_flat(allp, torch.autograd.grad(L[k], allp, retain_graph=k < 2, allow_unused=True)) for k in range(3)]
        st = None
        if opt is not None:
            mom, v, step, wd, b1, b2, eps = None, None, None, None, None, None, None
            per = {}
            for k in ("backbone", "W", "lora_R", "lora_U1", "lora_U2", "heads"):
                per[k] = _adam_state(opt, G[k])
            st = per
        row = {}
        for k, sl in slices.items():
            P = gp[:, sl]
            gbar = P.mean(0)
            cs = _cos_stats(P)
            if cs is None or gbar.norm() == 0:
                row[k] = None
                continue
            C, cmean, cmin, neg, dirs = cs
            unique = (P - gbar).norm(dim=1).pow(2).mean().sqrt()
            r = dict(norm_per_pref=P.norm(dim=1).cpu().tolist(), gbar_norm=float(gbar.norm()),
                     cos_mean=cmean, cos_min=cmin, neg_share=neg, dir_share=dirs, cos_matrix=C.round(3).tolist(),
                     mean_vs_centroid=_cos(gbar, gn["C"][sl]),
                     shared_unique_ratio=float(gbar.norm() / unique) if unique > 0 else float("inf"),
                     vertex_norm={n_: float(gn[n_][sl].norm()) for n_ in ("R", "U1", "U2")},
                     vertex_cos={"R-U1": _cos(gn["R"][sl], gn["U1"][sl]), "R-U2": _cos(gn["R"][sl], gn["U2"][sl]),
                                 "U1-U2": _cos(gn["U1"][sl], gn["U2"][sl])},
                     vertex_vs_mean={n_: _cos(gn[n_][sl], gbar) for n_ in ("R", "U1", "U2")},
                     comp_share={n_: float(gk[i, sl].norm() / gbar.norm()) for i, n_ in enumerate(("L_R", "L_U1", "L_U2"))},
                     comp_cos_with_mean={n_: _cos(gk[i, sl], gbar) for i, n_ in enumerate(("L_R", "L_U1", "L_U2"))},
                     comp_cos_at_C={"R-U1": _cos(cu[0][sl], cu[1][sl]), "R-U2": _cos(cu[0][sl], cu[2][sl]), "U1-U2": _cos(cu[1][sl], cu[2][sl])})
            base = {"heads_r": "heads", "head_u1": "heads", "head_u2": "heads"}.get(k, k)
            if st is not None:
                mom, vv, step, wd, b1, b2, eps = st[base]
                if base != k:                          # sub-slice of the heads state
                    sub = slices[k] - slices[base][0]
                    mom, vv = mom[sub], vv[sub]
                theta = torch.cat([p.detach().reshape(-1).float() for p in G[k]])
                t1 = step + 1
                m1 = b1 * mom + (1 - b1) * gbar
                v1 = b2 * vv + (1 - b2) * gbar ** 2
                adam = (m1 / (1 - b1 ** t1)) / ((v1 / (1 - b2 ** t1)).sqrt() + eps)
                u = adam + wd * theta
                pre = 1.0 / ((vv / (1 - b2 ** step)).sqrt() + eps) if step > 0 else None
                r["adam"] = dict(step=step, cos_update_mean=_cos(u, gbar), cos_update_centroid=_cos(u, gn["C"][sl]),
                                 cos_adampart_mean=_cos(adam, gbar), cos_momentum_mean=_cos(m1, gbar),
                                 wd_share=float((wd * theta).norm() / u.norm()) if u.norm() > 0 else float("nan"),
                                 update_vertex_cos={n_: _cos(u, gn[n_][sl]) for n_ in ("R", "U1", "U2")})
                if pre is not None:
                    pc = _cos_stats(P * pre)
                    r["adam"].update(pre_cos_mean=pc[1] if pc else float("nan"), pre_dir_share=pc[4] if pc else float("nan"),
                                     pre_mean_vs_centroid=_cos(gbar * pre, gn["C"][sl] * pre))
            row[k] = r
        acc.append(row)
    torch.set_rng_state(rng[0])
    if rng[1] is not None:
        torch.cuda.set_rng_state_all(rng[1])
    for k_, v in m.items():
        v.train(was[k_])
    return _average(acc)


def _average(rows):
    out = {}
    for k in rows[0]:
        rs = [r[k] for r in rows if r.get(k) is not None]
        if not rs:
            out[k] = None
            continue
        out[k] = _avg_dict(rs)
    return out


def _avg_dict(rs):
    o = {}
    for key, v in rs[0].items():
        if isinstance(v, dict):
            o[key] = _avg_dict([r[key] for r in rs if key in r])
        elif isinstance(v, list):
            o[key] = np.mean([r[key] for r in rs], 0).round(4).tolist()
        else:
            vals = [r[key] for r in rs if r.get(key) is not None]
            o[key] = float(np.nanmean(vals)) if vals else None
    return o


@torch.no_grad()
def adapter_contribution(m, x1, x2):
    """||Delta W(lam) h|| / ||W h|| on fixed images at the vertices and centroid, per modality; and ||A B|| / ||W|| per branch."""
    out = {}
    for e, x in (("enc_m1", x1), ("enc_m2", x2)):
        c = m[e].classifier
        f = m[e].feat(x)
        multi = getattr(m[e], "multilayer", False)
        base = m[e].pre_norm_mix(f, 0.0, 0.0) if multi else c.linear(f)
        r = {}
        for n_, lam in PREFS.items():
            if n_ not in ("R", "U1", "U2", "C"):
                continue
            (a, b), (cc, d) = mix(lam)
            wr, wu = (a, b) if e == "enc_m1" else (cc, d)
            out_ = m[e].pre_norm_mix(f, wr, wu) if multi else c.forward_mix(f, wr, wu)
            r[n_] = float(((out_ - base).norm(dim=1) / base.norm(dim=1)).mean())
        w = float(c.linear.weight.norm())
        r["dW_r_over_W"] = float((c.scale * c.A_r @ c.B_r).norm()) / w
        r["dW_u_over_W"] = float((c.scale * c.A_u @ c.B_u).norm()) / w
        out[e] = r
    return out

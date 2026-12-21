"""Experiment 40 (and 41): optimised STEER V2 training step for the Trifeature exp29 recipe (mined unified U1, all-layer LoRA,
exclusive routing), plus the Experiment 39 CLUB variants and the Experiment 41 cross-modal residual pathway.

Mathematics is the exp29 objective (train.objective with CAPTURE_TERMS + train.exclusive_step); only the computation changes:
  batch    the 15 preferences go through the encoders as ONE stacked batch. LoRA layers use the factored form
           W x + s (w_R * dW_R x + w_U * dW_U x) with per-sample coefficients (exact by linearity; no BatchNorm / dropout in
           the Trifeature AlexNet or heads, so stacking changes no statistics). Every loss is still computed per preference on
           its own slice: positives, negatives, mined partners and CLUB pairs never cross preferences.
  group    exclusive routing with ONE autograd.grad per group (R, U1, U2, CLUB_1, CLUB_2) on the sum over preferences
           instead of one per group and preference (exact by linearity of the gradient).
  fastclub CLUBInfoNCECritic's first layer is linear on [y, x]: W [y_i; x_j] + b = (W_y y_i + b) + W_x x_j, so the N x N x 512
           first-layer input is never built; T0 = diag(T1) (the paired rows are the diagonal of the pair grid).
Every flag off = the sequential computation (one preference at a time, per-preference routing), which verify40 compares with
the legacy train.exclusive_step / critic_step.
CLUB variants (Exp39 semantics): CLUB_k is a separate routed term coef_k * max(0, CLUB_k(u_k, sg r_k)) with coef_k = alpha(t) *
lambda_Uk (pref) or alpha(t) (global), accumulated apart; beta (or the capped beta_eff on the U-adapter family) is applied to
the accumulated gradient. Routes: base (U group: base_k + U adapters_k + u_k head, = STEER V2) or nobase (U adapters + head).
Exp41: e_1 = h_1 - alpha sg(P_21(h_2)), e_2 = h_2 - alpha sg(P_12(h_1)); u_k = g_Uk(e_k); predictors trained apart.
"""
import torch
import torch.nn.functional as F

from multilora import LoRADualConv                                 # exp11 (on sys.path via train.py)


# ---------------------------------------------------------------- batched preference forward (factored LoRA) ------------
def _w(w, x):
    return w.view((-1,) + (1,) * (x.dim() - 1))


def lin_mix(L, x, wr, wu):
    if not torch.is_tensor(wr):
        return L.forward_mix(x, wr, wu)
    out = F.linear(x, L.linear.weight, L.linear.bias)
    return out + L.scale * (_w(wr, x) * F.linear(F.linear(x, L.B_r), L.A_r) + _w(wu, x) * F.linear(F.linear(x, L.B_u), L.A_u))


def conv_mix(C, x, wr, wu):
    if not torch.is_tensor(wr):
        return C.forward_mix(x, wr, wu)
    shp = C.conv.weight.shape
    out = C.conv._conv_forward(x, C.conv.weight, C.conv.bias)
    dr, du = (C.A_r @ C.B_r).view(shp), (C.A_u @ C.B_u).view(shp)
    return out + C.scale * (_w(wr, x) * C.conv._conv_forward(x, dr, None) + _w(wu, x) * C.conv._conv_forward(x, du, None))


def conv_mix_P(C, x, W):
    """all P preferences at once with MERGED kernels W_p = W + s (w_R,p dW_R + w_U,p dW_U) (= legacy arithmetic), as ONE grouped
    convolution: x (P*B, C, H, W) stacked by preference -> (B, P*C, H, W), weights (P*O, C, k, k), groups = P."""
    P = W.shape[0]; conv = C.conv
    assert conv.groups == 1 and conv.padding_mode == "zeros"
    shp = conv.weight.shape
    dr, du = (C.A_r @ C.B_r).view(shp), (C.A_u @ C.B_u).view(shp)
    Wp = conv.weight[None] + C.scale * (W[:, 0].view(P, 1, 1, 1, 1) * dr[None] + W[:, 1].view(P, 1, 1, 1, 1) * du[None])
    PB, Ci, H, Wd = x.shape; B = PB // P
    xb = x.view(P, B, Ci, H, Wd).transpose(0, 1).reshape(B, P * Ci, H, Wd)
    y = F.conv2d(xb, Wp.reshape(P * shp[0], *shp[1:]), conv.bias.repeat(P) if conv.bias is not None else None,
                 conv.stride, conv.padding, conv.dilation, groups=P)
    return y.view(B, P, shp[0], *y.shape[2:]).transpose(0, 1).reshape(P * B, shp[0], *y.shape[2:])


def lin_mix_P(L, x, W):
    """all P preferences with merged weights, one batched matmul: x (P*B, in) -> (P*B, out)."""
    P = W.shape[0]; B = x.shape[0] // P
    Wp = L.linear.weight[None] + L.scale * (W[:, 0].view(P, 1, 1) * (L.A_r @ L.B_r)[None] + W[:, 1].view(P, 1, 1) * (L.A_u @ L.B_u)[None])
    y = torch.bmm(x.view(P, B, -1), Wp.transpose(1, 2))
    return (y + L.linear.bias if L.linear.bias is not None else y).reshape(P * B, -1)


def head_P(enc, f, W):
    """= common.head at each of P preferences (rows of W = (w_R, w_U)), f stacked (P*B, ...) by preference."""
    if getattr(enc, "multilayer", False):
        x = f
        for mod in enc.features[enc.first:]:
            x = conv_mix_P(mod, x, W) if isinstance(mod, LoRADualConv) else mod(x)
        x = torch.flatten(enc.avgpool(x), 1)
        return F.normalize(lin_mix_P(enc.classifier, x, W), dim=-1)
    return F.normalize(lin_mix_P(enc.classifier, f, W), dim=-1)


def head_vec(enc, f, wr, wu):
    """= common.head(enc, f, w_r, w_u) with per-sample (tensor) coefficients."""
    if getattr(enc, "multilayer", False):
        x = f
        for mod in enc.features[enc.first:]:
            x = conv_mix(mod, x, wr, wu) if isinstance(mod, LoRADualConv) else mod(x)
        x = torch.flatten(enc.avgpool(x), 1)
        return F.normalize(lin_mix(enc.classifier, x, wr, wu), dim=-1)
    return F.normalize(lin_mix(enc.classifier, f, wr, wu), dim=-1)


def heads_all(T, enc, f, prefs, k, batch):
    """encoder outputs of trunk features f at every preference -> list (one tensor per preference)."""
    if not batch:
        return [T.head(enc, f, *T.mix(l)[k - 1]) for l in prefs]
    P, B = len(prefs), f.shape[0]
    W = torch.tensor([T.mix(l)[k - 1] for l in prefs], dtype=f.dtype, device=f.device)
    if batch == "factored":                                       # per-sample factored LoRA (real-data style; 3 convs per layer)
        h = head_vec(enc, f.repeat((P,) + (1,) * (f.dim() - 1)), W[:, 0].repeat_interleave(B), W[:, 1].repeat_interleave(B))
    else:                                                          # merged per-preference kernels, grouped conv / batched matmul
        h = head_P(enc, f.repeat((P,) + (1,) * (f.dim() - 1)), W)
    return list(h.view(P, B, -1).unbind(0))


# ---------------------------------------------------------------- CLUB critic (exact decomposition) ---------------------
def club_grid(crit, x, y):
    """T1[i, j] = f([y_i, x_j]) (as CLUBInfoNCECritic) without building the concatenated N x N x (dy + dx) input."""
    L1 = crit._f[0]; dy = y.shape[1]
    ay = F.linear(y, L1.weight[:, :dy], L1.bias); ax = F.linear(x, L1.weight[:, dy:])
    z = ay[:, None, :] + ax[None, :, :]
    for mod in crit._f[1:]:
        z = mod(z)
    return z.squeeze(-1)


def club_estimate(crit, x, y, fast):
    if not fast:
        return crit(x, y)
    T1 = club_grid(crit, x, y)
    return T1.diagonal().mean() - T1.mean()


def club_learning_loss(crit, x, y, fast):
    if not fast:
        return crit.learning_loss(x, y)
    T1 = club_grid(crit, x, y)
    return -(T1.diagonal().mean() - (T1.logsumexp(dim=1).mean() - torch.log(torch.tensor(float(y.shape[0]), device=y.device))))


def club_learning_backward(crit, x, y, fast, chunk):
    """backward of crit.learning_loss(x, y) (+ returns its value). fast and chunk > 0: exact row-block evaluation of
    -mean_i T1[i,i] + mean_i logsumexp_j T1[i,j] - log N (a sum over rows i), so peak memory is chunk x N x hidden."""
    if not fast or chunk <= 0:
        l = club_learning_loss(crit, x, y, fast); l.backward(); return float(l)
    L1, dy, N = crit._f[0], y.shape[1], y.shape[0]
    tail = lambda z: torch.nn.Sequential(*crit._f[1:])(z).squeeze(-1)                 # noqa: E731
    l0 = -tail(F.linear(y, L1.weight[:, :dy], L1.bias) + F.linear(x, L1.weight[:, dy:])).mean(); l0.backward(); tot = float(l0)
    for s0 in range(0, N, chunk):
        ay = F.linear(y[s0:s0 + chunk], L1.weight[:, :dy], L1.bias); ax = F.linear(x, L1.weight[:, dy:])
        l1 = tail(ay[:, None, :] + ax[None, :, :]).logsumexp(dim=1).sum() / N; l1.backward(); tot += float(l1)
    return tot - float(torch.log(torch.tensor(float(N))))


# ---------------------------------------------------------------- per-preference terms -----------------------------------
def terms(T, m, views, prefs, cfg, device):
    """-> list over preferences of dict(group -> term), terms already divided by the number of preferences.
    Groups R / U1 / U2 (lambda-weighted SSL terms, L_Uk WITHOUT CLUB) and C1 / C2 or C1nb / C2nb (coef_k * CLUB_k, no beta)."""
    batch, P = cfg["batch"], len(prefs)
    x = [views[0][0], views[0][1], views[1][0], views[1][1]]
    f1a, f1b, f2a, f2b = [T.trunk(m[e], v.to(device)) for e, v in zip(("enc_m1",) * 2 + ("enc_m2",) * 2, x)]
    mined = T.U1_MODE == "mined_full" and T.MINED_P is not None and T.U1_SHAPE_SIM is not None
    H = {"1a": heads_all(T, m["enc_m1"], f1a, prefs, 1, batch), "1b": heads_all(T, m["enc_m1"], f1b, prefs, 1, batch),
         "2a": heads_all(T, m["enc_m2"], f2a, prefs, 2, batch), "2b": heads_all(T, m["enc_m2"], f2b, prefs, 2, batch)}
    if mined:
        H["p1"] = heads_all(T, m["enc_m1"], T.trunk(m["enc_m1"], T.MINED_P[0]), prefs, 1, batch)
        if cfg.get("xres") and len(T.MINED_P) > 2:
            H["p2"] = heads_all(T, m["enc_m2"], T.trunk(m["enc_m2"], T.MINED_P[2]), prefs, 2, batch)
    al = cfg.get("xres_alpha", 0.0)

    def res(k, h1, h2):                                            # Exp41: cross-modal residual, predicted part detached
        if not cfg.get("xres") or al == 0.0:
            return h1 if k == 1 else h2
        return h1 - al * m["pred_21"](h2).detach() if k == 1 else h2 - al * m["pred_12"](h1).detach()

    out = []
    for i, lam in enumerate(prefs):
        h1a, h1b, h2a, h2b = H["1a"][i], H["1b"][i], H["2a"][i], H["2b"][i]
        zr1, zr2 = m["proj_r1"](h1a), m["proj_r2"](h2a)
        zu1, zu1b = m["proj_u1"](res(1, h1a, h2a)), m["proj_u1"](res(1, h1b, h2b))
        zu2, zu2b = m["proj_u2"](res(2, h1a, h2a)), m["proj_u2"](res(2, h1b, h2b))
        L_R = T.infonce_cross(zr1, zr2)
        if mined:
            hp1 = H["p1"][i]
            hp = res(1, hp1, H["p2"][i]) if "p2" in H else hp1
            L_U1 = T.unified_u1(zu1, zu1b, m["proj_u1"](hp), T.MINED_P[1], T.MINED_IDX[0], T.MINED_IDX[1], T.U1_FORM, T.NN_ALPHA,
                                T.MINED_IDX[2], parts=True)[0]
        else:
            L_U1 = T.nt_xent(zu1, zu1b)
        L_U2 = T.nt_xent(zu2, zu2b)
        d = {"R": lam[0] * L_R / P, "U1": lam[1] * L_U1 / P, "U2": lam[2] * L_U2 / P, "_raw": (float(L_R), float(L_U1), float(L_U2))}
        if cfg["club"]:
            tg = {"own": (zr1, zr2), "other_r": (zr2, zr1), "other_h": (h2a, h1a)}[cfg.get("club_target", "own")]   # exp42 cross-modal CLUB
            for k, (crit, zu, zr) in ((1, (m["club_1"], zu1, tg[0])), (2, (m["club_2"], zu2, tg[1]))):
                coef = cfg["club_alpha"] * (lam[k] if cfg["club_weight"] == "pref" else 1.0)
                if coef > 0:
                    cv = torch.clamp(club_estimate(crit, zu, zr.detach(), cfg["fastclub"]), min=0.0)
                    d[f"C{k}" + ("" if cfg["club_route"] == "base" else "nb")] = coef * cv / P
                    d[f"_club{k}"] = float(cv)
        out.append(d)
    return out


def groups(T, m):
    G = T.exclusive_groups(m)
    for k, e in ((1, "enc_m1"), (2, "enc_m2")):
        uad = [p for n, p in m[e].named_parameters() if any(s in n for s in ("A_u", "B_u"))]
        base = [p for n, p in m[e].named_parameters() if not any(s in n for s in ("A_r", "B_r", "A_u", "B_u"))]
        G[f"C{k}"] = base + uad + list(m[f"proj_u{k}"].parameters())
        G[f"C{k}nb"] = uad + list(m[f"proj_u{k}"].parameters())
        G[f"U{k}ad"], G[f"U{k}head"], G[f"base{k}"] = uad, list(m[f"proj_u{k}"].parameters()), base
    return G


def backward(G, per_pref, grouped, cbuf, counter=None):
    """routed accumulation into .grad (CLUB groups into cbuf). grouped: one autograd.grad per group on the summed terms."""
    keys = ("R", "U1", "U2", "C1", "C2", "C1nb", "C2nb")
    if grouped:
        S = {}
        for d in per_pref:
            for g in keys:
                if g in d:
                    S[g] = d[g] if g not in S else S[g] + d[g]
        batches = [S]
    else:
        batches = per_pref
    todo = [(g, d[g]) for d in batches for g in keys if g in d and torch.is_tensor(d[g]) and d[g].requires_grad]
    for j, (g, t) in enumerate(todo):
        gs = torch.autograd.grad(t, G[g], retain_graph=j < len(todo) - 1, allow_unused=True)
        if counter is not None:
            counter[0] += 1
        for p, x in zip(G[g], gs):
            if x is None:
                continue
            if g.startswith("C"):
                cbuf[id(p)] = x.clone() if id(p) not in cbuf else cbuf[id(p)] + x
            else:
                p.grad = x.clone() if p.grad is None else p.grad + x


def _nrm(ps, get):
    v = [get(p) for p in ps]
    v = [x for x in v if x is not None]
    return float(torch.sqrt(sum((x.float() ** 2).sum() for x in v))) if v else 0.0


def apply_club(G, cbuf, cfg, opt):
    """beta_k (or the capped beta_eff on the accumulated U-adapter gradients) times the accumulated CLUB gradient -> .grad.
    Returns beta_eff, raw ratios (U adapters, head, base vs its whole routed SSL gradient), AdamW-preconditioned ratio, cap_active."""
    st = {}
    for k in (1, 2):
        grp = G[f"C{k}" if cfg["club_route"] == "base" else f"C{k}nb"]
        if not any(id(p) in cbuf for p in grp):
            st[f"beta_eff_{k}"] = 0.0; continue
        gb, gg = (lambda p: cbuf.get(id(p))), (lambda p: p.grad)
        nU, nC = _nrm(G[f"U{k}ad"], gg), _nrm(G[f"U{k}ad"], gb)
        beta = cfg["beta"]
        if cfg["cap"] > 0:
            capb = 0.0 if nU == 0 else cfg["cap"] * nU / (nC + 1e-12)
            st[f"cap_active_{k}"] = float(capb < cfg["beta_max"])
            beta = min(cfg["beta_max"], capb)
        st[f"beta_eff_{k}"] = beta
        st[f"club_grad_ad_{k}"], st[f"ssl_grad_ad_{k}"] = nC, nU
        if nU > 0:
            st[f"ratio_ad_{k}"] = beta * nC / nU
        nh = _nrm(G[f"U{k}head"], gg)
        if nh > 0:
            st[f"ratio_head_{k}"] = beta * _nrm(G[f"U{k}head"], gb) / nh
        nb_ = _nrm(G[f"base{k}"], gg)
        if cfg["club_route"] == "base" and nb_ > 0:
            st[f"ratio_base_{k}"] = beta * _nrm(G[f"base{k}"], gb) / nb_
        pre = []
        for p in G[f"U{k}ad"]:
            s_ = opt.state.get(p, {})
            if "exp_avg_sq" in s_ and id(p) in cbuf and p.grad is not None:
                dd = 1.0 / (s_["exp_avg_sq"].sqrt() + 1e-8); pre.append((beta * cbuf[id(p)] * dd, p.grad * dd))
        if pre:
            den = float(torch.sqrt(sum((y ** 2).sum() for _, y in pre)))
            if den > 0:
                st[f"upd_ratio_ad_{k}"] = float(torch.sqrt(sum((x ** 2).sum() for x, _ in pre))) / den
        for p in grp:
            if id(p) in cbuf:
                p.grad = beta * cbuf[id(p)] if p.grad is None else p.grad + beta * cbuf[id(p)]
    return st


def club_alpha(kind, t):
    """const = 1; progressive = 0 for t <= 0.1, linear to 1 at t = 0.3 (t = fraction of training before the step)."""
    if kind == "const":
        return 1.0
    return 0.0 if t <= 0.1 else min(1.0, (10.0 * t - 1.0) / 2.0)


# ---------------------------------------------------------------- critic update -------------------------------------------
def critic_update(T, m, opt_c, views, prefs, cfg, device, K):
    """K critic steps on the SAME detached pooled (u, r) of this step's preferences (= train.critic_step when K = 1)."""
    with torch.no_grad():
        f1a, f2a = T.trunk(m["enc_m1"], views[0][0].to(device)), T.trunk(m["enc_m2"], views[1][0].to(device))
        h1 = torch.cat(heads_all(T, m["enc_m1"], f1a, prefs, 1, cfg["batch"])); h2 = torch.cat(heads_all(T, m["enc_m2"], f2a, prefs, 2, cfg["batch"]))
        u1, r1, u2, r2 = m["proj_u1"](h1), m["proj_r1"](h1), m["proj_u2"](h2), m["proj_r2"](h2)
        if cfg.get("xres") and cfg.get("xres_alpha", 0) > 0:     # (Exp41 runs have no CLUB; kept for completeness)
            u1, u2 = m["proj_u1"](h1 - cfg["xres_alpha"] * m["pred_21"](h2)), m["proj_u2"](h2 - cfg["xres_alpha"] * m["pred_12"](h1))
        ct = cfg.get("club_target", "own")                       # exp42: the critic models (u_k, target_k)
        if ct == "other_r":
            r1, r2 = r2, r1
        elif ct == "other_h":
            r1, r2 = h2, h1
    cl = None
    for _ in range(K):
        opt_c.zero_grad()
        cl = club_learning_backward(m["club_1"], u1, r1, cfg["fastclub"], cfg.get("critic_chunk", 256)) + \
            club_learning_backward(m["club_2"], u2, r2, cfg["fastclub"], cfg.get("critic_chunk", 256))
        opt_c.step()
    return cl


# ---------------------------------------------------------------- Exp41 predictors ---------------------------------------
def pred_step(T, m, opt_p, views, prefs, device, batch, shuffle=False, gen=None):
    """ONE Adam step on MSE(sg h_1, P_21(sg h_2)) + MSE(sg h_2, P_12(sg h_1)), pooled over the step's preferences (view a).
    shuffle (control G): h_2 / h_1 re-paired by a random permutation within each preference's batch."""
    with torch.no_grad():
        f1, f2 = T.trunk(m["enc_m1"], views[0][0].to(device)), T.trunk(m["enc_m2"], views[1][0].to(device))
        H1, H2 = heads_all(T, m["enc_m1"], f1, prefs, 1, batch), heads_all(T, m["enc_m2"], f2, prefs, 2, batch)
        if shuffle:
            B = H1[0].shape[0]
            perms = [torch.randperm(B, generator=gen).to(device) for _ in H1]
            S2, S1 = [h[p] for h, p in zip(H2, perms)], [h[p] for h, p in zip(H1, perms)]
        else:
            S2, S1 = H2, H1
        H1, H2, S1, S2 = (torch.cat(x) for x in (H1, H2, S1, S2))
    opt_p.zero_grad()
    lp = ((m["pred_21"](S2) - H1) ** 2).sum(1).mean() + ((m["pred_12"](S1) - H2) ** 2).sum(1).mean()
    lp.backward(); opt_p.step()
    return float(lp) / 2


# ---------------------------------------------------------------- one optimiser step -------------------------------------
def train_step(T, m, opt, opt_c, views, prefs, cfg, G, device, counter=None):
    """critic update(s) (unless CLUB is off or idle in warm-up-off), routed encoder gradients, CLUB beta / cap, AdamW step.
    Returns (loss value, raw components mean, club stats dict, critic loss or None)."""
    crit = None
    if cfg["club"] and (cfg["club_alpha"] > 0 or cfg["critic_warmup"]):
        crit = critic_update(T, m, opt_c, views, prefs, cfg, device, cfg["critic_steps"])
    opt.zero_grad()
    cl = dict(cfg); cl["club"] = cfg["club"] and cfg["club_alpha"] > 0
    cbuf, per, ch = {}, [], cfg.get("pref_chunk", 0) or len(prefs)
    for c0 in range(0, len(prefs), ch):                            # exact: terms divide by the chunk size, rescaled to 1 / (all preferences)
        pc = terms(T, m, views, prefs[c0:c0 + ch], cl, device)
        for d in pc:
            for g in ("R", "U1", "U2", "C1", "C2", "C1nb", "C2nb"):
                if g in d:
                    d[g] = d[g] * (len(pc) / len(prefs))
        backward(G, pc, cfg["group"], cbuf, counter)
        per += [{k: (float(v) if torch.is_tensor(v) else v) for k, v in d.items()} for d in pc]
        del pc
    st = apply_club(G, cbuf, cfg, opt) if cbuf else {}
    opt.step()
    loss = sum(d[g] for d in per for g in ("R", "U1", "U2") if g in d)
    raw = [sum(d["_raw"][i] for d in per) / len(per) for i in range(3)]
    for k in (1, 2):
        v = [d[f"_club{k}"] for d in per if f"_club{k}" in d]
        if v:
            st[f"club_est_{k}"] = sum(v) / len(v)
    return loss, raw, st, crit

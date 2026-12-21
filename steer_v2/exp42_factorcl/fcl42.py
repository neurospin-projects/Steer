"""STEER-FactorCL-C1 (Experiment 42, user direction 2026-12-21): STEER V2 with FactorCL-SSL's CLUB design, cross-modal C1 target.

Per preference lambda = (lR, lU1, lU2), views a / b of each modality (b plays FactorCL's augmented view X'):
  STEER SSL (unchanged):  L_R = InfoNCE(r1a, r2a) (dot product, T 0.1);  L_U1 = mined unified NT-Xent(u1);  L_U2 = NT-Xent(u2)
  dedicated, UNNORMALISED FactorCL heads (official mlp_head(d, d) = Linear-ReLU-Linear) on the SSL head outputs:
     C1 CLUB heads      fc_u1(u1), fc_r2(r2)   and   fc_u2(u2), fc_r1(r1)
     conditional CLUB   fcc_r1 / fcc_r2 on [r_k(a), r_k(b)]       (minimised: belongs to S)
     conditional NCE    fci_u1 / fci_u2 on [u_k(a), u_k(b)]       (maximised: belongs to U1 and U2)
  X12 = CLUB_12( fc_u1(u1a), fc_r2(r2a) )          signed (no clamp), NO stop-gradient on either side
  X21 = CLUB_21( fc_u2(u2a), fc_r1(r1a) )
  CC  = CLUB_c ( [fcc_r1(r1a), fcc_r1(r1b)], [fcc_r2(r2a), fcc_r2(r2b)] )
  IC  = -NCE_c ( [fci_u1(u1a), fci_u1(u1b)], [fci_u2(u2a), fci_u2(u2b)] )   (InfoNCECritic.forward = -lower bound; minimised)
  encoder objective per preference (1 / P of the sum over the step's P preferences):
     lR (L_R + beta CC)  +  lU1 (L_U1 + beta X12)  +  lU2 (L_U2 + beta X21)  +  (lU1 + lU2) / 2 * IC
Exclusive routing (each term only into its group; critic parameters receive NO encoder update):
  R  : lR L_R                -> base_1, base_2, R adapters 1 & 2, proj_r1, proj_r2                (= STEER)
  RC : lR beta CC            -> the R group + fcc_r1, fcc_r2
  U1 : lU1 L_U1              -> base_1, U adapters 1, proj_u1                                      (= STEER)
  U2 : lU2 L_U2              -> base_2, U adapters 2, proj_u2
  X12: lU1 beta X12          -> U1 group  +  base_2, R adapters 2, proj_r2  +  fc_u1, fc_r2   (both modalities, no stop-gradient)
  X21: lU2 beta X21          -> U2 group  +  base_1, R adapters 1, proj_r1  +  fc_u2, fc_r1
  IC : (lU1 + lU2) / 2 IC    -> U1 and U2 groups + fci_u1, fci_u2 + the NCE critic infonce_cond (FactorCL: NCE critics train with the encoder)
Order (official FactorCL): ENCODER step first (AdamW, STEER's encoder optimiser), then ONE step of the three CLUB critics (club_1,
club_2, club_cond; Adam lr 1e-4, no weight decay, no scheduler) on representations RECOMPUTED with the updated encoder, same batch,
within-preference negatives (P1): the learning losses of the P preferences are averaged.
"""
import torch
import torch.nn as nn

import fast40 as F40                                               # heads_all, exact critic decomposition
from pareto_ssl.factorcl import CLUBInfoNCECritic, InfoNCECritic

HEADS = ("fc_u1", "fc_u2", "fc_r1", "fc_r2", "fcc_r1", "fcc_r2", "fci_u1", "fci_u2")
CRITICS = ("club_1", "club_2", "club_cond")


def mlp_head(d):
    return nn.Sequential(nn.Linear(d, d), nn.ReLU(inplace=False), nn.Linear(d, d))      # official mlp_head(d, d)


def build_extra(m, proj, device, seed):
    """add the dedicated heads and critics to the model dict (saved / loaded with it). Deterministic from the seed."""
    g = torch.random.get_rng_state()
    torch.manual_seed(int(seed) + 4343)
    for k in HEADS:
        m[k] = mlp_head(proj).to(device)
    m["club_1"] = CLUBInfoNCECritic(proj, proj, 512, 1, "relu").to(device)     # x = fc_u1(u1), y = fc_r2(r2)
    m["club_2"] = CLUBInfoNCECritic(proj, proj, 512, 1, "relu").to(device)     # x = fc_u2(u2), y = fc_r1(r1)
    m["club_cond"] = CLUBInfoNCECritic(2 * proj, 2 * proj, 512, 1, "relu").to(device)
    m["infonce_cond"] = InfoNCECritic(2 * proj, 2 * proj, 512, 1, "relu").to(device)
    torch.random.set_rng_state(g)
    return m


def encoder_extra_params(m):
    return [p for k in HEADS + ("infonce_cond",) for p in m[k].parameters()]


def critic_params(m):
    return [p for k in CRITICS for p in m[k].parameters()]


def groups(T, m):
    G = T.exclusive_groups(m)
    fam = lambda e, ks: [p for n, p in m[e].named_parameters() if any(s in n for s in ks)]                 # noqa: E731
    base = lambda e: [p for n, p in m[e].named_parameters() if not any(s in n for s in ("A_r", "B_r", "A_u", "B_u"))]  # noqa: E731
    P = lambda *ks: [p for k in ks for p in m[k].parameters()]                                             # noqa: E731
    G["RC"] = G["R"] + P("fcc_r1", "fcc_r2")
    G["X12"] = G["U1"] + base("enc_m2") + fam("enc_m2", ("A_r", "B_r")) + P("proj_r2", "fc_u1", "fc_r2")
    G["X21"] = G["U2"] + base("enc_m1") + fam("enc_m1", ("A_r", "B_r")) + P("proj_r1", "fc_u2", "fc_r1")
    G["IC"] = G["U1"] + [p for p in G["U2"] if all(p is not q for q in G["U1"])] + P("fci_u1", "fci_u2", "infonce_cond")
    G["U1ad"], G["U2ad"] = fam("enc_m1", ("A_u", "B_u")), fam("enc_m2", ("A_u", "B_u"))
    return G


def _reps(T, m, views, prefs, cfg, device, need_partner=True):
    x = [views[0][0], views[0][1], views[1][0], views[1][1]]
    f = [T.trunk(m[e], v.to(device)) for e, v in zip(("enc_m1",) * 2 + ("enc_m2",) * 2, x)]
    b = cfg.get("batch", False)
    H = {"1a": F40.heads_all(T, m["enc_m1"], f[0], prefs, 1, b), "1b": F40.heads_all(T, m["enc_m1"], f[1], prefs, 1, b),
         "2a": F40.heads_all(T, m["enc_m2"], f[2], prefs, 2, b), "2b": F40.heads_all(T, m["enc_m2"], f[3], prefs, 2, b)}
    if need_partner and T.U1_MODE == "mined_full" and T.MINED_P is not None and T.U1_SHAPE_SIM is not None:
        H["p1"] = F40.heads_all(T, m["enc_m1"], T.trunk(m["enc_m1"], T.MINED_P[0]), prefs, 1, b)
    return H


def terms(T, m, views, prefs, cfg, device):
    """-> list over preferences of dict(group -> term / P) and raw values."""
    P, beta = len(prefs), cfg["beta"]
    H = _reps(T, m, views, prefs, cfg, device)
    cat = lambda a_, b_: torch.cat([a_, b_], 1)                     # noqa: E731
    out = []
    for i, lam in enumerate(prefs):
        r1a, r2a = m["proj_r1"](H["1a"][i]), m["proj_r2"](H["2a"][i]); r1b, r2b = m["proj_r1"](H["1b"][i]), m["proj_r2"](H["2b"][i])
        u1a, u1b = m["proj_u1"](H["1a"][i]), m["proj_u1"](H["1b"][i]); u2a, u2b = m["proj_u2"](H["2a"][i]), m["proj_u2"](H["2b"][i])
        L_R = T.infonce_cross(r1a, r2a)
        if "p1" in H:
            L_U1 = T.unified_u1(u1a, u1b, m["proj_u1"](H["p1"][i]), T.MINED_P[1], T.MINED_IDX[0], T.MINED_IDX[1], T.U1_FORM, T.NN_ALPHA,
                                T.MINED_IDX[2], parts=True)[0]
        else:
            L_U1 = T.nt_xent(u1a, u1b)
        L_U2 = T.nt_xent(u2a, u2b)
        X12 = F40.club_estimate(m["club_1"], m["fc_u1"](u1a), m["fc_r2"](r2a), cfg.get("fastclub", True))     # signed, no detach
        X21 = F40.club_estimate(m["club_2"], m["fc_u2"](u2a), m["fc_r1"](r1a), cfg.get("fastclub", True))
        CC = F40.club_estimate(m["club_cond"], cat(m["fcc_r1"](r1a), m["fcc_r1"](r1b)), cat(m["fcc_r2"](r2a), m["fcc_r2"](r2b)), cfg.get("fastclub", True))
        IC = m["infonce_cond"](cat(m["fci_u1"](u1a), m["fci_u1"](u1b)), cat(m["fci_u2"](u2a), m["fci_u2"](u2b)))
        lr_, l1, l2 = lam
        out.append({"R": lr_ * L_R / P, "RC": lr_ * beta * CC / P, "U1": l1 * L_U1 / P, "U2": l2 * L_U2 / P,
                    "X12": l1 * beta * X12 / P, "X21": l2 * beta * X21 / P, "IC": 0.5 * (l1 + l2) * IC / P,
                    "_raw": (float(L_R), float(L_U1), float(L_U2)), "_X12": float(X12), "_X21": float(X21), "_CC": float(CC), "_IC": float(IC)})
    return out


KEYS = ("R", "RC", "U1", "U2", "X12", "X21", "IC")


def backward(G, per_pref, norms=None):
    """grouped routed accumulation into .grad (one autograd.grad per group on the summed terms). norms: records ||grad|| of the
    U1 / X12 terms on the U1 adapters and of U2 / X21 on the U2 adapters (CLUB-to-SSL ratio monitoring)."""
    S = {}
    for d in per_pref:
        for g in KEYS:
            if g in d and torch.is_tensor(d[g]) and d[g].requires_grad:
                S[g] = d[g] if g not in S else S[g] + d[g]
    todo = list(S.items())
    for j, (g, t) in enumerate(todo):
        gs = torch.autograd.grad(t, G[g], retain_graph=j < len(todo) - 1, allow_unused=True)
        if norms is not None:
            for fam, src in (("U1ad", ("U1", "X12")), ("U2ad", ("U2", "X21"))):
                if g in src:
                    ids = {id(p) for p in G[fam]}
                    v = [x for p, x in zip(G[g], gs) if x is not None and id(p) in ids]
                    norms[f"{g}@{fam}"] = norms.get(f"{g}@{fam}", 0.0) + (float(torch.sqrt(sum((x.float() ** 2).sum() for x in v))) if v else 0.0)
        for p, x in zip(G[g], gs):
            if x is not None:
                p.grad = x.clone() if p.grad is None else p.grad + x


def critic_update(T, m, opt_c, views, prefs, cfg, device):
    """ONE critic step after the encoder step, on representations recomputed with the UPDATED encoder (no gradient into it);
    within-preference negatives: the three learning losses are averaged over the preferences."""
    with torch.no_grad():
        H = _reps(T, m, views, prefs, cfg, device, need_partner=False)
        Z = []
        for i in range(len(prefs)):
            r1a, r2a = m["proj_r1"](H["1a"][i]), m["proj_r2"](H["2a"][i]); r1b, r2b = m["proj_r1"](H["1b"][i]), m["proj_r2"](H["2b"][i])
            u1a, u2a = m["proj_u1"](H["1a"][i]), m["proj_u2"](H["2a"][i])
            Z.append((m["fc_u1"](u1a), m["fc_r2"](r2a), m["fc_u2"](u2a), m["fc_r1"](r1a),
                      torch.cat([m["fcc_r1"](r1a), m["fcc_r1"](r1b)], 1), torch.cat([m["fcc_r2"](r2a), m["fcc_r2"](r2b)], 1)))
    opt_c.zero_grad()
    tot = 0.0
    for z in Z:
        l = (F40.club_learning_loss(m["club_1"], z[0], z[1], True) + F40.club_learning_loss(m["club_2"], z[2], z[3], True)
             + F40.club_learning_loss(m["club_cond"], z[4], z[5], True)) / len(Z)
        l.backward(); tot += float(l)
    opt_c.step()
    return tot


def train_step(T, m, opt, opt_c, views, prefs, cfg, G, device):
    """encoder step (routed, grouped, preference chunks), AdamW step, THEN one critic step on recomputed representations."""
    opt.zero_grad()
    per, ch, norms = [], cfg.get("pref_chunk", 0) or len(prefs), {}
    for c0 in range(0, len(prefs), ch):
        pc = terms(T, m, views, prefs[c0:c0 + ch], cfg, device)
        for d in pc:
            for g in KEYS:
                d[g] = d[g] * (len(pc) / len(prefs))
        backward(G, pc, norms)
        per += [{k: (float(v) if torch.is_tensor(v) else v) for k, v in d.items()} for d in pc]
        del pc
    opt.step()
    crit = critic_update(T, m, opt_c, views, prefs, cfg, device)
    st = {k: sum(d[f"_{k}"] for d in per) / len(per) for k in ("X12", "X21", "CC", "IC")}
    for k in (1, 2):
        s_, c_ = norms.get(f"U{k}@U{k}ad", 0.0), norms.get(f"X{k}{3 - k}@U{k}ad", 0.0)
        st[f"club_ssl_ratio_ad_{k}"] = c_ / s_ if s_ > 0 else float("nan")
        st[f"club_grad_ad_{k}"], st[f"ssl_grad_ad_{k}"] = c_, s_
    loss = sum(d[g] for d in per for g in KEYS if g in d)
    raw = [sum(d["_raw"][i] for d in per) / len(per) for i in range(3)]
    return loss, raw, st, crit

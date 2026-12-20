"""Experiment 39, section 32: pre-launch checks of the CLUB variants in train_mb_v2.py (--exp39). Real batch, random model with
non-zero adapters. Prints PASS / FAIL per check and CLUB39 PASS at the end.
  1 schedule     real-data palora preferences == the synthetic STEER V2.0 implementation (common.schedule_prefs) at every step
  2 equivalence  --exp39 at its defaults (pref, base, const, no cap) gives the same routed gradients as the original STEER V2 path
  3 asymmetry    CLUB_k gradient (natural, before routing) never reaches r_k's head (it does reach R adapters via h_k); routed: base_k + U adapters_k +
                 u_k head (route base) / U adapters_k + u_k head only (route nobase); never the other modality
  4 indirect     route base: the CLUB gradient reaches the shared base (indirect path to r_k); route nobase: exactly zero there
  5 weighting    pref: no CLUB term at (1,0,0), only CLUB_1 at (0,1,0), coefficient 0.25 at (0.5,0.25,0.25); global: coefficient 1
  6 ramp         progressive alpha at prespecified fractions; epoch boundaries 20 / 60 of 200
  7 cap          beta_eff * ||g_C|| / ||g_U|| == c on U adapters after accumulation; beta_eff <= beta_max; beta_eff = 0 when g_U = 0;
                 per-preference caps vs the accumulated cap (reported, not assumed equal)
  8 critic-only  the critic step writes no encoder gradient; the encoder step writes no critic gradient
  9 warm-up      dry runs (humor, 10 epochs x 2 batches): warm-up off -> 0 critic updates in epoch 1, on -> 2
 10 resume       interrupted (stop after epoch 5, bundle every 5) + resumed run == uninterrupted run, bit-exact weights
    cd steer_v2/exp39_club_steering && python3 verify39.py [--dataset humor] [--skip-dry]
"""
import argparse
import os
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp31_real_world")]
import train_mb_v2 as TM                                          # noqa: E402
import common as Cm                                               # noqa: E402  (exp08 common, on sys.path via TM)
MB = TM.MB
FAIL = []


def ok(name, cond, info=""):
    print(f"  {'PASS' if cond else 'FAIL'}  {name} {info}", flush=True)
    if not cond:
        FAIL.append(name)


class A:                                                          # the argparse fields step_accumulate / apply_club read
    lam_club, loss_weight, club_cap, club_beta_max, club_route, club_weight = 0.25, "pref", 0.0, 0.25, "base", "pref"


def fam_of(G):
    F = {k: G[k] for k in ("base1", "base2", "U1ad", "U2ad", "U1head", "U2head")}
    enc_v, enc_t = TM._E
    F["R1ad"] = [p for n, p in enc_v.named_parameters() if any(k in n for k in ("A_r", "B_r"))]
    F["R2ad"] = [p for n, p in enc_t.named_parameters() if any(k in n for k in ("A_r", "B_r"))]
    F["R1head"], F["R2head"] = list(TM._H["v_r"].parameters()), list(TM._H["t_r"].parameters())
    return F


def reached(params_grad, F):
    return {f for f, ps in F.items() if any(params_grad.get(id(p)) is not None and float(params_grad[id(p)].abs().max()) > 0 for p in ps)}


def grads_of(models, views, prefs, G, a, club_split, cbuf):
    enc_v, enc_t, heads, cv, ct = models
    allp = [p for m in (enc_v, enc_t, *heads.values()) for p in m.parameters()]
    for p in allp:
        p.grad = None
    TM.step_accumulate(models, views, prefs, G, a, "exclusive", club_split=club_split, cbuf=cbuf)
    return {id(p): (p.grad.clone() if p.grad is not None else None) for p in allp}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", default="humor"); ap.add_argument("--skip-dry", action="store_true")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu"); args = ap.parse_args()
    dev = args.device
    # 1 schedule ------------------------------------------------------------------------------------------------------------
    grid = MB.simplex_grid(5); total = 1000; worst = 0.0
    for step in (0, 1, 7, 99, 100, 500, 998, 999):
        real = MB.anneal_simplex(grid, min(1.0, (step + 1) / total), 1.0 / 5.0, mode="power")      # train_mb_v2 palora branch
        syn = Cm.schedule_prefs("palora", grid, step, total)
        worst = max(worst, float(np.abs(np.array(real, float) - np.array(syn, float)).max()))
    ok("1 palora schedule == synthetic STEER V2.0", worst == 0.0, f"max |diff| {worst:.1e}")
    # model + batch ---------------------------------------------------------------------------------------------------------
    torch.manual_seed(0)
    models = TM.build(args.dataset, dev); enc_v, enc_t, heads, club_v, club_t = models
    TM._E, TM._H = (enc_v, enc_t), heads
    with torch.no_grad():
        for e in (enc_v, enc_t):
            for n, p in e.named_parameters():
                if any(k in n for k in TM.LORA_KEYS):
                    p.add_(0.05 * torch.randn_like(p))
    for m in (enc_v, enc_t, *heads.values(), club_v, club_t):
        m.eval()                                                  # dropout off: deterministic comparisons
    batch = next(iter(MB._ssl_loader(args.dataset, 32)))
    (aug1, aug2) = batch
    views = (aug1[0].float().to(dev), aug1[1].float().to(dev), aug2[0].float().to(dev), aug2[1].float().to(dev))
    G = TM.groups(enc_v, enc_t, heads); F = fam_of(G); a = A()
    oc = torch.optim.Adam(list(club_v.parameters()) + list(club_t.parameters()), lr=1e-3)   # fit the critics so CLUB > 0
    with torch.no_grad():
        feats = [(heads[f"{m}_u"](TM.fwd(e, x, 0.4, 0.3)), heads[f"{m}_r"](TM.fwd(e, x, 0.4, 0.3))) for m, e, x in (("v", enc_v, views[0]), ("t", enc_t, views[1]))]
    for _ in range(300):
        oc.zero_grad(); TM.critic_backward(club_v, *feats[0], 0); TM.critic_backward(club_t, *feats[1], 0); oc.step()
    cvals = [float(c(u_, r_)) for c, (u_, r_) in zip((club_v, club_t), feats)]
    print(f"        fitted critics: CLUB estimates {[round(x, 3) for x in cvals]}")
    prefs = [(1 / 3, 1 / 3, 1 / 3), (0.5, 0.25, 0.25), (0.0, 1.0, 0.0), (1.0, 0.0, 0.0), (0.25, 0.25, 0.5)]
    # 2 equivalence ---------------------------------------------------------------------------------------------------------
    allp = [p for m in (enc_v, enc_t, *heads.values()) for p in m.parameters()]
    for p in allp:
        p.grad = None
    TM.step_accumulate(models, views, prefs, G, a, "exclusive")
    g0 = {id(p): p.grad.clone() for p in allp if p.grad is not None}
    cbuf = {}
    for p in allp:
        p.grad = None
    TM.step_accumulate(models, views, prefs, G, a, "exclusive", club_split=dict(alpha=1.0, weight="pref", route="base"), cbuf=cbuf)
    TM.apply_club(G, cbuf, a, torch.optim.AdamW(allp))
    g1 = {id(p): p.grad.clone() for p in allp if p.grad is not None}
    rel = max(float((g0[k] - g1[k]).abs().max() / (g0[k].abs().max() + 1e-12)) for k in g0)
    ok("2 --exp39 defaults == STEER V2 gradients", set(g0) == set(g1) and rel < 1e-4, f"max relative diff {rel:.1e} over {len(g0)} tensors")
    # 3-5 per-preference routing / weighting -------------------------------------------------------------------------------
    for route in ("base", "nobase"):
        for lam in ((1, 0, 0), (0, 1, 0), (0, 0, 1), (0.5, 0.25, 0.25)):
            for weight in ("pref", "global"):
                cb = {}
                grads_of(models, views, [lam], G, a, dict(alpha=1.0, weight=weight, route=route), cb)
                r = reached(cb, F)
                want = set()
                for k in (1, 2):
                    if (lam[k] if weight == "pref" else 1.0) > 0:
                        want |= {f"U{k}head"} | ({f"U{k}ad"} if lam[k] > 0 else set()) | ({f"base{k}"} if route == "base" else set())
                        # (U adapters are scaled by lambda_Uk in forward_mix: at lambda_Uk = 0 nothing can reach them)
                ok(f"3/4/5 CLUB reach route={route} weight={weight} lam={lam}", r == want, f"reached {sorted(r)}")
    ex = []
    TM.objective_terms(enc_v, enc_t, heads, club_v, club_t, *views[:1], views[2], views[1], views[3], (0.5, 0.25, 0.25), 0.25, 0.1, False,
                       extra=ex, club_split=dict(alpha=1.0, weight="pref", route="base"))
    raw = [float(torch.clamp(c(h_u, h_r), min=0)) for c, h_u, h_r in
           ((club_v, heads["v_u"](TM.fwd(enc_v, views[0], 0.5, 0.25)), heads["v_r"](TM.fwd(enc_v, views[0], 0.5, 0.25))),
            (club_t, heads["t_u"](TM.fwd(enc_t, views[1], 0.5, 0.25)), heads["t_r"](TM.fwd(enc_t, views[1], 0.5, 0.25))))]
    ok("5 coefficient 0.25 at (0.5, 0.25, 0.25)", len(ex) == 2 and all(abs(float(t) - 0.25 * r_) < 1e-5 * max(1, r_) for (t, _), r_ in zip(ex, raw)),
       f"terms {[round(float(t), 5) for t, _ in ex]} vs 0.25 x {[round(x, 5) for x in raw]}")
    # natural (unrouted) reach of CLUB: r head and R adapters must get nothing (stop-gradient on r)
    ex = []
    TM.objective_terms(enc_v, enc_t, heads, club_v, club_t, views[0], views[2], views[1], views[3], (0.2, 0.4, 0.4), 0.25, 0.1, False,
                       extra=ex, club_split=dict(alpha=1.0, weight="pref", route="base"))
    allF = [p for ps in F.values() for p in ps]
    for (t, g), k in zip(ex, (1, 2)):
        gs = torch.autograd.grad(t, allF, retain_graph=True, allow_unused=True)
        nat = reached({id(p): x for p, x in zip(allF, gs)}, F)
        ok(f"3 stop-gradient: natural CLUB_{k} reach excludes the r_k head", f"R{k}head" not in nat and f"R{3 - k}head" not in nat, f"natural {sorted(nat)}")
        print(f"        note: unrouted, CLUB_{k} reaches R adapters via h_k = {f'R{k}ad' in nat} (indirect path; exclusive routing drops it, base keeps it)")
    # 6 ramp ----------------------------------------------------------------------------------------------------------------
    want = {0.0: 0, 0.1: 0, 0.15: 0.25, 0.2: 0.5, 0.3: 1, 0.5: 1, 1.0: 1}
    got = {t: TM.club_alpha("progressive", t) for t in want}
    ok("6 progressive alpha", all(abs(got[t] - w) < 1e-9 for t, w in want.items()) and TM.club_alpha("const", 0.0) == 1.0, f"{got}")
    ok("6 epoch boundaries (200 epochs)", TM.club_alpha("progressive", 20 / 200) == 0 and TM.club_alpha("progressive", 60 / 200) == 1
       and 0 < TM.club_alpha("progressive", 40 / 200) < 1)
    # 7 cap -----------------------------------------------------------------------------------------------------------------
    for c in (0.1, 0.3, 0.5):
        a.club_cap, a.club_beta_max = c, 100.0
        cb = {}
        grads_of(models, views, prefs, G, a, dict(alpha=1.0, weight="pref", route="base"), cb)
        gU = {k: TM._nrm(G[f"U{k}ad"], lambda p: p.grad) for k in (1, 2)}
        st = TM.apply_club(G, cb, a, torch.optim.AdamW(allp))
        ok(f"7 cap c={c}: accumulated ratio on U adapters == c", all(abs(st[f"ratio_ad_{k}"] - c) < 1e-4 for k in (1, 2)),
           f"ratios {[round(st['ratio_ad_' + str(k)], 5) for k in (1, 2)]} beta_eff {[round(st['beta_eff_' + str(k)], 5) for k in (1, 2)]}")
        # per-preference caps: cap each preference's own ratio, then accumulate -> the accumulated ratio is not c in general
        per = []
        for k in (1, 2):
            num = 0; den = 0
            sumU = None; sumC = None
            for lam in prefs:
                cbp = {}
                g = grads_of(models, views, [lam], G, a, dict(alpha=1.0, weight="pref", route="base"), cbp)
                u = torch.cat([g[id(p)].flatten() if g[id(p)] is not None else torch.zeros(p.numel(), device=dev) for p in G[f"U{k}ad"]])
                cc = torch.cat([cbp[id(p)].flatten() if id(p) in cbp else torch.zeros(p.numel(), device=dev) for p in G[f"U{k}ad"]])
                b = 0.0 if float(u.norm()) == 0 else c * float(u.norm()) / (float(cc.norm()) + 1e-12)
                sumU = u if sumU is None else sumU + u; sumC = b * cc if sumC is None else sumC + b * cc
            per.append(float(sumC.norm() / (sumU.norm() + 1e-12)))
        print(f"        per-preference capping then accumulation gives ratio {[round(x, 3) for x in per]} (not guaranteed = {c}); the trainer caps the accumulated gradient")
    a.club_cap, a.club_beta_max = 0.3, 1e-6
    cb = {}; grads_of(models, views, prefs, G, a, dict(alpha=1.0, weight="pref", route="base"), cb)
    st = TM.apply_club(G, cb, a, torch.optim.AdamW(allp))
    ok("7 beta_eff <= beta_max", all(st[f"beta_eff_{k}"] <= 1e-6 for k in (1, 2)))
    a.club_beta_max = 1.0; cb = {}
    grads_of(models, views, [(1.0, 0.0, 0.0)], G, a, dict(alpha=1.0, weight="global", route="base"), cb)
    st = TM.apply_club(G, cb, a, torch.optim.AdamW(allp))
    ok("7 beta_eff = 0 when the unique gradient is 0 (global CLUB at the R vertex)", all(st[f"beta_eff_{k}"] == 0 for k in (1, 2)), f"{st}")
    a.club_cap, a.club_beta_max = 0.0, 0.25
    # 8 critic-only / encoder-only ------------------------------------------------------------------------------------------
    for p in allp + list(club_v.parameters()):
        p.grad = None
    with torch.no_grad():
        h = TM.fwd(enc_v, views[0], 1 / 3, 1 / 3); u, r = heads["v_u"](h), heads["v_r"](h)
    TM.critic_backward(club_v, u, r, 16)
    ok("8 critic step writes no encoder / head gradient", all(p.grad is None for p in allp) and any(p.grad is not None for p in club_v.parameters()))
    for p in list(club_v.parameters()) + list(club_t.parameters()):
        p.grad = None
    grads_of(models, views, prefs, G, a, dict(alpha=1.0, weight="pref", route="base"), {})
    ok("8 encoder step writes no critic gradient", all(p.grad is None for p in list(club_v.parameters()) + list(club_t.parameters())))
    # 9-10 dry runs through main() ------------------------------------------------------------------------------------------
    if not args.skip_dry:
        import json
        with tempfile.TemporaryDirectory(dir=os.environ.get("CLAUDE_JOB_DIR", None) and os.path.join(os.environ["CLAUDE_JOB_DIR"], "tmp")) as d:
            def run(tag, *extra):
                sys.argv = ["train_mb_v2.py", "--dataset", args.dataset, "--seed", "0", "--epochs", "10", "--max-batches", "2", "--batch-size", "32",
                            "--anneal-schedule", "palora", "--exp39", "--ckpt-root", d, "--tag", tag, "--device", dev, *extra]
                TM.main()
                return os.path.join(d, args.dataset, f"steerv2_exclusive_pref_lc0.25{tag}_seed0")
            lg = {w: json.load(open(os.path.join(run(f"_w{w}", "--club-ramp", "progressive", "--critic-warmup", w), "train_log.json")))
                  for w in ("off", "on")}
            ok("9 warm-up off: no critic update while alpha = 0; on: critic trained",
               lg["off"][0]["critic_steps_active"] == 0 and lg["on"][0]["critic_steps_active"] == 2 and lg["off"][-1]["club_alpha"] == 1.0,
               f"epoch-1 critic steps off/on = {lg['off'][0]['critic_steps_active']}/{lg['on'][0]['critic_steps_active']}, "
               f"alpha by epoch {[round(r['club_alpha'], 3) for r in lg['on']]}")
            cap = run("_full", "--club-ramp", "progressive", "--club-cap", "0.3", "--club-beta-max", "5")
            run("_int", "--club-ramp", "progressive", "--club-cap", "0.3", "--club-beta-max", "5", "--ckpt-every", "5", "--stop-after-epoch", "5")
            intr = run("_int", "--club-ramp", "progressive", "--club-cap", "0.3", "--club-beta-max", "5", "--ckpt-every", "5")
            diff = max(float((torch.load(os.path.join(cap, f), map_location="cpu")[k] - torch.load(os.path.join(intr, f), map_location="cpu")[k]).abs().max())
                       for f in ("enc_v.pth", "enc_t.pth", "proj_v_u.pth", "club_v.pth") for k in torch.load(os.path.join(cap, f), map_location="cpu"))
            ok("10 interrupted + resumed == uninterrupted (weights incl. critic)", diff == 0.0, f"max |diff| {diff:.1e}")
            last = json.load(open(os.path.join(cap, "train_log.json")))[-1]
            print("        logged keys (last epoch):", {k: round(v, 3) for k, v in last.items() if k.startswith(("beta_eff", "ratio_", "upd_ratio", "club_alpha")) and not k.endswith("_steps")})
    print("CLUB39 PASS" if not FAIL else f"CLUB39 FAIL ({len(FAIL)}): {FAIL}")


if __name__ == "__main__":
    main()

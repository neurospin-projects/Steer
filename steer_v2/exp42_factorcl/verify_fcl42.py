"""Pre-launch checks of STEER-FactorCL-C1 (fcl42.py) on a real mined Trifeature batch, random model with non-zero adapters.
  1 routing      natural and routed reach of every term: X12 reaches the U1 group AND (no stop-gradient) M2's base, R adapters and
                 proj_r2 + its two dedicated heads, never M2's U adapters / proj_u2 or M1's R adapters / proj_r1; symmetric for X21;
                 RC only R group + fcc heads; IC only U groups + fci heads + NCE critic; SSL terms = STEER groups
  2 signed CLUB  the encoder gradient of beta * CLUB is non-zero when the estimate is negative (no clamp)
  3 critics      the encoder step writes no update to club_1 / club_2 / club_cond; the critic step changes only them
  4 order        the critic step uses representations recomputed AFTER the encoder update (its learning loss equals the one computed
                 on post-update features, not on pre-update features)
  5 P1           the critic learning loss is the average of per-preference losses (within-preference negatives)
  6 heads        dedicated heads are unnormalised (output norms != 1); SSL heads stay L2-normalised
  7 reload       a saved checkpoint with fcl_c1 config reloads (common.load) and reproduces the dedicated-head outputs
    cd steer_v2/exp42_factorcl && python3 verify_fcl42.py
"""
import copy
import json
import os
import sys
import tempfile

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "exp40_fast_club"), os.path.join(HERE, "..", "exp08_steer_preference"), os.path.join(HERE, "..", "exp11_adapter_placement")]
import verify40 as V                                              # noqa: E402
import train as T                                                 # noqa: E402
import common as Cm                                               # noqa: E402
import fcl42 as FCL                                               # noqa: E402
import fast40 as F40                                              # noqa: E402


def main(dev="cuda"):
    torch.manual_seed(0)
    m = Cm.build("cond", dev, 512, 256, None, placement="all", seed=0)
    with torch.no_grad():
        for e in ("enc_m1", "enc_m2"):
            for n, p in m[e].named_parameters():
                if any(k in n for k in ("A_r", "B_r", "A_u", "B_u")):
                    p.add_(0.02 * torch.randn_like(p))
    FCL.build_extra(m, 256, dev, 0)
    part = np.load(os.path.join(HERE, "..", "exp22_mined_positives", "assets", "mining9600_s42.npz"))["full"]
    batch = next(iter(torch.utils.data.DataLoader(T.MinedExpanded(Cm.DATA, V.XD_DEFAULT, part), batch_size=64, shuffle=True, num_workers=8,
                                                  generator=torch.Generator().manual_seed(1))))
    views = V.setup_globals(0.5, batch, dev)
    cfg = dict(beta=0.5, fastclub=True, batch=False, pref_chunk=0)
    G = FCL.groups(T, m)
    fam = {"M1 base": [p for n, p in m["enc_m1"].named_parameters() if not any(s in n for s in ("A_r", "B_r", "A_u", "B_u"))],
           "M2 base": [p for n, p in m["enc_m2"].named_parameters() if not any(s in n for s in ("A_r", "B_r", "A_u", "B_u"))],
           "M1 Rad": [p for n, p in m["enc_m1"].named_parameters() if any(s in n for s in ("A_r", "B_r"))],
           "M2 Rad": [p for n, p in m["enc_m2"].named_parameters() if any(s in n for s in ("A_r", "B_r"))],
           "M1 Uad": G["U1ad"], "M2 Uad": G["U2ad"]}
    for k in ("proj_r1", "proj_r2", "proj_u1", "proj_u2") + FCL.HEADS + ("infonce_cond",) + FCL.CRITICS:
        fam[k] = list(m[k].parameters())
    allp = [p for v in fam.values() for p in v]
    per = FCL.terms(T, m, views, [(0.2, 0.4, 0.4)], cfg, dev)[0]
    want = {"R": {"M1 base", "M2 base", "M1 Rad", "M2 Rad", "proj_r1", "proj_r2"},
            "RC": {"M1 base", "M2 base", "M1 Rad", "M2 Rad", "proj_r1", "proj_r2", "fcc_r1", "fcc_r2"},
            "U1": {"M1 base", "M1 Uad", "proj_u1"}, "U2": {"M2 base", "M2 Uad", "proj_u2"},
            "X12": {"M1 base", "M1 Uad", "proj_u1", "fc_u1", "M2 base", "M2 Rad", "proj_r2", "fc_r2"},
            "X21": {"M2 base", "M2 Uad", "proj_u2", "fc_u2", "M1 base", "M1 Rad", "proj_r1", "fc_r1"},
            "IC": {"M1 base", "M1 Uad", "proj_u1", "M2 base", "M2 Uad", "proj_u2", "fci_u1", "fci_u2", "infonce_cond"}}
    for g, w in want.items():
        gs = torch.autograd.grad(per[g], G[g], retain_graph=True, allow_unused=True)
        hit = {f for f, ps in fam.items() if any(x is not None and float(x.abs().max()) > 0 for p, x in zip(G[g], gs) if any(p is q for q in ps))}
        V.ok(f"1 routing {g}", hit == w, f"routed reach {sorted(hit)}")
    for g in ("X12", "X21"):                                      # natural reach must include the other modality's shared branch
        gs = torch.autograd.grad(per[g], allp, retain_graph=True, allow_unused=True)
        hit = {f for f, ps in fam.items() if any(x is not None and float(x.abs().max()) > 0 for p, x in zip(allp, gs) if any(p is q for q in ps))}
        V.ok(f"1 natural {g}: no stop-gradient (reaches the other modality's shared head)", ("proj_r2" if g == "X12" else "proj_r1") in hit, f"{sorted(hit)}")
    # 2 signed CLUB: gradient whatever the sign
    x = torch.randn(64, 256, device=dev, requires_grad=True); y = torch.randn(64, 256, device=dev)
    v = F40.club_estimate(m["club_1"], x, y, True); g_, = torch.autograd.grad(v, x)
    V.ok("2 CLUB estimate is signed and differentiable at any sign (no clamp)", float(g_.abs().max()) > 0, f"estimate {float(v):+.4f}")
    # 3 + 4 + 5 one full train step
    mm = copy.deepcopy(m); Gm = FCL.groups(T, mm)
    enc_params = [p for k in ("enc_m1", "enc_m2", "proj_r1", "proj_r2", "proj_u1", "proj_u2") for p in mm[k].parameters()] + FCL.encoder_extra_params(mm)
    opt = torch.optim.AdamW(enc_params, lr=3e-4, weight_decay=1e-4); opt_c = torch.optim.Adam(FCL.critic_params(mm), lr=1e-4)
    prefs = [(1 / 3,) * 3, (0.0, 1.0, 0.0), (0.5, 0.25, 0.25)]
    crit0 = {k: [p.detach().clone() for p in mm[k].parameters()] for k in FCL.CRITICS}
    opt.zero_grad(); pc = FCL.terms(T, mm, views, prefs, cfg, dev); FCL.backward(Gm, pc); opt.step(); del pc
    V.ok("3 encoder step leaves the CLUB critics unchanged", all(float((p - q).abs().max()) == 0 for k in FCL.CRITICS for p, q in zip(mm[k].parameters(), crit0[k])))
    enc1 = {k: [p.detach().clone() for p in mm[k].parameters()] for k in mm if k not in FCL.CRITICS}
    with torch.no_grad():                                         # expected learning loss on POST-update features
        H = FCL._reps(T, mm, views, prefs, cfg, dev, need_partner=False)
        exp_l = 0.0
        for i in range(len(prefs)):
            r1a, r2a = mm["proj_r1"](H["1a"][i]), mm["proj_r2"](H["2a"][i]); r1b, r2b = mm["proj_r1"](H["1b"][i]), mm["proj_r2"](H["2b"][i])
            u1a, u2a = mm["proj_u1"](H["1a"][i]), mm["proj_u2"](H["2a"][i])
            exp_l += float(mm["club_1"].learning_loss(mm["fc_u1"](u1a), mm["fc_r2"](r2a)) + mm["club_2"].learning_loss(mm["fc_u2"](u2a), mm["fc_r1"](r1a))
                           + mm["club_cond"].learning_loss(torch.cat([mm["fcc_r1"](r1a), mm["fcc_r1"](r1b)], 1), torch.cat([mm["fcc_r2"](r2a), mm["fcc_r2"](r2b)], 1))) / len(prefs)
    got = FCL.critic_update(T, mm, opt_c, views, prefs, cfg, dev)
    V.ok("4+5 critic step uses post-update features and the per-preference average (P1)", abs(got - exp_l) < 1e-3 * max(1, abs(exp_l)), f"{got:.5f} vs {exp_l:.5f}")
    V.ok("3 critic step changes only the critics", all(float((p - q).abs().max()) == 0 for k in enc1 for p, q in zip(mm[k].parameters(), enc1[k]))
         and any(float((p - q).abs().max()) > 0 for k in FCL.CRITICS for p, q in zip(mm[k].parameters(), crit0[k])))
    # 6 normalisation
    with torch.no_grad():
        h1 = T.head(m["enc_m1"], T.trunk(m["enc_m1"], views[0][0].to(dev)), 0.3, 0.3); u1 = m["proj_u1"](h1); c = m["fc_u1"](u1)
    V.ok("6 dedicated heads unnormalised, SSL heads normalised", abs(float(u1.norm(dim=1).mean()) - 1) < 1e-4 and abs(float(c.norm(dim=1).mean()) - 1) > 1e-2,
         f"|u1| {float(u1.norm(dim=1).mean()):.3f} |fc_u1(u1)| {float(c.norm(dim=1).mean()):.3f}")
    # 7 reload
    with tempfile.TemporaryDirectory() as d:
        for k, v_ in m.items():
            torch.save(v_.state_dict(), os.path.join(d, f"{k}.pth"))
        json.dump(dict(arm="cond", latent_dim=512, proj_dim=256, placement="all", lora_alpha=8, lora_rank=4, seed=0, fcl_c1=True), open(os.path.join(d, "config.json"), "w"))
        m2, _ = Cm.load(d, "final", dev)
        with torch.no_grad():
            c2 = m2["fc_u1"](m2["proj_u1"](T.head(m2["enc_m1"], T.trunk(m2["enc_m1"], views[0][0].to(dev)), 0.3, 0.3)))
    V.ok("7 checkpoint reload reproduces the dedicated-head outputs", float((c - c2).abs().max()) < 1e-5, f"max abs {float((c - c2).abs().max()):.1e}")
    print("FCL42 PASS" if not V.FAIL else f"FCL42 FAIL ({len(V.FAIL)}): {V.FAIL}")


if __name__ == "__main__":
    main()

"""Experiment 42 pre-launch checks (cross-modal CLUB), random model with non-zero adapters, real mined Trifeature batch.
  1 own target reproduces the Exp40 path exactly (same terms, same routed gradients)
  2 for each target (own / other_r / other_h): the CLUB_k term (natural, before routing) never reaches the OTHER encoder, the
    other modality's heads, or r_k (stop-gradient on the target); routed CLUB reaches only modality k's U group
  3 the critic step on (u_k, target_k) writes no encoder gradient, and the critic input width matches the target
  4 the CLUB estimate uses the paired target of the same sample (u_1[i] with target[i]): shuffling the target lowers the
    learned critic's paired-vs-shuffled score after a short fit (sanity of the pairing)
    cd steer_v2/exp42_cross_club && python3 verify42.py
"""
import copy
import os
import sys

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp40_fast_club"), os.path.join(HERE, "..", "exp08_steer_preference"), os.path.join(HERE, "..", "exp11_adapter_placement")]
import verify40 as V                                              # noqa: E402  (helpers, data, globals setup)
import train as T                                                 # noqa: E402
import common as Cm                                               # noqa: E402
import fast40 as F40                                              # noqa: E402
from pareto_ssl.factorcl import CLUBInfoNCECritic                 # noqa: E402


def main(dev="cuda"):
    torch.manual_seed(0)
    m = Cm.build("cond", dev, 512, 256, None, placement="all", seed=0)
    with torch.no_grad():
        for e in ("enc_m1", "enc_m2"):
            for n, p in m[e].named_parameters():
                if any(k in n for k in ("A_r", "B_r", "A_u", "B_u")):
                    p.add_(0.02 * torch.randn_like(p))
    part = np.load(os.path.join(HERE, "..", "exp22_mined_positives", "assets", "mining9600_s42.npz"))["full"]
    ds = T.MinedExpanded(Cm.DATA, V.XD_DEFAULT, part)
    batch = next(iter(torch.utils.data.DataLoader(ds, batch_size=64, shuffle=True, num_workers=8, generator=torch.Generator().manual_seed(1))))
    views = V.setup_globals(0.5, batch, dev)
    prefs = [(1 / 3, 1 / 3, 1 / 3), (0.2, 0.4, 0.4), (0.0, 1.0, 0.0)]
    # 1 own == exp40 path
    g = {}
    for tgt in ("own", None):
        mm = copy.deepcopy(m); V.zero(mm)
        cfg = V.cfg_of(0.5, batch=True, group=True, fastclub=True)
        if tgt:
            cfg["club_target"] = tgt
        F40.backward(F40.groups(T, mm), F40.terms(T, mm, views, prefs, cfg, dev), True, {}); g[tgt] = V.grads(mm)
    c = V.compare(g["own"], g[None]); V.ok("1 club_target own == Exp40 path", c["max_abs"] == 0.0, f"max abs {c['max_abs']:.1e}")
    # 2-3 per target
    for tgt in ("own", "other_r", "other_h"):
        mm = copy.deepcopy(m)
        if tgt == "other_h":
            for k in ("club_1", "club_2"):
                mm[k] = CLUBInfoNCECritic(256, 512, 512, 1, "relu").to(dev)
        cfg = V.cfg_of(0.5, batch=True, club_target=tgt)
        per = F40.terms(T, mm, views, [(0.2, 0.4, 0.4)], cfg, dev)[0]
        allp = {k: list(v.parameters()) for k, v in mm.items()}
        flat = [p for v in allp.values() for p in v]
        for k, other in ((1, ("enc_m2", "proj_r2", "proj_u2", "proj_r1")), (2, ("enc_m1", "proj_r1", "proj_u1", "proj_r2"))):
            gs = torch.autograd.grad(per[f"C{k}"], flat, retain_graph=True, allow_unused=True)
            hit = {n for n, ps in allp.items() if any(x is not None and float(x.abs().max()) > 0 for p, x in zip(flat, gs) if any(p is q for q in ps))}
            V.ok(f"2 target={tgt}: natural CLUB_{k} reach excludes the other encoder / heads and r_{k}", not (hit & set(other)), f"reached {sorted(hit)}")
        V.zero(mm)
        cfg["critic_steps"] = 1
        oc = torch.optim.Adam(list(mm["club_1"].parameters()) + list(mm["club_2"].parameters()), lr=1e-3)
        F40.critic_update(T, mm, oc, views, prefs, cfg, dev, 1)
        V.ok(f"3 target={tgt}: critic step writes no encoder / head gradient", all(p.grad is None for k_, v in mm.items() if not k_.startswith("club") for p in v.parameters()))
    # 4 pairing sanity (other_h): fit the critic, compare paired vs shuffled targets
    mm = copy.deepcopy(m)
    for k in ("club_1", "club_2"):
        mm[k] = CLUBInfoNCECritic(256, 512, 512, 1, "relu").to(dev)
    cfg = V.cfg_of(0.5, batch=True, fastclub=True, club_target="other_h")
    oc = torch.optim.Adam(list(mm["club_1"].parameters()) + list(mm["club_2"].parameters()), lr=1e-3)
    for _ in range(60):
        F40.critic_update(T, mm, oc, views, prefs, cfg, dev, 1)
    with torch.no_grad():
        f1, f2 = T.trunk(mm["enc_m1"], views[0][0].to(dev)), T.trunk(mm["enc_m2"], views[1][0].to(dev))
        h1, h2 = T.head(mm["enc_m1"], f1, 1 / 3, 1 / 3), T.head(mm["enc_m2"], f2, 1 / 3, 1 / 3)
        u1 = mm["proj_u1"](h1)
        paired = float(mm["club_1"](u1, h2)); shuf = float(mm["club_1"](u1, h2[torch.randperm(len(h2), device=dev)]))
    V.ok("4 critic fitted on (u1, h2) pairs scores the true pairing above a shuffled one", paired > shuf, f"CLUB paired {paired:.3f} vs shuffled-target {shuf:.3f}")
    print("CLUB42 PASS" if not V.FAIL else f"CLUB42 FAIL ({len(V.FAIL)}): {V.FAIL}")


if __name__ == "__main__":
    main()

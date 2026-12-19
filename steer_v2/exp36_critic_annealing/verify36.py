"""Experiment 36, section 12: numerical check of the alternating optimisation in train_mb_v2 (one real batch, dropout off).
  1. critic updates (K = 3, the trainer's loop) change ONLY the critics: encoder / adapter / head parameters bit-identical
  2. the encoder update (step_accumulate + AdamW step) leaves the critics bit-identical
  3. the CLUB term still differentiates through the critic into u_k and the U adapters (representations NOT detached):
     the routed CLUB gradient into M1's U adapters is non-zero, and the routed encoder step writes no critic gradient
    python3 steer_v2/exp36_critic_annealing/verify36.py --dataset avmnist
"""
import argparse
import copy
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "exp31_real_world"))
import train_mb_v2 as T                                      # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--dataset", default="avmnist"); ap.add_argument("--device", default="cuda"); a = ap.parse_args()
torch.manual_seed(0)
models = T.build(a.dataset, a.device); ev, et, heads, cv, ct = models
with torch.no_grad():
    for e in (ev, et):
        for n, p in e.named_parameters():
            if any(k in n for k in T.LORA_KEYS):
                p.add_(0.05 * torch.randn_like(p))
for m in (ev, et, *heads.values(), cv, ct):
    m.eval()
G = T.groups(ev, et, heads)
enc_p = [p for m in (ev, et, *heads.values()) for p in m.parameters()]
crit_p = list(cv.parameters()) + list(ct.parameters())
opt = torch.optim.AdamW([{"params": [p for e in (ev, et) for p in e.parameters()]}, {"params": [p for h in heads.values() for p in h.parameters()]}], lr=3e-4, weight_decay=1e-4)
opt_c = torch.optim.Adam(crit_p, lr=3e-4)
a1, a2 = next(iter(T.MB._ssl_loader(a.dataset, 32, num_workers=0)))
v_a, t_a, v_b, t_b = (x.float().to(a.device) for x in (a1[0], a1[1], a2[0], a2[1]))
prefs = T.MB.simplex_grid(5)
class A_: lam_club = 0.25; loss_weight = "pref"
snap = lambda ps: [p.detach().clone() for p in ps]                                     # noqa: E731
same = lambda x, y: max(float((p - q).abs().max()) for p, q in zip(x, y))              # noqa: E731
# 1. K = 3 critic updates exactly as the trainer does them
e0, c0 = snap(enc_p), snap(crit_p)
with torch.no_grad():
    U, Rr, U2, R2 = [], [], [], []
    for w_r, w_u1, w_u2 in prefs:
        hv, ht = T.fwd(ev, v_a, w_r, w_u1), T.fwd(et, t_a, w_r, w_u2)
        U.append(heads["v_u"](hv)); Rr.append(heads["v_r"](hv)); U2.append(heads["t_u"](ht)); R2.append(heads["t_r"](ht))
U, Rr, U2, R2 = torch.cat(U), torch.cat(Rr), torch.cat(U2), torch.cat(R2)
for _ in range(3):
    opt_c.zero_grad(); T.critic_backward(cv, U, Rr, 128); T.critic_backward(ct, U2, R2, 128)
    torch.nn.utils.clip_grad_norm_(crit_p, 1.0); opt_c.step()
print(f"1. after 3 critic updates: max |encoder/head change| = {same(enc_p, e0):.1e} (must be 0); max |critic change| = {same(crit_p, c0):.1e} (must be > 0)")
ok1 = same(enc_p, e0) == 0 and same(crit_p, c0) > 0
# 3. the CLUB term reaches the U adapters through the critic's input, and gives the critic no gradient
hv = T.fwd(ev, v_a, 1 / 3, 1 / 3); u, r = heads["v_u"](hv), heads["v_r"](hv)
club = (1 / 3) * 0.25 * torch.clamp(cv(u, r.detach()), min=0.0)
uad = [p for n, p in ev.named_parameters() if "A_u" in n or "B_u" in n]
g_u = torch.autograd.grad(club, uad, retain_graph=True, allow_unused=True)
n_u = sum(float(x.norm()) for x in g_u if x is not None)
print(f"3. routed CLUB gradient into M1 U adapters: norm {n_u:.3e} (must be > 0, i.e. the representation is not detached)")
ok3 = n_u > 0
# 2. the encoder update leaves the critics unchanged
c1 = snap(crit_p)
for p in enc_p + crit_p:
    p.grad = None
T.step_accumulate(models, (v_a, t_a, v_b, t_b), prefs, G, A_, "exclusive")
crit_grad = max((float(p.grad.abs().max()) if p.grad is not None else 0.0) for p in crit_p)
opt.step()
print(f"2. encoder step: max |critic change| = {same(crit_p, c1):.1e} (must be 0); critic .grad written by the routed step = {crit_grad:.1e} (must be 0)")
ok2 = same(crit_p, c1) == 0 and crit_grad == 0
print("ALTERNATION PASS" if ok1 and ok2 and ok3 else "ALTERNATION FAIL")

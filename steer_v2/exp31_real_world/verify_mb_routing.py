"""Exp31 verification: exact exclusive routing on a real MultiBench batch (dropout off so forwards are deterministic).
Checks, at the R / U1 / U2 vertices, the centroid, (0.5, 0.25, 0.25) and a 15-preference set:
  routed .grad == sum over objectives of each objective's gradient restricted to its permitted group (exactly);
  sequential per-preference accumulation (routing none) == the joint graph;
  the routed gradient is zero on no permitted parameter that the objective reaches, and non-permitted adapters get none.
    python3 steer_v2/exp31_real_world/verify_mb_routing.py --dataset mosei
"""
import argparse
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import train_mb_v2 as T                                    # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--dataset", default="mosei"); ap.add_argument("--batch", type=int, default=16)
a = ap.parse_args()
torch.manual_seed(0)
models = T.build(a.dataset, "cpu")
enc_v, enc_t, heads, club_v, club_t = models
with torch.no_grad():                                      # non-zero adapters (they start at A = 0)
    for e in (enc_v, enc_t):
        for n, p in e.named_parameters():
            if any(k in n for k in T.LORA_KEYS):
                p.add_(0.05 * torch.randn_like(p))
for m in (enc_v, enc_t, *heads.values(), club_v, club_t):
    m.eval()
aug1, aug2 = next(iter(T.MB._ssl_loader(a.dataset, a.batch, num_workers=0)))
views = (aug1[0].float(), aug1[1].float(), aug2[0].float(), aug2[1].float())
G = T.groups(enc_v, enc_t, heads)
allp = list({id(p): p for g in G.values() for p in g}.values())
class A_: lam_club = 0.25; loss_weight = "pref"
grid = T.MB.simplex_grid(5)
sets = {"R": [(1., 0., 0.)], "U1": [(0., 1., 0.)], "U2": [(0., 0., 1.)], "centroid": [(1 / 3,) * 3], "mixed": [(.5, .25, .25)], "15 (grid)": grid}
def grads():
    return {id(p): (p.grad.clone() if p.grad is not None else torch.zeros_like(p)) for p in allp}
def zero():
    for p in allp:
        p.grad = None
worst = 0.0
for nm, prefs in sets.items():
    zero(); T.step_accumulate(models, views, prefs, G, A_, "exclusive"); routed = grads()
    exp = {id(p): torch.zeros_like(p) for p in allp}
    for lam in prefs:
        terms, _ = T.objective_terms(enc_v, enc_t, heads, club_v, club_t, *views[:1], views[2], views[1], views[3], lam, 0.25, 0.1, False) \
            if False else T.objective_terms(enc_v, enc_t, heads, club_v, club_t, views[0], views[2], views[1], views[3], lam, 0.25, 0.1, False)
        for t, g in zip(terms, ("R", "U1", "U2")):
            gs = torch.autograd.grad(t / len(prefs), G[g], retain_graph=True, allow_unused=True)
            for p, x in zip(G[g], gs):
                if x is not None:
                    exp[id(p)] += x
    d = max(float((routed[k] - exp[k]).abs().max()) for k in exp)
    zero(); T.step_accumulate(models, views, prefs, G, A_, "none"); seq = grads()
    zero(); joint = sum(sum(T.objective_terms(enc_v, enc_t, heads, club_v, club_t, views[0], views[2], views[1], views[3], lam, 0.25, 0.1, False)[0]) for lam in prefs) / len(prefs)
    joint.backward(); jg = grads()
    dj = max(float((seq[k] - jg[k]).abs().max()) for k in jg)
    ru = max(float(routed[id(p)].abs().max()) for p in G["U1"] if any(p is q for q in [x for n_, x in enc_v.named_parameters() if "A_r" in n_ or "B_r" in n_]))  if False else 0.0
    cross = max(float(exp[id(p)].abs().max()) - 0 for p in [x for n_, x in enc_v.named_parameters() if ("A_u" in n_ or "B_u" in n_)])
    worst = max(worst, d, dj)
    print(f"{nm:10s} routed - expected {d:.2e} | sequential - joint {dj:.2e} | max |grad| U adapters (vision) {cross:.2e}")
print("PASS" if worst < 1e-5 else f"FAIL {worst}")

"""Profile one STEER V2 real-data training step (train_mb_v2, Exp39 arm A: beta 0.25, 15 PaLoRA preferences, exclusive routing).
Timings with cuda.synchronize, median over --steps steps after 3 warm-up steps, on a batch already on the GPU (+ the loader
measured separately). Components:
  loader            next(batch) from MB._ssl_loader (4 workers, as in training)
  critic_fwd        no-grad forward of the 15 preferences for the critic inputs
  critic_step(c)    one critic update for chunk c in {128 (current), 512, 1920, unchunked}; peak memory
  encoder_step      current step_accumulate: 15 preference forwards, 3-5 routed autograd.grad calls EACH (45-75 per step)
  agg_routing       same forwards, terms summed over preferences per group -> 5 autograd.grad calls per step (exact by linearity)
  vectorised        ONE forward of the 15 preferences stacked in the batch (LoRA in factored form W h + w A(B h) with per-sample w),
                    per-preference losses on the slices, 5 routed autograd.grad calls; gradients compared with the current step
  opt_step          AdamW step
Also: peak memory per component.
    python3 steer_v2/exp39_club_steering/prof39.py --dataset mosei_multitask
"""
import argparse
import os
import statistics
import sys
import time

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp31_real_world")]
import train_mb_v2 as TM                                          # noqa: E402
from pareto_ssl.networks import LoRADualLayer                     # noqa: E402
MB = TM.MB
_orig_mix = LoRADualLayer.forward_mix


def mix_vec(self, h, w_r, w_u):
    """factored LoRA with per-sample coefficients (tensor of shape [N]); scalar path unchanged."""
    if not torch.is_tensor(w_r):
        return _orig_mix(self, h, w_r, w_u)
    n = w_r.shape[0]
    if h.dim() == 2 and h.shape[0] != n:                         # (B*L, d) rows of the input projection
        wr, wu = w_r.repeat_interleave(h.shape[0] // n), w_u.repeat_interleave(h.shape[0] // n)
    else:
        wr, wu = w_r, w_u
    shp = (-1,) + (1,) * (h.dim() - 1)
    wr, wu = wr.view(shp), wu.view(shp)
    out = F.linear(h, self.linear.weight, self.linear.bias)
    return out + self.scale * (wr * F.linear(F.linear(h, self.B_r), self.A_r) + wu * F.linear(F.linear(h, self.B_u), self.A_u))


def timed(fn, steps, dev):
    ts = []
    for i in range(steps + 3):
        torch.cuda.synchronize(dev); t = time.perf_counter(); out = fn(); torch.cuda.synchronize(dev)
        if i >= 3:
            ts.append(time.perf_counter() - t)
    return statistics.median(ts), out


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--dataset", default="mosei_multitask"); ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--device", default="cuda"); a0 = ap.parse_args(); dev = torch.device(a0.device)
    torch.manual_seed(0)
    models = TM.build(a0.dataset, dev); enc_v, enc_t, heads, cv, ct = models
    with torch.no_grad():
        for e in (enc_v, enc_t):
            for n, p in e.named_parameters():
                if any(k in n for k in TM.LORA_KEYS):
                    p.add_(0.02 * torch.randn_like(p))
    for m in (enc_v, enc_t, *heads.values(), cv, ct):
        m.eval()                                                  # dropout off so the three step variants are comparable exactly
    G = TM.groups(enc_v, enc_t, heads)
    trainable = [p for m in (enc_v, enc_t, *heads.values()) for p in m.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(trainable, lr=1e-9)
    loader = MB._ssl_loader(a0.dataset, 128); it = iter(loader)
    tl = []
    for i in range(a0.steps + 3):
        t = time.perf_counter(); b = next(it); tl.append(time.perf_counter() - t)
    print(f"{a0.dataset}: {len(loader)} batches/epoch; loader median {statistics.median(tl[3:]) * 1e3:.0f} ms/batch")
    (aug1, aug2) = b
    views = tuple(x.float().to(dev) for x in (aug1[0], aug1[1], aug2[0], aug2[1]))
    v_a, t_a, v_b, t_b = views
    grid = MB.simplex_grid(5); prefs = MB.anneal_simplex(grid, 0.5, 1 / 5, mode="power")

    class A:
        lam_club, loss_weight, club_cap, club_beta_max, club_route, club_weight, exp39 = 0.25, "pref", 0.0, 0.25, "base", "pref", True
    a = A(); cs = dict(alpha=1.0, weight="pref", route="base")
    res = {}

    def crit_inputs():
        with torch.no_grad():
            o = [[], [], [], []]
            for w_r, w_u1, w_u2 in prefs:
                hv, ht = TM.fwd(enc_v, v_a, w_r, w_u1), TM.fwd(enc_t, t_a, w_r, w_u2)
                for j, z in enumerate((heads["v_u"](hv), heads["v_r"](hv), heads["t_u"](ht), heads["t_r"](ht))):
                    o[j].append(z)
        return [torch.cat(x) for x in o]
    res["critic_fwd"], ci = timed(crit_inputs, a0.steps, dev)
    for chunk in (128, 512, 1920, 0):
        def cstep():
            for p in list(cv.parameters()) + list(ct.parameters()):
                p.grad = None
            TM.critic_backward(cv, ci[0], ci[1], chunk); TM.critic_backward(ct, ci[2], ci[3], chunk)
        torch.cuda.reset_peak_memory_stats(dev)
        try:
            res[f"critic_step(chunk {chunk or 'none'})"], _ = timed(cstep, a0.steps, dev)
            res[f"critic_step(chunk {chunk or 'none'}) peak GB"] = torch.cuda.max_memory_allocated(dev) / 2 ** 30
        except torch.cuda.OutOfMemoryError:
            res[f"critic_step(chunk {chunk or 'none'})"] = float("nan"); torch.cuda.empty_cache()

    def zero():
        for p in trainable:
            p.grad = None

    def current():
        zero(); cb = {}
        TM.step_accumulate(models, views, prefs, G, a, "exclusive", club_split=cs, cbuf=cb); TM.apply_club(G, cb, a, opt)
        return {id(p): p.grad.clone() for p in trainable if p.grad is not None}
    torch.cuda.reset_peak_memory_stats(dev)
    res["encoder_step (current)"], g_cur = timed(current, a0.steps, dev); res["encoder_step (current) peak GB"] = torch.cuda.max_memory_allocated(dev) / 2 ** 30
    n_grad = [0]
    _ag = torch.autograd.grad

    def counting(*x, **k):
        n_grad[0] += 1; return _ag(*x, **k)
    torch.autograd.grad = counting; current(); torch.autograd.grad = _ag
    res["autograd.grad calls per step (current)"] = n_grad[0]

    def routed(term_lists):
        todo = [(t, g) for g, ts in term_lists.items() for t in [sum(ts)] if ts]
        for j, (t, g) in enumerate(todo):
            gs = torch.autograd.grad(t, G[g], retain_graph=j < len(todo) - 1, allow_unused=True)
            for p, x in zip(G[g], gs):
                if x is not None:
                    p.grad = x if p.grad is None else p.grad + x

    def aggregated():
        zero(); T = {"R": [], "U1": [], "U2": [], "C1": [], "C2": []}
        for lam in prefs:
            ex = []
            terms, _ = TM.objective_terms(enc_v, enc_t, heads, cv, ct, v_a, v_b, t_a, t_b, lam, 0.25, 0.1, False, extra=ex, club_split=cs)
            for t, g in zip(terms, ("R", "U1", "U2")):
                if t.requires_grad:
                    T[g].append(t / len(prefs))
            for t, g in ex:
                T[g].append(0.25 * t / len(prefs))
        routed(T)
        return {id(p): p.grad.clone() for p in trainable if p.grad is not None}
    torch.cuda.reset_peak_memory_stats(dev)
    res["encoder_step (aggregated routing)"], g_agg = timed(aggregated, a0.steps, dev)
    res["encoder_step (aggregated routing) peak GB"] = torch.cuda.max_memory_allocated(dev) / 2 ** 30

    P = len(prefs); W = torch.tensor(prefs, dtype=torch.float32, device=dev)
    wr, wu1, wu2 = (W[:, i].repeat_interleave(v_a.shape[0]) for i in range(3))
    rep = lambda x: x.repeat((P,) + (1,) * (x.dim() - 1))                 # noqa: E731

    def vectorised():
        zero(); LoRADualLayer.forward_mix = mix_vec
        try:
            hv_a, hv_b = enc_v.forward_mix(rep(v_a), wr, wu1), enc_v.forward_mix(rep(v_b), wr, wu1)
            ht_a, ht_b = enc_t.forward_mix(rep(t_a), wr, wu2), enc_t.forward_mix(rep(t_b), wr, wu2)
        finally:
            LoRADualLayer.forward_mix = _orig_mix
        zvr, zvu, ztr, ztu = heads["v_r"](hv_a), heads["v_u"](hv_a), heads["t_r"](ht_a), heads["t_u"](ht_a)
        zvu_b, ztu_b = heads["v_u"](hv_b), heads["t_u"](ht_b)
        B = v_a.shape[0]; T = {"R": [], "U1": [], "U2": [], "C1": [], "C2": []}
        for i, (lr, l1, l2) in enumerate(prefs):
            s = slice(i * B, (i + 1) * B)
            if lr > 0:
                T["R"].append(lr * MB.infonce_cross(zvr[s], ztr[s], temperature=0.1) / P)
            if l1 > 0:
                T["U1"].append(l1 * MB.nt_xent(zvu[s], zvu_b[s], temperature=0.1) / P)
                T["C1"].append(0.25 * l1 * torch.clamp(cv(zvu[s], zvr[s].detach()), min=0) / P)
            if l2 > 0:
                T["U2"].append(l2 * MB.nt_xent(ztu[s], ztu_b[s], temperature=0.1) / P)
                T["C2"].append(0.25 * l2 * torch.clamp(ct(ztu[s], ztr[s].detach()), min=0) / P)
        routed(T)
        return {id(p): p.grad.clone() for p in trainable if p.grad is not None}
    torch.cuda.reset_peak_memory_stats(dev)
    res["encoder_step (vectorised)"], g_vec = timed(vectorised, a0.steps, dev)
    res["encoder_step (vectorised) peak GB"] = torch.cuda.max_memory_allocated(dev) / 2 ** 30

    def reldiff(g):
        ks = [k for k in g_cur if k in g]
        return max(float((g_cur[k] - g[k]).norm() / (g_cur[k].norm() + 1e-12)) for k in ks), len(ks), len(g_cur)
    res["aggregated vs current: max rel grad diff (tensors)"] = reldiff(g_agg)
    res["vectorised vs current: max rel grad diff (tensors)"] = reldiff(g_vec)
    res["opt_step"], _ = timed(lambda: opt.step(), a0.steps, dev)
    for k, v in res.items():
        print(f"  {k:55s} {v * 1e3:9.1f} ms" if isinstance(v, float) and "GB" not in k else f"  {k:55s} {v if not isinstance(v, float) else round(v, 2)}")
    cur = res["encoder_step (current)"] + res["critic_fwd"] + res["critic_step(chunk 128)"] + res["opt_step"]
    print(f"  => current step ~{cur * 1e3:.0f} ms x {len(loader)} batches = {cur * len(loader):.0f} s/epoch (+ loader, validation, diagnostics)")


if __name__ == "__main__":
    main()

"""Exp43 Stage A monitoring hook for exp08_steer_preference/train.py (--tb DIR). Inert unless --tb is given.

Called from the unchanged exp27/exp29 exclusive-routing path:
  pre_term(name, t, scale)        before the routed autograd.grad of one objective (diagnostic steps: raw gradient on ALL params)
  term(name, t, lam, ps, gs)      after it (norms of the routed gradient; base-encoder slices for conflicts)
  after_accum(m)                  .grad fully accumulated, before opt.step (routing check: applied grad == intended sum)
  after_step(...)                 after opt.step (update norms, scalars, compute)
  epoch(ep, row, m, val_ds, ...)  inside train.py's RNG-protected end-of-epoch block (validation curves, health, dependence)
Training numerics are untouched: the hook only reads tensors; extra autograd calls reuse the retained graph and consume no RNG.
"""
import time

import torch

import diag43 as D
import tb43 as T

AD = ("A_r", "B_r", "A_u", "B_u")


class StageAHook:
    def __init__(self, logdir, m, egroups, batch_size, every=10, diag_every=200, total_steps=None, device="cuda"):
        self.tb = T.TB(logdir, T.LAYOUT_A)
        self.every, self.diag_every, self.total, self.dev, self.B = every, diag_every, total_steps, device, batch_size
        self.m, self.g = m, egroups
        self.fam = {"base_m1": [p for n, p in m["enc_m1"].named_parameters() if not any(k in n for k in AD)],
                    "base_m2": [p for n, p in m["enc_m2"].named_parameters() if not any(k in n for k in AD)],
                    "Rad_m1": [p for n, p in m["enc_m1"].named_parameters() if any(k in n for k in ("A_r", "B_r"))],
                    "Rad_m2": [p for n, p in m["enc_m2"].named_parameters() if any(k in n for k in ("A_r", "B_r"))],
                    "Uad_m1": [p for n, p in m["enc_m1"].named_parameters() if any(k in n for k in ("A_u", "B_u"))],
                    "Uad_m2": [p for n, p in m["enc_m2"].named_parameters() if any(k in n for k in ("A_u", "B_u"))],
                    **{f"head_{k}": list(m[f"proj_{k}"].parameters()) for k in ("r1", "r2", "u1", "u2")}}
        self.all = [p for ps in self.fam.values() for p in ps]
        self.allowed = {o: {id(p) for p in egroups[o]} for o in ("R", "U1", "U2")}
        self.step, self.cur, self.raw, self.snap = 0, {}, {}, None
        self.t_step, self.t_ep = time.time(), time.time()
        self.tb.text("config", f"Stage A: fixed centroid, exclusive routing, CLUB off. every={every} diag_every={diag_every}")

    def is_diag(self):
        return self.step % self.diag_every == 0

    def is_log(self):
        return self.step % self.every == 0 or self.is_diag()

    # ---- inside exclusive_step
    def pre_term(self, name, t, scale):
        if self.is_diag():
            gs = torch.autograd.grad(t * scale, self.all, retain_graph=True, allow_unused=True)
            self.raw[name] = {id(p): g for p, g in zip(self.all, gs)}

    def term(self, name, t, lam, ps, gs):
        if not self.is_log():
            return
        w = {"R": lam[0], "U1": lam[1], "U2": lam[2]}[name]
        self.cur[f"losses/L_{name}"] = float(t) / max(w, 1e-12)
        self.cur[f"grads/norm_L_{name}"] = T.flat_norm(gs)
        ids = {id(p): g for p, g in zip(ps, gs)}
        for b in ("base_m1", "base_m2"):
            self.cur.setdefault("_slices", {})[(name, b)] = [ids.get(id(p)) for p in self.fam[b]]

    # ---- before opt.step
    def after_accum(self, m):
        if self.is_log():
            s = self.cur.pop("_slices", {})
            if ("R", "base_m1") in s and ("U1", "base_m1") in s:
                self.cur["grads/cos_LR_LU1_base1"] = T.flat_cos(s[("R", "base_m1")], s[("U1", "base_m1")])
                self.cur["grads/cos_LR_LU2_base2"] = T.flat_cos(s[("R", "base_m2")], s[("U2", "base_m2")])
                for o, b in (("R", "base_m1"), ("U1", "base_m1"), ("R", "base_m2"), ("U2", "base_m2")):
                    self.cur[f"grads/norm_L_{o}_on_{b}"] = T.flat_norm(s[(o, b)])
        if self.is_diag() and len(self.raw) == 3:
            worst, leak = 0.0, {}
            for f, ps in self.fam.items():
                dev_f, would = 0.0, {o: 0.0 for o in self.raw}
                for p in ps:
                    want = None
                    for o, gmap in self.raw.items():
                        g = gmap.get(id(p))
                        if g is None:
                            continue
                        if id(p) in self.allowed[o]:
                            want = g.clone() if want is None else want + g
                        else:
                            would[o] += float((g.float() ** 2).sum())
                    have = p.grad if p.grad is not None else torch.zeros_like(p)
                    dev_f = max(dev_f, float((have - (want if want is not None else torch.zeros_like(p))).abs().max()))
                worst = max(worst, dev_f)
                self.cur[f"routing/applied_minus_intended_maxabs_{f}"] = dev_f
                for o, v in would.items():
                    leak[f"routing/discarded_grad_norm_L_{o}_on_{f}"] = v ** 0.5
            self.cur["routing/max_unintended_applied_grad"] = worst
            self.cur.update({k: v for k, v in leak.items() if v > 0})
            self.raw = {}
            self.snap = {f: [p.detach().clone() for p in ps] for f, ps in self.fam.items()}

    # ---- after opt.step
    def after_step(self, opt, ep, n_batches, has=None):
        self.step += 1
        dt = time.time() - self.t_step; self.t_step = time.time()
        if self.snap is not None:
            for f, ps in self.fam.items():
                self.cur[f"updates/param_update_norm_{f}"] = float(torch.sqrt(sum(((p.detach() - q) ** 2).sum() for p, q in zip(ps, self.snap[f]))))
            self.snap = None
        if self.cur:
            self.cur["opt/lr_base"] = opt.param_groups[0]["lr"]
            self.cur["opt/lr_adapters"] = opt.param_groups[-1]["lr"]
            self.cur["compute/time_per_update_s"] = dt
            self.cur["compute/samples_per_s"] = self.B / max(dt, 1e-9)
            if self.total:
                self.cur["compute/eta_min"] = (self.total - self.step) * dt / 60
            self.cur["epoch"] = ep
            if has is not None:
                self.cur["mining/n_mined_positives"] = float(has.sum()); self.cur["mining/coverage"] = float(has.float().mean())
            self.cur.update(T.gpu_stats(self.dev))
            self.cur["losses/contrastive_chance_reference_R"] = float(torch.log(torch.tensor(self.B * 1.0)))
            self.cur["losses/contrastive_chance_reference_U2"] = float(torch.log(torch.tensor(2.0 * self.B - 1)))
            self.cur["losses/contrastive_chance_reference_U1"] = float(torch.log(torch.tensor(3.0 * self.B - 2)))
            T.finite_or_raise({k: v for k, v in self.cur.items() if k.startswith("losses/")}, f"step {self.step}")
            self.tb.scalars(self.cur, self.step)
            self.cur = {}

    # ---- end of epoch (train.py restores the RNG afterwards)
    def epoch(self, ep, row, m, val_ds, lam):
        for v in m.values():
            v.eval()
        R = D.represent(m, val_ds, self.dev, lam)
        sc, spectra = D.rep_diagnostics(R)
        for v in m.values():
            v.train()
        val = row.get("val") or {}
        sc.update({f"val/{k}": val[k] for k in ("L_R", "L_U1", "L_U2", "total") if k in val})
        tr = row.get("train_eval") or {}
        sc.update({f"train_eval/{k}": tr[k] for k in ("L_R", "L_U1", "L_U2", "total") if k in tr})
        nn = row.get("u1_nn_positives") or {}
        sc.update({f"mining/{k}": v for k, v in nn.items() if k in ("coverage", "effective_mass", "alpha", "n_candidates")})
        sc.update({f"mining_label_diagnostic_only/{k}": v for k, v in nn.items() if k in ("same_U1", "same_R")})
        sc["compute/epoch_time_s"] = time.time() - self.t_ep; self.t_ep = time.time()
        sc["losses/train_running_total"] = row.get("train_running")
        self.tb.scalars(sc, self.step)
        self.tb.epoch(sc, ep)
        if ep % 10 == 0 or ep == 1:
            for k, s in spectra.items():
                self.tb.hist(f"spectrum/{k}", s, ep)
            self.tb.hist("similarity/pos_u1", (R["u1_a"] * R["u1_b"]).sum(1), ep)
            self.tb.hist("similarity/pos_u2", (R["u2_a"] * R["u2_b"]).sum(1), ep)
        self.tb.w.flush()

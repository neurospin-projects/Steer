"""Experiment 42 stage A, section 3: numerical equivalence of the NCE-CLUB critic between the OFFICIAL FactorCL code
(critic_objectives.py, read-only clone passed by path), STEER's copy (pareto_ssl.factorcl) and the Exp40 implementations
(fast decomposition, row-blocked backward). Identical input tensors and critic parameters; strict fp32 (TF32 off) and default.
Quantities: pairwise scores T1, InfoNCE learning loss, CLUB penalty, gradients wrt critic parameters and wrt the representation
inputs (x = unique, y = reference), and the parameters after one Adam step (official optimiser: Adam lr 1e-4, no clip).
    python3 -I steer_v2/exp42_factorcl/eq42.py --official <clone dir> --out <json>
"""
import argparse
import importlib.util
import json
import os
import sys

import torch

PROG = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path[:0] = [PROG, os.path.join(PROG, "steer_v2", "exp40_fast_club"), os.path.join(PROG, "steer_v2", "exp11_adapter_placement")]
import pareto_ssl.factorcl as OURS                                 # noqa: E402
import fast40 as F40                                               # noqa: E402


def load_official(d):
    src = open(os.path.join(d, "critic_objectives.py"), encoding="utf-8").read().replace("\r\n", "\n")
    spec = importlib.util.spec_from_loader("fcl_official", loader=None); mod = importlib.util.module_from_spec(spec)
    exec(compile(src, "critic_objectives.py", "exec"), mod.__dict__)         # module text read from the read-only clone
    return mod


def rel(a, b):
    return float((a - b).norm() / (a.norm() + 1e-30))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--official", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
    OFF = load_official(a.official); dev = "cuda" if torch.cuda.is_available() else "cpu"
    res = {}
    for tf in (False, True):
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = tf
        for N, dx, dy in ((128, 256, 256), (640, 256, 512)):
            torch.manual_seed(0)
            co = OFF.CLUBInfoNCECritic(dx, dy, 512, 1, "relu").to(dev)
            cs = OURS.CLUBInfoNCECritic(dx, dy, 512, 1, "relu").to(dev); cs.load_state_dict(co.state_dict())
            x0 = torch.randn(N, dx, device=dev); y0 = 0.3 * torch.randn(N, dy, device=dev)
            y0[:, :dx] += 0.5 * x0[:, :dy] if dy <= dx else 0.0
            out = {}
            # pairwise scores T1[i, j] = f([y_i, x_j])
            with torch.no_grad():
                T1o = co._f(torch.cat([y0.unsqueeze(1).repeat(1, N, 1), x0.unsqueeze(0).repeat(N, 1, 1)], -1)).squeeze(-1)
                T1f = F40.club_grid(cs, x0, y0)
            out["scores_rel"] = rel(T1o, T1f)
            # losses and gradients (official vs ours vs fast vs blockwise)
            def run(fn, crit):
                x, y = x0.clone().requires_grad_(), y0.clone().requires_grad_()
                for p in crit.parameters():
                    p.grad = None
                v = fn(crit, x, y)
                return float(v), [p.grad.clone() for p in crit.parameters()], x.grad.clone(), y.grad.clone()
            def L_off(c, x, y):
                l = c.learning_loss(x, y); l.backward(); return l
            def L_fast(c, x, y):
                l = F40.club_learning_loss(c, x, y, True); l.backward(); return l
            def L_block(c, x, y):
                return F40.club_learning_backward(c, x, y, True, 64)
            def C_off(c, x, y):
                l = c(x, y); l.backward(); return l
            def C_fast(c, x, y):
                l = F40.club_estimate(c, x, y, True); l.backward(); return l
            ref = run(L_off, co)
            for nm, fn, crit in (("learning_ours", L_off, cs), ("learning_fast", L_fast, cs), ("learning_blockwise", L_block, cs)):
                r = run(fn, crit)
                out[nm] = dict(loss_abs=abs(r[0] - ref[0]), grad_params_rel=rel(torch.cat([g.flatten() for g in ref[1]]), torch.cat([g.flatten() for g in r[1]])),
                               grad_x_rel=rel(ref[2], r[2]), grad_y_rel=rel(ref[3], r[3]))
            refc = run(C_off, co)
            for nm, fn in (("club_ours", C_off), ("club_fast", C_fast)):
                r = run(fn, cs)
                out[nm] = dict(value_abs=abs(r[0] - refc[0]), grad_params_rel=rel(torch.cat([g.flatten() for g in refc[1]]), torch.cat([g.flatten() for g in r[1]])),
                               grad_x_rel=rel(refc[2], r[2]), grad_y_rel=rel(refc[3], r[3]))
            # one official optimiser step (Adam lr 1e-4) on the learning loss: official vs blockwise
            for nm, crit, fn in (("off", co, L_off), ("blk", cs, L_block)):
                crit.load_state_dict(OFF.CLUBInfoNCECritic(dx, dy, 512, 1, "relu").to(dev).state_dict()) if False else None
            torch.manual_seed(1); co2 = OFF.CLUBInfoNCECritic(dx, dy, 512, 1, "relu").to(dev); cs2 = OURS.CLUBInfoNCECritic(dx, dy, 512, 1, "relu").to(dev); cs2.load_state_dict(co2.state_dict())
            oo, ob = torch.optim.Adam(co2.parameters(), lr=1e-4), torch.optim.Adam(cs2.parameters(), lr=1e-4)
            for c_, o_, fn in ((co2, oo, L_off), (cs2, ob, L_block)):
                o_.zero_grad(); fn(c_, x0.clone(), y0.clone()); o_.step()
            out["adam_step_param_max_abs"] = max(float((p - q).abs().max()) for p, q in zip(co2.parameters(), cs2.parameters()))
            res[f"tf32={tf}|N={N}|dx={dx}|dy={dy}"] = out
            print(f"tf32={tf} N={N} dy={dy}: scores {out['scores_rel']:.1e} | learning ours {out['learning_ours']['grad_params_rel']:.1e} "
                  f"fast {out['learning_fast']['grad_params_rel']:.1e} block {out['learning_blockwise']['grad_params_rel']:.1e} "
                  f"(x {out['learning_blockwise']['grad_x_rel']:.1e}) | club fast {out['club_fast']['grad_params_rel']:.1e} (x {out['club_fast']['grad_x_rel']:.1e}) | "
                  f"adam step {out['adam_step_param_max_abs']:.1e}", flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()

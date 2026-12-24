"""Exp54 analysis, step 5 (gradients read only, no weight is changed): which preferences push shape into u_i AS SEEN AT THE CENTROID?
First-order effect of one descent direction of each preference's weighted L_Ui on the shape share of u_i at C (S = between/total kernel share given the true shape, analysis only):  - <grad S, g_p> / |grad S| ; positive = this preference adds shape
    python3 headpull.py --run steer_exp50_54B_s42 --z <scratch> --out <dir>"""
import sys, os                                                     # noqa: E401
src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "mechanism.py")).read().split("lb = {f:")[0].replace('ap.add_argument("--run"', 'ap.add_argument("--run"', 1); __doc__ = "x"; exec(compile(src, os.path.join(os.path.dirname(os.path.abspath(__file__)), "mechanism.py"), "exec"))      # the same batches, references and context as mechanism.py
lb = torch.as_tensor(lab["R"], device=dev); PF = [tuple(map(float, p)) for p in X.schedule_prefs("palora", X.GRID, 3599, 3600)]; o = dict(run=a.run, pull={}, share_C={})
for (x1, x2, xp2, i, p), c in list(zip(BT, CT))[:12]:
    im = c["im"]; y = lb[im]; q = ((y[:, None] == y[None]) & (im[:, None] != im[None])).double(); q = q / q.sum(1, keepdim=True).clamp(min=1)
    for k in (1, 2):
        ps = list(m[f"proj_u{k}"].parameters()); x = (x1[:2 * n], x2)[k - 1]
        with torch.no_grad():
            hC = X.encode(m, k, x, C)
        Vv, _, Bb = Q.decompose(Q.gram(m[f"proj_u{k}"](hC), med[f"u{k}"], "combo"), q, im); S = Bb / Vv; gS = T4.gr(S, ps, False); o["share_C"].setdefault(f"u{k}", []).append(float(S))
        for ip, lam in enumerate(PF):
            if lam[k] <= 0:
                continue
            with torch.no_grad():
                H = X.encode(m, k, x1 if k == 1 else x2, lam)
            u = m[f"proj_u{k}"](H); l_ = E.cond_unified(u[:n], u[n:2 * n], u[2 * n:], c["R2"], c["R2p"], c["i"], c["p"], c["s"][0], 1., 1.)[0] if k == 1 else E.cond_simclr(u[:n], u[n:], c["w2"]); g_ = lam[k] / len(PF) * T4.gr(l_, ps, False)
            o["pull"].setdefault(f"u{k}|" + "_".join(f"{v:.3f}" for v in lam), []).append([float(-(gS @ g_) / gS.norm()), float(g_.norm())])
o = dict(run=a.run, share_C={k: float(np.mean(v)) for k, v in o["share_C"].items()}, pull={k: [float(np.mean([z[0] for z in v])), float(np.std([z[0] for z in v]) / len(v) ** .5), float(np.median([z[1] for z in v]))] for k, v in o["pull"].items()})
json.dump(o, open(os.path.join(a.out, f"headpull_{a.run}.json"), "w"), indent=1)
for k, v in o["pull"].items():
    print(a.run, k, "pull %.4f +- %.4f | norm %.4f" % tuple(v))

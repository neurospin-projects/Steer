"""Exp10 step 1: audit of the conditional STEER preference optimisation (no training).

For each model state (a fresh initialisation per seed, and the best / final checkpoints of conditional runs)
and a FIXED set of training batches (TrifeatureTrainDataset with its training augmentation, drawn once with a
fixed seed and reused for every state), compute the gradient of each preference's training loss

    g_p = grad [ lam_pR L_R(theta; lam_p) + lam_pU1 L_U1(theta; lam_p) + lam_pU2 L_U2(theta; lam_p) ]

for the 15 side-5 grid preferences (the targets of the power annealing, i.e. the training preferences at
tau = 1), split by parameter group and modality:
    trunk     AlexNet conv features (lambda-independent)          W        final linear 9216->512 (shared)
    lora_r    A_r, B_r (coefficient lam_R)                         lora_u   A_u, B_u (coefficient lam_U1 / lam_U2)
    r1 r2 u1 u2  the four projection heads (lambda-independent)
The CLUB critics are not trained by the encoder step and are excluded. Dropout masks are identical across
preferences (fixed RNG state before every forward), as in training where the trunk is computed once per step.

Reported per group (mean over batches, sd over batches):
  cos_pairs      15 x 15 cosine matrix of g_p; mean / min off-diagonal, share of negative pairs
  vertices       cos(g_R, g_U1), cos(g_R, g_U2), cos(g_U1, g_U2)
  coherence      ||mean_p g_p|| / mean_p ||g_p||   (1 = all preferences push the same way)
  pref_energy    sum_p ||g_p - mean g||^2 / sum_p ||g_p||^2   (share of the gradient that depends on the preference,
                 direction AND magnitude: a head trained by one loss only differs across preferences in scale)
  dir_energy     1 - ||mean_p g_p/||g_p|| ||^2   (direction only; 0 = every preference pushes the same direction)
  to_mean        cos(g_p, mean g) at R, U1, U2 and C(entroid conditioning, uniform weights)
  centroid_equiv cos(mean_p g_p, g_C) and ||mean g - g_C|| / ||mean g||: is the averaged objective the centroid objective?
  components     cos(grad L_R, grad L_U1), cos(grad L_R, grad L_U2), cos(grad L_U1, grad L_U2), unweighted, at lam = C
Conditioning gain (no gradient, eval mode, same batches): L(weights lam_a, conditioning lam_b) for a, b in
{R, U1, U2, C}; gain_a = L(a, cond C) - L(a, cond a) > 0 means the model uses lambda to lower its own objective.
Analytic LoRA routing weights over the 15-point grid are reported alongside.

    python3 steer_v2/exp10_conditional_training/grad_audit.py --ckpts <ckpt dir> [...] --init-seeds 42 43 44
"""
import argparse
import json
import os
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader

HERE = os.path.dirname(os.path.abspath(__file__))
E8 = os.path.join(HERE, "..", "exp08_steer_preference")
sys.path.insert(0, E8)
from common import DATA, PREFS, LAM_CLUB, build, load, trunk, head, mix, lam_key   # noqa: E402
from pareto_ssl.losses import nt_xent, infonce_cross                               # noqa: E402
from pareto_ssl.datasets import TrifeatureTrainDataset                             # noqa: E402
from pareto_ssl.benchmark import set_seed, simplex_grid                            # noqa: E402
from lib.paths import out_dir                                                      # noqa: E402

GRID = simplex_grid(5)
NAMED = ["R", "U1", "U2", "C"]
HEADS = ["proj_r1", "proj_r2", "proj_u1", "proj_u2"]


def groups(m):
    """{group: [params]}; encoder groups per modality."""
    g = {}
    for e, t in (("enc_m1", "m1"), ("enc_m2", "m2")):
        c = m[e].classifier
        g[f"{t}.trunk"] = [p for n, p in m[e].named_parameters() if not n.startswith("classifier")]
        g[f"{t}.W"] = list(c.linear.parameters())
        g[f"{t}.lora_r"] = [c.A_r, c.B_r]
        g[f"{t}.lora_u"] = [c.A_u, c.B_u]
    for h in HEADS:
        g[h.replace("proj_", "")] = list(m[h].parameters())
    return g


def components(m, views, lam, device):
    """(L_R, L_U1, L_U2) at conditioning lam, the training forward of train.objective."""
    x = [views[0][0], views[0][1], views[1][0], views[1][1]]
    f1a, f1b, f2a, f2b = [trunk(m[e], v.to(device)) for e, v in zip(("enc_m1",) * 2 + ("enc_m2",) * 2, x)]
    (a, b), (c, d) = mix(lam)
    h1a, h1b = head(m["enc_m1"], f1a, a, b), head(m["enc_m1"], f1b, a, b)
    h2a, h2b = head(m["enc_m2"], f2a, c, d), head(m["enc_m2"], f2b, c, d)
    zr1, zu1, zu1b = m["proj_r1"](h1a), m["proj_u1"](h1a), m["proj_u1"](h1b)
    zr2, zu2, zu2b = m["proj_r2"](h2a), m["proj_u2"](h2a), m["proj_u2"](h2b)
    L_R = infonce_cross(zr1, zr2)
    L_U1 = nt_xent(zu1, zu1b) + LAM_CLUB * torch.clamp(m["club_1"](zu1, zr1.detach()), min=0.0)
    L_U2 = nt_xent(zu2, zu2b) + LAM_CLUB * torch.clamp(m["club_2"](zu2, zr2.detach()), min=0.0)
    return L_R, L_U1, L_U2


def grad_of(m, G, loss):
    for ps in G.values():
        for p in ps:
            p.grad = None
    loss.backward()
    return {k: torch.cat([(p.grad if p.grad is not None else torch.zeros_like(p)).flatten() for p in ps]).float()
            for k, ps in G.items()}


def cos(a, b):
    na, nb = a.norm(), b.norm()
    return float(a @ b / (na * nb)) if na > 0 and nb > 0 else float("nan")


def cosmat(Pn):
    return (Pn @ Pn.T).cpu().numpy()


def audit_state(m, batches, device, rng_seed=0):
    G = groups(m)
    for v in m.values():
        v.train()
    out = {}
    per_batch = []
    for views in batches:
        gp, comp = [], {}
        for lam in GRID:
            torch.manual_seed(rng_seed)
            LR, LU1, LU2 = components(m, views, lam, device)
            gp.append(grad_of(m, G, lam[0] * LR + lam[1] * LU1 + lam[2] * LU2))
        named = {}
        for n in NAMED:
            lam = PREFS[n]
            torch.manual_seed(rng_seed)
            LR, LU1, LU2 = components(m, views, lam, device)
            named[n] = grad_of(m, G, lam[0] * LR + lam[1] * LU1 + lam[2] * LU2)
        for k, L in zip(("L_R", "L_U1", "L_U2"), range(3)):
            torch.manual_seed(rng_seed)
            comp[k] = grad_of(m, G, components(m, views, PREFS["C"], device)[L])
        row = {}
        for g in G:
            P = torch.stack([x[g] for x in gp])                     # 15 x D
            n = P.norm(dim=1)
            mean = P.mean(0)
            ok = n > 0
            if ok.sum() < 2:
                row[g] = None
                continue
            Pn = P[ok] / n[ok, None]
            C = cosmat(Pn)
            off = C[~np.eye(len(C), dtype=bool)]
            gC = named["C"][g]
            row[g] = dict(
                cos_mean=float(off.mean()), cos_min=float(off.min()), neg_share=float((off < 0).mean()),
                coherence=float(mean.norm() / n.mean()),
                pref_energy=float(((P - mean) ** 2).sum() / (P ** 2).sum()),
                dir_energy=float(1.0 - Pn.mean(0).norm() ** 2),
                vertices={"R-U1": cos(named["R"][g], named["U1"][g]), "R-U2": cos(named["R"][g], named["U2"][g]),
                          "U1-U2": cos(named["U1"][g], named["U2"][g])},
                to_mean={n_: cos(named[n_][g], mean) for n_ in NAMED},
                centroid_equiv={"cos": cos(mean, gC), "rel_diff": float((mean - gC).norm() / mean.norm()) if mean.norm() > 0 else float("nan")},
                components={"R-U1": cos(comp["L_R"][g], comp["L_U1"][g]), "R-U2": cos(comp["L_R"][g], comp["L_U2"][g]),
                            "U1-U2": cos(comp["L_U1"][g], comp["L_U2"][g])},
                norm_mean=float(n.mean()), cos_matrix=C.tolist() if ok.all() else None)
        per_batch.append(row)
    # average over batches (cos matrices averaged elementwise)
    for g in per_batch[0]:
        rows = [r[g] for r in per_batch if r[g] is not None]
        if not rows:
            out[g] = None
            continue
        agg = {}
        for k, v in rows[0].items():
            if isinstance(v, dict):
                agg[k] = {kk: [float(np.mean([r[k][kk] for r in rows])), float(np.std([r[k][kk] for r in rows]))] for kk in v}
            elif k == "cos_matrix":
                agg[k] = np.mean([r[k] for r in rows if r[k] is not None], 0).round(3).tolist() if all(r[k] is not None for r in rows) else None
            else:
                agg[k] = [float(np.mean([r[k] for r in rows])), float(np.std([r[k] for r in rows]))]
        out[g] = agg
    return out


@torch.no_grad()
def conditioning_gain(m, batches, device):
    for v in m.values():
        v.eval()
    Lm = np.zeros((4, 4))
    for views in batches:
        comps = {}
        for b in NAMED:
            comps[b] = [float(x) for x in components(m, views, PREFS[b], device)]
        for i, a_ in enumerate(NAMED):
            w = PREFS[a_]
            for j, b in enumerate(NAMED):
                Lm[i, j] += sum(wk * c for wk, c in zip(w, comps[b])) / len(batches)
    for v in m.values():
        v.train()
    gain = {a_: float(Lm[i, NAMED.index("C")] - Lm[i, i]) for i, a_ in enumerate(NAMED)}
    return {"loss_matrix_rows_weights_cols_conditioning": Lm.round(4).tolist(), "order": NAMED, "gain_vs_centroid_conditioning": gain}


def analytic_routing():
    g = np.array(GRID)
    R, U1, U2 = g[:, 0], g[:, 1], g[:, 2]
    return {"m1.lora_r": {"L_R": float((R * R).mean()), "L_U1": float((R * U1).mean())},
            "m1.lora_u": {"L_R": float((U1 * R).mean()), "L_U1": float((U1 * U1).mean())},
            "shared (trunk, W, heads)": {"L_R": float(R.mean()), "L_U1": float(U1.mean()), "L_U2": float(U2.mean())},
            "note": "weight of each loss component in the averaged gradient of a LoRA branch = E_grid[coefficient x loss weight]; "
                    "M1 never receives L_U2 gradient (L_U2 depends on M2 only; CLUB uses detached r2)."}


def fmt(v):
    return "–" if v is None else f"{v[0]:+.2f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpts", nargs="*", default=[], help="conditional checkpoint dirs (best and final are both audited)")
    ap.add_argument("--init-seeds", nargs="*", type=int, default=[42, 43, 44])
    ap.add_argument("--n-batches", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--exp", default="exp10")
    ap.add_argument("--date", default=None)
    a = ap.parse_args()
    out = out_dir(a.exp, "grad_audit", date=a.date)
    set_seed(0)
    dl = DataLoader(TrifeatureTrainDataset(a.data), batch_size=a.batch_size, shuffle=True, num_workers=4, drop_last=True,
                    generator=torch.Generator().manual_seed(0))
    batches = []
    for v in dl:
        batches.append(v)
        if len(batches) == a.n_batches:
            break
    states = []
    for s in a.init_seeds:
        set_seed(s)
        states.append((f"init_s{s}", build("cond", a.device)))
    for ck in a.ckpts:
        for w in ("best", "final"):
            m, cfg = load(ck, w, a.device)
            states.append((f"{cfg['name']}_{w}", m))
    res = {"analytic_routing": analytic_routing(), "grid": GRID, "n_batches": a.n_batches, "states": {}}
    for name, m in states:
        r = {"grad": audit_state(m, batches, a.device), "gain": conditioning_gain(m, batches, a.device)}
        res["states"][name] = r
        print(name, " ".join(f"{g}:{fmt(v['cos_mean'])}/{fmt(v['pref_energy'])}" for g, v in r["grad"].items() if v), flush=True)
        json.dump(res, open(out / "grad_audit.json", "w"))
    # markdown summary
    G = [g for g in next(iter(res["states"].values()))["grad"]]
    L = ["# EXP10 gradient audit — do preference objectives conflict in conditional STEER?", "",
         f"{a.n_batches} fixed training batches of {a.batch_size} (training augmentation, drawn once). 15 grid preferences "
         "(power-annealing targets). Values = mean over batches. Details and 15x15 matrices in grad_audit.json.", "",
         "## Analytic routing (averaged objective over the 15-point grid)", "", "```", json.dumps(res["analytic_routing"], indent=1), "```", ""]
    for title, key in (("Mean pairwise cosine between preference gradients", "cos_mean"),
                       ("Share of negative preference pairs", "neg_share"),
                       ("Coherence ||mean g|| / mean ||g_p||", "coherence"),
                       ("Preference-dependent share of gradient energy (direction and magnitude)", "pref_energy"),
                       ("Preference-dependent share of gradient direction", "dir_energy")):
        L += [f"## {title}", "", "| state | " + " | ".join(G) + " |", "|---|" + "---|" * len(G)]
        for name, r in res["states"].items():
            L.append(f"| {name} | " + " | ".join("–" if r["grad"][g] is None else f"{r['grad'][g][key][0]:.3f}" for g in G) + " |")
        L.append("")
    for title, key in (("Vertex gradient cosines (R−U1 / R−U2 / U1−U2)", "vertices"),
                       ("Unweighted loss-component gradient cosines at λ = C (L_R−L_U1 / L_R−L_U2 / L_U1−L_U2)", "components")):
        L += [f"## {title}", "", "| state | " + " | ".join(G) + " |", "|---|" + "---|" * len(G)]
        for name, r in res["states"].items():
            cells = []
            for g in G:
                v = r["grad"][g]
                cells.append("–" if v is None else " / ".join("nan" if np.isnan(v[key][k][0]) else f"{v[key][k][0]:+.2f}" for k in ("R-U1", "R-U2", "U1-U2")))
            L.append(f"| {name} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Is the averaged objective the centroid objective? cos(mean_p g_p, g_C) / relative difference", "",
          "| state | " + " | ".join(G) + " |", "|---|" + "---|" * len(G)]
    for name, r in res["states"].items():
        L.append(f"| {name} | " + " | ".join("–" if r["grad"][g] is None else f"{r['grad'][g]['centroid_equiv']['cos'][0]:.3f} / {r['grad'][g]['centroid_equiv']['rel_diff'][0]:.2f}" for g in G) + " |")
    L += ["", "## Conditioning gain: L(weights a, conditioning C) − L(weights a, conditioning a)  (> 0 = λ used to lower its own objective)", "",
          "| state | " + " | ".join(NAMED) + " |", "|---|" + "---|" * len(NAMED)]
    for name, r in res["states"].items():
        L.append(f"| {name} | " + " | ".join(f"{r['gain']['gain_vs_centroid_conditioning'][n]:+.4f}" for n in NAMED) + " |")
    open(out / "EXP10_gradient_audit_preference_conflict.md", "w").write("\n".join(L) + "\n")
    print("->", out)


if __name__ == "__main__":
    main()

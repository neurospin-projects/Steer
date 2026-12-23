"""Exp47 Step B (and prepared Step C): STEER with factor-only positives and a Gaussian channel on the encoder output.
L_R = InfoNCE(r1, r2); L_Uk = InfoNCE(u_k, u_k of a mined partner), mining-only (no instance positive), partners cluster-balanced and redrawn at every step.
h~ = normalize(h) + sigma * eps, fresh for every view (and preference), before all heads. sigma ramps linearly from 0 over the first --ramp epochs.
No CLUB, HSIC or residual. Recipe as Exp29: AdamW 3e-4 (wd 1e-4), cosine per epoch, 200 epochs x 2,400 of 9,600 pairs, batch 128, temperature 0.1.
Batches, augmentations and partners are identical in all configurations of a seed (own noise generator).
Step B: --arm off --lam R|U1|U2|C (plain encoder).   Step C: --arm cond (conv + final adapters, PaLoRA schedule, 15 preferences, exclusive routing).
    python3 steer_v2/exp47b_bottleneck/train47b.py --arm off --lam C --sigma 0.25 --seed 42
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader, RandomSampler
from torch.utils.tensorboard import SummaryWriter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp08_steer_preference"), os.path.join(HERE, "..", "exp07_final_benchmark")]
import train as T                                                  # noqa: E402  (datasets, unified_u1, exclusive_groups, GRID)
from common import build, trunk, head, mix, schedule_prefs, DATA, LORA_RANK, LORA_ALPHA, LORA_LR_MULT   # noqa: E402
from pareto_ssl.losses import infonce_cross                        # noqa: E402
from pareto_ssl.datasets import _aug_for, PAIR, N_TRAIN            # noqa: E402
from pareto_ssl.benchmark import set_seed                          # noqa: E402
from probe_encoders import Imgs                                    # noqa: E402
from lib.paths import PHASES                                       # noqa: E402

LAMS = {"R": (1., 0., 0.), "U1": (0., 1., 0.), "U2": (0., 0., 1.), "C": (1 / 3, 1 / 3, 1 / 3)}
HEADS = ("proj_r1", "proj_r2", "proj_u1", "proj_u2")


class Data(T.ExpandedTrain):
    """two views per modality, one view of the U1 partner (M1) and of the U2 partner (M2), record / partner ids, descriptor cosines."""
    def __init__(self, data, extra, asset):
        super().__init__(data, extra); z = np.load(asset); self.Q = [z["p1"].astype(int), z["p2"].astype(int)]; self.S = [z["s1"].astype(np.float32), z["s2"].astype(np.float32)]
        self.cl = z["clusters"]; self.K = int(self.cl.max()) + 1; assert len(self.records) == len(self.cl) == 9600

    def img(self, i, k):
        return Image.open(os.path.join(self.data_dir, self.records[i][("M1_path", "M2_path")[k]])).convert("RGB")

    def __getitem__(self, i):
        x, pid, sim = [], [], []
        for k in (0, 1):
            c = int(torch.randint(self.K - 1, (1,))); c += c >= self.cl[i]; p = int(self.Q[k][i, c]); im, aug = self.img(i, k), _aug_for(PAIR[k])
            x += [aug(im), aug(im), aug(self.img(p, k))]; pid.append(p); sim.append(self.S[k][i, c])
        return x, i, pid[0], pid[1], sim[0], sim[1]


def erank(Z):
    s = torch.linalg.svdvals((Z - Z.mean(0)).float()); p = s / s.sum(); return float(torch.exp(-(p * torch.log(p + 1e-12)).sum()))


def gnorm(gs):
    return float(torch.sqrt(sum((g ** 2).sum() for g in gs if g is not None))) if any(g is not None for g in gs) else 0.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=["off", "cond"], default="off"); ap.add_argument("--lam", choices=list(LAMS), default="C"); ap.add_argument("--sigma", type=float, required=True)
    ap.add_argument("--loss-weight", choices=["pref", "uniform"], default="pref", help="Step C control"); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ramp", type=int, default=60); ap.add_argument("--epochs", type=int, default=200); ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--workers", type=int, default=20); ap.add_argument("--max-steps", type=int, default=0, help="TEST ONLY"); ap.add_argument("--tag", default="")
    ap.add_argument("--tb-every", type=int, default=10); ap.add_argument("--cos-every", type=int, default=100); ap.add_argument("--rep-every", type=int, default=5)
    a = ap.parse_args(); dev, t0, B = "cuda", time.time(), 128
    root = PHASES["exp29"].parent; name = f"exp47b{a.tag}_{a.arm}_sig{round(100 * a.sigma):03d}_" + (a.lam if a.arm == "off" else a.loss_weight) + f"_s{a.seed}"
    ck = root / "checkpoints" / name
    if (ck / "DONE").exists():
        print("already trained", name); return
    ck.mkdir(parents=True, exist_ok=True); tb = SummaryWriter(str(root / "exp47b_bottleneck" / "tb" / name))
    set_seed(a.seed); m = build(a.arm, dev, placement="all", seed=a.seed)
    ds = Data(DATA, str(PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200"), os.path.join(HERE, "assets", f"balanced9600_s{a.seed}.npz"))
    g = torch.Generator().manual_seed(a.seed); dl = DataLoader(ds, batch_size=B, sampler=RandomSampler(ds, num_samples=2400, generator=g), num_workers=a.workers, pin_memory=True,
                                                             drop_last=True, persistent_workers=True, generator=torch.Generator().manual_seed(a.seed + 1))
    ng = torch.Generator(dev).manual_seed(a.seed + 4747)
    nets = ("enc_m1", "enc_m2") + HEADS; named = [(n, p) for k in nets for n, p in m[k].named_parameters()]; isl = lambda n: any(s in n for s in T.LORA_KEYS)      # noqa: E731
    gr = [{"params": [p for n, p in named if not isl(n)], "lr": a.lr}]
    if a.arm == "cond":
        gr.append({"params": [p for n, p in named if isl(n)], "lr": a.lr * LORA_LR_MULT})
    opt = torch.optim.AdamW(gr, weight_decay=1e-4); sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=a.epochs)
    routes = T.exclusive_groups(m) if a.arm == "cond" else None; total = a.epochs * len(dl)
    val = json.load(open(os.path.join(DATA, "metadata.json")))[N_TRAIN:N_TRAIN + 200]
    Xv = [torch.cat(list(DataLoader(Imgs(DATA, val, k), batch_size=200))).to(dev) for k in ("M1_path", "M2_path")]
    active = [k for k, w in zip(("R", "U1", "U2"), LAMS[a.lam]) if w > 0 or a.arm == "cond"]
    cfg = dict(vars(a), name=name, latent_dim=512, proj_dim=256, placement="all", lora_alpha=LORA_ALPHA, lora_rank=LORA_RANK, adapter_init="steer", encoder="lora_alexnet", batch_size=B,
               train_lam=list(LAMS[a.lam]) if a.arm == "off" else None, active=active, steps=total, command=" ".join(sys.argv))

    def channel(h, sig):
        return h + sig * torch.randn(h.shape, device=dev, generator=ng) if sig else h

    def losses(x, idx, p1, p2, lam, sig, info=None):
        w, out = mix(lam), {}
        want = {0: ("R" in active, "U1" in active), 1: ("R" in active, "U2" in active)}; H = {}
        for k, e in ((0, "enc_m1"), (1, "enc_m2")):
            r_, u_ = want[k]
            for v in ([0] if r_ or u_ else []) + ([1, 2] if u_ else []):
                h = head(m[e], trunk(m[e], x[3 * k + v]), *w[k]); H[k, v] = channel(h, sig)
                if info is not None and v == 0:
                    info[f"norm/h{k + 1}_clean"], info[f"norm/h{k + 1}_noisy"] = float(h.norm(dim=1).mean()), float(H[k, v].norm(dim=1).mean())
                    info[f"snr/h{k + 1}_total"] = float((h ** 2).sum(1).mean() / max(sig ** 2 * h.shape[1], 1e-12)) if sig else float("nan")
                    info[f"snr/h{k + 1}_centred"] = float(((h - h.mean(0)) ** 2).sum(1).mean() / max(sig ** 2 * h.shape[1], 1e-12)) if sig else float("nan")
        if "R" in active:
            z1, z2 = m["proj_r1"](H[0, 0]), m["proj_r2"](H[1, 0]); out["R"] = infonce_cross(z1, z2)
            if info is not None:
                S = z1 @ z2.T; info["sim/R_pos"], info["sim/R_neg"] = float(S.diagonal().mean()), float((S.sum() - S.diagonal().sum()) / (B * (B - 1)))
        for k, u, p in ((0, "U1", p1), (1, "U2", p2)):
            if u in active:
                za, zb, zp = (m[f"proj_u{k + 1}"](H[k, v]) for v in (0, 1, 2))
                out[u] = T.unified_u1(za, zb, zp, torch.ones(B, dtype=torch.bool), idx, p, "mineonly", 1.0) / 2          # / 2: plain mean InfoNCE (mineonly carries a factor 2)
                if info is not None:
                    S = za @ zp.T; info[f"sim/{u}_pos_mined"], info[f"sim/{u}_neg"] = float(S.diagonal().mean()), float((S.sum() - S.diagonal().sum()) / (B * (B - 1)))
                    info[f"sim/{u}_own_view_not_trained"] = float((za * zb).sum(1).mean())
        return out

    @torch.no_grad()
    def reps(sig, step):
        gv = torch.Generator(dev).manual_seed(0)
        for pn, lam in (LAMS.items() if a.arm == "cond" else [(a.lam, LAMS[a.lam])]):
            w = mix(lam); Z = {}
            for k, e in ((0, "enc_m1"), (1, "enc_m2")):
                if "R" in active or f"U{k + 1}" in active:
                    h = head(m[e], trunk(m[e], Xv[k]), *w[k]); hn = h + sig * torch.randn(h.shape, device=dev, generator=gv); Z[f"h{k + 1}"], Z[f"h{k + 1}_noisy"] = h, hn
                    for q in ("R", f"U{k + 1}"):
                        if q in active:
                            Z[f"{q[0].lower()}{k + 1}_noisy"], Z[f"{q[0].lower()}{k + 1}"] = m[f"proj_{q[0].lower()}{k + 1}"](hn), m[f"proj_{q[0].lower()}{k + 1}"](h)
            for n, z in Z.items():
                tb.add_scalar(f"erank_{pn}/{n}", erank(z), step); tb.add_scalar(f"collapse_mean_cos_{pn}/{n}", float((torch.nn.functional.normalize(z.mean(0), dim=0) @ torch.nn.functional.normalize(z, dim=1).T).mean()), step)
            if "R" in active:
                for t_ in ("", "_noisy"):
                    tb.add_scalar(f"retrieval_{pn}/R@1{t_}", float(((Z["r1" + t_] @ Z["r2" + t_].T).argmax(1) == torch.arange(200, device=dev)).float().mean()), step)

    step, hist, tr = 0, [], time.time()
    for ep in range(a.epochs):
        seen, clh, acc = (set(), set()), np.zeros((2, ds.K)), {}
        for x, idx, p1, p2, s1, s2 in dl:
            sig = a.sigma * min(1.0, step / max(1, a.ramp * len(dl))); x = [v.to(dev, non_blocking=True) for v in x]
            log, cosd = step % a.tb_every == 0, step % a.cos_every == 0; info = {} if log else None; opt.zero_grad(set_to_none=True)
            if a.arm == "off":
                L = losses(x, idx, p1, p2, LAMS[a.lam], sig, info); W = dict(zip(("R", "U1", "U2"), LAMS[a.lam]))
                if cosd and len(L) > 1:                              # read-only: conflict of the objectives on each encoder
                    for k, e in ((1, "enc_m1"), (2, "enc_m2")):
                        ps = list(m[e].parameters()); ga, gb = (torch.cat([q.flatten() for q in torch.autograd.grad(L[o], ps, retain_graph=True)]) for o in ("R", f"U{k}"))
                        tb.add_scalar(f"grad_cos/R_vs_U{k}_enc{k}", float(torch.nn.functional.cosine_similarity(ga, gb, 0)), step)
                        tb.add_scalar(f"grad_obj/R_enc{k}", float(ga.norm()), step); tb.add_scalar(f"grad_obj/U{k}_enc{k}", float(gb.norm()), step)
                sum(W[k] * v for k, v in L.items()).backward(); Lm = {k: float(v) for k, v in L.items()} if log else {}
            else:                                                    # Step C: exclusive routing, preference by preference (as exp27 exclusive_step)
                prefs = schedule_prefs("palora", T.GRID, step, total); Lm = {}
                for i, lam in enumerate(prefs):
                    L = losses(x, idx, p1, p2, lam, sig, info if i == 0 else None); W = (1 / 3,) * 3 if a.loss_weight == "uniform" else lam
                    raw = {}
                    for j, (o, w_) in enumerate(zip(("R", "U1", "U2"), W)):
                        Lm[o] = Lm.get(o, 0.0) + float(L[o]) / len(prefs)
                        gs = torch.autograd.grad(L[o] * w_ / len(prefs), routes[o], retain_graph=j < 2, allow_unused=True); raw[o] = gs
                        for q, g_ in zip(routes[o], gs):
                            if g_ is not None:
                                q.grad = g_.clone() if q.grad is None else q.grad + g_
                    if cosd:
                        for k in (1, 2):
                            base = [n for n, q in enumerate(routes[f"U{k}"]) if any(q is r for r in routes["R"])]; pos = {id(r): n for n, r in enumerate(routes["R"])}
                            ga = torch.cat([raw["R"][pos[id(routes[f"U{k}"][n])]].flatten() for n in base]); gb = torch.cat([raw[f"U{k}"][n].flatten() for n in base])
                            if ga.norm() > 0 and gb.norm() > 0:
                                acc.setdefault(f"grad_cos/R_vs_U{k}_enc{k}", []).append(float(torch.nn.functional.cosine_similarity(ga, gb, 0)))
            if log:
                if not all(np.isfinite(v) for v in Lm.values()):
                    raise RuntimeError(f"non-finite loss at step {step}: {Lm}")
                for k in nets:
                    info[f"grad_norm/{k}"] = gnorm([p.grad for p in m[k].parameters()])
                info |= {f"loss/L_{k}": v for k, v in Lm.items()} | {"train/sigma": sig, "train/lr": opt.param_groups[0]["lr"], "mining/U1_distance": 1 - float(s1.float().mean()),
                         "mining/U2_distance": 1 - float(s2.float().mean()), "time/s_per_step": (time.time() - tr) / max(1, step)}
                for k, v in info.items():
                    if np.isfinite(v):
                        tb.add_scalar(k, v, step)
                hist.append(dict(step=step, sigma=sig, **{k: round(v, 5) for k, v in Lm.items()}))
            opt.step(); step += 1
            for k, p in enumerate((p1, p2)):
                seen[k].update(p.tolist()); np.add.at(clh[k], ds.cl[p.numpy()], 1)
            if a.max_steps and step >= a.max_steps:
                break
        sch.step()
        for k in (0, 1):
            q = clh[k] / clh[k].sum(); tb.add_scalar(f"mining/U{k + 1}_unique_partners_per_epoch", len(seen[k]), step)
            tb.add_scalar(f"mining/U{k + 1}_partner_cluster_entropy_bits", float(-(q[q > 0] * np.log2(q[q > 0])).sum()), step)
            tb.add_histogram(f"mining/U{k + 1}_partner_clusters", np.repeat(np.arange(ds.K), clh[k].astype(int)), step)
        for k, v in acc.items():
            tb.add_scalar(k, float(np.mean(v)), step)
        if ep % a.rep_every == 0 or ep == a.epochs - 1:
            reps(sig, step); print(f"ep {ep + 1} step {step} sigma {sig:.3f} {hist[-1]} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        if a.max_steps and step >= a.max_steps:
            break
    cfg["minutes"] = (time.time() - t0) / 60; tb.add_scalar("time/train_minutes", cfg["minutes"], step); tb.close()
    for k, v in m.items():
        torch.save(v.state_dict(), ck / f"{k}.pth")
    json.dump(hist, open(ck / "train_log.json", "w")); json.dump(cfg, open(ck / "config.json", "w"), indent=1); (ck / "DONE").touch(); print("DONE", name, f"{cfg['minutes']:.1f} min", flush=True)


if __name__ == "__main__":
    main()

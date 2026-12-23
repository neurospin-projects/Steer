"""Exp49: cross-modal CLUB as stage B, from the Exp48 F checkpoint (encoder 256, heads 128, conditional negatives, mined U1). No preference, no steering. Protocol: EXP49_protocol_*.md
config  A  frozen encoders and shared heads, no CLUB      B  same + CLUB      C  everything trainable, no CLUB      D  same + CLUB
loss    L_R + L_U1(F) + L_U2(F) + beta * [CLUB(u1, sg r2) + CLUB(u2, sg r1)];  each CLUB = clamp(mean of TWO critics, min 0) (Exp27 / Exp44 convention; signed values logged)
critics critic44: FactorCL CLUBInfoNCECritic, Adam 1e-4, fitted on detached representations of cached augmented training pairs, held-out loss, early stopping, best weights restored
cycle   1 fit and check -> 2 freeze the critics -> 3 `block` updates (starts at 1, at most 5) -> 4 recompute the representations -> 5 warm refresh, as many critic updates as needed -> 6 check.
        block + 1 after 5 stable refreshes in a row; block - 1 when the critics in use had gone stale (held-out loss > 0.1 nats above the refreshed ones); back to 1 after a recovery.
check   Exp44 thresholds: the two critics agree (cos >= 0.7, norm ratio in [0.5, 2], on d CLUB / d u and on the head-parameter gradient), held-out losses within 0.1 nats.
audit   every 25 updates an INDEPENDENT critic is fitted from scratch: each critic in use must agree with it by the same thresholds.
failure -> updates pause, both critics refitted from scratch (at most 3 attempts) -> otherwise the last reliable model is restored, saved and the run stops.
        A direction where new critics find no dependence (held-out AUC <= 0.55 and loss >= -0.05 nats) is reported as exhausted, not as a failure: its penalty is off until the next refresh.
        A / C only fit scratch pairs every 50 updates, as a diagnostic: they never act on the loss and never stop.
extension (EXP49EXT_protocol_*.md, all off by default)
        --label       run name exp49e_<label>
        --no-mining   L_U1 = the conditional SimCLR of Exp48 E (ordinary positives only) instead of the unified objective with mined partners
        --split       one gate per direction: a direction whose critics cannot be repaired is SUSPENDED (its CLUB term is off, its contrastive loss stays), the other one goes on;
                      new critics are tried again at every audit (25 updates), by the same thresholds. Nothing is rolled back.
        --resume N    continue a run saved at update N: the first N batches are skipped, new optimiser with warm-up, new critics
No factor label is read here.    python3 steer_v2/exp49_club/train49.py --config D
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, RandomSampler

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [os.path.join(HERE, "..", "exp48_conditional"), os.path.join(HERE, "..", "exp44_club_reliable")]
import train48 as E                                                # noqa: E402
import critic44 as K                                               # noqa: E402
from common import load, DATA                                      # noqa: E402

CFG = {"A": (False, False), "B": (False, True), "C": (True, False), "D": (True, True)}       # (encoders and shared heads trainable, CLUB)
UNIQ = {"12": ("U1", {"proj_u1", "enc_m1"}), "21": ("U2", {"proj_u2", "enc_m2"})}


class ImagePool(K.Pool):
    """Exp44 pool on both augmented views of the 9,600 training pairs (19,200 rows). When the encoders move, h and r are recomputed from the cached images."""
    def __init__(self, m, loader, moving, val_pairs, batch, seed, dev):
        self.moving, self.x, H, I = moving, ([], []), ([], []), []
        for v1, v2, i in loader:
            for a, b in zip(v1, v2):
                for k, x in enumerate((a, b)):
                    if moving:
                        self.x[k].append(x.to(dev).half())
                    else:
                        with torch.no_grad():
                            H[k].append(m[f"enc_m{k + 1}"](x.to(dev)))
                I.append(i.to(dev))
        h = [torch.cat(z) for z in H] if not moving else self.encode(m)
        with torch.no_grad():
            super().__init__(h[0], h[1], m["proj_r1"](h[0]), m["proj_r2"](h[1]), torch.cat(I), val_pairs, batch, seed)
        self.refresh_u(m)

    @torch.no_grad()
    def encode(self, m):
        return [torch.cat([m[f"enc_m{k + 1}"](x.float()) for x in self.x[k]]) for k in (0, 1)]

    @torch.no_grad()
    def update(self, m):
        if self.moving:
            h = self.encode(m); self.h = {"u1": h[0], "u2": h[1]}; self.r = {"r1": m["proj_r1"](h[0]), "r2": m["proj_r2"](h[1])}
        self.refresh_u(m)


class WithIndex(torch.utils.data.Dataset):
    def __init__(self, d): self.d = d
    def __len__(self): return len(self.d)
    def __getitem__(self, i): v = self.d[i]; return v[0], v[1], i


def fit_warm(c, opt, pool, d, budget, every=50, patience=3, tol=0.005):
    """adaptive refresh: train until the held-out loss stops improving, restore the best weights. Returns (converged, updates, best, history) as K.fit_converged."""
    return K.fit_converged(c, opt, pool, d, budget, eval_every=every, patience=patience, tol=tol)


@torch.no_grad()
def scores(c, pool, d):
    """mean score of matched and of mismatched pairs on the held-out batches"""
    uk, rk, _ = K.DIRS[d]; P_, N_ = [], []
    for b in pool.val_batches:
        u, r = pool.u[uk][b], pool.r[rk][b]; B = len(b); T = c._f(torch.cat([r.unsqueeze(1).expand(B, B, -1), u.unsqueeze(0).expand(B, B, -1)], -1)).squeeze(-1); m = T.diagonal().mean(); P_.append(float(m)); N_.append(float((T.sum() - T.diagonal().sum()) / (B * (B - 1))))
    return float(np.mean(P_)), float(np.mean(N_))


class Pair:
    """the two critics of one direction"""
    def __init__(self, d, dim, seed, dev):
        self.d, self.dim, self.seed, self.dev, self.n, self.c, self.on = d, dim, seed, dev, 0, None, True; self.sus = False

    def new(self, k=2):
        self.n += 1; s = self.seed * 10000 + 1000 * (self.d == "21") + 2 * self.n
        return [K.new_critic(self.dim, self.dim, s + j, self.dev) for j in range(k)]

    def fit(self, cs, pool, budget, warm=False):
        for c, _ in cs:
            c.requires_grad_(True)
        out = [(fit_warm if warm else K.fit_converged)(c, o, pool, self.d, budget) for c, o in cs]
        for c, _ in cs:
            c.requires_grad_(False)
        return out

    def club(self, u, r):
        return torch.stack([c(u, r) for c, _ in self.c])


ATTEMPTS, STALE, NEED_CONV = 3, K.LOSS_TOL, True


def refresh(P, m, pool, budget, mode, tb, step, count, split=False):
    """mode: scratch | warm | audit (= warm, then an independent critic from scratch). Returns (reliable, stable, summary). Labels are never used."""
    ok_all, stable, S, asked = True, True, {}, mode; t0 = time.time()
    for d, p in P.items():
        mode = asked
        if p.sus:
            if asked != "audit":
                continue
            mode = "scratch"                                        # suspended: try a new pair
        s = dict(attempts=0, was_suspended=float(p.sus), from_scratch=float(mode == "scratch"), on=1.0)
        def check(a, b, tag):
            ag = K.agreement(a, b, m, pool, d); gap = abs(K.val_loss(a, pool, d) - K.val_loss(b, pool, d)); s.update({f"{tag}_{k}": float(ag[k]) for k in ("cos_u", "cos_param", "cos_param_min", "ratio_u", "ratio_param", "n_near_zero")} | {f"{tag}_loss_gap": gap})
            return K.agree_ok(ag) and gap <= K.LOSS_TOL
        if mode == "scratch":
            p.c = p.new(); fit = p.fit(p.c, pool, budget)
        else:
            before = [K.val_loss(c, pool, d) for c, _ in p.c]; fit = p.fit(p.c, pool, budget, warm=True); s["stale_loss"] = float(np.mean(before) - np.mean([f[2] for f in fit])); stable &= s["stale_loss"] <= STALE
        conv = all(f[0] for f in fit) or not NEED_CONV; s["updates_total"] = float(sum(f[1] for f in fit)); ok = check(p.c[0][0], p.c[1][0], "agree") and conv
        if mode == "audit":
            ind = p.new(1); fi = p.fit(ind, pool, budget)[0]; s |= dict(audit_auc=K.auc(ind[0][0], pool, d), audit_val_loss=fi[2], audit_updates=float(fi[1])); q = [check(c, ind[0][0], f"audit{j + 1}") for j, (c, _) in enumerate(p.c)]; s["audit_ok"] = float(all(q)); ok = ok and all(q)
        s["reliable_before_recovery"] = float(ok)
        while not ok and s["attempts"] < ATTEMPTS:                  # representation updates are paused here
            s["attempts"] += 1; stable = False; p.c = p.new(); fit = p.fit(p.c, pool, budget); s["updates_total"] += sum(f[1] for f in fit); ok = check(p.c[0][0], p.c[1][0], "agree") and (all(f[0] for f in fit) or not NEED_CONV); s["from_scratch"] = 1.0
            if not ok and all(K.auc(c, pool, d) <= .55 and f[2] >= -.05 for (c, _), f in zip(p.c, fit)):
                s["on"] = 0.0; ok = True
        for j, f in enumerate(fit):
            c = p.c[j][0]; a_, b_ = scores(c, pool, d); s |= {f"train_loss_{j + 1}": f[3][-1][1], f"val_loss_{j + 1}": f[2], f"updates_{j + 1}": float(f[1]), f"club_signed_val_{j + 1}": K.club_val(c, pool, d)[0], f"score_matched_{j + 1}": a_, f"score_mismatched_{j + 1}": b_, f"auc_{j + 1}": K.auc(c, pool, d)}
        p.on = bool(s["on"]) and (ok or not split); p.sus = split and not ok; s["suspended"] = float(p.sus); s["reliable"] = float(ok); ok_all &= ok; count["failures"] += s["reliable_before_recovery"] == 0; count["attempts"] += s["attempts"]; count["critic_updates"] += s["updates_total"]; S[d] = s
        for k, v in s.items():
            if math.isfinite(v):
                tb.add_scalar(f"critic{d}/{k}", v, step)
    for k, v in count.items():
        tb.add_scalar(f"reliability/{k}_total", v, step)
    tb.add_scalar("time/critic_refresh_s", time.time() - t0, step)
    print(f"step {step} {asked} ({time.time() - t0:.0f} s): " + " | ".join(f"{d} {'ok' if s['reliable'] else 'UNRELIABLE'}{'' if s['on'] else ' EXHAUSTED'}{' SUSPENDED' if s['suspended'] else ' REACTIVATED' if s['was_suspended'] else ''}{' recovered after ' + str(s['attempts']) if s['attempts'] else ''} cos {s['agree_cos_u']:.2f}/{s['agree_cos_param']:.2f} ratio {s['agree_ratio_param']:.2f} val {s['val_loss_1']:.2f}/{s['val_loss_2']:.2f} upd {s['updates_total']:.0f} auc {(s['auc_1'] + s['auc_2']) / 2:.3f}"
          + (f" stale {s['stale_loss']:+.2f}" if "stale_loss" in s else "") + (f" audit cos {min(s['audit1_cos_u'], s['audit2_cos_u'], s['audit1_cos_param'], s['audit2_cos_param']):.2f} gap {max(s['audit1_loss_gap'], s['audit2_loss_gap']):.2f} auc {s['audit_auc']:.3f}" if "audit_auc" in s else "") for d, s in S.items()), flush=True)
    return ok_all, stable, S


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--config", choices=list(CFG), required=True); ap.add_argument("--start", default="exp48_red128_condmine_s42"); ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--steps", type=int, default=300); ap.add_argument("--beta", type=float, default=0.5); ap.add_argument("--lr", type=float, default=3e-4); ap.add_argument("--warmup", type=int, default=20, help="linear learning-rate warm-up (new optimiser on pretrained weights)"); ap.add_argument("--max-block", type=int, default=5); ap.add_argument("--grow-after", type=int, default=5); ap.add_argument("--audit-every", type=int, default=25); ap.add_argument("--snap", default="50,100,200")
    ap.add_argument("--budget", type=int, default=30000); ap.add_argument("--workers", type=int, default=11); ap.add_argument("--match", default="", help="CLUB run whose stopping step is also saved (controls)")
    ap.add_argument("--tag", default=""); ap.add_argument("--label", default=""); ap.add_argument("--no-mining", action="store_true"); ap.add_argument("--split", action="store_true"); ap.add_argument("--resume", type=int, default=0); ap.add_argument("--test-cos", type=float, default=0.0, help="TEST ONLY: agreement threshold"); a = ap.parse_args()
    from torch.utils.tensorboard import SummaryWriter
    from evalfast import lin_cka, hsic_rbf
    from probe_encoders import Imgs
    if a.test_cos:
        global NEED_CONV; NEED_CONV = False
        K.COS_MIN, K.RATIO_LO, K.RATIO_HI, K.LOSS_TOL = a.test_cos, 0.0, 1e9, 1e9
    dev, t0 = "cuda", time.time(); root = E.PHASES["exp29"].parent; joint, club = CFG[a.config]; name = f"exp49e{a.tag}_{a.label}_s{a.seed}" if a.label else f"exp49c{a.tag}_{a.config}_s{a.seed}"; ck = root / "checkpoints" / name
    if (ck / "DONE").exists():
        print("already trained", name); return
    E.set_seed(a.seed); m, cfg = load(str(root / "checkpoints" / a.start), "final", dev); assert cfg["arch"] == "red128" and cfg["unique"] == "condmine" and cfg["seed"] == a.seed, "Exp49 starts from Exp48 F"; assert not a.resume or (cfg["steps_done"] == a.resume and cfg["config"] == a.config), "wrong resume checkpoint"
    ck.mkdir(parents=True, exist_ok=True); nets = E.NETS if joint else ("proj_u1", "proj_u2")
    for k, v in m.items():
        v.requires_grad_(k in nets)
    named = [(k, p) for k in nets for p in m[k].parameters()]; params = [p for _, p in named]; start = {k: {n: t.clone() for n, t in m[k].state_dict().items()} for k in E.NETS}
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=1e-4)
    snaps = {int(x) for x in a.snap.split(",") if x and int(x) < a.steps}
    if a.match:
        n = json.load(open(root / "checkpoints" / a.match / "config.json"))["steps_done"]; snaps |= {n} if 0 < n < a.steps else set()
    XTRA = str(E.PHASES["exp14"] / "dataset" / "trifeature_v2_A_C_train_extra7200"); ds = E.MinedViews(DATA, XTRA, np.load(os.path.join(HERE, "..", "exp22_mined_positives", "assets", f"mining9600_s{a.seed}.npz"))["full"]); assert len(ds) == 9600
    G = lambda i: torch.Generator().manual_seed(a.seed * 1000 + 490 + i)      # noqa: E731    separate streams: critic work cannot change the training batches
    pool = ImagePool(m, DataLoader(WithIndex(E.T.ExpandedTrain(DATA, XTRA)), batch_size=256, shuffle=True, num_workers=a.workers, generator=G(0)), joint, torch.randperm(9600, generator=G(1))[:1280], E.B, a.seed * 1000 + 492, dev)
    dl = DataLoader(ds, batch_size=E.B, sampler=RandomSampler(ds, num_samples=2400, generator=G(4)), num_workers=a.workers, pin_memory=True, drop_last=True, persistent_workers=True, generator=G(5))
    val = json.load(open(os.path.join(DATA, "metadata.json")))[E.N_TRAIN:E.N_TRAIN + 200]; Xv = [torch.cat(list(DataLoader(Imgs(DATA, val, k), batch_size=200))).to(dev) for k in ("M1_path", "M2_path")]
    tb = SummaryWriter(str(root / "exp49_club" / "tb" / name)); tb.add_text("config", json.dumps(vars(a) | dict(trainable=nets, club=club))); print(name, "pool", len(pool.tr), "train rows", len(pool.val_batches), "validation batches", f"{time.time() - t0:.0f} s", flush=True)
    P = {d: Pair(d, cfg["proj_dim"], a.seed, dev) for d in K.DIRS}; P["12"].n = P["21"].n = 250 if a.resume else 0; s, buf, hist, Z0, status = tuple(cfg["bandwidth"]), ([], []), [], {}, "completed"

    @torch.no_grad()
    def diag(step):
        Z = dict(zip(("h1", "h2"), (m["enc_m1"](Xv[0]), m["enc_m2"](Xv[1])))); Z |= {f"{q}{k}": m[f"proj_{q}{k}"](Z[f"h{k}"]) for q in "ru" for k in (1, 2)}
        if not Z0:
            Z0.update(Z)
        for k, z in Z.items():
            sv = torch.linalg.svdvals(z - z.mean(0)); p = sv / sv.sum(); q = dict(rep_erank=torch.exp(-(p * torch.log(p + 1e-12)).sum()), rep_var_min=z.var(0).min(), rep_mean_cos=F.cosine_similarity(z, z.mean(0)[None]).mean(),
                                                                                       drift_1_minus_cos=1 - F.cosine_similarity(z, Z0[k]).mean(), drift_1_minus_cka=1 - lin_cka(z.cpu().numpy(), Z0[k].cpu().numpy()))
            for n, v in q.items():
                tb.add_scalar(f"{n}/{k}", float(v), step)
        for k in E.NETS:
            sd = m[k].state_dict(); num = sum(float(((sd[n] - t) ** 2).sum()) for n, t in start[k].items()); dr = math.sqrt(num / sum(float((t ** 2).sum()) for t in start[k].values())); tb.add_scalar(f"drift_parameters/{k}", dr, step)
            assert k in nets or dr == 0, f"frozen {k} changed"
        for x, y in (("u1", "r2"), ("u2", "r1"), ("u1", "r1"), ("u2", "r2"), ("r1", "r2")):
            tb.add_scalar(f"dependence_cka/{x}_{y}", lin_cka(Z[x].cpu().numpy(), Z[y].cpu().numpy()), step); tb.add_scalar(f"dependence_hsic_over_null/{x}_{y}", hsic_rbf(Z[x].cpu().numpy(), Z[y].cpu().numpy(), perms=5)["ratio"], step)
        tb.add_scalar("val/L_R", float(E.infonce_cross(Z["r1"], Z["r2"])), step)

    def save(path, n, st):
        path.mkdir(parents=True, exist_ok=True)
        for k, v in m.items():
            torch.save(v.state_dict(), path / f"{k}.pth")
        json.dump(cfg | dict(name=path.name, exp49=vars(a), config=a.config, stage="CLUB", unique="condmine", steps_done=n, status=st, reliability=count, events=events, critics=crit_log, minutes=(time.time() - t0) / 60, command=" ".join(sys.argv)), open(path / "config.json", "w"), indent=1)

    crit_log, events, count = [], [], dict(failures=0, attempts=0, critic_updates=0); step = a.resume; diag(step); ok, _, S = refresh(P, m, pool, a.budget, "scratch", tb, step, count, a.split); crit_log.append(dict(step=step, block=0, mode="scratch", **S)); since = calm = 0; block = 1; done = club and not ok and not a.split; skip = a.resume; events += [dict(step=step, direction=d, event="suspended") for d, q in S.items() if q["suspended"]]
    state = lambda: {k: {n: t.clone() for n, t in m[k].state_dict().items()} for k in nets}; good = (0, state())      # noqa: E731    last model with reliable critics
    if done:
        status = "critics unreliable before any update"
    flat = lambda g, k: torch.cat([(x if x is not None else torch.zeros_like(p)).flatten() for (n, p), x in zip(named, g) if n == k])      # noqa: E731
    while not done:
        for v1, v2, *mx in dl:
            if skip:                                                # same batches as the uninterrupted runs
                skip -= 1; continue
            x = [v.to(dev, non_blocking=True) for v in (*v1, *v2)]; bi, pi, xp1, xp2 = (t.to(dev, non_blocking=True) for t in mx); o = E.forward(m, x)
            for b_, R in zip(buf, (o["R1"], o["R2"])):
                b_.append(R); del b_[:-8]
            if len(buf[0]) == 8 and step % E.CAL == 0:
                s = (E.calibrate(buf[1]), E.calibrate(buf[0]))
            mq, mine = {}, None
            if not a.no_mining:
                zp = m["proj_u1"](m["enc_m1"](xp1))
                with torch.no_grad():
                    Rp = m["proj_r2"](m["enc_m2"](xp2))
                mine = dict(fn=lambda o, s1, rh: (lambda u: (mq.update(u[1]), u[0])[1])(E.cond_unified(o["u1a"], o["u1b"], zp, o["R2"], Rp, bi, pi, s1, 1.0, 1.0)))
            L, _ = E.objectives(o, s, 1.0, mine)
            parts = {k: v for k, v in L.items() if joint or k != "R"}; log = step % 10 == 0; g = lambda y: torch.autograd.grad(y, params, retain_graph=True, allow_unused=True)      # noqa: E731
            gS = g(sum(parts.values())); info = {f"loss/L_{k}": float(v) for k, v in L.items()} | {"weights/bandwidth_U1_from_r2": s[0], "weights/bandwidth_U2_from_r1": s[1]} | ({} if a.no_mining else {"mining/sim_u1_partner": float(mq["sim_mined"]), "mining/loss_partner": float(mq["mined"]), "mining/loss_instance": float(mq["inst"])})
            if club:
                C = {"12": P["12"].club(o["u1a"], o["r2"].detach()), "21": P["21"].club(o["u2a"], o["r1"].detach())}; info |= {f"club/{d}_active": float(P[d].on) for d in P}; pen = {d: c.mean().clamp(min=0) * P[d].on for d, c in C.items()}; gC = g(a.beta * (pen["12"] + pen["21"]))
                for d, c in C.items():
                    info |= {f"club/{d}_critic1": float(c[0]), f"club/{d}_critic2": float(c[1]), f"club/{d}_mean_signed": float(c.mean()), f"club/{d}_penalty": a.beta * float(pen[d])}
                for k in nets:
                    x_, y_ = flat(gS, k), flat(gC, k); info |= {f"grad_contrastive/{k}": float(x_.norm()), f"grad_club/{k}": float(y_.norm()), f"grad_ratio_club_over_contrastive/{k}": float(y_.norm() / x_.norm().clamp(min=1e-12)), f"grad_cos_contrastive_club/{k}": float(F.cosine_similarity(x_, y_, 0))}
                if log:
                    for d, (_, allowed) in UNIQ.items():             # routing: CLUB(u_k) reaches only head k and, in D, encoder k
                        gd = g(pen[d]) if float(pen[d]) > 0 else None; hit = {k for k in nets if gd is not None and float(flat(gd, k).norm()) > 0}; assert hit <= allowed, f"CLUB {d} reaches {hit}"
                        assert gd is None or hit == allowed & set(nets), f"CLUB {d} does not reach {allowed & set(nets)}"
            else:
                gC = [None] * len(params); info |= {f"grad_contrastive/{k}": float(flat(gS, k).norm()) for k in nets}
            if log:
                for q, l_ in parts.items():
                    gq = g(l_); info |= {f"grad_L_{q}/{k}": float(flat(gq, k).norm()) for k in nets}
            if not all(math.isfinite(v) for v in info.values()):
                raise RuntimeError(f"non-finite value at step {step}: {info}")
            for p, x_, y_ in zip(params, gS, gC):
                p.grad = x_ if y_ is None else y_ if x_ is None else x_ + y_
            opt.param_groups[0]["lr"] = info["train/lr"] = a.lr * min(1.0, (step - a.resume + 1) / max(1, a.warmup)); opt.step(); step += 1
            for k, v in info.items():
                tb.add_scalar(k, v, step)
            hist.append(dict(step=step, **{k: round(v, 5) for k, v in info.items() if k.startswith(("loss", "club", "grad_ratio", "grad_cos"))}))
            since += 1; audit = step % a.audit_every == 0
            if step % 5 == 0:
                diag(step)
            if club and (audit or step >= a.steps or ((since >= block or step in snaps) and not all(p.sus for p in P.values()))):
                pool.update(m); used = since; ok, stable, S = refresh(P, m, pool, a.budget, "audit" if audit else "warm", tb, step, count, a.split); crit_log.append(dict(step=step, block=used, mode="audit" if audit else "warm", **S)); since = 0
                stale = any(q.get("stale_loss", 0) > STALE for q in S.values()); rec = any(q["attempts"] and not q["was_suspended"] for q in S.values()); calm = calm + 1 if stable else 0; block = 1 if rec else max(1, block - 1) if stale else block
                if calm >= a.grow_after and block < a.max_block:
                    block += 1; calm = 0
                tb.add_scalar("reliability/updates_between_refreshes", block, step)
                if a.split:
                    for d, q in S.items():
                        if q["suspended"] != q["was_suspended"]:
                            events.append(dict(step=step, direction=d, event="suspended" if q["suspended"] else "reactivated"))
                            if q["suspended"] and sum(e["direction"] == d and e["event"] == "suspended" for e in events) == 1:
                                snaps.add(step)                      # also evaluated: the model when CLUB of this direction is first switched off
                elif ok:
                    good = (step, state())
                else:
                    for k, sd in good[1].items():
                        m[k].load_state_dict(sd)
                    status, done = f"critics unreliable at step {step}, not recovered in {ATTEMPTS} attempts; model of step {good[0]} restored", True; step = good[0]
            elif not club and step % 50 == 0:
                pool.update(m); ok, _, S = refresh(P, m, pool, a.budget, "scratch", tb, step, count); crit_log.append(dict(step=step, block=50, mode="scratch", **S))
            if step in snaps and not done and step < a.steps:
                save(root / "checkpoints" / f"{name}_at{step}", step, "snapshot")
            if step % 10 == 0 or done:
                print(f"  step {step} " + " ".join(f"{k.split('/')[-1]} {v:.3f}" for k, v in info.items() if k.startswith(("loss/", "club/")) and "critic" not in k) + (f" | block {block} | CLUB/contrastive " + " ".join(f"{k} {info[f'grad_ratio_club_over_contrastive/{k}']:.1f}" for k in nets) if club else "") + f" ({(time.time() - t0) / 60:.1f} min)", flush=True)
            if step >= a.steps or done:
                done = True; break
    save(ck, step, status); json.dump(hist, open(ck / "train_log.json", "w")); tb.close(); (ck / "DONE").touch(); print("DONE", name, status, step, "updates", f"{(time.time() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()

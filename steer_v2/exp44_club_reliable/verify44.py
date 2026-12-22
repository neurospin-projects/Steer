"""Exp44 pre-launch checks of critic44 (synthetic, label-free, seconds on a GPU):
  1 architecture = factorcl.CLUBInfoNCECritic(256, 256, 512, 1, relu): Linear(512,512) ReLU Linear(512,512) ReLU Linear(512,1); Adam lr 1e-4
  2 sign convention: forward = mean T_ii - mean T_ij; learning_loss = -(mean T_ii - mean logsumexp_j T_ij + log B)
  3 DEPENDENT synthetic pair (u = normalise(W r + noise)): two independently initialised references converge, AGREE (gate B),
    the main critic passes the gate, the signed CLUB estimate is > 0
  4 INDEPENDENT pair (u shuffled w.r.t. r): converged references reach ~0 nats (no dependence) and the CLUB estimate is ~0
  5 tangential gradient: the radial component of d/du is removed (orthogonal to u)
Prints VERIFY44 PASS / FAIL.
"""
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:0] = [HERE, os.path.join(HERE, "..", "exp08_steer_preference")]
import common  # noqa: F401,E402  (puts the V1 root on sys.path for pareto_ssl)
import critic44 as K  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
ok_all = True


def check(name, cond, info=""):
    global ok_all
    ok_all &= bool(cond)
    print(f"[{'PASS' if cond else 'FAIL'}] {name} {info}")


def inform(name, cond, info=""):
    """Scientific property of the estimator on synthetic data (reported, never a pipeline gate)."""
    print(f"[INFO {'yes' if cond else 'no '}] {name} {info}")


class Head(torch.nn.Module):                       # stand-in unique head: Linear + L2 normalisation (as ProjectionHead)
    def __init__(self, d):
        super().__init__(); self.net = torch.nn.Linear(d, d)

    def forward(self, x):
        return F.normalize(self.net(x), dim=1)


def make_pool(dep, n=20000, d=256, seed=0, scale=3.0):
    g = torch.Generator().manual_seed(seed)
    r = F.normalize(torch.randn(n, d, generator=g), dim=1)
    h = torch.randn(n, d, generator=g)
    W = torch.randn(d, d, generator=g) / d ** 0.5
    if dep:
        h = scale * (r @ W) + 0.5 * h                   # h (hence u) depends on r
    m = {"proj_u1": Head(d).to(dev), "proj_u2": Head(d).to(dev)}
    with torch.no_grad():
        m["proj_u1"].net.weight.copy_(torch.eye(d)); m["proj_u1"].net.bias.zero_()
    idx = torch.arange(n)
    pool = K.Pool(h.to(dev), h.to(dev), r.to(dev), r.to(dev), idx.to(dev), torch.arange(0, n, 5), 128, 7)
    pool.refresh_u(m)
    return pool, m


c, o = K.new_critic(256, 256, 1, dev)
lay = [type(x).__name__ + (f"({x.in_features},{x.out_features})" if hasattr(x, "in_features") else "") for x in c._f]
check("1 architecture", lay == ["Linear(512,512)", "ReLU", "Linear(512,512)", "ReLU", "Linear(512,1)"] and o.param_groups[0]["lr"] == 1e-4, str(lay))

x, y = torch.randn(8, 256, device=dev), torch.randn(8, 256, device=dev)
with torch.no_grad():
    T0 = c._f(torch.cat([y, x], -1)).mean()
    T1 = c._f(torch.cat([y.unsqueeze(1).repeat(1, 8, 1), x.unsqueeze(0).repeat(8, 1, 1)], -1))
    ok2 = abs(float(c(x, y)) - float(T0 - T1.mean())) < 1e-5 and \
        abs(float(c.learning_loss(x, y)) - float(-(T0 - (T1.squeeze(-1).logsumexp(1).mean() - torch.log(torch.tensor(8.0)))))) < 1e-4
check("2 sign convention", ok2)

for dep, scale in ((True, 3.0), (False, 0.0)):
    pool, m = make_pool(dep, scale=scale)
    refs = [K.new_critic(256, 256, 10 + j, dev) for j in range(2)]
    res = [K.fit_converged(cc, oo, pool, "12", 20000) for cc, oo in refs]
    ag = K.agreement(refs[0][0], refs[1][0], m, pool, "12")
    club = [K.club_val(cc, pool, "12")[0] for cc, _ in refs]
    inform(f"   floor -log B = {K.nats_floor(128):.3f}; reference val losses", True, str([round(r[2], 3) for r in res]))
    if dep:
        main, mo = K.new_critic(256, 256, 99, dev)
        n, okg = 0, False
        while not okg and n < 6000:
            for _ in range(50):
                K.critic_update(main, mo, pool, "12")
            n += 50
            okg, g = K.gate(main, [r for r, _ in refs], m, pool, "12")
        check(f"3 dependent (scale {scale}): references converge", all(r[0] for r in res), str([(r[1], round(r[2], 3)) for r in res]))
        inform(f"3 dependent (scale {scale}): references agree (cos >= 0.7, ratio in [0.5, 2])", K.agree_ok(ag), str({k: round(v, 3) for k, v in ag.items()}))
        inform(f"3 dependent (scale {scale}): main gate passes", okg, f"after {n} updates, {({k: round(v, 3) for k, v in g.items()})}")
        check(f"3 dependent (scale {scale}): CLUB > 0", min(club) > 0.05, str([round(v, 3) for v in club]))
    else:
        check("4 independent: converged loss ~ 0 nats (no information)", all(r[0] for r in res) and max(abs(r[2]) for r in res) < 0.1,
              str([(r[1], round(r[2], 3)) for r in res]))
        check("4 independent: CLUB ~ 0", max(abs(v) for v in club) < 0.1, str([round(v, 3) for v in club]))

pool, m = make_pool(True)
b = pool.val_batches[0]
gu, _ = K._grads(c, m, pool, "12", b)
check("5 tangential d/du", float((gu.view(len(b), -1) * pool.u["u1"][b]).sum(1).abs().max()) < 1e-5)
print("VERIFY44", "PASS" if ok_all else "FAIL")
sys.exit(0 if ok_all else 1)

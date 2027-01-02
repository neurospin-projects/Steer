"""Exp96: Vision & Touch for the STEER trainer. vtf = image + force (the modalities of the released end-effector task), vtp = image + proprioception (those of the released contact task).
Inputs as released (InfMasking 3e10249 = CoMM): image 128 x 128, ImageNet normalisation; force = tanh of the last 32 of 50 readings, 6 channels; proprioception = 8 raw values.
Views as released: image random resized crop (area 0.08-1), colour jitter (p .8), grey (p .2), blur (p .5), flip (p .5); force: noise 0.1 (p .5) then 0-80 % of the readings set to 0 (p .5); proprioception: noise 0.1 (p .5). Same operations in one pass on the GPU.
Splits: by TRAJECTORY, 6 / 2 / 2 of the 10 trajectories of each of the 15 recording sessions = 90 / 30 / 30. The released split is by file (20 files per trajectory): 149 of its 149 test trajectories are also in training, and its validation set is its test set.
Training: steps 0-48 of every file. Probes, validation and test: steps 0, 4, ..., 36, so that every target exists. H = 10 steps ahead.
Targets   contact1  contact at t+1 (released task)          ee1  x, y, z, yaw at t+1 (released task; for vtp position is an INPUT: reported apart, never a result)
          contact10 contact at t+10     disp10  change of x, y, z, yaw between t and t+10     force10  log mean force at t+10     flow10  log mean optical flow at t+10"""
import json, math, os, sys      # noqa: E401

import numpy as np
import torch
import torch.nn.functional as F

H_ = os.path.dirname(os.path.abspath(__file__)); sys.path[:0] = [os.path.join(H_, "..", "exp53_realdata")]
import data53 as D                                                  # noqa: E402

ROOT = os.environ.get("VT") or os.path.join(D.ROOT, "data", "multibench", "visionandtouch", "vt_full"); B, AHEAD, STRIDE = 128, 10, 4; SPLITS = ("train", "valid", "test"); seed_of = D.seed_of; CLS, REG = ("contact1", "contact10"), ("ee1", "disp10", "force10", "flow10")
MEAN, STD = (torch.tensor(v).view(1, 3, 1, 1) for v in ([.485, .456, .406], [.229, .224, .225]))


def division(names):
    """split of each trajectory"""
    ses = [n.rsplit("_", 1)[0] for n in names]; r, out = np.random.default_rng(96), np.empty(len(names), object)
    for s in sorted(set(ses)):
        i = np.flatnonzero(np.array(ses) == s); assert len(i) == 10; i = r.permutation(i); out[i[:6]], out[i[6:8]], out[i[8:]] = "train", "valid", "test"
    return out


def targets(g):
    """(files, 50, ...) -> {name: (files, 50) or (files, 50, d)}, filled for the steps 0-39"""
    p, c = g("proprio")[..., :4].astype(np.float64), g("contact").astype(np.int64); f = np.log(np.linalg.norm(g("force")[..., :3], axis=-1).mean(-1) + 1e-3); w = np.log(g("flow") + 1e-3); z = lambda a, h: np.concatenate([a[:, h:], np.repeat(a[:, -1:], h, 1)], 1)      # noqa: E731
    return dict(contact1=z(c, 1), contact10=z(c, AHEAD), ee1=z(p, 1), disp10=z(p, AHEAD) - p, force10=z(f, AHEAD), flow10=z(w, AHEAD))


class VT:
    """the interface train53.py and base58.py expect; y = contact1 and contact10 (monitoring)"""
    def __init__(self, ds, dev="cuda", released=False):
        j = json.load(open(os.path.join(ROOT, "files.json"))); tr = np.array(j["traj"]); g = lambda n: np.load(os.path.join(ROOT, n + ".npy")); self.ds, self.dev, self.tasks = ds, dev, list(CLS); self.dim = {1: "image", 2: {"vtf": "force", "vtp": "proprio"}[ds]}      # noqa: E731
        self.image = torch.as_tensor(np.load(os.path.join(ROOT, "image.npy"))).to(dev); o = g("force"); self.touch = torch.as_tensor(np.tanh(o[:, :, -32:]) if ds == "vtf" else g("proprio"), dtype=torch.float32, device=dev); self.target, steps = targets(g), g("steps")
        part = division(j["names"])[tr] if not released else np.where(np.load(os.path.join(ROOT, "released_split.npy")) == 1, "test", "train"); self.row, self.len, self.y, self.group, self.usable = {}, {}, {}, {}, {}
        for s in SPLITS + ("probe",):
            fs = np.flatnonzero(part == ("train" if s == "probe" else "test" if released and s == "valid" else s)); t = np.arange(49) if s == "train" else np.arange(0, 37, STRIDE); r = np.stack([np.repeat(fs, len(t)), np.tile(t, len(fs))], 1); r = r[r[:, 1] < steps[r[:, 0]] - 1]; self.row[s] = r
            self.len[s] = np.ones(len(r), np.int64); self.group[s] = tr[r[:, 0]]; self.y[s] = np.stack([self.target[k][r[:, 0], r[:, 1]] for k in CLS], 1); self.usable[s] = np.arange(len(r)) if s != "valid" else np.sort(np.random.default_rng(1).permutation(len(r))[:4096])

    def _at(self, x, s, i): r = torch.as_tensor(self.row[s][i], device=self.dev); return x[r[:, 0], r[:, 1]]

    def image01(self, s, i): return self._at(self.image, s, i).permute(0, 3, 1, 2).float() / 255.

    def clean(self, s, k, i): return (self.image01(s, i) - MEAN.to(self.dev)) / STD.to(self.dev) if k == 1 else self._at(self.touch, s, i)

    def view(self, s, k, i, seed):
        g = torch.Generator(self.dev).manual_seed(seed_of(seed, k)); n = len(i); u = lambda a=0., b=1., q=(): a + (b - a) * torch.rand((n, *q), generator=g, device=self.dev)      # noqa: E731
        if k == 1: return simclr(self.image01(s, i), u, lambda q: torch.rand(q, generator=g, device=self.dev))      # noqa: E701
        x = self.clean(s, k, i); w = (-1,) + (1,) * (x.ndim - 1); x = x + .1 * torch.randn(x.shape, generator=g, device=self.dev) * (u() < .5).view(w)
        if self.ds == "vtf":
            T = x.shape[1]; rank = u(q=(T,)).argsort(1).argsort(1); x = x * ~((rank < (u(0, .8) * T).round()[:, None]) & (u() < .5)[:, None])[..., None]
        return x

    def pair(self, s, i, seed):
        return {k: torch.cat([self.view(s, k, i, seed_of(seed, 1)), self.view(s, k, i, seed_of(seed, 2))]) for k in (1, 2)}


def simclr(x, u, rand):
    n = len(x); v = lambda t: t.view(-1, 1, 1, 1); area, ratio = u(.08, 1.), torch.exp(u(math.log(3 / 4), math.log(4 / 3))); w, h = (area * ratio).sqrt().clamp(max=1), (area / ratio).sqrt().clamp(max=1); cx, cy, fl = u(-1, 1) * (1 - w), u(-1, 1) * (1 - h), torch.where(u() < .5, -1., 1.); z = torch.zeros_like(w)      # noqa: E731
    x = F.grid_sample(x, F.affine_grid(torch.stack([torch.stack([w * fl, z, cx], 1), torch.stack([z, h, cy], 1)], 1), x.shape, align_corners=False), mode="bilinear", padding_mode="reflection", align_corners=False)
    on = v((u() < .8).float()); grey = lambda q: (q * q.new_tensor([.299, .587, .114]).view(1, 3, 1, 1)).sum(1, keepdim=True); y = (x * v(u(.6, 1.4))).clamp(0, 1); m = grey(y).mean((2, 3), keepdim=True); y = (m + (y - m) * v(u(.6, 1.4))).clamp(0, 1); m = grey(y); y = (m + (y - m) * v(u(.6, 1.4))).clamp(0, 1)      # noqa: E731
    a = u(-.1, .1) * 2 * math.pi; c, s = a.cos(), a.sin(); to = x.new_tensor([[.299, .587, .114], [.596, -.274, -.322], [.211, -.523, .312]]); o, e = torch.zeros_like(c), torch.ones_like(c); R = torch.stack([torch.stack([e, o, o], 1), torch.stack([o, c, -s], 1), torch.stack([o, s, c], 1)], 1)      # hue = rotation of the colour plane (YIQ)
    y = torch.einsum("nij,njhw->nihw", torch.linalg.inv(to) @ R @ to, y).clamp(0, 1); x = x + on * (y - x); x = torch.where(v(u()) < .2, grey(x).expand_as(x), x)
    r = torch.arange(-6, 7, device=x.device).float(); q = torch.exp(-r[None] ** 2 / (2 * u(.1, 2.)[:, None] ** 2)); q = torch.where((u() < .5)[:, None], q / q.sum(1, keepdim=True), (r == 0).float()[None]).repeat_interleave(3, 0); H, W = x.shape[2:]; f = F.pad(x, (6, 6, 6, 6), mode="reflect").view(1, 3 * n, H + 12, W + 12)
    x = F.conv2d(F.conv2d(f, q[:, None, None], groups=3 * n), q[:, None, :, None], groups=3 * n).view(n, 3, H, W); return (x - MEAN.to(x)) / STD.to(x)


def batches(data, mode, seed, epoch, s="train", b=None):
    b = b or B; i = np.random.default_rng(seed_of(seed, epoch, 77)).permutation(len(data.row[s])); return [i[a:a + b] for a in range(0, len(i) - b + 1, b)]

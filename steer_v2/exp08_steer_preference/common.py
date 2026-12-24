"""Exp08 shared pieces: preferences, model construction, exact checkpoint restoration, lambda forward.

Reported V1 STEER = benchmark.py `simclr_simplex_enc_decomp_R`, ablation `full`
(pareto_ssl/ablations/reported_config.py, Trifeature entry). lambda = (l_R, l_U1, l_U2) acts at:
  (1) the LOSS:     sum_p [ l_R L_R + l_U1 L_U1 + l_U2 L_U2 ] / |P|            benchmark.py:1438
  (2) the ENCODER:  last AlexNet linear 9216->512 is a LoRADualLayer,
                    W(l) = W + (alpha/r) [ l_R A_r B_r + l_Um A_u B_u ]     networks.py:326
                    modality m sees (l_R, l_Um) only; conv trunk is lambda-blind.
  (3) the READ-OUT: probe-time only, `dim` gives round(l_k * 256) coordinates to each head block
                    [R^ = norm((r1(h1)+r2(h2))/2) | u1(h1) | u2(h2)]          benchmark.py:2185,2454
Heads (r1, r2, u1, u2) are plain MLPs, lambda-blind. alpha = 8, r = 4 -> scale 2.0 at training;
V1's probe (probe_lambda_cond._load_enc) rebuilds the encoder WITHOUT alpha -> scale 1.0. Here the
scale is restored from config.json and checked against reference embeddings saved at training.
"""
import json
import math
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.abspath(os.path.join(HERE, "..", ".."))
V1_ROOT = os.path.abspath(os.environ.get("STEER_V1_ROOT", ROOT))
sys.path.insert(0, V1_ROOT)
sys.path.insert(0, os.path.join(ROOT, "steer_v2"))
from pareto_ssl.networks import AlexNetEncoder, LoRAAlexNetEncoder, ProjectionHead   # noqa: E402
from pareto_ssl.factorcl import CLUBInfoNCECritic                                    # noqa: E402
from lib.paths import PHASES                                                         # noqa: E402

# the frozen Exp07 benchmark, under the V2 output root (local icml_outputs/, Jean-Zay $STEER_V2_OUT)
DATA = str(PHASES["exp07"] / "dataset" / "trifeature_v2_A_C")
LATENT, PROJ, LAM_CLUB = 512, 256, 0.5
LORA_RANK, LORA_ALPHA, LORA_LR_MULT, ANNEAL_Q, SIMPLEX_SIDE = 4, 8.0, 10.0, 1.0, 5

PREFS = {"R": (1.0, 0.0, 0.0), "U1": (0.0, 1.0, 0.0), "U2": (0.0, 0.0, 1.0),
         "C": (1 / 3, 1 / 3, 1 / 3),
         "RU1": (0.5, 0.5, 0.0), "RU2": (0.5, 0.0, 0.5), "U1U2": (0.0, 0.5, 0.5)}
PRIORITY = ["R", "U1", "U2", "C"]                     # vertices + centroid first
TS = (0.0, 0.25, 0.5, 0.75, 1.0)
PATHS = {"R-U1": [(1 - t, t, 0.0) for t in TS], "R-U2": [(1 - t, 0.0, t) for t in TS],
         "U1-U2": [(0.0, 1 - t, t) for t in TS]}


def lam_key(lam):
    return "(" + ",".join(f"{x:.3f}" for x in lam) + ")"


def schedule_prefs(schedule, grid, step, total):
    """The preference vectors a conditional run averages at optimisation step `step` (0-based) of `total`.
    steer  = current STEER: power annealing, Q = ANNEAL_Q (1), tau = step / (total - 1)  (tau = 0 -> all centroid)
    fixed  = the raw grid at every step (no annealing)
    palora = official PaLoRA release: exponent 5 t, t = (step + 1) / total (AnnealingSampler mul = 5,
             base_trainer t); vertices stay vertices for t > 0 under every power schedule."""
    from pareto_ssl.benchmark import anneal_simplex
    if schedule == "steer":
        return anneal_simplex(grid, min(1.0, step / max(1, total - 1)), ANNEAL_Q, mode="power")
    if schedule == "fixed":
        return list(grid)
    if schedule == "palora":
        return anneal_simplex(grid, min(1.0, (step + 1) / total), 1.0 / 5.0, mode="power")
    raise ValueError(schedule)


def eval_lams():
    """The 7 named preferences + equally spaced path points, deduplicated, as {key: lam}."""
    out = {lam_key(v): v for v in PREFS.values()}
    for pts in PATHS.values():
        for p in pts:
            out.setdefault(lam_key(p), p)
    return out


class ResNet18Encoder(torch.nn.Module):
    """Exp17: torchvision ResNet-18 (random init, BatchNorm) -> Linear(512, latent) -> L2-normalise; the drop-in
    counterpart of AlexNetEncoder (same 224 px input, same normalised latent output)."""

    def __init__(self, latent=LATENT):
        super().__init__()
        import torchvision
        self.net = torchvision.models.resnet18(weights=None)
        self.net.fc = torch.nn.Linear(512, latent)

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


def build(arm, device, latent=LATENT, proj=PROJ, hidden=None, placement="final", lora_alpha=LORA_ALPHA,
          adapter_init="steer", seed=0, encoder="lora_alexnet"):
    """arm: cond / fixed (LoRA encoder, as reported STEER) or off (plain encoder = V1 `neither`).
    latent / proj = encoder output and head dimensions (Exp09 capacity; defaults = V1 512 / 256).
    The CLUB critic hidden width stays 512 at every size, as in V1 (benchmark.py:1334).
    hidden = head hidden width (V1 ProjectionHead: = latent). Only when it differs is the head's `net` rebuilt as
    Linear(latent, hidden) -> ReLU -> Linear(hidden, proj); same module names, so checkpoints keep their keys.
    Exp11: placement late | all adds preference adapters to AlexNet conv layers (exp11_adapter_placement/multilora.py),
    lora_alpha sets the adapter scale alpha / rank of every adapter, adapter_init steer | palora; the defaults build
    exactly the original model (no extra RNG draw)."""
    lora = arm in ("cond", "fixed") and encoder == "lora_alexnet"
    if encoder == "resnet18":                       # Exp17: plain encoders (fixed-preference diagnostic only)
        mk = lambda: ResNet18Encoder(latent)        # noqa: E731
    else:
        mk = (lambda: LoRAAlexNetEncoder(latent, branches=2, rank=LORA_RANK, alpha=lora_alpha)) if lora \
            else (lambda: AlexNetEncoder(latent))
    m = {"enc_m1": mk(), "enc_m2": mk()}
    for k in ("proj_r1", "proj_r2", "proj_u1", "proj_u2"):
        m[k] = ProjectionHead(latent, proj)
        if hidden is not None and hidden != latent:
            m[k].net = torch.nn.Sequential(torch.nn.Linear(latent, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, proj))
    m["club_1"] = CLUBInfoNCECritic(proj, proj, 512, 1, "relu")
    m["club_2"] = CLUBInfoNCECritic(proj, proj, 512, 1, "relu")
    if lora and (placement != "final" or adapter_init != "steer"):
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp11_adapter_placement"))
        import multilora
        for j, e in enumerate(("enc_m1", "enc_m2")):
            gen = torch.Generator().manual_seed(int(seed) * 10 + j + 1)        # adapters only: base weights untouched
            if adapter_init == "palora":                                         # final layer, PaLoRA convention
                c = m[e].classifier
                bound = 1.0 / (c.B_r.shape[1] ** 0.5)
                with torch.no_grad():
                    c.B_r.uniform_(-bound, bound, generator=gen); c.B_u.uniform_(-bound, bound, generator=gen)
            if placement != "final":
                m[e] = multilora.wrap(m[e], placement, LORA_RANK, lora_alpha / LORA_RANK, adapter_init, gen.initial_seed() + 100)
    return {k: v.to(device) for k, v in m.items()}


def is_lora(enc):
    return isinstance(enc, LoRAAlexNetEncoder) or getattr(enc, "multilayer", False)


def set_lora_scale(enc, s):
    if hasattr(enc, "set_scale"):
        enc.set_scale(s)
    else:
        enc.classifier.scale = s


def trunk(enc, x):
    """lambda-independent part: conv features (LoRA enc) or the full output (plain enc)."""
    return enc.feat(x) if is_lora(enc) else enc(x)


def head(enc, f, w_r, w_u):
    """Encoder output h (512-d, L2-normalised) from trunk features at mix (w_r, w_u)."""
    return enc.head_mix_from_feat(f, w_r, w_u) if is_lora(enc) else f


def mix(lam):
    """Per-modality LoRA coefficients: m1 sees (l_R, l_U1), m2 sees (l_R, l_U2) -- V1 routing."""
    return (lam[0], lam[1]), (lam[0], lam[2])


def load(ck, which, device):
    """Restore a checkpoint dir; `which` = best | final. Scale comes from config.json, not defaults."""
    cfg = json.load(open(os.path.join(ck, "config.json")))
    m = build(cfg["arm"], device, cfg.get("latent_dim", LATENT), cfg.get("proj_dim", PROJ), cfg.get("head_hidden"),
              placement=cfg.get("placement", "final"), lora_alpha=cfg.get("lora_alpha", LORA_ALPHA),
              adapter_init=cfg.get("adapter_init", "steer"), seed=cfg.get("seed", 0), encoder=cfg.get("encoder", "lora_alexnet"))
    for k_, d_ in (cfg.get("head_dims") or {}).items():      # exp51 PCA on all heads: output size of each head
        m[k_].net[2] = torch.nn.Linear(m[k_].net[2].in_features, d_).to(device)
    if cfg.get("shared_dim"):                                # exp51 PCA extension: smaller output layer on the two shared heads only
        for k_ in ("proj_r1", "proj_r2"):
            m[k_].net[2] = torch.nn.Linear(m[k_].net[2].in_features, cfg["shared_dim"]).to(device)
    if cfg.get("fcl_c1"):                                    # exp42 STEER-FactorCL-C1: dedicated heads and critics
        sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp42_factorcl"),
                        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp40_fast_club"),
                        os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp11_adapter_placement")]
        import fcl42
        fcl42.build_extra(m, cfg.get("proj_dim", PROJ), device, cfg.get("seed", 0))
    if cfg.get("club_target") == "other_h":                  # exp42: cross-modal CLUB on the other encoder output
        for k_ in ("club_1", "club_2"):
            m[k_] = CLUBInfoNCECritic(cfg.get("proj_dim", PROJ), cfg.get("latent_dim", LATENT), 512, 1, "relu").to(device)
    pre = {"best": "best_", "final": "", "cwes": "cwes_"}.get(which, f"{which}_")       # epNNN -> epNNN_ (exp14 milestones)
    for k in list(m):
        p = os.path.join(ck, f"{pre}{k}.pth")
        m[k].load_state_dict(torch.load(p, map_location=device, weights_only=True))
        m[k].eval()
    for e in (m["enc_m1"], m["enc_m2"]):
        if is_lora(e):
            set_lora_scale(e, cfg["lora_alpha"] / cfg["lora_rank"])
    return m, cfg


@torch.no_grad()
def reference_embeddings(m, x1, x2):
    """h at every named preference on fixed images: written at training, re-checked at probing."""
    out = {}
    f1, f2 = trunk(m["enc_m1"], x1), trunk(m["enc_m2"], x2)
    for name, lam in PREFS.items():
        (a, b), (c, d) = mix(lam)
        out[name] = (head(m["enc_m1"], f1, a, b).cpu(), head(m["enc_m2"], f2, c, d).cpu())
    return out


def dim_split(weights, D):
    """Largest-remainder allocation (= benchmark._dim_split)."""
    raw = [w * D for w in weights]
    base = [int(x) for x in raw]
    for i in sorted(range(len(raw)), key=lambda i: raw[i] - base[i], reverse=True)[:D - sum(base)]:
        base[i] += 1
    return base


def fuse(m, h1, h2):
    """V1 decomp_R head blocks (benchmark.py:2448-2453): R^ = norm((r1(h1) + r2(h2)) / 2), u1(h1), u2(h2);
    also returns the raw four heads for the diagnostic four-head concat."""
    r1, r2, u1, u2 = m["proj_r1"](h1), m["proj_r2"](h2), m["proj_u1"](h1), m["proj_u2"](h2)
    return F.normalize((r1 + r2) / 2.0, dim=-1), u1, u2, (r1, r2, u1, u2)


def readout(R, U1, U2, lam, mode):
    """V1 decomp_R read-outs on head blocks. dim: first round(l_k*256) coords of each block (V1 default);
    none: full [R^;U1;U2] 768-d, lambda-independent."""
    if mode == "none":
        return F.normalize(torch.cat([R, U1, U2], -1), dim=-1)
    n = dim_split(lam, R.shape[-1])
    return F.normalize(torch.cat([b[:, :k] for b, k in zip((R, U1, U2), n) if k > 0], -1), dim=-1)

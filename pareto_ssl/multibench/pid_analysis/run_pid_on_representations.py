#!/usr/bin/env python3
"""
PID on the LEARNED representations of a trained LoRA-curve model, swept over λ.

For a trained approach-4/5 LoRA model (simclr_lora_curve / simclr_lora_enc_curve),
the per-modality representation is
    z_m(λ) = lora_proj_m( enc_m(img) , λ )          (proj_dim, L2-normalised)
For each λ ∈ {0.0, 0.1, …, 1.0} we take X1 = z1(λ), X2 = z2(λ) and run the BATCH
PID estimator (Liang et al.) with three label targets on the 15-shapes data:
    Y = R  (shape,   15 classes)   — shared factor
    Y = U1 (deform,  10 classes)   — M1-unique factor
    Y = U2 (texture, 10 classes)   — M2-unique factor
giving [R, U1, U2, S] in bits for each (λ, target). This shows how the
information the representation captures shifts along the Pareto curve:
at λ→1 the model is trained for shared (shape) info, at λ→0 for unique info.

The representation-building path (encoder + LoRA proj forward, transforms,
pair construction) mirrors probe_lambda_cond() in pareto_ssl/benchmark.py
exactly, so the features are identical to what the linear-probe curve sees.

Usage (on Jean-Zay):
  python run_pid_on_representations.py \
      --enc-dir  $SCRATCH/pareto_ssl_multibench/pareto_ssl/results_15shapes_jeanzay/_parts/simclr_lora_curve \
      --data-dir $SCRATCH/pareto_ssl_multibench/CoMM/data/trifeatures_15shapes_corr00 \
      --results-dir <out>
"""

import os, sys, json, argparse
import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
PROGRAM_ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))  # .../Program
sys.path.insert(0, PROGRAM_ROOT)
sys.path.insert(0, os.path.join(PROGRAM_ROOT, 'CoMM'))
sys.path.insert(0, os.path.join(HERE, 'estimator'))

from ce_alignment_information import critic_ce_alignment, MultimodalDataset
import ce_alignment_information as _cea
from pareto_ssl.networks import (AlexNetEncoder, LoRAAlexNetEncoder,
                                 LoRATriProjectionHead, LoRADualProjectionHead)
from pareto_ssl.datasets import PairProbeDataset, _EVAL, _remap

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
LOG2   = torch.log(torch.tensor(2.0))


# ── PID helper ────────────────────────────────────────────────────────────────

def _znorm(x):
    mu  = x.mean(0, keepdims=True)
    std = x.std(0, keepdims=True).clip(min=1e-6)
    return (x - mu) / std

def run_pid_once(x1_np, x2_np, y_np, num_labels, seed=42,
                 discrim_epochs=40, ce_epochs=10):
    """Single BATCH-estimator run. Returns [R, U1, U2, S] in bits."""
    torch.manual_seed(seed); np.random.seed(seed)
    x1_np = _znorm(x1_np.astype(np.float32))
    x2_np = _znorm(x2_np.astype(np.float32))
    _cea.batch_size = max(16, min(64, len(x1_np) // 10))
    x1 = torch.tensor(x1_np, dtype=torch.float32)
    x2 = torch.tensor(x2_np, dtype=torch.float32)
    y  = torch.tensor(y_np,  dtype=torch.long).unsqueeze(-1)
    ds = MultimodalDataset([x1, x2], y)
    results, _, _ = critic_ce_alignment(
        x1, x2, y, num_labels, ds, ds,
        discrim_epochs=discrim_epochs, ce_epochs=ce_epochs)
    return (torch.mean(results, dim=0).cpu() / LOG2).tolist()


# ── Pair dataset returning all three labels (R, U1, U2) ───────────────────────

class PidPairDataset(Dataset):
    """Reuses PairProbeDataset's deterministic (i,j) pairing (seed-fixed, so the
    same pairs the linear-probe curve uses) but returns BOTH images plus all
    three labels at once — R=rec_i[R], U1=rec_i[U1], U2=rec_j[U2]."""
    def __init__(self, data_dir, split='test', max_pairs=10000, seed=42):
        base = PairProbeDataset(data_dir, split=split, task='share',
                                max_pairs=max_pairs, seed=seed)
        self.pairs   = base.pairs
        self.records = base.records
        self.data_dir = data_dir
    def __len__(self):
        return len(self.pairs)
    def __getitem__(self, idx):
        i, j = self.pairs[idx]
        ri, rj = self.records[i], self.records[j]
        m1 = _EVAL(Image.open(_remap(ri['M1_path'], self.data_dir)).convert('RGB'))
        m2 = _EVAL(Image.open(_remap(rj['M2_path'], self.data_dir)).convert('RGB'))
        return m1, m2, int(ri['R']), int(ri['U1']), int(rj['U2'])


# ── Model loading (mirrors probe_lambda_cond in benchmark.py) ─────────────────

def load_model(enc_dir, latent_dim, proj_dim):
    meta_path = os.path.join(enc_dir, 'train_meta.json')
    meta = {}
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
    branches   = meta.get('branches', 2)
    rank       = meta.get('rank', 4)
    latent_dim = meta.get('latent_dim', latent_dim)
    proj_dim   = meta.get('proj_dim', proj_dim)

    use_lora_enc = os.path.exists(os.path.join(enc_dir, 'lora_enc_0.pth'))
    use_lora     = os.path.exists(os.path.join(enc_dir, 'lora_proj_m1.pth'))
    if not use_lora:
        raise FileNotFoundError(
            f'{enc_dir} has no lora_proj_m1.pth — this script only handles '
            f'LoRA methods (simclr_lora_curve / _linear / _enc_*).')

    enc_prefix = 'lora_enc' if use_lora_enc else 'enc'
    def _load_enc(name):
        if use_lora_enc:
            enc = LoRAAlexNetEncoder(latent_dim, branches=branches, rank=rank).to(DEVICE)
        else:
            enc = AlexNetEncoder(latent_dim).to(DEVICE)
        enc.load_state_dict(torch.load(os.path.join(enc_dir, name),
                                       map_location=DEVICE, weights_only=True))
        return enc.eval()

    ProjCls = LoRATriProjectionHead if branches == 3 else LoRADualProjectionHead
    def _load_proj(name):
        h = ProjCls(latent_dim, proj_dim, rank=rank).to(DEVICE)
        h.load_state_dict(torch.load(os.path.join(enc_dir, name),
                                     map_location=DEVICE, weights_only=True))
        return h.eval()

    enc_m1 = _load_enc(f'{enc_prefix}_0.pth')
    enc_m2 = _load_enc(f'{enc_prefix}_1.pth')
    proj_m1 = _load_proj('lora_proj_m1.pth')
    proj_m2 = _load_proj('lora_proj_m2.pth')
    return dict(enc_m1=enc_m1, enc_m2=enc_m2, proj_m1=proj_m1, proj_m2=proj_m2,
                use_lora_enc=use_lora_enc, branches=branches, rank=rank,
                latent_dim=latent_dim, proj_dim=proj_dim,
                method=meta.get('method', 'unknown'))


# ── Feature extraction ────────────────────────────────────────────────────────

@torch.no_grad()
def extract_base_features(model, loader):
    """Extract λ-independent base features h = enc(img) once (frozen encoder),
    plus the labels. Only valid when use_lora_enc is False."""
    H1, H2, YR, YU1, YU2 = [], [], [], [], []
    for m1, m2, r, u1, u2 in loader:
        m1 = m1.to(DEVICE); m2 = m2.to(DEVICE)
        H1.append(model['enc_m1'](m1).cpu())
        H2.append(model['enc_m2'](m2).cpu())
        YR.append(r); YU1.append(u1); YU2.append(u2)
    return (torch.cat(H1), torch.cat(H2),
            torch.cat(YR).numpy(), torch.cat(YU1).numpy(), torch.cat(YU2).numpy())

@torch.no_grad()
def project_at_lambda(model, H1, H2, lam, batch=512):
    """z_m(λ) = lora_proj_m(h_m, λ) from cached base features (frozen encoder)."""
    Z1, Z2 = [], []
    for s in range(0, len(H1), batch):
        h1 = H1[s:s+batch].to(DEVICE); h2 = H2[s:s+batch].to(DEVICE)
        Z1.append(model['proj_m1'](h1, lam).cpu().numpy())
        Z2.append(model['proj_m2'](h2, lam).cpu().numpy())
    return np.concatenate(Z1), np.concatenate(Z2)

@torch.no_grad()
def extract_at_lambda_full(model, loader, lam):
    """Full recompute enc(img, λ) then proj — needed when encoder is LoRA (app.5)."""
    Z1, Z2, YR, YU1, YU2 = [], [], [], [], []
    for m1, m2, r, u1, u2 in loader:
        m1 = m1.to(DEVICE); m2 = m2.to(DEVICE)
        h1 = model['enc_m1'](m1, lam); h2 = model['enc_m2'](m2, lam)
        Z1.append(model['proj_m1'](h1, lam).cpu().numpy())
        Z2.append(model['proj_m2'](h2, lam).cpu().numpy())
        YR.append(r); YU1.append(u1); YU2.append(u2)
    return (np.concatenate(Z1), np.concatenate(Z2),
            torch.cat(YR).numpy(), torch.cat(YU1).numpy(), torch.cat(YU2).numpy())


# ── Main sweep ────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--enc-dir', required=True,
                    help='Trained LoRA checkpoint dir (enc_*.pth, lora_proj_m*.pth, train_meta.json)')
    ap.add_argument('--data-dir', required=True, help='trifeatures_15shapes_corr00/')
    ap.add_argument('--results-dir', default=os.path.join(HERE, 'results'))
    ap.add_argument('--split', default='test', choices=['train', 'val', 'test'])
    ap.add_argument('--max-pairs', type=int, default=3000,
                    help='Cap on number of (M1,M2) pairs used for PID')
    ap.add_argument('--batch-size', type=int, default=128)
    ap.add_argument('--latent-dim', type=int, default=512)
    ap.add_argument('--proj-dim', type=int, default=256)
    ap.add_argument('--lambdas', default='0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9,1.0')
    ap.add_argument('--seeds', default='42,43')
    ap.add_argument('--discrim-epochs', type=int, default=40,
                    help='Discriminator training epochs per PID run (lower = faster)')
    ap.add_argument('--ce-epochs', type=int, default=10,
                    help='CE-alignment training epochs per PID run')
    ap.add_argument('--n-shape-cls', type=int, default=15)
    ap.add_argument('--n-deform-cls', type=int, default=10)
    ap.add_argument('--n-texture-cls', type=int, default=10)
    args = ap.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    lambdas = [float(x) for x in args.lambdas.split(',')]
    seeds   = [int(x)   for x in args.seeds.split(',')]

    print(f'Device: {DEVICE}')
    print(f'Loading model from {args.enc_dir}')
    model = load_model(args.enc_dir, args.latent_dim, args.proj_dim)
    print(f'  method={model["method"]}  branches={model["branches"]}  '
          f'use_lora_enc={model["use_lora_enc"]}  proj_dim={model["proj_dim"]}')

    ds = PidPairDataset(args.data_dir, split=args.split, max_pairs=args.max_pairs)
    loader = DataLoader(ds, batch_size=args.batch_size, shuffle=False, num_workers=4)
    print(f'  {len(ds)} pairs ({args.split} split)')

    targets = [('R', args.n_shape_cls), ('U1', args.n_deform_cls), ('U2', args.n_texture_cls)]

    # Cache base features once if the encoder is frozen (approach 4).
    cached = None
    if not model['use_lora_enc']:
        print('  Frozen encoder → extracting base AlexNet features once...')
        H1, H2, yR, yU1, yU2 = extract_base_features(model, loader)
        cached = (H1, H2, {'R': yR, 'U1': yU1, 'U2': yU2})

    all_results = {'meta': {'method': model['method'], 'branches': model['branches'],
                            'use_lora_enc': model['use_lora_enc'],
                            'split': args.split, 'n_pairs': len(ds),
                            'proj_dim': model['proj_dim']},
                   'lambdas': lambdas, 'curve': {}}

    for lam in lambdas:
        print(f'\n=== λ={lam:.2f} ===', flush=True)
        if cached is not None:
            H1, H2, labels = cached
            z1, z2 = project_at_lambda(model, H1, H2, lam)
        else:
            z1, z2, yR, yU1, yU2 = extract_at_lambda_full(model, loader, lam)
            labels = {'R': yR, 'U1': yU1, 'U2': yU2}

        lam_out = {}
        for tname, ncls in targets:
            y = labels[tname]
            runs = []
            for sd in seeds:
                r = run_pid_once(z1, z2, y, ncls, seed=sd,
                                 discrim_epochs=args.discrim_epochs,
                                 ce_epochs=args.ce_epochs)
                runs.append(r)
            arr = np.array(runs)
            m = arr.mean(0).tolist(); s = arr.std(0).tolist()
            R, U1, U2, S = m
            print(f'  Y={tname:<3} ({ncls:2d} cls)  R={R:.3f}  U1={U1:.3f}  '
                  f'U2={U2:.3f}  S={S:.3f}  total={sum(m):.3f}', flush=True)
            lam_out[tname] = {'mean': m, 'std': s, 'num_labels': ncls}
        all_results['curve'][f'{lam:.2f}'] = lam_out

        # ── incremental save: write after every λ so a timeout never loses work ──
        out_path = os.path.join(args.results_dir,
                                f'pid_representations_{model["method"]}_{args.split}.json')
        with open(out_path, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f'  [saved partial → {out_path}  ({len(all_results["curve"])}/{len(lambdas)} λ done)]',
              flush=True)

    print(f'\nAll λ done. Final results → {out_path}')

    # ── Summary tables (one per target) ──
    for tname, ncls in targets:
        print(f'\n{"="*66}')
        print(f'  Y = {tname}  ({ncls} classes)   — PID vs λ')
        print(f'{"="*66}')
        print(f'  {"λ":>5}  {"R":>7}  {"U1":>7}  {"U2":>7}  {"S":>7}  {"Total":>7}')
        print(f'  {"-"*52}')
        for lam in lambdas:
            m = all_results['curve'][f'{lam:.2f}'][tname]['mean']
            print(f'  {lam:5.2f}  {m[0]:7.3f}  {m[1]:7.3f}  {m[2]:7.3f}  '
                  f'{m[3]:7.3f}  {sum(m):7.3f}')

    # ── Optional plot ──
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(15, 4), sharex=True)
        for ax, (tname, ncls) in zip(axes, targets):
            for k, comp in enumerate(['R', 'U1', 'U2', 'S']):
                ys = [all_results['curve'][f'{lam:.2f}'][tname]['mean'][k] for lam in lambdas]
                ax.plot(lambdas, ys, marker='o', label=comp)
            ax.set_title(f'Y = {tname} ({ncls} cls)')
            ax.set_xlabel('λ (0=Unique  →  1=Shared)')
            ax.set_ylabel('bits'); ax.grid(alpha=0.3); ax.legend()
        fig.suptitle(f'PID on learned representations — {model["method"]} ({args.split})')
        fig.tight_layout()
        png = os.path.join(args.results_dir,
                           f'pid_representations_{model["method"]}_{args.split}.png')
        fig.savefig(png, dpi=120)
        print(f'Plot  → {png}')
    except Exception as e:
        print(f'(plot skipped: {e})')


if __name__ == '__main__':
    main()

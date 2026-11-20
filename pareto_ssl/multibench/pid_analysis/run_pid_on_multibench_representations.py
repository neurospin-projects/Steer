#!/usr/bin/env python3
"""
PID on the LEARNED MultiBench representations of a trained λ-conditioned model,
swept over λ  (MOSI / UR-FUNNY / MUStARD, vision + text).

For a trained approach-1/2/3/4/5 model, the per-modality representation at λ is
produced exactly as pareto_ssl/multibench/probe.py produces it for the linear
probe — we import probe._load_models and probe._get_all_z and reuse them, so the
features are identical to what the probe curve sees:
    z_v(λ) = vision representation at λ  (X1)
    z_t(λ) = text   representation at λ  (X2)
For each λ ∈ {0.0 … 1.0} we run the BATCH PID estimator (Liang et al.) with the
task label Y (binary sentiment/humor/sarcasm), giving [R, U1, U2, S] in bits.
This shows how the shared / vision-unique / text-unique / synergistic content of
the representation pair shifts along the Pareto curve.

The trained checkpoint used is the FINAL one (enc_v.pth / enc_t.pth /
proj_v.pth / proj_t.pth at the top of enc_dir — the last epoch).

Usage (on Jean-Zay):
  python run_pid_on_multibench_representations.py \
      --enc-dir $SCRATCH/pareto_ssl_multibench/pareto_ssl/multibench/results/Output/multibench/mosi/approach2/simclr_single_per_batch_filmproj_base_seed42 \
      --results-dir <out>
  (approach / dataset / film_mode / dims are read from the checkpoint's train_meta.json)
"""

import os, sys, json, argparse
import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
PROGRAM_ROOT = os.path.abspath(os.path.join(HERE, '..', '..', '..'))  # .../Program
sys.path.insert(0, PROGRAM_ROOT)
sys.path.insert(0, os.path.join(PROGRAM_ROOT, 'CoMM'))
sys.path.insert(0, os.path.join(HERE, 'estimator'))

# Reuse probe.py's exact model-loading + z(λ) extraction
from pareto_ssl.multibench import probe as _probe
from ce_alignment_information import critic_ce_alignment, MultimodalDataset
import ce_alignment_information as _cea

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
LOG2   = torch.log(torch.tensor(2.0))


# ── PID engine (same as the trifeature version) ───────────────────────────────

def _znorm(x):
    mu  = x.mean(0, keepdims=True)
    std = x.std(0, keepdims=True).clip(min=1e-6)
    return (x - mu) / std

def run_pid_once(x1_np, x2_np, y_np, num_labels, seed=42,
                 discrim_epochs=40, ce_epochs=10):
    """Single BATCH-estimator run. Returns [R, U1, U2, S] in bits."""
    torch.manual_seed(seed); np.random.seed(seed)
    x1_np = _znorm(np.asarray(x1_np, dtype=np.float32))
    x2_np = _znorm(np.asarray(x2_np, dtype=np.float32))
    _cea.batch_size = max(16, min(64, len(x1_np) // 10))
    x1 = torch.tensor(x1_np, dtype=torch.float32)
    x2 = torch.tensor(x2_np, dtype=torch.float32)
    y  = torch.tensor(np.asarray(y_np), dtype=torch.long).unsqueeze(-1)
    ds = MultimodalDataset([x1, x2], y)
    results, _, _ = critic_ce_alignment(
        x1, x2, y, num_labels, ds, ds,
        discrim_epochs=discrim_epochs, ce_epochs=ce_epochs)
    return (torch.mean(results, dim=0).cpu() / LOG2).tolist()


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--enc-dir', required=True,
                    help='Trained checkpoint dir (enc_v.pth, enc_t.pth, proj_v.pth, proj_t.pth, train_meta.json)')
    ap.add_argument('--results-dir', default=os.path.join(HERE, 'results'))
    ap.add_argument('--split', default='test', choices=['train', 'valid', 'test'])
    ap.add_argument('--approach', type=int, default=None, help='override; else read from train_meta.json')
    ap.add_argument('--dataset', default=None, help='override; else read from train_meta.json')
    ap.add_argument('--enc-dim', type=int, default=128)
    ap.add_argument('--proj-dim', type=int, default=64)
    ap.add_argument('--batch-size', type=int, default=64)
    ap.add_argument('--lambdas', default=None,
                    help='comma list; default = probe LAMBDA_GRID (0.0..1.0 step 0.1)')
    ap.add_argument('--seeds', default='42,43')
    ap.add_argument('--discrim-epochs', type=int, default=40)
    ap.add_argument('--ce-epochs', type=int, default=10)
    args = ap.parse_args()

    os.makedirs(args.results_dir, exist_ok=True)
    seeds = [int(s) for s in args.seeds.split(',')]

    # ── read train_meta.json for approach/dataset/film_mode/dims ──
    meta = {}
    meta_path = os.path.join(args.enc_dir, 'train_meta.json')
    if os.path.exists(meta_path):
        with open(meta_path) as f:
            meta = json.load(f)
    approach  = args.approach if args.approach is not None else meta.get('approach')
    dataset   = args.dataset  if args.dataset  is not None else meta.get('dataset')
    film_mode = meta.get('film_mode', 'none')
    enc_dim   = meta.get('enc_dim',  args.enc_dim)
    proj_dim  = meta.get('proj_dim', args.proj_dim)
    if approach is None or dataset is None:
        raise SystemExit('approach/dataset not in train_meta.json — pass --approach and --dataset')

    print(f'Device: {DEVICE}')
    print(f'Checkpoint: {args.enc_dir}')
    print(f'  approach={approach}  dataset={dataset}  film_mode={film_mode}  '
          f'enc_dim={enc_dim}  proj_dim={proj_dim}  split={args.split}')

    # ── load models (final checkpoint) + extract z_v(λ), z_t(λ) via probe.py ──
    enc_v, enc_t, proj_v_r, proj_t_r, proj_v_u, proj_t_u = _probe._load_models(
        args.enc_dir, approach, dataset, enc_dim, proj_dim, DEVICE,
        enc_ckpt_v=None, enc_ckpt_t=None, film_mode=film_mode)

    print('  Extracting z_v(λ) (vision) ...', flush=True)
    zv_dict, labels = _probe._get_all_z(
        enc_v, enc_t, proj_v_r, proj_v_u, proj_t_r, proj_t_u,
        dataset, args.split, film_mode, args.batch_size, DEVICE, modality='vision')
    print('  Extracting z_t(λ) (text) ...', flush=True)
    zt_dict, _ = _probe._get_all_z(
        enc_v, enc_t, proj_v_r, proj_v_u, proj_t_r, proj_t_u,
        dataset, args.split, film_mode, args.batch_size, DEVICE, modality='text')

    y = np.asarray(labels).astype(int).ravel()
    num_labels = int(y.max()) + 1
    lambdas = ([float(x) for x in args.lambdas.split(',')]
               if args.lambdas else sorted(zv_dict.keys()))
    print(f'  N={len(y)}  num_labels={num_labels}  '
          f'z_v dim={zv_dict[lambdas[0]].shape[1]}  z_t dim={zt_dict[lambdas[0]].shape[1]}')

    all_results = {'meta': {'approach': approach, 'dataset': dataset,
                            'film_mode': film_mode, 'split': args.split,
                            'n': int(len(y)), 'num_labels': num_labels,
                            'method': meta.get('method', 'unknown')},
                   'lambdas': lambdas, 'curve': {}}

    for lam in lambdas:
        z1 = zv_dict[lam]; z2 = zt_dict[lam]
        runs = []
        for sd in seeds:
            r = run_pid_once(z1, z2, y, num_labels, seed=sd,
                             discrim_epochs=args.discrim_epochs, ce_epochs=args.ce_epochs)
            runs.append(r)
        arr = np.array(runs)
        m = arr.mean(0).tolist(); s = arr.std(0).tolist()
        R, U1, U2, S = m
        print(f'  λ={lam:.2f}  R={R:.3f}  U1(vision)={U1:.3f}  U2(text)={U2:.3f}  '
              f'S={S:.3f}  total={sum(m):.3f}', flush=True)
        all_results['curve'][f'{lam:.2f}'] = {'mean': m, 'std': s}

        # ── incremental save after every λ (survives a timeout) ──
        out_path = os.path.join(
            args.results_dir,
            f'pid_multibench_{dataset}_ap{approach}_{meta.get("method","m")}_{args.split}.json')
        with open(out_path, 'w') as f:
            json.dump(all_results, f, indent=2)
        print(f'  [saved partial → {out_path}  ({len(all_results["curve"])}/{len(lambdas)} λ done)]',
              flush=True)

    print(f'\nAll λ done. Final results → {out_path}')

    # ── summary table ──
    print(f'\n{"="*70}')
    print(f'  PID on representations — {dataset} approach{approach} '
          f'({meta.get("method","")})  X1=vision  X2=text')
    print(f'{"="*70}')
    print(f'  {"λ":>5}  {"R":>7}  {"U1(vis)":>8}  {"U2(txt)":>8}  {"S":>7}  {"Total":>7}')
    print(f'  {"-"*54}')
    for lam in lambdas:
        m = all_results['curve'][f'{lam:.2f}']['mean']
        print(f'  {lam:5.2f}  {m[0]:7.3f}  {m[1]:8.3f}  {m[2]:8.3f}  {m[3]:7.3f}  {sum(m):7.3f}')

    # ── plot ──
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        fig, ax = plt.subplots(figsize=(7, 4.5))
        for k, comp in enumerate(['R', 'U1 (vision)', 'U2 (text)', 'S']):
            ys = [all_results['curve'][f'{lam:.2f}']['mean'][k] for lam in lambdas]
            ax.plot(lambdas, ys, marker='o', label=comp)
        ax.set_xlabel('λ  (0 = Unique  →  1 = Shared)')
        ax.set_ylabel('bits')
        ax.set_title(f'PID on representations — {dataset} ap{approach} ({meta.get("method","")})')
        ax.grid(alpha=0.3); ax.legend()
        fig.tight_layout()
        png = out_path.replace('.json', '.png')
        fig.savefig(png, dpi=120)
        print(f'Plot  → {png}')
    except Exception as e:
        print(f'(plot skipped: {e})')


if __name__ == '__main__':
    main()

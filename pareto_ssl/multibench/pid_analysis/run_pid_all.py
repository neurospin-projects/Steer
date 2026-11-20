#!/usr/bin/env python3
"""
PID estimation for Pareto-SSL project.

Estimator: BATCH (Liang et al., NeurIPS 2023) — ce_alignment_information.py
           Fixes applied vs. original (synthetic / 15-shapes sections only):
             - batch_size=64 → adaptive (max 16, min 64, N//10)
             - log(p.clamp(1e-8)) everywhere to prevent log(0)=NaN
             - z-score normalization of X1, X2 before estimation
             - joint discriminator uses TwoTowerDiscrim (separate MLP per modality)

MultiBench section reproduces the reference pipeline exactly
(estimators/batch_estimates.ipynb in github.com/pliang279/PID):
  - features are the full flattened padded sequence (N, T*D), not mean-pooled
  - discriminators (X1, X2, joint) are plain Linear layers on
    Identity-encoded / concatenated features — no hidden layers
  - discriminators are pretrained externally with AdamW, lr=1e-3,
    weight_decay=0.01, 10 epochs, batch_size=32, then passed into
    critic_ce_alignment(discrim_1=..., discrim_2=..., discrim_12=...)
  - trained on the official 'train' split, evaluated on the official
    'test' split (previously we used train==test, which inflated MI)

Sections:
  1. Synthetic binary (redundant / unique / xor / AND) — ground-truth validation
  2. 15-shapes synthetic (AlexNet features) — Y ∈ {R, U1, U2}
  3. MultiBench: MOSI, UR-FUNNY, MUStARD (X1=text, X2=configurable via --x2)

Usage (on Jean-Zay, from this directory):
  python run_pid_all.py [--skip-shapes] [--x2 vision|audio]

Results saved to: results/pid_results.json
"""

import os, sys, json, random, pickle, argparse
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms, models
from PIL import Image

HERE      = os.path.dirname(os.path.abspath(__file__))

# defaults for Neurospin — override with --data-root / --shapes-dir on Jean-Zay
_DEFAULT_DATA_ROOT   = '/neurospin/dico/babdelghani/Runs/02_champollion_v1/Program/CoMM/data'
_DEFAULT_SHAPES_DIR  = os.path.join(_DEFAULT_DATA_ROOT, 'trifeatures_15shapes_corr00')

sys.path.insert(0, os.path.join(HERE, 'estimator'))
from ce_alignment_information import critic_ce_alignment, MultimodalDataset
import ce_alignment_information as _cea

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
LOG2   = torch.log(torch.tensor(2.0))


# ── helpers ───────────────────────────────────────────────────────────────────

def flatten_seq(x):
    """Flatten the padded (N,T,d) sequence into (N, T*d), matching Liang et al.'s
    reference pipeline (they reshape, not mean-pool, before the Identity encoder)."""
    return x.reshape(x.shape[0], -1)

def znorm(x):
    """Z-score normalize each feature column."""
    mu  = x.mean(0, keepdims=True)
    std = x.std(0, keepdims=True).clip(min=1e-6)
    return (x - mu) / std

def znorm_fit(x_train):
    mu  = x_train.mean(0, keepdims=True)
    std = x_train.std(0, keepdims=True).clip(min=1e-6)
    return mu, std

def znorm_apply(x, mu, std):
    return (x - mu) / std


# ── PID runner ────────────────────────────────────────────────────────────────

def run_pid_once(x1_np, x2_np, y_np, num_labels, seed=42,
                 discrim_epochs=40, ce_epochs=10):
    """Single run of BATCH estimator. Returns [R, U1, U2, S] in bits."""
    torch.manual_seed(seed); np.random.seed(seed)
    x1_np = znorm(x1_np)
    x2_np = znorm(x2_np)
    _cea.batch_size = max(16, min(64, len(x1_np) // 10))
    x1 = torch.tensor(x1_np, dtype=torch.float32)
    x2 = torch.tensor(x2_np, dtype=torch.float32)
    y  = torch.tensor(y_np,  dtype=torch.long).unsqueeze(-1)
    ds = MultimodalDataset([x1, x2], y)
    results, _, _ = critic_ce_alignment(
        x1, x2, y, num_labels, ds, ds,
        discrim_epochs=discrim_epochs, ce_epochs=ce_epochs)
    return (torch.mean(results, dim=0).cpu() / LOG2).tolist()

def run_pid_multi(x1_np, x2_np, y_np, num_labels, seeds=(42, 43, 44), **kw):
    runs = []
    for s in seeds:
        r = run_pid_once(x1_np, x2_np, y_np, num_labels, seed=s, **kw)
        R, U1, U2, S = r
        print(f'    seed={s}  R={R:.3f}  U1={U1:.3f}  U2={U2:.3f}  S={S:.3f}  total={sum(r):.3f}',
              flush=True)
        runs.append(r)
    arr = np.array(runs)
    return arr.mean(0).tolist(), arr.std(0).tolist()


# ── Section 1: synthetic binary ───────────────────────────────────────────────

def run_synthetic():
    print('\n' + '='*65)
    print('SECTION 1 — SYNTHETIC BINARY (ground-truth validation)')
    print('='*65)
    x1b = np.array([[0],[0],[1],[1]], dtype=np.float32)
    x2b = np.array([[0],[1],[0],[1]], dtype=np.float32)
    N   = 1024
    cases = [
        ('redundant',  x1b, x1b.copy(), x1b.ravel().astype(int), 2, 'R≈1'),
        ('unique-X1',  x1b, x2b,        x1b.ravel().astype(int), 2, 'U1≈1'),
        ('xor',        x1b, x2b, np.logical_xor(x1b,x2b).astype(int).ravel(), 2, 'S≈1'),
        ('AND',        x1b, x2b, (x1b*x2b).astype(int).ravel(), 2, 'mixed R+S'),
    ]
    rows = {}
    for name, x1r, x2r, yr, nl, expected in cases:
        print(f'\n  [{name}]  expected: {expected}')
        x1e = np.tile(x1r, (N,1)); x2e = np.tile(x2r, (N,1)); ye = np.tile(yr, N)
        m, s = run_pid_multi(x1e, x2e, ye, nl, seeds=(42,))
        rows[name] = {'mean': m, 'std': s, 'expected': expected}
    return rows


# ── Section 2: 15-shapes ──────────────────────────────────────────────────────

class Shapes15Dataset(Dataset):
    def __init__(self, meta, label_key):
        self.meta = meta; self.label_key = label_key
    def __len__(self): return len(self.meta)
    def __getitem__(self, i):
        row = self.meta[i]
        m1  = TRANSFORM(Image.open(row['M1_path']).convert('RGB'))
        m2  = TRANSFORM(Image.open(row['M2_path']).convert('RGB'))
        return m1, m2, int(row[self.label_key])

TRANSFORM = transforms.Compose([
    transforms.Resize(224),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225]),
])

class AlexNetFeatures(nn.Module):
    def __init__(self):
        super().__init__()
        base = models.alexnet(weights=models.AlexNet_Weights.IMAGENET1K_V1)
        self.features = base.features
        self.avgpool  = base.avgpool
    def forward(self, x):
        return torch.flatten(self.avgpool(self.features(x)), 1)  # (B, 9216)

@torch.no_grad()
def extract_shapes_features(meta, label_key, extractor, batch_size=128):
    ds     = Shapes15Dataset(meta, label_key)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=4)
    X1s, X2s, Ys = [], [], []
    for m1, m2, y in loader:
        X1s.append(extractor(m1.to(DEVICE)).cpu())
        X2s.append(extractor(m2.to(DEVICE)).cpu())
        Ys.append(y)
    return torch.cat(X1s).numpy(), torch.cat(X2s).numpy(), torch.cat(Ys).numpy()

def run_15shapes():
    print('\n' + '='*65)
    print('SECTION 2 — 15-SHAPES (AlexNet ImageNet, 5000 samples)')
    print('  X1=M1 (shape+deform), X2=M2 (shape+texture)')
    print('='*65)
    meta = json.load(open(os.path.join(SHAPES_DIR, 'metadata.json')))
    random.seed(42); random.shuffle(meta); meta = meta[:5000]
    extractor = AlexNetFeatures().to(DEVICE).eval()
    print('  Extracting AlexNet features...', flush=True)
    cases = [
        ('Y=R  (shape,  15 cls)', 'R',  15, 'R dominant'),
        ('Y=U1 (deform, 10 cls)', 'U1', 10, 'U1 dominant'),
        ('Y=U2 (texture,10 cls)', 'U2', 10, 'U2 dominant'),
    ]
    rows = {}
    for name, lk, nl, expected in cases:
        print(f'\n  [{name}]  expected: {expected}')
        x1, x2, y = extract_shapes_features(meta, lk, extractor)
        m, s = run_pid_multi(x1, x2, y, nl, seeds=(42, 43))
        rows[name] = {'mean': m, 'std': s, 'expected': expected,
                      'label_key': lk, 'num_labels': nl}
    return rows


# ── Section 3: MultiBench (reproduces batch_estimates.ipynb exactly) ──────────

X2_MODALITY = 'vision'  # set from --x2 arg at runtime

def _extract_labels(name, s):
    if name == 'mosi':
        return (np.array(s['labels'], dtype=np.float32).ravel() >= 0).astype(int)
    elif name == 'humor':
        return np.array(s['labels'], dtype=np.float32).ravel().astype(int)
    else:
        labs = s['labels'].tolist() if hasattr(s['labels'], 'tolist') else list(s['labels'])
        return np.array([(1 if l == 1 else 0) for l in labs], dtype=int)

def load_dataset(name):
    """Loads train+test splits, flattening sequences (N,T,D)→(N,T*D) like the
    reference notebook (no mean-pooling)."""
    paths = {
        'mosi':    os.path.join(DATA_ROOT, 'mosi/mosi_data.pkl'),
        'humor':   os.path.join(DATA_ROOT, 'humor/humor.pkl'),
        'mustard': os.path.join(DATA_ROOT, 'sarcasm/sarcasm.pkl'),
    }
    d = pickle.load(open(paths[name], 'rb'))
    m2_key = X2_MODALITY

    def extract(split):
        s  = d[split]
        x1 = flatten_seq(np.array(s['text'],  dtype=np.float32))
        x2 = flatten_seq(np.array(s[m2_key], dtype=np.float32))
        y  = _extract_labels(name, s)
        return x1, x2, y

    x1_tr, x2_tr, y_tr = extract('train')
    x1_te, x2_te, y_te = extract('test')
    print(f'  {name}: N_train={len(y_tr)}  N_test={len(y_te)}  '
          f'x1(text)={x1_tr.shape[1]}  x2({m2_key})={x2_tr.shape[1]}  '
          f'labels(train)={dict(zip(*np.unique(y_tr, return_counts=True)))}')
    return (x1_tr, x2_tr, y_tr), (x1_te, x2_te, y_te), m2_key


class LinearDiscrim(nn.Module):
    """Matches the reference: Identity encoders + concat fusion + single Linear
    head, no hidden layers. Used for X1-only, X2-only, and joint discriminators."""
    def __init__(self, in_dim, num_labels):
        super().__init__()
        self.fc = nn.Linear(in_dim, num_labels)
    def forward(self, *xs):
        return self.fc(torch.cat(xs, dim=-1))


def train_eval_linear_discrim(label, xs_train, y_train, xs_test, y_test, num_labels,
                              num_epoch=10, lr=1e-3, weight_decay=0.01, batch_size=32):
    """Pretrain a LinearDiscrim with AdamW + weight_decay, exactly as
    training_structures.Supervised_Learning.train is called in the reference
    notebook (lr=1e-3, weight_decay=0.01, 10 epochs)."""
    in_dim = sum(x.shape[1] for x in xs_train)
    model  = LinearDiscrim(in_dim, num_labels).to(DEVICE)

    xs_train_t = [torch.tensor(x, dtype=torch.float32) for x in xs_train]
    y_train_t  = torch.tensor(y_train, dtype=torch.long).unsqueeze(-1)
    xs_test_t  = [torch.tensor(x, dtype=torch.float32) for x in xs_test]
    y_test_t   = torch.tensor(y_test, dtype=torch.long).unsqueeze(-1)

    train_loader = DataLoader(MultimodalDataset(xs_train_t, y_train_t),
                              batch_size=batch_size, shuffle=True, drop_last=True)
    test_loader  = DataLoader(MultimodalDataset(xs_test_t, y_test_t),
                              batch_size=batch_size, shuffle=False, drop_last=False)

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    model.train()
    for _ in range(num_epoch):
        for *xs, y in train_loader:
            xs = [x.to(DEVICE) for x in xs]
            y  = y.to(DEVICE).squeeze(-1)
            opt.zero_grad()
            loss = nn.CrossEntropyLoss()(model(*xs), y)
            loss.backward()
            opt.step()

    model.eval()
    correct, total, losses = 0, 0, []
    with torch.no_grad():
        for *xs, y in test_loader:
            xs = [x.to(DEVICE) for x in xs]
            y  = y.to(DEVICE).squeeze(-1)
            logits = model(*xs)
            losses.append(nn.CrossEntropyLoss()(logits, y).item())
            correct += (logits.argmax(-1) == y).sum().item()
            total   += len(y)
    acc = correct / total if total else 0.0
    print(f'    [{label:<16}] test acc={acc*100:5.1f}%  loss={sum(losses)/len(losses):.4f}')
    return model, acc


def run_multibench():
    print('\n' + '='*65)
    print(f'SECTION 3 — MULTIBENCH  (X1=text, X2={X2_MODALITY})')
    print('  Reference-faithful: flattened seq, linear discriminators, held-out test split')
    print('='*65)
    rows = {}
    for name in ['mosi', 'humor', 'mustard']:
        print(f'\n  [{name.upper()}]')
        (x1_tr, x2_tr, y_tr), (x1_te, x2_te, y_te), m2_key = load_dataset(name)

        mu1, std1 = znorm_fit(x1_tr)
        mu2, std2 = znorm_fit(x2_tr)
        x1_tr_n = znorm_apply(x1_tr, mu1, std1); x1_te_n = znorm_apply(x1_te, mu1, std1)
        x2_tr_n = znorm_apply(x2_tr, mu2, std2); x2_te_n = znorm_apply(x2_te, mu2, std2)

        print('  Pretraining linear discriminators (AdamW, wd=0.01, 10 epochs)...')
        d1,  acc1  = train_eval_linear_discrim('X1-only(text)', [x1_tr_n], y_tr, [x1_te_n], y_te, num_labels=2)
        d2,  acc2  = train_eval_linear_discrim(f'X2-only({m2_key})', [x2_tr_n], y_tr, [x2_te_n], y_te, num_labels=2)
        d12, acc12 = train_eval_linear_discrim('Joint(X1+X2)', [x1_tr_n, x2_tr_n], y_tr, [x1_te_n, x2_te_n], y_te, num_labels=2)

        x1_tr_t = torch.tensor(x1_tr_n, dtype=torch.float32)
        x2_tr_t = torch.tensor(x2_tr_n, dtype=torch.float32)
        y_tr_t  = torch.tensor(y_tr, dtype=torch.long).unsqueeze(-1)
        train_ds = MultimodalDataset([x1_tr_t, x2_tr_t], y_tr_t)
        test_ds  = MultimodalDataset(
            [torch.tensor(x1_te_n, dtype=torch.float32), torch.tensor(x2_te_n, dtype=torch.float32)],
            torch.tensor(y_te, dtype=torch.long).unsqueeze(-1))

        _cea.batch_size = max(16, min(64, len(y_tr) // 10))

        print('  Training CE-alignment (coupling network) on top of fixed discriminators...')
        runs = []
        for seed in (42, 43, 44):
            torch.manual_seed(seed); np.random.seed(seed)
            results, _, _ = critic_ce_alignment(
                x1_tr_t, x2_tr_t, y_tr_t, 2, train_ds, test_ds,
                discrim_1=d1, discrim_2=d2, discrim_12=d12,
                learned_discrim=True, shuffle=True, ce_epochs=8)
            r = (torch.mean(results, dim=0).cpu() / LOG2).tolist()
            R, U1, U2, S = r
            print(f'    seed={seed}  R={R:.3f}  U1={U1:.3f}  U2={U2:.3f}  S={S:.3f}  total={sum(r):.3f}')
            runs.append(r)
        arr = np.array(runs)
        rows[name] = {'mean': arr.mean(0).tolist(), 'std': arr.std(0).tolist(),
                      'x2_modality': m2_key,
                      'discrim_acc': {'x1': acc1, 'x2': acc2, 'joint': acc12}}
    return rows


# ── Print table ───────────────────────────────────────────────────────────────

def print_table(title, rows):
    print(f'\n{"="*72}')
    print(f'  {title}')
    print(f'{"="*72}')
    print(f'  {"Name":<22}  {"R":>7}  {"U1":>7}  {"U2":>7}  {"S":>7}  {"Total":>7}')
    print(f'  {"-"*60}')
    for name, v in rows.items():
        R, U1, U2, S = v['mean']
        total = R + U1 + U2 + S
        dom = ['R','U1','U2','S'][int(np.argmax(v['mean']))]
        print(f'  {name:<22}  {R:7.3f}  {U1:7.3f}  {U2:7.3f}  {S:7.3f}  {total:7.3f}  [{dom}]')
    print(f'{"="*72}')


# ── Main ──────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--skip-shapes',    action='store_true', help='Skip 15-shapes section')
    parser.add_argument('--skip-synthetic', action='store_true')
    parser.add_argument('--skip-multibench',action='store_true')
    parser.add_argument('--x2', default='vision', choices=['vision', 'audio'],
                        help='Second modality for MultiBench (default: vision)')
    parser.add_argument('--data-root',  default=_DEFAULT_DATA_ROOT,
                        help='Root of MultiBench pkl files (mosi/, humor/, sarcasm/)')
    parser.add_argument('--shapes-dir', default=_DEFAULT_SHAPES_DIR,
                        help='Path to trifeatures_15shapes_corr00/')
    parser.add_argument('--results-dir', default=os.path.join(HERE, 'results'),
                        help='Where to write pid_results.json')
    args = parser.parse_args()

    DATA_ROOT   = args.data_root
    SHAPES_DIR  = args.shapes_dir
    RESULTS_DIR = args.results_dir
    X2_MODALITY = args.x2

    print(f'Device: {DEVICE}  |  batch_size: adaptive (N//10, clamped [16,64])')
    print(f'Data root : {DATA_ROOT}')
    print(f'Shapes dir: {SHAPES_DIR}')
    os.makedirs(RESULTS_DIR, exist_ok=True)

    all_results = {}

    if not args.skip_synthetic:
        all_results['synthetic_binary'] = run_synthetic()
        print_table('SYNTHETIC BINARY', all_results['synthetic_binary'])

    if not args.skip_shapes:
        all_results['shapes_15'] = run_15shapes()
        print_table('15-SHAPES', all_results['shapes_15'])

    if not args.skip_multibench:
        all_results['multibench'] = run_multibench()
        print_table('MULTIBENCH', all_results['multibench'])

    out_path = os.path.join(RESULTS_DIR, 'pid_results.json')
    json.dump(all_results, open(out_path, 'w'), indent=2)
    print(f'\nResults saved → {out_path}')

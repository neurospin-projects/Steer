"""Exp74: L_R, L_U1, L_U2 at the 16 preferences on pairs not used for training.   python3 loss74.py --source own:humor|F:..|C:..|mm|tri|av --models 54E@42 A1@42 P@42 ...   [--check]
-> icml_outputs/exp74/<source>/<model>.npz   loss (split, repetition, batch, preference, objective R U1 U2, version: weighted as in training | ordinary);  splits test, train"""
import argparse, json, os, sys, time      # noqa: E401

import numpy as np
import torch

ap = argparse.ArgumentParser(); ap.add_argument("--source", required=True); ap.add_argument("--models", nargs="+", required=True); ap.add_argument("--reps", type=int, default=3); ap.add_argument("--limit", type=int, default=4096); ap.add_argument("--check", action="store_true"); a = ap.parse_args(); sys.argv = sys.argv[:1]
H = os.path.dirname(os.path.abspath(__file__)); fam, _, ds = a.source.partition(":"); sys.path[:0] = [os.path.join(H, "..", q) for q in ("exp53_realdata", "exp64_matched_pipelines", "exp67_mmimdb", "exp72_avmnist", "exp55_downstream")]
if fam == "tri":
    import extract55 as XT                                          # noqa: E402
import data53 as D                                                  # noqa: E402
BASE = os.environ.get("STEER_V2_OUT") or os.path.join(D.ROOT, "icml_outputs"); OD = os.path.join(BASE, "exp74", a.source.replace(":", "_")); os.makedirs(OD, exist_ok=True); dev = "cuda"
RUNS = {"own": os.path.join(BASE, "exp58", "runs", ds), "mm": os.path.join(BASE, "exp67", "exp58", "runs", "mmimdb"), "av": os.path.join(BASE, "exp72", "exp58", "runs", "avmnist")}.get(fam, os.path.join(BASE, "exp64", fam, "exp58", "runs", ds))
if fam in ("F", "C"):
    import pipe64 as P64; P64.install(fam, ds, os.path.join(BASE, "exp64", fam))      # noqa: E702
elif fam == "mm":
    import pipe67 as P67; P67.install(os.path.join(BASE, "exp67")); ds = "mmimdb"      # noqa: E702
elif fam == "av":
    import pipe72 as P72; P72.install(os.path.join(BASE, "exp72")); ds = "avmnist"      # noqa: E702
import enc53 as N                                                   # noqa: E402
import obj53 as O                                                   # noqa: E402
E, C, PF = O.E, O.C, [(i / 4, j / 4, (4 - i - j) / 4) for i in range(5) for j in range(5 - i)] + [(1 / 3,) * 3]; CEN = 15; t0 = time.time()


class Tri:
    """held-out and training pairs of TriFeature, two views of each image with the training augmentations"""
    B = 128

    def __init__(self):
        import train48 as T48; from PIL import Image; import random      # noqa: E401,E702
        R = XT.rows(); R = {"test": R["heldout"], "train": R["train"]}; self.usable = {s: np.arange(len(r)) for s, r in R.items()}; self.v = {}

        class V(torch.utils.data.Dataset):
            def __init__(s_, r): s_.r = r
            def __len__(s_): return len(s_.r)

            def __getitem__(s_, i):
                torch.manual_seed(D.seed_of(74, i) % 2 ** 62); random.seed(i); np.random.seed(i % 2 ** 32); o = []
                for md, k in zip(T48.PAIR, ("M1_path", "M2_path")):
                    im = Image.open(T48._remap(s_.r[i][k], XT.W.DATA)).convert("RGB"); f = T48._aug_for(md); o += [f(im).half(), f(im).half()]
                return o
        for s, r in R.items():
            q = [torch.stack(z) for z in zip(*[b for c in torch.utils.data.DataLoader(V(r), batch_size=64, num_workers=min(20, len(os.sched_getaffinity(0)) - 2)) for b in zip(*c)])]; self.v[s] = {1: q[:2], 2: q[2:]}

    def pair(self, s, i, seed): i = torch.as_tensor(i); return {k: torch.cat([v[i] for v in self.v[s][k]]).float().to(dev) for k in (1, 2)}


def mmimdb():
    import data67 as M
    d = M.MMIMDB(dev, splits=("test", "train"), train=False); d.bb = M.Backbones(dev); V = {}; d.B = M.B
    for s in ("test", "train"):
        ix = np.sort(np.random.default_rng(74).choice(len(d.len[s]), min(a.limit, len(d.len[s])), replace=False)); F = {1: [], 2: []}
        for z in M.loader(M.Views(s, d.bb.module), [[(int(j), 74) for j in ix[b:b + 64]] for b in range(0, len(ix), 64)]):
            v = d.tokens(z, 74); [F[k].append(torch.stack([torch.nn.functional.pad(q, (0, 0, 0, (50 if k == 1 else M.L_TXT) - q.shape[1])).half() for q in v[k]])) for k in (1, 2)]
        V[s] = {k: torch.cat(v, 1) for k, v in F.items()}; d.usable[s] = np.arange(len(ix)); print(s, len(ix), "films, views ready", f"{time.time() - t0:.0f} s", flush=True)

    def pair(s, i, seed): i = torch.as_tensor(i, device=dev); return {k: torch.cat([V[s][k][0][i], V[s][k][1][i]]).float() for k in (1, 2)}
    d.pair = pair; return d


data = Tri() if fam == "tri" else mmimdb() if fam == "mm" else D.Real(ds, dev); BS = getattr(data, "B", D.B); print(a.source, "batch", BS, {s: len(data.usable[s]) for s in ("test", "train")}, f"{time.time() - t0:.0f} s", flush=True)


def load(name):
    """-> plain, function(k, x, preferences) -> encoder outputs (preferences, rows, width), heads"""
    c, sd = name.split("@")
    if fam == "tri":
        K = os.path.join(BASE, "checkpoints"); f = {"54E": f"{K}/steer_exp50_54E_s{sd}", "A1": f"{K}/steer_exp50_A1_s{sd}", "P": f"{K}/steer_exp50_lr_P_s{sd}/snapshots/ep200", "E70": f"{K}/steer_exp50_iso_54E_s{sd}", "E71": f"{K}/steer_exp50_h71heads_54B_s{sd}"}[c]; m, cfg = XT.W.load(f, "final", dev); plain = cfg["arm"] == "off"; import train50 as T50      # noqa: E702
        return plain, (lambda k, x, ps: torch.stack([m[f"enc_m{k}"](x) if plain else T50.encode(m, k, x, p) for p in ps])), m
    f = os.path.join(BASE, {"54E_iso": "exp70", "54E_h71": "exp71"}[c], "exp58", "runs", "mmimdb", f"{c}_s{sd}") if c in ("54E_iso", "54E_h71") else os.path.join(RUNS, f"{c}_s{sd}"); plain = json.load(open(os.path.join(f, "config.json")))["plain"]; m = N.load(N.make(data, 42, dev, plain), f); return plain, (lambda k, x, ps: O.encode_many(m, k, x, ps)), m


@torch.no_grad()
def losses(enc, m, x, ps, s, back=False):
    n = len(x[1]) // 2; hd = lambda q, h: m[f"proj_{q}"](h.flatten(0, 1)).view(*h.shape[:2], -1)      # noqa: E731
    R = {k: m[f"proj_r{k}"](enc(k, x[k], [C])[0]) for k in (1, 2)}
    if back:
        return R
    h = {k: enc(k, x[k], ps) for k in (1, 2)}; o = torch.zeros(len(ps), 3, 2, device=dev); o[:, 0] = O.l_r(hd("r1", h[1])[:, :n], hd("r2", h[2])[:, :n])[:, None]
    for k in (1, 2):
        z = hd(f"u{k}", h[k]); o[:, k, 0], o[:, k, 1] = O.l_u(z, E.kernel(R[3 - k], s[k - 1])), O.l_u(z, None)
    return o


def cut(s, rep):
    u = data.usable[s]; u = np.random.default_rng(D.seed_of(74, rep, len(u))).permutation(u); u = u[:a.limit]; return [u[j:j + BS] for j in range(0, len(u) - BS + 1, BS)]


for name in a.models:
    fp = os.path.join(OD, name + ".npz"); t1 = time.time()
    if os.path.exists(fp) and not a.check:
        continue
    plain, enc, m = load(name); ps = [C] if plain else PF
    if a.check:                                                      # the trainer's own validation loss at the centroid (same batches and views); L_U depends on the calibration buffer of the last training updates
        u = data.usable["valid"]; b = [u[j:j + 128] for j in range(0, len(u) - 127, 128)]; X = [data.pair("valid", i, D.seed_of(98, t)) for t, i in enumerate(b)]; Rs = [losses(enc, m, x, [C], None, True) for x in X[:8]]; s = (E.calibrate([r[2] for r in Rs]), E.calibrate([r[1] for r in Rs])); v = torch.stack([losses(enc, m, x, [C], s)[0] for x in X]).mean(0)[:, 0]
        print(name, "here", [round(float(q), 3) for q in v], "trainer", [r for r in json.load(open(os.path.join(RUNS, name.replace("@", "_s"), "train_log.json"))) if r["kind"] == "validation"][-1]["validation_loss_centroid"], flush=True); continue
    out, bs = [], None
    for s_ in ("test", "train"):
        L = []; B = cut(s_, 0); Rs = [losses(enc, m, data.pair(s_, i, D.seed_of(74, 0, t)), [C], None, True) for t, i in enumerate(B[:8])]; s = (E.calibrate([r[2] for r in Rs]), E.calibrate([r[1] for r in Rs]))
        for rep in range(a.reps):
            L.append(torch.stack([losses(enc, m, data.pair(s_, i, D.seed_of(74, rep, t)), ps, s) for t, i in enumerate(cut(s_, rep))]).cpu().numpy())
        out.append(np.stack(L))
    if not all(np.isfinite(o).all() for o in out): raise RuntimeError("non-finite loss " + name)      # noqa: E701
    np.savez_compressed(fp + ".tmp.npz", test=out[0], train=out[1], prefs=np.array(ps), batch=BS); os.replace(fp + ".tmp.npz", fp); z = out[0].mean((0, 1)); print(name, out[0].shape, f"{time.time() - t1:.0f} s | centroid", z[-1, :, 0].round(3), "| R, U1, U2 vertices", {} if plain else {q: z[i, :, 0].round(3).tolist() for q, i in (("R", 14), ("U1", 4), ("U2", 0))}, flush=True)
print("DONE", a.source, f"{time.time() - t0:.0f} s")

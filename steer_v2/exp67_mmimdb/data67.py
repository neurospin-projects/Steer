"""Exp67: MM-IMDb through the released CoMM classes (commit f1fc87f): their augmentations, their text masking, their two frozen backbones. Only the storage is ours: posters.bin holds the original JPEG files in split order (pack67.py).
image   RandomResizedCrop 224, scale (0.08, 1); colour jitter p 0.8; grey p 0.2; blur p 0.5; flip; ImageNet normalisation (as released, although CLIP was trained with its own)  ->  frozen ViT-B/32 (timm vit_base_patch32_clip_224.openai) -> 50 tokens x 768
text    one plot drawn among the plots of the film, the same for both views; 15 % of the word pieces masked, drawn for each view; frozen clip-ViT-B-32-multilingual-v1 (DistilBERT), dropout active in training as released -> up to 128 tokens x 768
A view given to our encoders is (batch, tokens, 769): the last channel is 1 on valid tokens. Clean tokens (evaluation transform, no masking) are computed once: python3 data67.py --build"""
import io
import json
import os
import random
import sys
import time
import types

import numpy as np
import torch

HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.environ.get("STEER_V1_ROOT") or os.path.abspath(os.path.join(HERE, "..", "..")); BASE = os.path.join(os.environ.get("STEER_V2_OUT") or os.path.join(ROOT, "icml_outputs"), "exp67"); DATA, BACK = os.path.join(BASE, "data"), os.path.join(BASE, "backbones"); COMM = os.path.join(os.environ["OFFICIAL_CODE"], "CoMM")
B, L_TXT, SPLITS = 64, 128, ("train", "valid", "test"); NAME = {"train": "train", "valid": "dev", "dev": "dev", "test": "test"}; SHOW = ("animation", "comedy", "documentary", "drama", "horror", "sci-fi")      # genres followed during training (monitoring only)
META = {}


def meta():
    if not META:
        META.update(json.load(open(os.path.join(DATA, "meta.json")))); META["off"] = np.load(os.path.join(DATA, "offsets.npy")); a = 0
        for s in ("train", "dev", "test"):
            META[s]["first"] = a; a += len(META[s]["ids"])
    return META


def poster(s, i, _f={}):
    from PIL import Image
    p = os.getpid(); f = _f.setdefault(p, None) or _f.__setitem__(p, open(os.path.join(DATA, "posters.bin"), "rb")) or _f[p]; o, j = meta()["off"], meta()[NAME[s]]["first"] + i; f.seek(int(o[j])); return Image.open(io.BytesIO(f.read(int(o[j + 1] - o[j])))).convert("RGB")


def official():
    """released modules, reading our packed files"""
    if COMM not in sys.path:
        sys.path.insert(0, COMM)
    import timm
    import dataset.mmimdb as M                                       # noqa: E402
    from models.transformer import LanguageEncoder
    from models.vit import VisionTransformer
    if not hasattr(M, "_packed"):
        M._packed = True; make = timm.create_model
        timm.create_model = lambda name, **k: make(name, **k, **({"pretrained_cfg_overlay": dict(file=os.path.join(BACK, "vision", "open_clip_model.safetensors"))} if k.get("pretrained") else {}))

        import models.transformer as T; real = T.SentenceTransformer; T.SentenceTransformer = lambda name: real(os.path.join(BACK, "text"))

        def init(self, root, metadata, split="train"):
            q = meta()[split]; self.root, self.split = root, split; self.samples = [(i, p, [c for c, y in zip(meta()["classes"], v) if y]) for i, p, v in zip(q["ids"], q["plots"], q["y"])]
        M.MMIMDBDatasetBase.__init__ = init
        M.MMIMDBDatasetBase.get_raw_item = lambda self, i: (poster(self.split, i), np.random.choice(self.samples[i][1]), self.samples[i][2])
    return types.SimpleNamespace(M=M, vision=lambda: VisionTransformer("vit_base_patch32_clip_224.openai", pretrained=True, output_value="token_embeddings", freeze=True), text=lambda p=0.15: LanguageEncoder(os.path.join(BACK, "text"), output_value="token_embeddings", normalize_embeddings=True, use_dataset_cache=False, mask_prob=p, freeze=True))


def seed_of(*k):
    return int(np.random.SeedSequence([int(v) for v in k]).generate_state(1, np.uint64)[0] >> 1)


class Views(torch.utils.data.Dataset):
    """index = (film, seed). seed < 0: evaluation transform"""
    def __init__(self, s, module):
        self.s, self.aug, self.test = s, module.augment, module.test_transform

    def __getitem__(self, q):
        i, sd = q; g = seed_of(max(sd, 0), i, 3); random.seed(g); np.random.seed(g % 2 ** 32); torch.manual_seed(g); im = poster(self.s, i); t = str(np.random.choice(meta()[NAME[self.s]]["plots"][i])); return (i, self.test(im), t) if sd < 0 else (i, self.aug(im), self.aug(im), t)


def collate(b):
    q = list(zip(*b)); return [np.array(q[0])] + [torch.stack(v) for v in q[1:-1]] + [list(q[-1])]


def loader(ds, batches, workers=None):
    w = workers or max(1, min(24, int(os.environ.get("SLURM_CPUS_PER_TASK", 20)) - 1)); return iter(torch.utils.data.DataLoader(ds, batch_sampler=batches, num_workers=w, pin_memory=True, collate_fn=collate, prefetch_factor=4))


class Backbones:
    def __init__(self, dev):
        o = official(); self.v, self.t, self.dev = o.vision().to(dev), o.text().to(dev), dev; self.module = o.M.MMIMDBDataModule("CoMM", batch_size=B, num_workers=0)

    @torch.no_grad()
    def image(self, x):
        self.v.eval(); return self.v(x.to(self.dev, non_blocking=True))

    @torch.no_grad()
    def words(self, t, train, seed=0):
        """(batch, tokens, 768) and the validity mask"""
        self.t.train(train)
        with torch.random.fork_rng(devices=[self.dev]):
            torch.manual_seed(seed); o = self.t(t)
        return o["token_embeddings"], ~o["attention_mask"]


def with_mask(x, m=None):
    return torch.cat([x, torch.ones_like(x[..., :1]) if m is None else m[..., None].to(x.dtype)], -1)


def pad(x, m, n):
    return torch.nn.functional.pad(x, (0, 0, 0, n - x.shape[1])), torch.nn.functional.pad(m, (0, n - m.shape[1]))


def build(dev="cuda"):
    """clean tokens of every film, half precision, and the pooled embeddings of the two backbones"""
    bb = Backbones(dev); import safetensors.torch as st; W = st.load_file(os.path.join(BACK, "text", "2_Dense", "model.safetensors"))["linear.weight"].to(dev).float(); V = st.load_file(os.path.join(BACK, "vision", "open_clip_model.safetensors"))["visual.proj"].to(dev).float()
    for s in SPLITS:
        n = len(meta()[NAME[s]]["ids"]); t0 = time.time(); I = np.lib.format.open_memmap(os.path.join(DATA, f"clean_{s}_image.npy"), "w+", np.float16, (n, 50, 768)); T = np.lib.format.open_memmap(os.path.join(DATA, f"clean_{s}_text.npy"), "w+", np.float16, (n, L_TXT, 768)); ln = np.zeros(n, np.int64); P = {k: np.zeros((n, d), np.float32) for k, d in (("image_cls", 768), ("image_mean", 768), ("image_clip", 512), ("text_mean", 768), ("text_clip", 512))}
        for i, x, t in loader(Views(s, bb.module), [[(j, -1) for j in range(a, min(n, a + 256))] for a in range(0, n, 256)]):
            v = bb.image(x); w, m = bb.words(t, False); mean = (w * m[..., None]).sum(1) / m.sum(1, keepdim=True); I[i] = v.half().cpu().numpy(); ln[i] = m.sum(1).cpu().numpy(); T[i] = pad(w, m, L_TXT)[0].half().cpu().numpy() * (np.arange(L_TXT)[None, :, None] < ln[i][:, None, None])
            for k, z in dict(image_cls=v[:, 0], image_mean=v[:, 1:].mean(1), image_clip=v[:, 0] @ V, text_mean=mean, text_clip=mean @ W.T).items():
                P[k][i] = z.float().cpu().numpy()
        I.flush(); T.flush(); np.savez(os.path.join(DATA, f"clean_{s}_pooled.npz"), length=ln, y=np.array(meta()[NAME[s]]["y"]), **P); print(s, n, f"{time.time() - t0:.0f} s", "text tokens mean", ln.mean(), flush=True)


class MMIMDB:
    """the interface train53.py expects from its data"""
    def __init__(self, dev="cuda", splits=("train", "valid"), train=True):
        self.ds, self.dev, self.dim, self.tasks = "mmimdb", dev, {1: 768, 2: 768}, list(SHOW); c = meta()["classes"]; self.classes = c; self.y, self.Y, self.len, self.group, self.usable, self.X = {}, {}, {}, {}, {}, {}
        for s in splits:
            q = np.load(os.path.join(DATA, f"clean_{s}_pooled.npz")); self.Y[s] = q["y"]; self.y[s] = q["y"][:, [c.index(g) for g in SHOW]]; self.len[s] = q["length"]; n = len(q["length"]); self.group[s] = np.arange(n); self.usable[s] = np.arange(n)
            for k, f in ((1, "image"), (2, "text")):
                self.X[s, k] = torch.as_tensor(np.load(os.path.join(DATA, f"clean_{s}_{f}.npy")), device=dev)
        self.plan, self.it, self.fixed = None, None, {}
        if train:
            self.bb = Backbones(dev); n = len(self.len["valid"]); F = {k: [] for k in (1, 2)}      # two fixed augmented views of the validation films
            for z in loader(Views("valid", self.bb.module), [[(j, 98) for j in range(a, min(n, a + B))] for a in range(0, n, B)]):
                v = self.tokens(z, 98); [F[k].append(torch.stack([(q if k == 1 else torch.nn.functional.pad(q, (0, 0, 0, L_TXT - q.shape[1]))).half() for q in v[k]])) for k in (1, 2)]
            self.fixed = {k: torch.cat(v, 1) for k, v in F.items()}

    def tokens(self, z, seed):
        """{modality: [view a, view b]}"""
        i, a, b, t = z; n = len(i); v = with_mask(self.bb.image(torch.cat([a, b]))); w = [with_mask(*self.bb.words(t, True, seed_of(seed, j))) for j in (1, 2)]; return {1: [v[:n], v[n:]], 2: w}

    def clean(self, s, k, i):
        i = torch.as_tensor(i, device=self.dev); x = self.X[s, k][i].float()
        if k == 1:
            return with_mask(x)
        n = torch.as_tensor(self.len[s], device=self.dev)[i]; L = int(n.max()); return with_mask(x[:, :L], torch.arange(L, device=self.dev)[None] < n[:, None])

    def view(self, s, k, i, seed):
        assert s == "valid"; return self.fixed[k][0][torch.as_tensor(i, device=self.dev)].float()

    def pair(self, s, i, seed):
        if s == "valid":
            j = torch.as_tensor(i, device=self.dev); return {k: torch.cat([self.fixed[k][0][j], self.fixed[k][1][j]]).float() for k in (1, 2)}
        if self.it is None:
            sd, ep, bs = self.plan; self.it = loader(Views("train", self.bb.module), [[(int(q), seed_of(sd, ep) % 2 ** 62) for q in b] for b in bs])
        z = next(self.it); assert np.array_equal(z[0], np.asarray(i)), "the loader is out of step"; v = self.tokens(z, seed); return {k: torch.cat(q) for k, q in v.items()}


def batches(data, mode, seed, epoch, s="train", b=None):
    b = b or B; i = np.random.default_rng(seed_of(seed, epoch, 77)).permutation(data.usable[s]); o = [i[j:j + b] for j in range(0, len(i) - b + 1, b)]; data.plan, data.it = (seed, epoch, o), None; return o


if __name__ == "__main__":
    if "--build" in sys.argv:
        build()

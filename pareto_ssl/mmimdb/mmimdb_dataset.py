"""
MM-IMDb dataset for Pareto-SSL benchmark.

Follows CoMM's MMIMDBDatasetMMSSL protocol exactly:
  - Image  : two independent random-crop augmentations of the raw JPEG poster
             (RandomResizedCrop + ColorJitter + Grayscale + GaussianBlur + Flip)
             → passed to frozen BLIP2 vision encoder at training time
  - Text   : one plot synopsis sampled randomly from the list (np.random.choice)
             → passed twice to frozen BLIP2 text encoder (with TextMasking inside
             the encoder, so the two calls produce differently-masked features)
  - Labels : 23-d multi-label binary genre vector for downstream probing

Two dataset classes:
  MMIMDBTrainDataset   → returns [(img_a, img_b), txt_clean] for SSL training
  MMIMDBProbeDataset   → returns ([img_eval, txt_clean], genre_label) for probing
"""

import json
import os
import random
from PIL import Image, ImageFilter

import numpy as np
import torch
from PIL import Image as _PILImage
_PILImage.MAX_IMAGE_PIXELS = None  # trusted local dataset, suppress decompression bomb warning
from torch.utils.data import Dataset
from torchvision import transforms
from sklearn.preprocessing import MultiLabelBinarizer

# ── Genre vocabulary: 23 classes, matching CoMM / FactorCL / MultiBench ───────
GENRES = [
    "drama", "comedy", "romance", "thriller", "crime", "action",
    "adventure", "horror", "documentary", "mystery", "sci-fi",
    "music", "fantasy", "family", "biography", "war", "history",
    "animation", "musical", "western", "sport", "short", "film-noir",
]

_MLB = MultiLabelBinarizer(classes=GENRES)
_MLB.fit([GENRES])   # fix order once


class GaussianBlur:
    """Gaussian blur augmentation from SimCLR (same as CoMM utils.py)."""
    def __init__(self, sigma=(0.1, 2.0)):
        self.sigma = sigma

    def __call__(self, x: Image.Image) -> Image.Image:
        sigma = random.uniform(self.sigma[0], self.sigma[1])
        return x.filter(ImageFilter.GaussianBlur(radius=sigma))


# BLIP2 / CLIP ViT normalization (OpenAI values — what LAVIS expects)
_BLIP2_MEAN = [0.48145466, 0.4578275,  0.40821073]
_BLIP2_STD  = [0.26862954, 0.26130258, 0.27577711]

# CoMM-style SimCLR augmentation for training
# scale=(0.08, 1.0) matches CoMM's ImageCaptionDataModule base class default
TRAIN_AUG = transforms.Compose([
    transforms.RandomResizedCrop(224, scale=(0.08, 1.0)),
    transforms.RandomApply([transforms.ColorJitter(0.4, 0.4, 0.4, 0.1)], p=0.8),
    transforms.RandomGrayscale(p=0.2),
    transforms.RandomApply([GaussianBlur()], p=0.5),
    transforms.RandomHorizontalFlip(),
    transforms.ToTensor(),
    transforms.Normalize(_BLIP2_MEAN, _BLIP2_STD),
])

# Deterministic eval transform for probing
EVAL_TRANSFORM = transforms.Compose([
    transforms.Resize(224),
    transforms.CenterCrop(224),
    transforms.ToTensor(),
    transforms.Normalize(_BLIP2_MEAN, _BLIP2_STD),
])


def _load_split(split_file: str, dataset_dir: str, split: str):
    """Load movie IDs + metadata for a given split."""
    with open(split_file) as f:
        ids = json.load(f)[split]
    if isinstance(ids, dict):
        ids = list(ids.keys())

    samples = []
    for mid in ids:
        with open(os.path.join(dataset_dir, f"{mid}.json")) as f:
            meta = json.load(f)
        plots  = meta.get("plot", [])
        genres = [g.lower() for g in meta.get("genres", [])]
        img_path = os.path.join(dataset_dir, f"{mid}.jpeg")
        samples.append((img_path, plots, genres))
    return samples


class MMIMDBTrainDataset(Dataset):
    """
    Returns [(img_a, img_b), txt] for SSL training.

      img_a, img_b : (3, 224, 224) tensors — two independent augmented views
      txt          : str — one plot synopsis sampled at random from the list

    The BLIP2 encoders (called in the training loop, not here) handle:
      - Vision: different crops already baked into img_a / img_b
      - Text  : TextMasking inside Blip2LanguageTransformer → two different
                masked versions when called twice on the same string
    """
    def __init__(self, dataset_dir: str, split_file: str, split: str = "train"):
        self.samples = _load_split(split_file, dataset_dir, split)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, plots, _ = self.samples[idx]
        img = Image.open(img_path).convert("RGB")
        img_a = TRAIN_AUG(img)
        img_b = TRAIN_AUG(img)
        txt = np.random.choice(plots) if plots else ""
        return [img_a, img_b], txt


class MMIMDBFeatDataset(Dataset):
    """
    Stage-1 training dataset — loads pre-extracted BLIP2 features (no BLIP2 at runtime).
    Returns ((img_a, img_b, txt_feat), label) where:
      img_a, img_b : two randomly sampled image views from K pre-extracted augmentations
      txt_feat     : one randomly sampled text view from K pre-extracted synopses
      label        : (23,) multi-label genre vector
    """
    def __init__(self, features_dir: str, split: str = "train"):
        self.img = np.load(os.path.join(features_dir, f"{split}_img_views.npy"))  # (N, K_img, 768)
        self.txt = np.load(os.path.join(features_dir, f"{split}_txt_views.npy"))  # (N, K_txt, 768)
        self.lbl = np.load(os.path.join(features_dir, f"{split}_labels.npy"))     # (N, 23)

    def __len__(self):
        return len(self.lbl)

    def __getitem__(self, idx):
        K_img = self.img.shape[1]
        K_txt = self.txt.shape[1]
        i, j  = (np.random.choice(K_img, 2, replace=False) if K_img > 1
                 else (0, 0))
        t     = np.random.randint(K_txt)
        img_a = torch.from_numpy(self.img[idx, i])
        img_b = torch.from_numpy(self.img[idx, j])
        txt   = torch.from_numpy(self.txt[idx, t])
        label = torch.from_numpy(self.lbl[idx])
        return (img_a, img_b, txt), label


class MMIMDBProbeDataset(Dataset):
    """
    Returns ([img_eval, txt_clean], genre_label) for linear probing.

      img_eval   : (3, 224, 224) tensor — center-crop, deterministic
      txt_clean  : str — first plot synopsis (deterministic)
      genre_label: (23,) float32 multi-label binary vector
    """
    def __init__(self, dataset_dir: str, split_file: str, split: str = "test"):
        self.samples = _load_split(split_file, dataset_dir, split)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, plots, genres = self.samples[idx]
        img = EVAL_TRANSFORM(Image.open(img_path).convert("RGB"))
        txt  = plots[0] if plots else ""
        label = torch.tensor(
            _MLB.transform([genres])[0], dtype=torch.float32)
        return [img, txt], label

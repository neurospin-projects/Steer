"""Random encoders for the STEER V2 architecture audit (exp02).

Every encoder maps a 3x224x224 image to a 512-d L2-normalised vector through a
final nn.Linear, exactly like V1's AlexNetEncoder, so the probe always sees the
same dimensionality and the same normalisation. Only the trunk differs:

    alexnet   V1 AlexNetEncoder, unchanged         conv5 256x6x6  -> 9216 -> 512
    smallcnn  4 x (conv3x3, ReLU, maxpool2)        256x4x4 (adaptive avg) -> 4096 -> 512
    resnet18  torchvision resnet18, no weights     global avg 512 -> 512
    mlp       image avg-pooled to 64x64, 2 layers  12288 -> 2048 -> ReLU -> 512

PyTorch default initialisation everywhere. Encoders are used in eval mode, so the
ResNet's BatchNorm layers apply their initial running statistics (mean 0, var 1)
and are the identity.
"""

import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.models import resnet18

sys.path.insert(0, os.path.join(os.environ.get("STEER_V1_ROOT", os.path.abspath(
    os.path.join(os.path.dirname(__file__), "..", ".."))), "pareto_ssl"))
from networks import AlexNetEncoder   # noqa: E402


class SmallCNNEncoder(nn.Module):
    def __init__(self, latent_dim: int = 512, widths=(32, 64, 128, 256), pool: int = 4):
        super().__init__()
        layers, c = [], 3
        for w in widths:
            layers += [nn.Conv2d(c, w, 3, padding=1), nn.ReLU(inplace=True), nn.MaxPool2d(2)]
            c = w
        self.features = nn.Sequential(*layers)              # 224 -> 14
        self.avgpool = nn.AdaptiveAvgPool2d(pool)
        self.classifier = nn.Linear(c * pool * pool, latent_dim)

    def forward(self, x):
        x = torch.flatten(self.avgpool(self.features(x)), 1)
        return F.normalize(self.classifier(x), dim=-1)


class ResNet18Encoder(nn.Module):
    def __init__(self, latent_dim: int = 512):
        super().__init__()
        self.net = resnet18(weights=None)
        self.net.fc = nn.Linear(512, latent_dim)

    def forward(self, x):
        return F.normalize(self.net(x), dim=-1)


class MLPEncoder(nn.Module):
    def __init__(self, latent_dim: int = 512, side: int = 64, hidden: int = 2048):
        super().__init__()
        self.side = side
        self.net = nn.Sequential(nn.Linear(3 * side * side, hidden), nn.ReLU(inplace=True),
                                 nn.Linear(hidden, latent_dim))

    def forward(self, x):
        x = F.adaptive_avg_pool2d(x, self.side)
        return F.normalize(self.net(torch.flatten(x, 1)), dim=-1)


ARCHS = {"alexnet": AlexNetEncoder, "smallcnn": SmallCNNEncoder,
         "resnet18": ResNet18Encoder, "mlp": MLPEncoder}


def build(arch: str, latent_dim: int = 512) -> nn.Module:
    return ARCHS[arch](latent_dim)


def n_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())

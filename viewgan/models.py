"""Networks: camera-change-conditioned U-Net generator, conditional patch discriminator,
and the object classifier used to check that a turned object is still the same toy.

All are fully convolutional over 1-channel images whose side is divisible by 16.
"""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils import spectral_norm

from viewgan.camera import COND_DIM

GEN_CHANNELS = 32
DISC_CHANNELS = 64
COND_EMBED = 128
CLASSIFIER_CHANNELS = 32


def _norm(c: int) -> nn.GroupNorm:
    return nn.GroupNorm(8, c)


class FiLM(nn.Module):
    """Scale and shift features by the camera change; starts as the identity."""

    def __init__(self, channels: int):
        super().__init__()
        self.proj = nn.Linear(COND_EMBED, 2 * channels)
        nn.init.zeros_(self.proj.weight)
        nn.init.zeros_(self.proj.bias)

    def forward(self, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.proj(emb)[:, :, None, None].chunk(2, dim=1)
        return x * (1 + gamma) + beta


class Down(nn.Module):
    def __init__(self, cin: int, cout: int):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 4, stride=2, padding=1)
        self.norm = _norm(cout)
        self.film = FiLM(cout)

    def forward(self, x, emb):
        return F.silu(self.film(self.norm(self.conv(x)), emb))


class ResBlock(nn.Module):
    def __init__(self, c: int):
        super().__init__()
        self.conv1, self.conv2 = nn.Conv2d(c, c, 3, padding=1), nn.Conv2d(c, c, 3, padding=1)
        self.norm1, self.norm2 = _norm(c), _norm(c)
        self.film1, self.film2 = FiLM(c), FiLM(c)

    def forward(self, x, emb):
        h = F.silu(self.film1(self.norm1(self.conv1(x)), emb))
        h = self.film2(self.norm2(self.conv2(h)), emb)
        return F.silu(x + h)


class Up(nn.Module):
    def __init__(self, cin: int, cskip: int, cout: int):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, padding=1)
        self.conv2 = nn.Conv2d(cout + cskip, cout, 3, padding=1)
        self.norm = _norm(cout)
        self.film = FiLM(cout)

    def forward(self, x, skip, emb):
        x = F.silu(self.conv1(F.interpolate(x, scale_factor=2, mode="nearest")))
        x = self.conv2(torch.cat([x, skip], dim=1))
        return F.silu(self.film(self.norm(x), emb))


class Generator(nn.Module):
    """(source image, encoded camera change) -> image of the same object from the new view."""

    def __init__(self, ch: int = GEN_CHANNELS):
        super().__init__()
        self.embed = nn.Sequential(nn.Linear(COND_DIM, COND_EMBED), nn.SiLU(),
                                   nn.Linear(COND_EMBED, COND_EMBED), nn.SiLU())
        self.stem = nn.Conv2d(1, ch, 3, padding=1)
        widths = [ch, 2 * ch, 4 * ch, 8 * ch, 8 * ch]
        self.downs = nn.ModuleList(Down(widths[i], widths[i + 1]) for i in range(4))
        self.mid = nn.ModuleList(ResBlock(widths[-1]) for _ in range(2))
        self.ups = nn.ModuleList(Up(widths[i + 1], widths[i], widths[i]) for i in reversed(range(4)))
        self.out = nn.Conv2d(ch, 1, 3, padding=1)

    def forward(self, x: torch.Tensor, change: torch.Tensor) -> torch.Tensor:
        emb = self.embed(change)
        h = F.silu(self.stem(x))
        skips = []
        for down in self.downs:
            skips.append(h)
            h = down(h, emb)
        for block in self.mid:
            h = block(h, emb)
        for up in self.ups:
            h = up(h, skips.pop(), emb)
        return torch.tanh(self.out(h))


class Discriminator(nn.Module):
    """Patch logits for (source, candidate view, camera change), all seen together."""

    def __init__(self, ch: int = DISC_CHANNELS):
        super().__init__()
        widths = [2 + COND_DIM, ch, 2 * ch, 4 * ch, 4 * ch]
        layers = []
        for i in range(4):
            layers += [spectral_norm(nn.Conv2d(widths[i], widths[i + 1], 4, stride=2, padding=1)),
                       nn.LeakyReLU(0.2)]
        layers.append(spectral_norm(nn.Conv2d(widths[-1], 1, 3, padding=1)))
        self.net = nn.Sequential(*layers)

    def forward(self, source: torch.Tensor, view: torch.Tensor, change: torch.Tensor) -> torch.Tensor:
        planes = change[:, :, None, None].expand(-1, -1, *source.shape[-2:])
        return self.net(torch.cat([source, view, planes], dim=1))


class ObjectClassifier(nn.Module):
    """Which toy is this? Trained on real views only; an evaluation instrument."""

    def __init__(self, n_classes: int, ch: int = CLASSIFIER_CHANNELS):
        super().__init__()
        layers, cin = [], 1
        for cout in (ch, 2 * ch, 4 * ch, 8 * ch):
            layers += [nn.Conv2d(cin, cout, 3, stride=2, padding=1), nn.BatchNorm2d(cout), nn.ReLU(),
                       nn.Conv2d(cout, cout, 3, padding=1), nn.BatchNorm2d(cout), nn.ReLU()]
            cin = cout
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(cin, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x).mean(dim=(2, 3)))

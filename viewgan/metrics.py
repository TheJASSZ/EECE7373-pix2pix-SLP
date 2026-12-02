"""Per-image error metrics against the true view. Inputs are [B, 1, H, W] in [-1, 1]."""
from __future__ import annotations

import warnings
from pathlib import Path

import torch
import torch.nn.functional as F

SSIM_SIGMA = 1.5
SSIM_WINDOW = 11
SSIM_C1 = 0.01 ** 2
SSIM_C2 = 0.03 ** 2


def _to01(x: torch.Tensor) -> torch.Tensor:
    return (x.float().clamp(-1, 1) + 1.0) / 2.0


def psnr(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Peak signal-to-noise ratio in dB on the [0, 1] scale, one value per image."""
    mse = (_to01(pred) - _to01(target)).pow(2).flatten(1).mean(1)
    return 10.0 * torch.log10(1.0 / mse.clamp_min(1e-10))


def _gaussian_window(device) -> torch.Tensor:
    coords = torch.arange(SSIM_WINDOW, dtype=torch.float32, device=device) - SSIM_WINDOW // 2
    g = torch.exp(-coords.pow(2) / (2 * SSIM_SIGMA ** 2))
    g = g / g.sum()
    return (g[:, None] * g[None, :])[None, None]


def ssim(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Gaussian-window SSIM (Wang et al. 2004) on the [0, 1] scale, one value per image.

    Averaged over the valid (unpadded) region, as scikit-image does.
    """
    x, y = _to01(pred), _to01(target)
    w = _gaussian_window(x.device)
    mu_x, mu_y = F.conv2d(x, w), F.conv2d(y, w)
    var_x = F.conv2d(x * x, w) - mu_x.pow(2)
    var_y = F.conv2d(y * y, w) - mu_y.pow(2)
    cov = F.conv2d(x * y, w) - mu_x * mu_y
    num = (2 * mu_x * mu_y + SSIM_C1) * (2 * cov + SSIM_C2)
    den = (mu_x.pow(2) + mu_y.pow(2) + SSIM_C1) * (var_x + var_y + SSIM_C2)
    return (num / den).flatten(1).mean(1)


class Lpips:
    """LPIPS (AlexNet, v0.1) distance; grayscale is repeated to three channels.

    Backbone weights are cached under `hub_dir` (inside --data-dir), not the user's home.
    """

    def __init__(self, device: torch.device, hub_dir: Path):
        import lpips

        torch.hub.set_dir(str(hub_dir))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")  # lpips calls torchvision's deprecated `pretrained=`
            self.model = lpips.LPIPS(net="alex", verbose=False).to(device).eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def __call__(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        p = pred.float().clamp(-1, 1).repeat(1, 3, 1, 1)
        t = target.float().clamp(-1, 1).repeat(1, 3, 1, 1)
        return self.model(p, t).flatten()


def lpips_hub_dir(data_dir: Path) -> Path:
    """torch.hub cache for the LPIPS backbone, kept under --data-dir."""
    return Path(data_dir) / "torch_hub"

"""Picture grids and turntable animations from uint8 grayscale images."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from PIL import Image

GAP = 2
BACKGROUND = 255


def to_uint8(image: torch.Tensor) -> np.ndarray:
    """[1, H, W] or [H, W] tensor in [-1, 1] -> uint8 [H, W]."""
    x = image.detach().float().cpu().squeeze(0).clamp(-1, 1)
    return ((x + 1.0) * 127.5).round().to(torch.uint8).numpy()


def grid(rows: list[list[np.ndarray]]) -> np.ndarray:
    """Tile equally sized images row by row, with white gaps."""
    h, w = rows[0][0].shape
    n_cols = max(len(r) for r in rows)
    canvas = np.full((len(rows) * (h + GAP) - GAP, n_cols * (w + GAP) - GAP), BACKGROUND, dtype=np.uint8)
    for i, row in enumerate(rows):
        for j, img in enumerate(row):
            canvas[i * (h + GAP): i * (h + GAP) + h, j * (w + GAP): j * (w + GAP) + w] = img
    return canvas


def save_grid(rows: list[list[np.ndarray]], path: Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(grid(rows)).save(path)
    return path


def save_gif(frames: list[np.ndarray], path: Path, frame_ms: int = 160) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    images = [Image.fromarray(f) for f in frames]
    images[0].save(path, save_all=True, append_images=images[1:], duration=frame_ms, loop=0)
    return path

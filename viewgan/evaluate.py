"""Evaluation: error against the true view as a function of chain length, per object group.

From each source view the object is turned k = 1..CHAIN_LENGTH azimuth steps (20 to 180
degrees) in one direction. "chain" methods get there by k single-step calls, each on the
previous output; "direct" methods (the upper bound) make one call with the total change.
Every output has an exact ground-truth image: the same object, elevation and lighting at
the new azimuth.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from viewgan.camera import N_AZIM, N_ELEV, encode
from viewgan.data import ObjectStore, to_tensor
from viewgan.metrics import Lpips, psnr, ssim
from viewgan.models import Generator, ObjectClassifier
from viewgan.norb import N_LIGHT
from viewgan.viz import save_gif, save_grid, to_uint8

CHAIN_LENGTH = 9  # up to 180 degrees, the farthest view from the source
TURNTABLE_STEPS = N_AZIM  # a full 360 degree turn
GRID_SOURCES = 4
EVAL_BATCH = 50
METRICS = ("psnr", "ssim", "lpips", "same_toy_acc")


@dataclass(frozen=True)
class Group:
    """Objects evaluated together. Class ids are `class_offset + object index` in the classifier."""
    name: str
    store: ObjectStore
    class_offset: int


@dataclass(frozen=True)
class Source:
    obj: int
    elev: int
    azim: int
    light: int
    direction: int  # +1 or -1 azimuth step per turn


def eval_sources(n_objects: int, n: int, seed: int) -> list[Source]:
    """The same sources for every method: a function of (number of objects, n, seed)."""
    rng = np.random.default_rng([seed, 2024])
    return [Source(int(rng.integers(n_objects)), int(rng.integers(N_ELEV)), int(rng.integers(N_AZIM)),
                   int(rng.integers(N_LIGHT)), 1 if k % 2 == 0 else -1) for k in range(n)]


@torch.no_grad()
def turn(generator: Generator, x: torch.Tensor, direction: torch.Tensor, steps: int, eval_mode: str
         ) -> list[torch.Tensor]:
    """Outputs after 1..steps azimuth turns of `direction` (per image, +1 or -1)."""
    no_tilt = torch.zeros_like(direction)
    outputs, y = [], x
    for k in range(1, steps + 1):
        if eval_mode == "chain":
            y = generator(y, encode(direction, no_tilt))
        elif eval_mode == "direct":
            y = generator(x, encode(direction * k, no_tilt))
        else:
            raise ValueError(f"unknown eval mode {eval_mode!r}")
        outputs.append(y)
    return outputs


def _truth(store: ObjectStore, s: Source, k: int) -> torch.Tensor:
    return to_tensor(store.view(s.obj, s.elev, s.azim + s.direction * k, s.light))


@torch.no_grad()
def evaluate_group(generator: Generator, eval_mode: str, group: Group, classifier: ObjectClassifier,
                   lpips: Lpips, sources: list[Source], device: torch.device) -> dict:
    """Mean PSNR / SSIM / LPIPS / same-toy accuracy at each chain length 1..CHAIN_LENGTH."""
    sums = {m: np.zeros(CHAIN_LENGTH) for m in METRICS}
    source_correct = 0
    for start in range(0, len(sources), EVAL_BATCH):
        chunk = sources[start:start + EVAL_BATCH]
        x = torch.stack([_truth(group.store, s, 0) for s in chunk]).to(device)
        labels = torch.tensor([group.class_offset + s.obj for s in chunk], device=device)
        direction = torch.tensor([s.direction for s in chunk], device=device)
        source_correct += int((classifier(x).argmax(1) == labels).sum())
        for k, y in enumerate(turn(generator, x, direction, CHAIN_LENGTH, eval_mode), start=1):
            truth = torch.stack([_truth(group.store, s, k) for s in chunk]).to(device)
            sums["psnr"][k - 1] += float(psnr(y, truth).sum())
            sums["ssim"][k - 1] += float(ssim(y, truth).sum())
            sums["lpips"][k - 1] += float(lpips(y, truth).sum())
            sums["same_toy_acc"][k - 1] += float((classifier(y).argmax(1) == labels).sum())
    result = {m: (sums[m] / len(sources)).tolist() for m in METRICS}
    result["source_same_toy_acc"] = source_correct / len(sources)  # the classifier on the real inputs
    result["n_sources"] = len(sources)
    return result


@torch.no_grad()
def save_samples(generator: Generator, eval_mode: str, group: Group, sources: list[Source],
                 samples_dir: Path, device: torch.device) -> list[Path]:
    """Picture grids (true row above generated row per source) and a 360 degree turntable."""
    chunk = sources[:GRID_SOURCES]
    x = torch.stack([_truth(group.store, s, 0) for s in chunk]).to(device)
    direction = torch.tensor([s.direction for s in chunk], device=device)
    outputs = turn(generator, x, direction, CHAIN_LENGTH, eval_mode)
    rows = []
    for i, s in enumerate(chunk):
        rows.append([to_uint8(_truth(group.store, s, k)) for k in range(CHAIN_LENGTH + 1)])
        rows.append([to_uint8(x[i])] + [to_uint8(y[i]) for y in outputs])
    paths = [save_grid(rows, samples_dir / f"chain_{group.name}.png")]

    s = Source(chunk[0].obj, chunk[0].elev, chunk[0].azim, chunk[0].light, 1)
    turntable = turn(generator, x[:1], torch.ones(1, dtype=torch.long, device=device), TURNTABLE_STEPS, eval_mode)
    truth_row = [to_uint8(_truth(group.store, s, k)) for k in range(TURNTABLE_STEPS + 1)]
    fake_row = [to_uint8(x[0])] + [to_uint8(y[0]) for y in turntable]
    paths.append(save_grid([truth_row, fake_row], samples_dir / f"turntable_{group.name}.png"))
    frames = [np.concatenate([t, np.full((t.shape[0], 2), 255, np.uint8), f], axis=1)
              for t, f in zip(truth_row, fake_row)]
    paths.append(save_gif(frames, samples_dir / f"turntable_{group.name}.gif"))
    return paths

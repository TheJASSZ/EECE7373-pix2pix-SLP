"""Camera changes on the SmallNORB view grid.

A change is (azimuth steps, elevation steps). One azimuth step is a 20 degree turn of the
turntable (18 steps per circle); one elevation step is a 5 degree tilt (9 elevations, 30-70
degrees). Changes compose by adding steps. The generator sees them through `encode`, a
continuous vector in which 20 + 20 degrees and 40 degrees are the same point.
"""
from __future__ import annotations

import math

import torch

from viewgan.norb import N_AZIM, N_ELEV

AZIM_STEP_DEG = 360.0 / N_AZIM  # 20 degrees
ELEV_STEP_DEG = 5.0
COND_DIM = 3
# Elevation degrees are divided by this so tilts and turns have comparable magnitude.
ELEV_SCALE_DEG = 20.0

SINGLE_STEPS = [(da, de) for da in (-1, 0, 1) for de in (-1, 0, 1) if (da, de) != (0, 0)]


def encode(azim_steps: torch.Tensor, elev_steps: torch.Tensor) -> torch.Tensor:
    """[B] integer steps -> [B, 3] float condition: (sin turn, cos turn, tilt degrees / 20)."""
    theta = azim_steps.float() * math.radians(AZIM_STEP_DEG)
    tilt = elev_steps.float() * (ELEV_STEP_DEG / ELEV_SCALE_DEG)
    return torch.stack([torch.sin(theta), torch.cos(theta), tilt], dim=-1)


def valid_changes(elev: int, mode: str) -> list[tuple[int, int]]:
    """Changes allowed from a view at elevation index `elev`.

    mode "single": one step of turn and/or tilt (the training set of the chained methods).
    mode "all_turns": every azimuth offset (-8..9 steps, any turn angle) with a tilt of at most
    one step (the upper bound: trained directly on every turn the evaluation asks for).
    """
    if mode == "single":
        candidates = SINGLE_STEPS
    elif mode == "all_turns":
        candidates = [(da, de) for da in range(-8, 10) for de in (-1, 0, 1) if (da, de) != (0, 0)]
    else:
        raise ValueError(f"unknown change mode {mode!r}")
    return [(da, de) for da, de in candidates if 0 <= elev + de < N_ELEV]

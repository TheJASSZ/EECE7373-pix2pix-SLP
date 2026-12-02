"""Datasets over the per-object SmallNORB view arrays written by `prepare_data.py`.

Arrays are opened lazily with memory mapping, so a dataset pickles cheaply into Windows
spawn workers and every worker shares the operating system's page cache.
"""
from __future__ import annotations

from pathlib import Path
from typing import Sequence

import numpy as np
import torch
from torch.utils.data import Dataset

from viewgan.camera import N_AZIM, N_ELEV, valid_changes
from viewgan.norb import N_LIGHT, object_path


def to_tensor(image: np.ndarray) -> torch.Tensor:
    """uint8 [H, W] -> float [1, H, W] in [-1, 1]."""
    return torch.from_numpy(np.asarray(image, dtype=np.float32) / 127.5 - 1.0).unsqueeze(0)


class ObjectStore:
    """The views of a fixed list of (category, instance) objects, indexed by position in that list."""

    def __init__(self, objects_dir: Path, objects: Sequence[tuple[int, int]]):
        self.objects_dir = Path(objects_dir)
        self.objects = [(int(c), int(i)) for c, i in objects]
        self._arrays: list[np.ndarray] | None = None
        missing = [o for o in self.objects if not object_path(self.objects_dir, *o).exists()]
        if missing:
            raise FileNotFoundError(
                f"objects {missing} not found in {self.objects_dir}; run prepare_data.py with this profile")

    def __len__(self) -> int:
        return len(self.objects)

    def __getstate__(self):
        state = dict(self.__dict__)
        state["_arrays"] = None
        return state

    def _views(self, obj: int) -> np.ndarray:
        if self._arrays is None:
            self._arrays = [np.load(object_path(self.objects_dir, *o), mmap_mode="r") for o in self.objects]
        return self._arrays[obj]

    def view(self, obj: int, elev: int, azim: int, light: int) -> np.ndarray:
        """uint8 [H, W] image of object `obj` (index into `objects`); azimuth wraps around."""
        return np.asarray(self._views(obj)[elev, azim % N_AZIM, light])


class PairDataset(Dataset):
    """Item k is a random chain: a source view, `chain` camera changes, and the true view after
    each. "views" is [chain + 1, 1, H, W] (views[0] is the source), "changes" is [chain, 2].

    The sample is a pure function of (seed, k), so training resumed from a checkpoint sees
    exactly the data an uninterrupted run would. `mode` picks the changes (see
    `camera.valid_changes`). Each consecutive (views[j], changes[j], views[j + 1]) is a real
    pair of the training kind: the discriminator's reference for step j of a chain.
    """

    def __init__(self, store: ObjectStore, mode: str, seed: int, length: int, chain: int = 2):
        self.store, self.mode, self.seed, self.length, self.chain = store, mode, seed, length, chain

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, k: int) -> dict:
        rng = np.random.default_rng([self.seed, k])
        obj = int(rng.integers(len(self.store)))
        elev, azim, light = (int(rng.integers(n)) for n in (N_ELEV, N_AZIM, N_LIGHT))
        views, changes = [to_tensor(self.store.view(obj, elev, azim, light))], []
        for _ in range(self.chain):
            da, de = _choose(rng, valid_changes(elev, self.mode))
            elev, azim = elev + de, azim + da
            changes.append((da, de))
            views.append(to_tensor(self.store.view(obj, elev, azim, light)))
        return {"views": torch.stack(views), "changes": torch.tensor(changes, dtype=torch.long), "obj": obj}


def _choose(rng: np.random.Generator, options: list[tuple[int, int]]) -> tuple[int, int]:
    return options[int(rng.integers(len(options)))]


def is_holdout_view(elev: int, azim: int, light: int) -> bool:
    """One view in 20 of every object is kept out of the classifier's training."""
    return (elev * N_AZIM * N_LIGHT + azim * N_LIGHT + light) % 20 == 7


def holdout_views() -> list[tuple[int, int, int]]:
    return [(e, a, l) for e in range(N_ELEV) for a in range(N_AZIM) for l in range(N_LIGHT)
            if is_holdout_view(e, a, l)]


class ViewDataset(Dataset):
    """Item k is a random real view (not held out) and its object index, a pure function of (seed, k)."""

    def __init__(self, store: ObjectStore, seed: int, length: int):
        self.store, self.seed, self.length = store, seed, length

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, k: int):
        rng = np.random.default_rng([self.seed, k, 1])
        while True:
            obj = int(rng.integers(len(self.store)))
            elev, azim, light = (int(rng.integers(n)) for n in (N_ELEV, N_AZIM, N_LIGHT))
            if not is_holdout_view(elev, azim, light):
                return to_tensor(self.store.view(obj, elev, azim, light)), obj

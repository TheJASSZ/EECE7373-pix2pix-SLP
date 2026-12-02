"""Resumable training: a generic loop over index-deterministic datasets, and the GAN trainer.

Every trainer checkpoints to `<run_dir>/ckpt_last.pt` every `checkpoint_every` steps, at least
every CHECKPOINT_EVERY_SEC, and when its loop ends; a later call resumes from it and continues
the same data stream.
"""
from __future__ import annotations

import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from viewgan.camera import encode
from viewgan.data import ObjectStore, PairDataset
from viewgan.methods import Method
from viewgan.models import Discriminator, Generator
from viewgan.utils import RunLog, load_torch, save_torch, seed_everything

LR = 2e-4
BETAS = (0.5, 0.999)
CHECKPOINT_EVERY_SEC = 8 * 60  # at least every 10 minutes of training


def load_checkpoint(path: Path) -> dict:
    return load_torch(path)


class Trainer:
    """Step counter, wall-time totals and checkpoint (de)serialisation shared by all trainers.

    Subclasses provide `config()`, `train_step(batch)`, `modules()` and `optimizers()`.
    """

    def __init__(self):
        self.step = 0
        self.train_seconds = 0.0  # wall time in training loops, start-up included
        self.steady_steps = 0  # steps timed after each loop's first batch (no start-up)
        self.steady_seconds = 0.0

    def config(self) -> dict:
        raise NotImplementedError

    def modules(self) -> dict[str, torch.nn.Module | None]:
        raise NotImplementedError

    def optimizers(self) -> dict[str, torch.optim.Optimizer | None]:
        raise NotImplementedError

    def train_step(self, batch) -> dict[str, torch.Tensor]:
        raise NotImplementedError

    def state_dict(self) -> dict:
        state = {"config": self.config(), "step": self.step, "train_seconds": self.train_seconds,
                 "steady_steps": self.steady_steps, "steady_seconds": self.steady_seconds}
        for name, part in {**self.modules(), **self.optimizers()}.items():
            state[name] = part.state_dict() if part is not None else {}
        return state

    def load_state_dict(self, state: dict) -> None:
        if state["config"] != self.config():
            raise ValueError(f"checkpoint was written with a different config: {state['config']}")
        self.step, self.train_seconds = state["step"], state["train_seconds"]
        self.steady_steps, self.steady_seconds = state["steady_steps"], state["steady_seconds"]
        for name, part in {**self.modules(), **self.optimizers()}.items():
            if part is not None:
                part.load_state_dict(state[name])

    def stats(self) -> dict:
        rate = self.steady_steps / self.steady_seconds if self.steady_seconds > 0 else None
        return {"step": self.step, "train_seconds": self.train_seconds, "steady_steps_per_sec": rate}


def _hinge_d(real: torch.Tensor, fake: torch.Tensor) -> torch.Tensor:
    return F.relu(1 - real).mean() + F.relu(1 + fake).mean()


class GanTrainer(Trainer):
    """Generator (+ discriminator when the method is adversarial) and their optimizers."""

    def __init__(self, method: Method, device: torch.device):
        super().__init__()
        self.method, self.device = method, device
        # The generator computes in bf16 on GPUs that support it; D, losses and weights stay fp32.
        self.bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
        self.generator = Generator().to(device)
        self.opt_g = torch.optim.Adam(self.generator.parameters(), lr=LR, betas=BETAS)
        self.discriminator = Discriminator().to(device) if method.adv_weight > 0 else None
        self.opt_d = (torch.optim.Adam(self.discriminator.parameters(), lr=LR, betas=BETAS)
                      if self.discriminator is not None else None)

    def config(self) -> dict:
        return self.method.to_dict()

    def modules(self):
        return {"generator": self.generator, "discriminator": self.discriminator}

    def optimizers(self):
        return {"opt_g": self.opt_g, "opt_d": self.opt_d}

    def _generate(self, *pairs: tuple[torch.Tensor, torch.Tensor]) -> list[torch.Tensor]:
        """One generator call over several (input, change) batches stacked together; same maths
        as separate calls (no batch statistics in G), but fuller GPU kernels."""
        x = torch.cat([p[0] for p in pairs])
        c = torch.cat([p[1] for p in pairs])
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=self.bf16):
            y = self.generator(x, c)
        return list(y.float().chunk(len(pairs)))

    def train_step(self, batch: dict) -> dict[str, torch.Tensor]:
        m, D, opt_d = self.method, self.discriminator, self.opt_d
        views = batch["views"].to(self.device, non_blocking=True)  # [B, chain + 1, 1, H, W]
        changes = batch["changes"].to(self.device)  # [B, chain, 2]
        conds = [encode(changes[:, j, 0], changes[:, j, 1]) for j in range(changes.shape[1])]
        x, target = views[:, 0], views[:, 1]
        a, b = changes[:, 0], changes[:, 1]
        ca, cb = conds[0], conds[1]

        # Calls on x: the first step, and the direct two-step jump for the two-turns rule.
        first = [(x, ca)]
        if m.two_turns_weight > 0:
            first.append((x, encode(a[:, 0] + b[:, 0], a[:, 1] + b[:, 1])))
        y1, *direct = self._generate(*first)
        # Calls on y1: the chained second step, and the turn back for the round-trip rule.
        # D judges the chained step as the b-turn of the true intermediate view, so every pair D
        # sees has a real source and it cannot reject chained outputs from the source slot alone.
        chain = D is not None or m.two_turns_weight > 0
        second = ([(y1, cb)] if chain else []) + ([(y1, encode(-a[:, 0], -a[:, 1]))] if m.round_trip_weight > 0 else [])
        outs = self._generate(*second) if second else []
        y2 = outs[0] if chain else None
        back = outs[-1] if m.round_trip_weight > 0 else None
        # Steps 3.. of the chain, each on the previous output, for D to judge (method.train_chain).
        steps = [y1] + ([y2] if y2 is not None else [])
        if D is not None:
            for j in range(2, changes.shape[1]):
                steps += self._generate((steps[-1], conds[j]))
        # D's real pair for step j is (true view j, true view j + 1, change j); the fake one puts the
        # generated step in the middle slot.
        judged = [(views[:, j], steps[j], conds[j], views[:, j + 1]) for j in range(len(steps))]
        losses = {}

        if D is not None:
            assert opt_d is not None and y2 is not None  # both exist whenever D does
            D.requires_grad_(True)
            loss_d = torch.stack([_hinge_d(D(src, real, c), D(src, fake.detach(), c))
                                  for src, fake, c, real in judged]).mean()
            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            opt_d.step()
            D.requires_grad_(False)
            losses["d"] = loss_d.detach()

        losses["pixel"] = F.l1_loss(y1, target)
        loss_g = m.pixel_weight * losses["pixel"]
        if D is not None:
            losses["adv"] = -torch.stack([D(src, fake, c).mean() for src, fake, c, _ in judged]).mean()
            loss_g = loss_g + m.adv_weight * losses["adv"]
        if m.two_turns_weight > 0:
            assert y2 is not None
            losses["two_turns"] = F.l1_loss(y2, direct[0])
            loss_g = loss_g + m.two_turns_weight * losses["two_turns"]
        if m.round_trip_weight > 0:
            assert back is not None
            losses["round_trip"] = F.l1_loss(back, x)
            loss_g = loss_g + m.round_trip_weight * losses["round_trip"]
        self.opt_g.zero_grad(set_to_none=True)
        loss_g.backward()
        self.opt_g.step()
        return {k: v.detach() for k, v in losses.items()}


def run_training(
    trainer: Trainer,
    dataset: Dataset,
    run_dir: Path,
    *,
    steps: int,
    batch_size: int,
    workers: int,
    log_every: int,
    checkpoint_every: int,
    pin_memory: bool,
    stop_at: int | None = None,
) -> dict:
    """Resume `trainer` from `<run_dir>/ckpt_last.pt` if present and train to `steps` (or `stop_at`).

    Batch i is dataset items [i * batch_size, (i + 1) * batch_size), so a resumed run sees
    the same data as an uninterrupted one.
    """
    run_dir = Path(run_dir)
    log = RunLog(run_dir / "log.txt")
    ckpt_path = run_dir / "ckpt_last.pt"
    if ckpt_path.exists():
        trainer.load_state_dict(load_checkpoint(ckpt_path))
        log(f"resumed from {ckpt_path.name} at step {trainer.step}")
    target = steps if stop_at is None else min(stop_at, steps)
    if trainer.step >= target:
        return trainer.stats()

    loader = DataLoader(dataset, batch_size=batch_size,
                        sampler=range(trainer.step * batch_size, target * batch_size),
                        num_workers=workers, pin_memory=pin_memory)
    log(f"training steps {trainer.step} -> {target} of {steps}, batch {batch_size}, workers {workers}")
    clock = _Clock(trainer)
    window_start, window_steps = None, 0
    for batch in loader:
        losses = trainer.train_step(batch)
        trainer.step += 1
        clock.tick()
        now = time.time()
        if window_start is None:
            window_start = now  # the first step absorbs data-loader start-up
        else:
            window_steps += 1
        if trainer.step % log_every == 0 or trainer.step == target:
            rate = window_steps / (now - window_start) if window_steps else float("nan")
            parts = " ".join(f"{k}={v.item():.4f}" for k, v in losses.items())
            log(f"step {trainer.step}/{steps} {parts} {rate:.2f} steps/s")
            window_start, window_steps = now, 0
        if trainer.step % checkpoint_every == 0 or now - clock.last_flush >= CHECKPOINT_EVERY_SEC:
            clock.flush()
            save_torch(ckpt_path, trainer.state_dict())
            log(f"checkpoint at step {trainer.step}")
    clock.flush()
    if trainer.step % checkpoint_every != 0:
        save_torch(ckpt_path, trainer.state_dict())
        log(f"checkpoint at step {trainer.step}")
    return trainer.stats()


class _Clock:
    """Adds wall time to the trainer's totals. The first step of each loop is not counted as
    steady, since it includes data-loader worker start-up."""

    def __init__(self, trainer: Trainer):
        self.trainer = trainer
        self.last_flush = time.time()
        self.steady_since: tuple[float, int] | None = None

    def tick(self) -> None:
        if self.steady_since is None:
            self.steady_since = (time.time(), self.trainer.step)

    def flush(self) -> None:
        now, t = time.time(), self.trainer
        t.train_seconds += now - self.last_flush
        self.last_flush = now
        if self.steady_since is not None:
            since, step = self.steady_since
            t.steady_seconds += now - since
            t.steady_steps += t.step - step
            self.steady_since = (now, t.step)


def train_method(
    method: Method,
    store: ObjectStore,
    run_dir: Path,
    *,
    steps: int,
    batch_size: int,
    seed: int,
    device: torch.device,
    workers: int,
    log_every: int,
    checkpoint_every: int,
    stop_at: int | None = None,
) -> dict:
    """Train one compared method; returns {"step", "train_seconds", "steady_steps_per_sec"}."""
    seed_everything(seed)
    trainer = GanTrainer(method, device)
    dataset = PairDataset(store, mode=method.change_mode, seed=seed, length=steps * batch_size,
                          chain=method.train_chain)
    return run_training(trainer, dataset, run_dir, steps=steps, batch_size=batch_size, workers=workers,
                        log_every=log_every, checkpoint_every=checkpoint_every,
                        pin_memory=device.type == "cuda", stop_at=stop_at)


def time_train_step(method: Method, device: torch.device, batch_size: int, image_size: int = 96,
                    warmup: int = 5, timed: int = 20) -> float:
    """Seconds per training step of `method` at `batch_size`, on random data (no data loading)."""
    trainer = GanTrainer(method, device)
    chain = method.train_chain
    batch = {"views": torch.rand(batch_size, chain + 1, 1, image_size, image_size) * 2 - 1,
             "changes": torch.tensor([[1, 0], [0, 1]] * ((chain + 1) // 2))[:chain].expand(batch_size, -1, -1)}
    for _ in range(warmup):
        trainer.train_step(batch)
    torch.cuda.synchronize(device)
    start = time.time()
    for _ in range(timed):
        trainer.train_step(batch)
    torch.cuda.synchronize(device)
    seconds = (time.time() - start) / timed
    del trainer, batch
    torch.cuda.empty_cache()  # leave the next method a clean GPU
    return seconds


def load_generator(run_dir: Path, device: torch.device) -> Generator:
    generator = Generator().to(device)
    generator.load_state_dict(load_checkpoint(Path(run_dir) / "ckpt_last.pt")["generator"])
    return generator.eval()

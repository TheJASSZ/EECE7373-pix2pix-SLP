"""The object classifier: an evaluation instrument that says which toy an image shows.

It is trained on real views of every object in the profile (seen and unseen alike) and is
never shown generated images, so "still the same toy after the turn" can be measured for
both groups.
"""
from __future__ import annotations

from pathlib import Path

import torch
import torch.nn.functional as F

from viewgan.data import ObjectStore, ViewDataset, holdout_views, to_tensor
from viewgan.models import ObjectClassifier
from viewgan.trainer import Trainer, load_checkpoint, run_training
from viewgan.utils import RunLog, load_json, save_json, seed_everything

CLASSIFIER_LR = 1e-3


class ClassifierTrainer(Trainer):
    def __init__(self, n_classes: int, device: torch.device):
        super().__init__()
        self.n_classes, self.device = n_classes, device
        self.model = ObjectClassifier(n_classes).to(device)
        self.opt = torch.optim.Adam(self.model.parameters(), lr=CLASSIFIER_LR)

    def config(self) -> dict:
        return {"kind": "object_classifier", "n_classes": self.n_classes}

    def modules(self):
        return {"model": self.model}

    def optimizers(self):
        return {"opt": self.opt}

    def train_step(self, batch) -> dict[str, torch.Tensor]:
        x, y = batch[0].to(self.device, non_blocking=True), batch[1].to(self.device)
        logits = self.model(x)
        loss = F.cross_entropy(logits, y)
        self.opt.zero_grad(set_to_none=True)
        loss.backward()
        self.opt.step()
        return {"ce": loss.detach(), "acc": (logits.argmax(1) == y).float().mean().detach()}


def train_classifier(store: ObjectStore, run_dir: Path, *, steps: int, batch_size: int, seed: int,
                     device: torch.device, workers: int, log_every: int, checkpoint_every: int) -> dict:
    seed_everything(seed)
    trainer = ClassifierTrainer(len(store), device)
    dataset = ViewDataset(store, seed=seed, length=steps * batch_size)
    return run_training(trainer, dataset, run_dir, steps=steps, batch_size=batch_size, workers=workers,
                        log_every=log_every, checkpoint_every=checkpoint_every,
                        pin_memory=device.type == "cuda")


def ready_classifier(store: ObjectStore, run_dir: Path, *, steps: int, batch_size: int, seed: int,
                     device: torch.device, workers: int, log_every: int, checkpoint_every: int
                     ) -> tuple[ObjectClassifier, dict]:
    """Train (or resume, or reuse) the classifier and measure it once; returns (model, metrics).

    Writes `<run_dir>/metrics.json`: accuracy on held-out real views and training throughput.
    """
    run_dir = Path(run_dir)
    stats = train_classifier(store, run_dir, steps=steps, batch_size=batch_size, seed=seed, device=device,
                             workers=workers, log_every=log_every, checkpoint_every=checkpoint_every)
    model = load_classifier(run_dir, len(store), device)
    metrics_path = run_dir / "metrics.json"
    if metrics_path.exists():
        return model, load_json(metrics_path)
    metrics = {"holdout_acc": holdout_accuracy(model, store, device), "n_classes": len(store),
               "objects": store.objects, "train": {**stats, "batch_size": batch_size}}
    save_json(metrics_path, metrics)
    RunLog(run_dir / "log.txt")(f"accuracy {metrics['holdout_acc']:.3f} on held-out real views")
    return model, metrics


def load_classifier(run_dir: Path, n_classes: int, device: torch.device) -> ObjectClassifier:
    model = ObjectClassifier(n_classes).to(device)
    model.load_state_dict(load_checkpoint(Path(run_dir) / "ckpt_last.pt")["model"])
    return model.eval()


@torch.no_grad()
def holdout_accuracy(model: ObjectClassifier, store: ObjectStore, device: torch.device, batch: int = 256) -> float:
    """Top-1 accuracy on the real views held out of classifier training."""
    items = [(obj, view) for obj in range(len(store)) for view in holdout_views()]
    correct = 0
    for start in range(0, len(items), batch):
        chunk = items[start:start + batch]
        x = torch.stack([to_tensor(store.view(obj, *view)) for obj, view in chunk]).to(device)
        labels = torch.tensor([obj for obj, _ in chunk], device=device)
        correct += int((model(x).argmax(1) == labels).sum())
    return correct / len(items)

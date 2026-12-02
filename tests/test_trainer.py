"""Training resumes from its checkpoint exactly where an uninterrupted run would be."""
import numpy as np
import pytest
import torch

from viewgan.data import ObjectStore
from viewgan.methods import METHODS
from viewgan.trainer import load_checkpoint, train_method

OBJECTS = [(0, 4), (1, 6)]


@pytest.fixture
def store(tmp_path):
    rng = np.random.default_rng(0)
    for c, i in OBJECTS:
        np.save(tmp_path / f"c{c}_i{i}.npy", rng.integers(0, 256, (9, 18, 6, 32, 32), dtype=np.uint8))
    return ObjectStore(tmp_path, OBJECTS)


def _train(store, run_dir, method, **kw):
    kw.setdefault("checkpoint_every", 100)
    return train_method(METHODS[method], store, run_dir, steps=4, batch_size=2, seed=0,
                        device=torch.device("cpu"), workers=0, log_every=1, **kw)


@pytest.mark.parametrize("method", ["viewgan", "pixel_only", "upper_bound_all_angles", "cgan_no_two_turns"])
def test_interrupted_then_resumed_training_matches_uninterrupted(store, tmp_path, method):
    straight, resumed = tmp_path / "straight", tmp_path / "resumed"
    _train(store, straight, method)
    stats = _train(store, resumed, method, stop_at=2)
    assert stats["step"] == 2
    assert load_checkpoint(resumed / "ckpt_last.pt")["step"] == 2
    _train(store, resumed, method)

    a, b = load_checkpoint(straight / "ckpt_last.pt"), load_checkpoint(resumed / "ckpt_last.pt")
    assert a["step"] == b["step"] == 4
    for net in ("generator", "discriminator"):
        assert a[net].keys() == b[net].keys()
        for name in a[net]:
            assert torch.equal(a[net][name], b[net][name]), f"{net}.{name} differs after resume"


def test_finished_training_does_no_more_steps(store, tmp_path):
    _train(store, tmp_path / "run", "viewgan")
    before = load_checkpoint(tmp_path / "run" / "ckpt_last.pt")
    stats = _train(store, tmp_path / "run", "viewgan")
    after = load_checkpoint(tmp_path / "run" / "ckpt_last.pt")
    assert stats["step"] == 4
    for name in before["generator"]:
        assert torch.equal(before["generator"][name], after["generator"][name])
    assert (tmp_path / "run" / "log.txt").read_text().count("step") >= 4


def test_checkpoints_are_written_periodically_during_training(store, tmp_path):
    _train(store, tmp_path / "run", "pixel_only", checkpoint_every=2)
    log = (tmp_path / "run" / "log.txt").read_text()
    assert "checkpoint at step 2" in log
    assert "checkpoint at step 4" in log
    assert "checkpoint at step 3" not in log

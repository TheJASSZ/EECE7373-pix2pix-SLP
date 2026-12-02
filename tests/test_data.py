"""Training chains: view k is exactly the source object's view after the first k camera changes."""
import numpy as np
import pytest

from viewgan.data import ObjectStore, PairDataset

OBJECTS = [(0, 4), (2, 7)]


@pytest.fixture
def store(tmp_path):
    """Each 4x4 view stores (elevation, azimuth, lighting, object number) in its first row."""
    for n, (c, i) in enumerate(OBJECTS):
        views = np.zeros((9, 18, 6, 4, 4), dtype=np.uint8)
        for e in range(9):
            for a in range(18):
                for l in range(6):
                    views[e, a, l, 0] = [e, a, l, n]
        np.save(tmp_path / f"c{c}_i{i}.npy", views)
    return ObjectStore(tmp_path, OBJECTS)


def _labels(image):
    pixels = np.rint((image.numpy()[0, 0] + 1.0) * 127.5).astype(int)
    return tuple(pixels)  # (elev, azim, light, object)


@pytest.mark.parametrize("mode", ["single", "all_turns"])
@pytest.mark.parametrize("chain", [2, 4])
def test_each_view_is_the_view_after_the_changes_so_far(store, mode, chain):
    ds = PairDataset(store, mode=mode, seed=0, length=150, chain=chain)
    for k in range(150):
        item = ds[k]
        assert item["views"].shape[0] == chain + 1
        assert item["changes"].shape == (chain, 2)
        e, a, l, n = _labels(item["views"][0])
        assert item["obj"] == n
        for step in range(1, chain + 1):
            ve, va, vl, vn = _labels(item["views"][step])
            da, de = item["changes"][:step].sum(0).tolist()
            assert (vn, vl) == (n, l)
            assert ve == e + de
            assert va == (a + da) % 18
        assert all(tuple(c) != (0, 0) for c in item["changes"].tolist())


def test_single_mode_only_trains_on_single_steps(store):
    ds = PairDataset(store, mode="single", seed=0, length=300, chain=4)
    assert max(int(ds[k]["changes"].abs().max()) for k in range(300)) == 1


def test_all_turns_mode_reaches_far_turns_with_small_tilts(store):
    ds = PairDataset(store, mode="all_turns", seed=0, length=300, chain=2)
    changes = np.concatenate([ds[k]["changes"].numpy() for k in range(300)])
    assert np.abs(changes[:, 0]).max() >= 8
    assert np.abs(changes[:, 1]).max() == 1


def test_samples_are_a_function_of_seed_and_index(store):
    first = PairDataset(store, mode="single", seed=3, length=10)[7]
    again = PairDataset(store, mode="single", seed=3, length=10)[7]
    for key in ("views", "changes"):
        assert (first[key] == again[key]).all()
    others = [PairDataset(store, mode="single", seed=s, length=10)[7] for s in range(4, 9)]
    assert any((o["views"] != first["views"]).any() or (o["changes"] != first["changes"]).any() for o in others)

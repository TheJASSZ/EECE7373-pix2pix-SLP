"""SmallNORB binary parsing: records land at the right (elevation, azimuth, lighting) slot."""
import gzip
import io

import numpy as np

from viewgan.norb import extract_objects, read_int_matrix

BYTE_MAGIC = 0x1E3D4C55
INT_MAGIC = 0x1E3D4C54


def _norb_bytes(magic, array):
    """Independent writer following the published SmallNORB layout (header dims padded to 3)."""
    dims = list(array.shape) + [1] * max(0, 3 - array.ndim)
    header = np.array([magic, array.ndim] + dims, dtype="<i4").tobytes()
    return header + array.tobytes()


def _gz(raw):
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb") as g:
        g.write(raw)
    buf.seek(0)
    return buf


def _synthetic_split(objects, rng, size=4):
    """Every view of each (category, instance), in shuffled order, with random pixels."""
    rows = [(c, i, e, a, l) for (c, i) in objects for e in range(9) for a in range(18) for l in range(6)]
    order = rng.permutation(len(rows))
    rows = [rows[k] for k in order]
    images = rng.integers(0, 256, size=(len(rows), 2, size, size), dtype=np.uint8)
    cat = np.array([r[0] for r in rows], dtype="<i4")
    info = np.array([[r[1], r[2], 2 * r[3], r[4]] for r in rows], dtype="<i4")
    return rows, images, cat, info


def test_int_matrix_roundtrip():
    info = np.arange(12, dtype="<i4").reshape(3, 4)
    np.testing.assert_array_equal(read_int_matrix(_gz(_norb_bytes(INT_MAGIC, info))), info)
    cat = np.array([4, 0, 2], dtype="<i4")
    np.testing.assert_array_equal(read_int_matrix(_gz(_norb_bytes(INT_MAGIC, cat))), cat)


def test_extract_places_left_camera_views_by_elevation_azimuth_lighting(tmp_path):
    rng = np.random.default_rng(0)
    rows, images, cat, info = _synthetic_split([(0, 4), (3, 7)], rng)
    dat = _gz(_norb_bytes(BYTE_MAGIC, images))

    written = extract_objects(dat, info, cat, tmp_path)

    assert sorted(written) == [(0, 4), (3, 7)]
    arrays = {key: np.load(tmp_path / f"c{key[0]}_i{key[1]}.npy") for key in written}
    assert arrays[(0, 4)].shape == (9, 18, 6, 4, 4)
    for k, (c, i, e, a, l) in enumerate(rows):
        np.testing.assert_array_equal(arrays[(c, i)][e, a, l], images[k, 0])


def test_prefix_writes_only_complete_objects(tmp_path):
    rng = np.random.default_rng(1)
    # Sorted like the SmallNORB test file: one object fully first, then the next.
    rows_a, img_a, cat_a, info_a = _synthetic_split([(1, 0)], rng)
    rows_b, img_b, cat_b, info_b = _synthetic_split([(2, 0)], rng)
    images = np.concatenate([img_a, img_b])
    cat = np.concatenate([cat_a, cat_b])
    info = np.concatenate([info_a, info_b])
    dat = _gz(_norb_bytes(BYTE_MAGIC, images))

    written = extract_objects(dat, info, cat, tmp_path, max_records=972 + 100)

    assert written == [(1, 0)]
    assert not (tmp_path / "c2_i0.npy").exists()


def test_existing_object_files_are_kept(tmp_path):
    rng = np.random.default_rng(2)
    _, images, cat, info = _synthetic_split([(1, 0)], rng)
    marker = np.zeros((9, 18, 6, 4, 4), dtype=np.uint8)
    np.save(tmp_path / "c1_i0.npy", marker)

    written = extract_objects(_gz(_norb_bytes(BYTE_MAGIC, images)), info, cat, tmp_path)

    assert written == [(1, 0)]
    np.testing.assert_array_equal(np.load(tmp_path / "c1_i0.npy"), marker)

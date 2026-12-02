"""SmallNORB binary format: streaming parser and per-object extraction.

File layout (LeCun et al.): little-endian int32 magic, int32 ndim, then max(ndim, 3)
int32 dims, then the raw matrix. `-dat` files hold uint8 [N, 2 cameras, 96, 96];
`-info` holds int32 [N, 4] = (instance, elevation 0-8, azimuth 0,2,..,34, lighting 0-5);
`-cat` holds int32 [N] = category 0-4.

Each object (category, instance) is written as one array [9 elev, 18 azim, 6 light, H, W]
of the left camera, to `<out_dir>/c<cat>_i<inst>.npy`, only once all 972 views are seen.
"""
from __future__ import annotations

import gzip
from pathlib import Path
from typing import Protocol

import numpy as np

from viewgan.utils import write_atomic

BYTE_MAGIC = 0x1E3D4C55
INT_MAGIC = 0x1E3D4C54
N_ELEV, N_AZIM, N_LIGHT = 9, 18, 6
VIEWS_PER_OBJECT = N_ELEV * N_AZIM * N_LIGHT
LEFT_CAMERA = 0  # of the stereo pair; the only camera used


class ByteReader(Protocol):
    """Anything with read(): files, gzip streams, HTTP responses.

    GzipFile's type stub also asks for seek(), but GzipFile only seeks to rewind; reading
    forward, as here, never calls it, so a non-seekable HTTP response streams fine.
    """

    def read(self, size: int = -1, /) -> bytes: ...


def _read_exact(f: ByteReader, n: int) -> bytes:
    chunks, got = [], 0
    while got < n:
        chunk = f.read(n - got)
        if not chunk:
            raise EOFError(f"stream ended after {got} of {n} bytes")
        chunks.append(chunk)
        got += len(chunk)
    return b"".join(chunks)


def _read_header(f: ByteReader) -> tuple[int, list[int]]:
    magic, ndim = np.frombuffer(_read_exact(f, 8), dtype="<i4")
    dims = np.frombuffer(_read_exact(f, 4 * max(int(ndim), 3)), dtype="<i4")
    return int(magic) & 0xFFFFFFFF, [int(d) for d in dims[: int(ndim)]]


def read_int_matrix(gz_stream: ByteReader) -> np.ndarray:
    """Parse a gzip-compressed SmallNORB int32 matrix (`-info` or `-cat` file)."""
    f = gzip.GzipFile(fileobj=gz_stream, mode="rb")  # type: ignore[call-overload]  # forward-only, see ByteReader
    magic, dims = _read_header(f)
    if magic != INT_MAGIC:
        raise ValueError(f"not a SmallNORB int matrix (magic {magic:#x})")
    count = int(np.prod(dims))
    return np.frombuffer(_read_exact(f, 4 * count), dtype="<i4").reshape(dims).copy()


def object_path(out_dir: Path, category: int, instance: int) -> Path:
    return Path(out_dir) / f"c{category}_i{instance}.npy"


def _npy_writer(array: np.ndarray):
    def write(path: Path) -> None:
        with open(path, "wb") as f:  # closed before write_atomic renames it
            np.save(f, array)
    return write


def extract_objects(
    dat_gz_stream: ByteReader,
    info: np.ndarray,
    cat: np.ndarray,
    out_dir: Path,
    max_records: int | None = None,
    camera: int = LEFT_CAMERA,
) -> list[tuple[int, int]]:
    """Stream records from a gzip-compressed `-dat` file and write every object whose views are all present.

    Reads at most `max_records` records (a prefix of the file). Objects that already have a
    file in `out_dir` are not rebuilt. Returns the sorted (category, instance) keys that are
    complete on disk among the objects met in the records read.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dat_stream = gzip.GzipFile(fileobj=dat_gz_stream, mode="rb")  # type: ignore[call-overload]  # see ByteReader
    magic, dims = _read_header(dat_stream)
    if magic != BYTE_MAGIC or len(dims) != 4:
        raise ValueError(f"not a SmallNORB image file (magic {magic:#x}, dims {dims})")
    n_records, n_cams, height, width = dims
    n_read = n_records if max_records is None else min(n_records, max_records)
    record_bytes = n_cams * height * width

    buffers: dict[tuple[int, int], np.ndarray] = {}
    counts: dict[tuple[int, int], int] = {}
    complete: set[tuple[int, int]] = set()
    for k in range(n_read):
        raw = _read_exact(dat_stream, record_bytes)
        key = (int(cat[k]), int(info[k, 0]))
        if key in complete:
            continue
        if key not in buffers:
            if object_path(out_dir, *key).exists():
                complete.add(key)
                continue
            buffers[key] = np.zeros((N_ELEV, N_AZIM, N_LIGHT, height, width), dtype=np.uint8)
            counts[key] = 0
        elev, azim, light = int(info[k, 1]), int(info[k, 2]) // 2, int(info[k, 3])
        image = np.frombuffer(raw, dtype=np.uint8).reshape(n_cams, height, width)[camera]
        buffers[key][elev, azim, light] = image
        counts[key] += 1
        if counts[key] == VIEWS_PER_OBJECT:
            write_atomic(object_path(out_dir, *key), _npy_writer(buffers.pop(key)))
            complete.add(key)
    return sorted(complete)


def objects_dir(data_dir: Path) -> Path:
    """Where `prepare_data.py` writes the per-object arrays under --data-dir."""
    return Path(data_dir) / "smallnorb" / "objects"

"""Download SmallNORB and write the objects a profile needs. Finished objects are skipped."""
from __future__ import annotations

import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

from viewgan.norb import extract_objects, object_path, objects_dir, read_int_matrix
from viewgan.profiles import TESTING_FILE_INSTANCES, TRAINING_FILE_INSTANCES, Profile
from viewgan.utils import write_atomic

BASE_URL = "https://cs.nyu.edu/~ylclab/data/norb-v1.0-small/"
FILE_STEMS = {
    "training": "smallnorb-5x46789x9x18x6x2x96x96-training",
    "testing": "smallnorb-5x01235x9x18x6x2x96x96-testing",
}
FILE_INSTANCES = {"training": TRAINING_FILE_INSTANCES, "testing": TESTING_FILE_INSTANCES}
ATTEMPTS = 3
TIMEOUT_SEC = 60


class _ProgressReader:
    """File-like wrapper around an HTTP response that logs download progress."""

    def __init__(self, raw, total: int | None, label: str, log: Callable[[str], None]):
        self.raw, self.total, self.label, self.log = raw, total, label, log
        self.done, self.next_report, self.start = 0, 16 << 20, time.time()

    def read(self, n: int = -1) -> bytes:
        chunk = self.raw.read(n)
        self.done += len(chunk)
        if self.done >= self.next_report:
            mb, rate = self.done / 2**20, self.done / 2**20 / max(time.time() - self.start, 1e-6)
            of = f" of {self.total / 2**20:.0f}" if self.total else ""
            self.log(f"  {self.label}: {mb:.0f}{of} MB downloaded ({rate:.1f} MB/s)")
            self.next_report += 16 << 20
        return chunk


def _fetch_small(raw_dir: Path, name: str, log: Callable[[str], None]) -> Path:
    path = raw_dir / name
    if not path.exists():
        log(f"downloading {name}")
        with urllib.request.urlopen(BASE_URL + name, timeout=TIMEOUT_SEC) as resp:
            content = resp.read()
        write_atomic(path, lambda tmp: tmp.write_bytes(content))
    return path


def prepare(profile: Profile, data_dir: Path, log: Callable[[str], None] = print) -> list[tuple[int, int]]:
    """Make sure every object of `profile` is in `objects_dir(data_dir)`. Returns them."""
    out_dir = objects_dir(data_dir)
    raw_dir = Path(data_dir) / "smallnorb" / "raw"
    wanted = sorted(set(profile.seen_objects) | set(profile.unseen_objects))
    for split, max_records in profile.records.items():
        if max_records == 0:
            continue
        missing = [o for o in wanted if o[1] in FILE_INSTANCES[split] and not object_path(out_dir, *o).exists()]
        if not missing:
            log(f"{split}: all needed objects already prepared")
            continue
        stem = FILE_STEMS[split]
        with open(_fetch_small(raw_dir, f"{stem}-info.mat.gz", log), "rb") as f:
            info = read_int_matrix(f)
        with open(_fetch_small(raw_dir, f"{stem}-cat.mat.gz", log), "rb") as f:
            cat = read_int_matrix(f)
        name = f"{stem}-dat.mat.gz"
        part = "all records" if max_records is None else f"first {max_records} records"
        log(f"{split}: streaming {name} ({part}); {len(missing)} objects to write")
        for attempt in range(1, ATTEMPTS + 1):
            try:
                with urllib.request.urlopen(BASE_URL + name, timeout=TIMEOUT_SEC) as resp:
                    total = resp.headers.get("Content-Length")
                    reader = _ProgressReader(resp, int(total) if total else None, name, log)
                    extract_objects(reader, info, cat, out_dir, max_records=max_records)
                break
            except (urllib.error.URLError, OSError, EOFError) as err:
                if attempt == ATTEMPTS:
                    raise
                log(f"  download failed ({err}); retrying ({attempt}/{ATTEMPTS - 1})")
                time.sleep(5 * attempt)
    still_missing = [o for o in wanted if not object_path(out_dir, *o).exists()]
    if still_missing:
        raise RuntimeError(f"objects {still_missing} were not found in the downloaded records")
    return wanted

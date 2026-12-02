"""Download and preprocess SmallNORB (and the LPIPS backbone) for a profile.

    python prepare_data.py --profile {smoke,full} --data-dir DIR

Safe to run again: objects already written and weights already cached are skipped.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import torch

from viewgan.data import ObjectStore
from viewgan.metrics import Lpips, lpips_hub_dir
from viewgan.norb import objects_dir
from viewgan.prepare import prepare
from viewgan.profiles import PROFILES
from viewgan.utils import RunLog
from viewgan.viz import save_grid


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", choices=sorted(PROFILES), required=True)
    parser.add_argument("--data-dir", type=Path, required=True)
    args = parser.parse_args()
    profile = PROFILES[args.profile]
    data_dir = args.data_dir
    log = RunLog(data_dir / "prepare_log.txt", prefix=f"[prepare {profile.name}] ")

    objects = prepare(profile, data_dir, log)
    log(f"{len(objects)} objects ready in {objects_dir(data_dir)}")

    log(f"caching LPIPS (AlexNet) weights in {lpips_hub_dir(data_dir)}")
    Lpips(torch.device("cpu"), lpips_hub_dir(data_dir))

    # Sanity check: one object across all 18 azimuths, at elevations 0, 4 and 8.
    store = ObjectStore(objects_dir(data_dir), [profile.seen_objects[0]])
    rows = [[store.view(0, elev, azim, 0) for azim in range(18)] for elev in (0, 4, 8)]
    path = save_grid(rows, data_dir / "smallnorb" / "first_check_azimuths.png")
    log(f"first check (object {profile.seen_objects[0]}, elevations 0/4/8 x 18 azimuths): {path}")


if __name__ == "__main__":
    main()

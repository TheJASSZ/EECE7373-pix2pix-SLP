"""The two run profiles. They differ only in these values; all code paths are shared.

SmallNORB ships two files. The training file holds instances 4, 6, 7, 8, 9 of each of the
5 categories in shuffled record order; the testing file holds instances 0, 1, 2, 3, 5 sorted
by instance, so its first 2 x 4860 records are 10 complete objects (instances 0 and 1).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

CATEGORIES = range(5)
TRAINING_FILE_INSTANCES = (4, 6, 7, 8, 9)
TESTING_FILE_INSTANCES = (0, 1, 2, 3, 5)
RECORDS_PER_TESTING_INSTANCE = 4860  # 5 categories x 9 elevations x 18 azimuths x 6 lightings


@dataclass(frozen=True)
class Profile:
    name: str
    # Dataset slice. Records to stream from each SmallNORB file: None = all, 0 = skip the file.
    records: dict
    seen_objects: tuple[tuple[int, int], ...]  # (category, instance) trained on
    unseen_objects: tuple[tuple[int, int], ...]  # (category, instance) never trained on by the generators
    # Training.
    train_steps: int
    batch_size: int
    classifier_steps: int
    classifier_batch_size: int
    log_every: int
    checkpoint_every: int  # steps; a checkpoint is also written at least every 8 minutes
    # Evaluation: source images per group (seen objects, unseen objects).
    eval_sources: int
    # One line printed at the top of summary.md.
    report_note: str

    def to_dict(self) -> dict:
        return asdict(self)


def _objects(instances) -> tuple[tuple[int, int], ...]:
    return tuple((c, i) for i in instances for c in CATEGORIES)


PROFILES: dict[str, Profile] = {
    "smoke": Profile(
        name="smoke",
        records={"training": 0, "testing": 2 * RECORDS_PER_TESTING_INSTANCE},
        seen_objects=_objects([0]),
        unseen_objects=_objects([1]),
        train_steps=160,
        batch_size=8,
        classifier_steps=100,
        classifier_batch_size=32,
        log_every=20,
        checkpoint_every=50,
        eval_sources=8,
        report_note="Smoke profile: a check that every code path runs. These numbers are not meaningful.",
    ),
    "full": Profile(
        name="full",
        records={"training": None, "testing": None},
        seen_objects=_objects(TRAINING_FILE_INSTANCES),
        unseen_objects=_objects(TESTING_FILE_INSTANCES),
        train_steps=12000,
        batch_size=64,
        classifier_steps=4000,
        classifier_batch_size=128,
        log_every=250,
        checkpoint_every=1000,
        eval_sources=500,
        report_note="Full profile, one seed.",
    ),
}

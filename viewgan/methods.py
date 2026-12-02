"""The four compared methods. They share every line of code and differ only in these fields."""
from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class Method:
    name: str
    description: str
    change_mode: str  # camera changes seen in training: "single" steps or "all_turns" (camera.valid_changes)
    eval_mode: str  # "chain": reach k steps by k single-step calls; "direct": one call with the total change
    pixel_weight: float  # L1 to the true view of the first step
    adv_weight: float  # hinge cGAN loss on every step of the training chain
    two_turns_weight: float  # G(G(x, a), b) == G(x, a + b)
    round_trip_weight: float  # G(G(x, a), -a) == x
    train_chain: int = 2  # steps unrolled per training chain; D judges every step after the first too
    steps_factor: int = 1  # training steps = profile train_steps x this

    def train_steps(self, profile_steps: int) -> int:
        return profile_steps * self.steps_factor

    def to_dict(self) -> dict:
        return asdict(self)


METHODS: dict[str, Method] = {
    m.name: m
    for m in [
        Method("viewgan", "cGAN + two-turns rule + round-trip rule, single steps, chained (the method)",
               change_mode="single", eval_mode="chain",
               pixel_weight=10.0, adv_weight=1.0, two_turns_weight=10.0, round_trip_weight=10.0,
               train_chain=4),
        Method("pixel_only", "L1 pixel loss only, single steps, chained",
               change_mode="single", eval_mode="chain",
               pixel_weight=10.0, adv_weight=0.0, two_turns_weight=0.0, round_trip_weight=0.0),
        Method("cgan_no_two_turns", "cGAN + round-trip rule without the two-turns rule, single steps, chained",
               change_mode="single", eval_mode="chain",
               pixel_weight=10.0, adv_weight=1.0, two_turns_weight=0.0, round_trip_weight=10.0,
               train_chain=4),
        Method("upper_bound_all_angles",
               "the method's losses trained directly on every turn angle (tilt <= 1 step), 2x steps, one direct jump",
               change_mode="all_turns", eval_mode="direct",
               pixel_weight=10.0, adv_weight=1.0, two_turns_weight=10.0, round_trip_weight=10.0,
               steps_factor=2),
    ]
}

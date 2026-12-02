"""Camera changes: a continuous, composable condition (20 degree turns, 5 degree tilts)."""
import math

import torch

from viewgan.camera import encode, valid_changes


def _expected(azim_deg, elev_deg):
    r = math.radians(azim_deg)
    return torch.tensor([math.sin(r), math.cos(r), elev_deg / 20.0])


def test_two_20_degree_turns_encode_as_one_40_degree_turn():
    two_turns = encode(torch.tensor([1]) + torch.tensor([1]), torch.tensor([0]))
    torch.testing.assert_close(two_turns[0], _expected(40, 0))


def test_turn_and_tilt_are_both_encoded():
    torch.testing.assert_close(encode(torch.tensor([-1]), torch.tensor([2]))[0], _expected(-20, 10))


def test_turning_there_and_back_is_no_change():
    torch.testing.assert_close(encode(torch.tensor([3 - 3]), torch.tensor([1 - 1]))[0], _expected(0, 0))


def test_half_turn_left_equals_half_turn_right_and_full_circle_is_no_change():
    torch.testing.assert_close(encode(torch.tensor([9]), torch.tensor([0])),
                               encode(torch.tensor([-9]), torch.tensor([0])))
    torch.testing.assert_close(encode(torch.tensor([18]), torch.tensor([0]))[0], _expected(0, 0))


def test_single_steps_stay_inside_the_elevation_range():
    at_bottom = valid_changes(elev=0, mode="single")
    assert sorted(at_bottom) == [(-1, 0), (-1, 1), (0, 1), (1, 0), (1, 1)]
    assert len(valid_changes(elev=4, mode="single")) == 8
    assert all(-1 <= de <= 0 for _, de in valid_changes(elev=8, mode="single"))


def test_all_turns_cover_every_azimuth_with_at_most_one_tilt_step():
    changes = valid_changes(elev=0, mode="all_turns")
    assert len(changes) == 18 * 2 - 1  # tilt 0 or +1 at the lowest elevation
    assert (0, 0) not in changes
    assert {da for da, _ in changes} == set(range(-8, 10))
    assert len(valid_changes(elev=4, mode="all_turns")) == 18 * 3 - 1

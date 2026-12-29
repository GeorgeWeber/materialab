"""
The boundary between two grains of SolidificationModel, with the grid turned.

Two grains grow side by side up a constant temperature gradient. Turning the gradient
and both crystals together by the same angle changes nothing but the direction of the
grid, so the boundary between the grains must keep its angle to the gradient. A model
that fails this lets the grid, and not the crystals, decide which grain wins.

A grain is named by its tilt: the angle in degrees by which its <100> direction leans
from the gradient toward +x. The boundary angle is measured from the gradient and is
positive where the left grain widens. A boundary that follows the <100> direction of
a grain has the angle of that grain's tilt, and one below the tilt of the left grain
cuts into that grain.
"""

import warnings

import numpy as np
import pytest
from materialite.models.solidification_model import grow_grains

# The tip speed law of the convolution models: v = A * undercooling ** B
A, B = 1.09e-10, 5.23
SPACING = 2.5e-6
PULL_SPEED = 0.05
# A grain tilted by 20 degrees trails an aligned one by 5.4 micrometres at the first
# gradient, twice the spacing, and by 0.27 micrometres at the second, a tenth of it
RESOLVED, UNRESOLVED = 1.0e5, 2.0e6
LEANS = (0, 20)


def tip_speed(undercooling):
    return A * np.asarray(undercooling) ** B


def rotation_about_y(degrees):
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])


def get_boundary_angle(left, right, lean, gradient, width=160.0e-6, height=275.0e-6):
    """
    Angle in degrees between the boundary of two grains and the temperature gradient.

    The gradient leans from z toward +x by ``lean`` degrees, and so do both crystals.
    The grains grow from material below a plane across the gradient.
    """
    dimensions = [int(round(width / SPACING)), 4, int(round(height / SPACING))]
    num_x, _, num_z = dimensions
    num_points = int(np.prod(dimensions))
    ids = np.column_stack(np.unravel_index(np.arange(num_points), dimensions))
    positions = ids * SPACING
    direction = np.array([np.sin(np.deg2rad(lean)), 0.0, np.cos(np.deg2rad(lean))])
    # The plane starts two points up at the side that the gradient leans toward
    corner = np.array([num_x * SPACING if lean > 0 else 0.0, 0.0, 2 * SPACING])
    distance = (positions - corner) @ direction
    is_left = positions[:, 0] < 0.5 * num_x * SPACING
    rotations = np.where(
        is_left[:, np.newaxis, np.newaxis],
        rotation_about_y(left + lean),
        rotation_about_y(right + lean),
    )
    with warnings.catch_warnings():
        # The coarse grid is the point of half of these tests
        warnings.simplefilter("ignore")
        crystal, _, _ = grow_grains(
            dimensions,
            [SPACING] * 3,
            melted=distance > 0,
            liquidus_time=np.maximum(distance, 0.0) / PULL_SPEED,
            cooling_rate=np.full(num_points, gradient * PULL_SPEED),
            rotations=rotations,
            tip_speed=tip_speed,
        )
    assert np.all(crystal >= 0)
    width_of_left = is_left[crystal].reshape(dimensions).mean(axis=(0, 1)) * num_x
    layer = np.arange(num_z)
    # Above the plane everywhere, below the top, and with both grains present
    steady = (layer > 10 + num_x * np.tan(np.deg2rad(lean))) & (layer < num_z - 5)
    steady &= (width_of_left > 2) & (width_of_left < num_x - 3)
    assert steady.sum() >= 12
    slope = np.polyfit(layer[steady], width_of_left[steady], 1)[0]
    return np.rad2deg(np.arctan(slope)) - lean


@pytest.mark.parametrize("gradient", [RESOLVED, UNRESOLVED])
@pytest.mark.parametrize("tilt", [0, 20])
def test_boundary_between_like_grains_follows_the_crystal_at_any_grid_angle(
    tilt, gradient
):
    for lean in (10, 20):
        angle = get_boundary_angle(tilt, tilt, lean, gradient)
        assert abs(angle - tilt) < 1.0


@pytest.mark.parametrize(
    "pair",
    [(0, 20), (0, -20), (0, 30), (0, -30), (10, -30), (-10, 30), (0, 45), (-15, 45)],
)
def test_boundary_angle_does_not_depend_on_the_grid_angle_on_a_fine_grid(pair):
    angles = [get_boundary_angle(*pair, lean, RESOLVED) for lean in LEANS]
    # The better aligned grain, on the left, is not cut into
    assert min(angles) > pair[0] - 1.0
    assert abs(angles[1] - angles[0]) < 4.0


@pytest.mark.parametrize(
    "pair", [(0, 20), (0, 30), (10, 30), (15, 30), (-10, 30), (-15, 30)]
)
def test_better_aligned_grain_is_not_cut_into_on_a_coarse_grid(pair):
    # The right grain leans away from the left one, or less toward it than the left
    # grain leans away
    for lean in LEANS:
        assert get_boundary_angle(*pair, lean, UNRESOLVED) > pair[0] - 1.0


@pytest.mark.parametrize("pair", [(0, -20), (10, -30)])
def test_grain_that_leans_toward_a_better_aligned_one_does_not_cut_into_it(pair):
    for lean in (10, 0, 20):
        assert get_boundary_angle(*pair, lean, UNRESOLVED) > pair[0] - 1.0


@pytest.mark.xfail(
    strict=True,
    reason="On a grid too coarse for the grains to compete and turned by 20 degrees, "
    "a grain that leans by 30 degrees toward a better aligned one cuts into it by "
    "1.0 degree (0/-30) and 1.1 degrees (15/-30).",
)
@pytest.mark.parametrize("pair", [(0, -30), (15, -30)])
def test_grain_that_leans_far_toward_a_better_aligned_one_does_not_cut_into_it(pair):
    assert get_boundary_angle(*pair, 20, UNRESOLVED) > pair[0] - 1.0


@pytest.mark.xfail(
    strict=True,
    reason="On a grid too coarse for the grains to compete, the boundary of a grain "
    "that leans away from a better aligned one depends on the grid angle: 0/30 "
    "degrees gives 15.6 and 11.4 degrees at grid angles of 0 and 20, -10/30 gives "
    "12.4 and 6.7, and 15/30 gives 22.0 and 14.8.",
)
@pytest.mark.parametrize("pair", [(0, 30), (-10, 30), (15, 30)])
def test_boundary_angle_does_not_depend_on_the_grid_angle_on_a_coarse_grid(pair):
    angles = [get_boundary_angle(*pair, lean, UNRESOLVED) for lean in LEANS]
    assert abs(angles[1] - angles[0]) < 4.0


@pytest.mark.xfail(
    strict=True,
    reason="A cubic crystal tilted by 45 degrees is the same crystal as one tilted by "
    "-45 degrees, but next to an aligned grain on a coarse grid the two give "
    "boundaries at 0.0 and 14.9 degrees (19.0 and 20.9 degrees on a fine grid).",
)
def test_two_rotations_of_the_same_crystal_give_the_same_boundary():
    angles = [get_boundary_angle(0, tilt, 0, UNRESOLVED) for tilt in (45, -45)]
    assert abs(angles[1] - angles[0]) < 1.0

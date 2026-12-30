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
from functools import lru_cache

import numpy as np
import pytest
from materialite.models.solidification_model import grow_grains
from test_solidification_model import PULL_SPEED, SPACING, rotation, tip_speed

# A grain tilted by 20 degrees trails an aligned one by 5.4 micrometres at the first
# gradient, twice the spacing, and by 0.27 micrometres at the second, a tenth of it
RESOLVED, UNRESOLVED = 1.0e5, 2.0e6
LEANS = (0, 20)


@lru_cache(maxsize=None)
def get_boundary_angle(
    left, right, lean, gradient, width=320.0e-6, height=275.0e-6, thickness=1
):
    """
    Angle in degrees between the boundary of two grains and the temperature gradient.

    The gradient leans from z toward +x by ``lean`` degrees, and so do both crystals.
    The grains grow from material below a plane across the gradient. The block is one
    point thick, which gives the same angles as a thicker one, and wide enough that its
    sides don't change them: at half the width, 0/-30 degrees on the coarse grid reads
    -1.0 degree, not -0.2. Runs are kept, since tests share them.
    """
    dimensions = [int(round(width / SPACING)), thickness, int(round(height / SPACING))]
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
        rotation("y", left + lean),
        rotation("y", right + lean),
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
    # The largest difference is 1.1 degrees, for 0/-30
    assert abs(angles[1] - angles[0]) < 2.0


@pytest.mark.parametrize(
    "pair",
    [
        # The right grain leans away from the left one
        (0, 20),
        (0, 30),
        (10, 30),
        (15, 30),
        (-10, 30),
        (-15, 30),
        # The right grain leans toward the left one
        (0, -20),
        (0, -30),
        (10, -30),
        (15, -30),
    ],
)
def test_better_aligned_grain_is_not_cut_into_on_a_coarse_grid(pair):
    for lean in LEANS:
        assert get_boundary_angle(*pair, lean, UNRESOLVED) > pair[0] - 1.0


def get_mean_change_with_grid_angle(pair):
    """
    Mean difference in degrees between the boundary angles at the two grid angles,
    over nine sizes of the block. One block alone says little: with 0/20 degrees
    the difference runs from 0.0 to 2.9 degrees over the nine.
    """
    changes = []
    for width in (300.0e-6, 320.0e-6, 340.0e-6):
        for height in (265.0e-6, 275.0e-6, 285.0e-6):
            angles = [
                get_boundary_angle(*pair, lean, UNRESOLVED, width=width, height=height)
                for lean in LEANS
            ]
            changes.append(abs(angles[1] - angles[0]))
    return np.mean(changes)


@pytest.mark.xfail(
    strict=True,
    reason="On a grid too coarse for the grains to compete, the boundary of a grain "
    "that leans away from a better aligned one depends on the grid angle. At 2e6 K/m, "
    "between grid angles of 0 and 20 degrees and as a mean over nine sizes of the "
    "block, 15/30 degrees differs by 6.6 degrees and -15/30 by 4.4. It gets worse as "
    "the grid gets coarser for the grains: at 5e6 K/m, 0/20 gives 19.3 and 13.4 "
    "degrees, 0/30 gives 19.4 and 12.9, and -15/40 gives 13.0 and 4.0.",
)
@pytest.mark.parametrize("pair", [(15, 30), (-15, 30)])
def test_boundary_angle_does_not_depend_on_the_grid_angle_on_a_coarse_grid(pair):
    # The same limit as on the fine grid
    assert get_mean_change_with_grid_angle(pair) < 2.0


@pytest.mark.parametrize("pair", [(0, 20), (0, 30)])
def test_boundary_of_an_aligned_grain_depends_little_on_the_grid_angle(pair):
    # Not within the 2 degrees of the fine grid in every block: the means are 1.8
    # and 2.4 degrees, and single blocks reach 2.9 and 4.2
    assert get_mean_change_with_grid_angle(pair) < 3.0


@pytest.mark.parametrize("gradient", [RESOLVED, UNRESOLVED])
def test_two_rotations_of_the_same_crystal_give_the_same_boundary(gradient):
    # A cubic crystal tilted by 45 degrees is the one tilted by -45 degrees
    angles = [get_boundary_angle(0, tilt, 0, gradient) for tilt in (45, -45)]
    assert abs(angles[1] - angles[0]) < 0.1

"""SolidificationModel against growth shapes and speeds with known answers."""

import dataclasses
import warnings
from itertools import count
from pathlib import Path
from time import monotonic

import numpy as np
import pytest
from materialite import Material
from materialite.alloy import ALLOYS, growth_law
from materialite.model_laws import TURN, check_model
from materialite.models import solidification_model
from materialite.models.solidification_model import (
    _DE_BRUIJN,
    _OFFSETS,
    _OPPOSITE,
    _PLACE_OF_BIT,
    SolidificationModel,
    _choose,
    _find_edge_of_melt,
    _get_liquidus_slope,
    _get_new_envelopes,
    _get_origin,
    _get_undercooling,
    _Grid,
    _mix,
    grow_grains,
)
from materialite.tensor import Orientation, Scalar
from numba import get_num_threads, set_num_threads
from numpy.testing import assert_allclose, assert_array_equal

# The tip speed law of the convolution models: v = A * undercooling ** B
A, B = 1.09e-10, 5.23
SPACING = 2.5e-6
GRADIENT = 1.0e5
PULL_SPEED = 0.05


@pytest.fixture(autouse=True)
def fail_if_a_run_does_not_end(monkeypatch):
    """An envelope that is never looked at again would let the time stand still."""
    share_out, num_calls = solidification_model._share_out, count(1)

    def count_calls(*args):
        if next(num_calls) > 150_000:
            pytest.fail("the model did not stop")
        return share_out(*args)

    monkeypatch.setattr(solidification_model, "_share_out", count_calls)


def tip_speed(undercooling):
    return A * np.asarray(undercooling) ** B


def undercooling_for(speed):
    return (speed / A) ** (1 / B)


def rotation(axis, degrees):
    angle = np.deg2rad(degrees)
    c, s = np.cos(angle), np.sin(angle)
    return {
        "x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]),
        "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]),
        "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]]),
    }[axis]


def grow_upright(dimensions, melted, liquidus_time, cooling_rate, **options):
    """``grow_grains`` with every crystal along the grid and one cooling rate."""
    num_points = int(np.prod(dimensions))
    return grow_grains(
        dimensions,
        [SPACING] * 3,
        melted=melted,
        liquidus_time=liquidus_time,
        cooling_rate=np.full(num_points, cooling_rate),
        rotations=np.tile(np.eye(3), (num_points, 1, 1)),
        **{"tip_speed": tip_speed, **options},
    )


def get_ids(dimensions):
    """The place of each point along x, y and z, counted in points."""
    return np.column_stack(np.unravel_index(np.arange(np.prod(dimensions)), dimensions))


def get_positions(dimensions, spacing):
    return get_ids(dimensions) * spacing


def grow_from_center(rotation_matrix, num=41, rate=1.0e6, part=0.42):
    """
    One crystal in the middle of a melt that cools at the same rate everywhere.

    Its undercooling is rate * time, so the half diagonal of its envelope is known.
    Returns the solid points at the time the corners have gone ``part`` of the way
    across the box, seen from the crystal, and that half diagonal.
    """
    dimensions = [num] * 3
    num_points = num**3
    center = np.ravel_multi_index([num // 2] * 3, dimensions)
    half_diagonal = part * num * SPACING
    end = (half_diagonal * (B + 1) / (A * rate**B)) ** (1 / (B + 1))
    _, capture_time, _ = grow_grains(
        dimensions,
        [SPACING] * 3,
        melted=np.ones(num_points, dtype=bool),
        liquidus_time=np.zeros(num_points),
        cooling_rate=np.full(num_points, rate),
        rotations=np.tile(rotation_matrix, (num_points, 1, 1)),
        tip_speed=tip_speed,
        seeds=[center],
    )
    positions = get_positions(dimensions, SPACING)
    return positions[capture_time <= end] - positions[center], half_diagonal


def get_reach(solid, direction):
    """How far the solid goes from the seed along a direction."""
    direction = np.asarray(direction, dtype=float)
    direction = direction / np.linalg.norm(direction)
    along = solid @ direction
    near = np.linalg.norm(solid - np.outer(along, direction), axis=1) < 1.01 * SPACING
    return along[near].max()


def grow_columns(
    tilts, spacing=SPACING, width=200.0e-6, height=400.0e-6, num_y=4, gradient=GRADIENT
):
    """
    Grains side by side along x that grow up a constant temperature gradient.

    The isotherms move up z at the pull speed. Each grain is turned about y by its
    tilt, which leans its <100> direction from z toward x.
    """
    dimensions = [int(round(width / spacing)), num_y, int(round(height / spacing))]
    num_points = int(np.prod(dimensions))
    positions = get_positions(dimensions, spacing)
    x, z = positions[:, 0], positions[:, 2]
    column = np.minimum((x / (width / len(tilts))).astype(int), len(tilts) - 1)
    rotations = np.array([rotation("y", tilt) for tilt in tilts])[column]
    crystal, capture_time, capture_undercooling = grow_grains(
        dimensions,
        [spacing] * 3,
        melted=z > 0.5 * spacing,
        liquidus_time=z / PULL_SPEED,
        cooling_rate=np.full(num_points, gradient * PULL_SPEED),
        rotations=rotations,
        tip_speed=tip_speed,
    )
    return dimensions, positions, column[crystal], capture_undercooling


def get_front_undercooling(tilt, spacing, gradient=2.0e6):
    """
    Mean undercooling at which the points of one tilted grain are captured.

    Away from the side that its tips move away from, where the grain has to make
    new tips, and from the start.
    """
    dimensions, positions, _, undercooling = grow_columns(
        [tilt],
        spacing,
        width=60 * spacing,
        height=60 * spacing,
        num_y=2,
        gradient=gradient,
    )
    undercooling = undercooling.reshape(dimensions)
    return undercooling[40:58, :, 30:55].mean()


def get_boundary_angle(left, right, spacing=SPACING):
    """Lean of the boundary of two grains in degrees, positive if the left widens."""
    dimensions, _, grain, _ = grow_columns([left, right], spacing)
    height = dimensions[2] * spacing
    width_of_left = (grain.reshape(dimensions) == 0).sum(axis=0).mean(axis=0) * spacing
    z = np.arange(dimensions[2]) * spacing
    steady = (z > 0.15 * height) & (z < 0.9 * height)
    slope = np.polyfit(z[steady], width_of_left[steady], 1)[0]
    return np.rad2deg(np.arctan(slope))


@pytest.mark.parametrize(
    "rotation_matrix",
    [
        np.eye(3),
        rotation("z", 45),
        rotation("z", 30),
        rotation("z", 50) @ rotation("y", 20) @ rotation("x", 35),
    ],
    ids=["aligned", "45 about z", "30 about z", "general"],
)
def test_one_crystal_grows_as_an_octahedron_along_its_own_axes(rotation_matrix):
    solid, half_diagonal = grow_from_center(rotation_matrix)
    axes = rotation_matrix.T
    corners = [get_reach(solid, axis) for axis in axes]
    edges = [get_reach(solid, axes[i] + axes[j]) for i, j in ((0, 1), (0, 2), (1, 2))]
    face = get_reach(solid, axes.sum(axis=0))

    # A grid aligned cube would give 1, 1.41 and 1.73 and a volume of 6
    assert_allclose(np.array(corners) / half_diagonal, 1.0, atol=0.08)
    assert_allclose(np.array(edges) / half_diagonal, 1 / np.sqrt(2), atol=0.08)
    assert_allclose(face / half_diagonal, 1 / np.sqrt(3), atol=0.08)
    volume = len(solid) * SPACING**3
    assert_allclose(volume / (4 / 3 * half_diagonal**3), 1.0, atol=0.12)


@pytest.mark.parametrize("tilt", [0, 15, 30, 45])
@pytest.mark.parametrize("gradient", [2.0e6, 1.0e7])
def test_front_settles_where_its_tips_keep_up_with_the_isotherms(tilt, gradient):
    # A grain tilted from the gradient must grow faster along its <100> to keep up.
    # At 1e7 K/m the temperature changes by half of the undercooling from one point
    # to the next, and the tips of a tilted grain pass between the points
    expected = undercooling_for(PULL_SPEED / np.cos(np.deg2rad(tilt)))
    measured = get_front_undercooling(tilt, 2.5e-6, gradient)
    assert_allclose(measured, expected, rtol=0.03)


def get_coarse_boundary_angle(pair, gradient=1.0e7):
    """
    Angle in degrees by which the left of two grains widens on a coarse grid.

    At 1e7 K/m the better aligned grain is ahead by a hundredth of the spacing or
    less. Rows in which the boundary has reached a side of the box are left out.
    """
    dimensions, _, grain, _ = grow_columns(
        pair, width=80 * SPACING, height=120 * SPACING, gradient=gradient
    )
    width_of_left = (grain.reshape(dimensions) == 0).sum(axis=0).mean(axis=0)
    z = np.arange(dimensions[2])
    steady = (z > 20) & (z < 110)
    steady &= (width_of_left > 2) & (width_of_left < dimensions[0] - 2)
    slope = np.polyfit(z[steady], width_of_left[steady], 1)[0]
    return np.rad2deg(np.arctan(slope))


@pytest.mark.parametrize(
    "pair, better", [((15, -30), 15), ((10, -30), 10), ((0, -20), 0), ((20, 0), 0)]
)
def test_boundary_of_converging_grains_follows_the_better_one_on_a_coarse_grid(
    pair, better
):
    assert_allclose(get_coarse_boundary_angle(pair), better, atol=1.5)


@pytest.mark.parametrize("pair", [(-30, 15), (0, 20), (-15, 40), (-20, 0)])
def test_better_grain_fills_the_opening_between_diverging_grains_on_a_coarse_grid(
    pair,
):
    # The boundary lies between the line halfway between the two <100> directions
    # and the direction of the worse grain
    angle = get_coarse_boundary_angle(pair)
    halfway = 0.5 * (pair[0] + pair[1])
    worse = pair[0] if abs(pair[0]) > abs(pair[1]) else pair[1]
    low, high = sorted([halfway, worse])
    assert low - 1.5 <= angle <= high + 1.5


@pytest.mark.parametrize("pair", [(15, 45), (30, 45)])
def test_boundary_with_a_grain_of_45_degrees_follows_the_better_one(pair):
    # A grain at 45 degrees has a second <100> direction that grows toward the other
    # grain, so the two converge
    assert_allclose(get_coarse_boundary_angle(pair), pair[0], atol=1.5)


@pytest.mark.parametrize("tilt", [0, 15])
def test_tilts_of_45_and_minus_45_degrees_are_the_same_crystal(tilt):
    # Both of its level corners lead. With only one, the boundary depends on which
    angle = get_coarse_boundary_angle((tilt, 45), gradient=2.0e6)
    assert_allclose(get_coarse_boundary_angle((tilt, -45), gradient=2.0e6), angle)
    assert_allclose(angle, tilt, atol=0.5)


def test_envelope_of_a_point_beyond_the_corner_that_entered_it_has_a_size():
    # The point lies past the corner along z, outside of the old envelope. Without
    # a limit on where it falls along the edges, the new envelope would be smaller
    # than half the reach, or of a size below zero
    reach, size = 1.0, 10.0
    corner = np.array([[0.0, 0.0, size]])
    new_sizes, new_centers = _get_new_envelopes(
        np.array([[0.0, 0.0, 1.5 * size]]), np.array([size]), reach, corner
    )
    assert_allclose(new_sizes, reach / np.sqrt(2))
    # It shares the corner
    assert_allclose(new_centers[0], [0.0, 0.0, size - new_sizes[0]])


@pytest.mark.parametrize("tilt", [15, 30])
def test_tilted_grain_does_not_overgrow_an_aligned_one_on_a_coarse_grid(tilt):
    # The spacing is over ten times the distance by which the tilted grain trails
    for pair in ((0, tilt), (0, -tilt)):
        dimensions, _, grain, _ = grow_columns(
            pair, spacing=160.0e-6, width=40 * 160.0e-6, height=100 * 160.0e-6
        )
        width_of_left = (grain.reshape(dimensions) == 0).sum(axis=0).mean(axis=0)
        assert np.all(width_of_left >= 20)


def test_boundary_between_like_grains_grows_straight_up():
    assert_allclose(get_boundary_angle(0, 0), 0.0, atol=0.1)


@pytest.mark.parametrize("tilt", [30, -30], ids=["diverging", "converging"])
def test_better_aligned_grain_overgrows_its_neighbor(tilt):
    # The aligned grain grows ahead of the tilted one, and sideways over it
    angle = get_boundary_angle(0, tilt)
    assert 8.0 < angle < 20.0
    # The mirror image leans the other way by about as much. Not exactly: a tip that
    # lies between two points is given to one of them, which is not the mirror image
    # of the one it is given to in the mirror image
    assert_allclose(get_boundary_angle(-tilt, 0), -angle, atol=1.5)


def test_boundary_angle_of_diverging_grains_does_not_depend_on_the_grid():
    coarse = get_boundary_angle(0, 30, spacing=2.5e-6)
    fine = get_boundary_angle(0, 30, spacing=1.25e-6)
    assert_allclose(fine, coarse, atol=1.0)


def test_converging_grain_is_overgrown_more_on_a_finer_grid():
    # From no overgrowth on a coarse grid toward that of the diverging grain
    coarse = get_boundary_angle(0, -30, spacing=2.5e-6)
    fine = get_boundary_angle(0, -30, spacing=1.25e-6)
    assert 0.0 < coarse < fine < get_boundary_angle(0, 30, spacing=1.25e-6) + 2.0


def test_melt_that_freezes_much_later_next_to_a_track_does_not_stall():
    # Two tracks side by side. The second freezes long after the first, whose points
    # at the side wait all that time with liquid next to them
    dimensions = [40, 3, 40]
    positions = get_positions(dimensions, SPACING)
    x, z = positions[:, 0], positions[:, 2]
    melted = z > 9.5 * SPACING
    delay = 1000 * 40 * SPACING / PULL_SPEED
    liquidus_time = z / PULL_SPEED + np.where(x > 19.5 * SPACING, delay, 0.0)
    calls = []

    def counted_speed(undercooling):
        calls.append(1)
        if len(calls) > 20000:
            raise AssertionError("The time step has stalled")
        return tip_speed(undercooling)

    rate = 2.0e6 * PULL_SPEED
    crystal, capture_time, undercooling = grow_upright(
        dimensions, melted, liquidus_time, rate, tip_speed=counted_speed
    )
    assert len(calls) < 20000
    assert np.all(crystal >= 0)
    # The second track freezes as the first did, and not at the undercooling that
    # the points of the first would have by then
    first, second = melted & (x < 13.5 * SPACING), melted & (x > 25.5 * SPACING)
    assert_allclose(capture_time[second] - delay, capture_time[first], rtol=0.01)
    assert np.max(undercooling[melted]) < 2 * undercooling_for(PULL_SPEED)


def test_cooling_rate_of_zero_is_refused():
    with pytest.raises(ValueError, match="cooling rate"):
        grow_upright([2, 2, 2], np.arange(8) > 3, np.zeros(8), 0.0)


def with_conditions(material, liquidus_time, cooling_rate, **fields):
    """The Material with one solidification event for each point, and other fields."""
    return material.create_fields(
        {
            **fields,
            "liquidus_time": Scalar(liquidus_time[:, np.newaxis], "pe"),
            "cooling_rate": Scalar(cooling_rate[:, np.newaxis], "pe"),
        }
    )


def with_luck(material):
    luck = np.random.default_rng(0).random(material.num_points)
    return material.create_fields({"luck": luck})


def melted_bar(num_z=40, num_melted=30, tilts=(0, 30)):
    """Two grains under a melt that freezes upward: the Material and its melt."""
    dimensions = [16, 3, num_z]
    material = Material(dimensions=dimensions, spacing=[SPACING] * 3)
    positions = get_positions(dimensions, SPACING)
    x, z = positions[:, 0], positions[:, 2]
    melted = z > (num_z - num_melted - 0.5) * SPACING
    grain = np.where(x < 8 * SPACING, 1, 2)
    rotations = np.array([rotation("y", tilt) for tilt in tilts])[grain - 1]
    liquidus_time = np.where(melted, z / PULL_SPEED, np.nan)
    cooling_rate = np.where(melted, GRADIENT * PULL_SPEED, np.nan)
    orientation = Orientation(rotations, "p")
    material = with_conditions(
        material, liquidus_time, cooling_rate, grain=grain, orientation=orientation
    )
    return material, melted


def test_melt_takes_the_grains_and_orientations_under_it():
    material, melted = melted_bar()
    result = SolidificationModel(tip_speed)(material)

    grain = result.extract("grain")
    before = material.extract("grain")
    assert_array_equal(grain[~melted], before[~melted])
    assert set(grain[melted]) == {1, 2}
    # Every point has the orientation of its grain
    rotations = result.extract("orientation").rotation_matrix
    for number, tilt in ((1, 0), (2, 30)):
        of_grain = rotations[grain == number]
        expected = np.tile(rotation("y", tilt), (len(of_grain), 1, 1))
        assert_allclose(of_grain, expected, atol=1e-12)
    # The aligned grain takes the larger part of the melt
    assert np.sum(grain[melted] == 1) > np.sum(grain[melted] == 2)

    capture_time = result.extract("capture_time")
    undercooling = result.extract("capture_undercooling")
    liquidus_time = material.extract("liquidus_time").components[:, 0]
    assert np.all(np.isnan(capture_time[~melted]))
    assert np.all(np.isnan(undercooling[~melted]))
    assert np.all(capture_time[melted] >= liquidus_time[melted])
    assert_allclose(
        undercooling[melted],
        GRADIENT * PULL_SPEED * (capture_time - liquidus_time)[melted],
        rtol=1e-9,
        atol=1e-9,
    )


def test_only_the_last_solidification_is_grown():
    material, melted = melted_bar()
    once = SolidificationModel(tip_speed)(material)
    liquidus_time = material.extract("liquidus_time").components[:, 0]
    cooling_rate = material.extract("cooling_rate").components[:, 0]
    # An earlier melting of the lower half, and no second event elsewhere
    z = get_positions(material.dimensions, SPACING)[:, 2]
    twice = z < 30 * SPACING
    again = twice & melted
    early = np.column_stack(
        [
            np.where(again, 0.5 * liquidus_time, liquidus_time),
            np.where(again, liquidus_time, np.nan),
        ]
    )
    rates = np.column_stack(
        [
            np.where(again, 7.0 * cooling_rate, cooling_rate),
            np.where(again, cooling_rate, np.nan),
        ]
    )
    remelted = material.create_fields(
        {"liquidus_time": Scalar(early, "pe"), "cooling_rate": Scalar(rates, "pe")}
    )
    result = SolidificationModel(tip_speed)(remelted)
    assert_array_equal(result.extract("grain"), once.extract("grain"))
    assert_allclose(
        result.extract("capture_time"), once.extract("capture_time"), equal_nan=True
    )


def test_waiting_front_is_not_stepped_past_the_cooling_of_its_neighbors():
    # A column that freezes upward. Its first layer freezes at once, the rest 1 s
    # later, and a seed at the top starts another 0.5 s after that. While the first
    # layer waits, the seed is the only point that sets the time step
    dimensions = [3, 3, 12]
    z = np.indices(dimensions)[2].ravel()
    melted = z > 1
    liquidus_time = np.where(z > 2, 1.0 + (z - 3) * SPACING / PULL_SPEED, 0.0)
    seed = np.ravel_multi_index([1, 1, 11], dimensions)
    liquidus_time[seed] = 1.5
    _, capture_time, undercooling = grow_upright(
        dimensions, melted, liquidus_time, 2.0e6 * PULL_SPEED, seeds=[seed]
    )
    second_layer = z == 3
    assert np.all(capture_time[second_layer] - 1.0 < 2.0e-3)
    assert np.all(undercooling[second_layer] < 2 * undercooling_for(PULL_SPEED))


def test_orientations_of_other_regions_than_the_grains_are_refused():
    material, _ = melted_bar()
    rotations = material.extract("orientation").rotation_matrix[[0, -1]]
    material = material.remove_field("orientation").create_fields(
        {"phase": material.extract("grain")}
    )
    of_phases = {"phase": [1, 2], "orientation": Orientation(rotations, "p")}
    material = material.create_regional_fields("phase", of_phases)
    with pytest.raises(ValueError, match="belongs to the regions 'phase'"):
        SolidificationModel(tip_speed)(material)


def test_melt_with_no_solid_around_it_keeps_its_grains_and_warns():
    material, melted = melted_bar(num_z=10, num_melted=10)
    assert np.all(melted)
    with pytest.warns(UserWarning, match="not reached by any grain"):
        result = SolidificationModel(tip_speed)(material)
    assert_array_equal(result.extract("grain"), material.extract("grain"))
    assert np.all(np.isnan(result.extract("capture_time")))
    assert_allclose(
        result.extract("orientation").rotation_matrix,
        material.extract("orientation").rotation_matrix,
    )


def with_orientations_of_grains(material):
    rotations = material.extract("orientation").rotation_matrix[[0, -1]]
    material = material.remove_field("orientation")
    of_grains = {"grain": [1, 2], "orientation": Orientation(rotations, "p")}
    return material.create_regional_fields("grain", of_grains)


def test_orientations_of_grains_follow_the_new_grain_numbers():
    by_point, melted = melted_bar()
    by_grain = with_orientations_of_grains(by_point)
    expected = SolidificationModel(tip_speed)(by_point)
    result = SolidificationModel(tip_speed)(by_grain)

    assert_array_equal(result.extract("grain"), expected.extract("grain"))
    assert_allclose(
        result.extract("orientation").rotation_matrix,
        expected.extract("orientation").rotation_matrix,
        atol=1e-12,
    )
    # Still those of the grains
    assert "orientation" in result.extract_regional_field("grain").columns
    assert_allclose(result.extract("capture_time"), expected.extract("capture_time"))


def test_unreached_melt_with_orientations_of_grains_can_be_read():
    material, _ = melted_bar(num_z=10, num_melted=10)
    material = with_orientations_of_grains(material)
    with pytest.warns(UserWarning, match="not reached by any grain"):
        result = SolidificationModel(tip_speed)(material)
    assert_array_equal(result.extract("grain"), material.extract("grain"))


def test_docstring_example_runs_and_regrows_the_track():
    from materialite.models import (
        LaserPath,
        RosenthalTemperature,
        SolidificationConditions,
    )

    material = Material(dimensions=[40, 40, 20], spacing=[5e-6, 5e-6, 5e-6])
    material = material.create_voronoi(num_regions=60, label="grain")
    material = material.assign_random_orientations(region_label="grain")
    path = LaserPath.single_line_scan(
        start=[0, 1e-4, 95e-6], end=[1.0e-3, 1e-4, 95e-6], velocity=0.5, power=100
    )
    source = RosenthalTemperature(path, time_step=2e-6)
    before = SolidificationConditions(source, liquidus_temperature=1609.0)(material)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        after = SolidificationModel(tip_speed)(before)

    melted = before.extract("melt_count") > 0
    assert np.sum(melted) > 1000
    assert np.all(np.isfinite(after.extract("capture_time")[melted]))
    grains = after.extract("grain")
    old = before.extract("grain")
    assert_array_equal(grains[~melted], old[~melted])
    assert set(grains[melted]) <= set(old)
    assert np.any(grains[melted] != old[melted])
    assert after.extract("orientation").rotation_matrix.shape == (len(grains), 3, 3)


def test_material_that_did_not_melt_is_returned_as_it_was():
    material, _ = melted_bar()
    nothing = np.full(material.num_points, np.nan)
    material = with_conditions(material, nothing, nothing)
    result = SolidificationModel(tip_speed)(material)
    assert_array_equal(result.extract("grain"), material.extract("grain"))
    assert_allclose(
        result.extract("orientation").rotation_matrix,
        material.extract("orientation").rotation_matrix,
    )


def test_small_envelope_is_handed_on_whole():
    # A captured point takes over an envelope that is not larger than it needs
    local = np.array([[0.3, 0.1, 0.0], [-0.2, 0.0, 0.25], [0.0, -0.4, 0.0]])
    sizes, centers = _get_new_envelopes(local, np.full(3, 0.5), reach=1.0)
    assert_allclose(sizes, 0.5)
    assert_allclose(centers, 0.0, atol=1e-15)


def test_point_level_with_two_corners_takes_the_same_one_whatever_the_last_digit():
    # Else rounding picks the corner, and with it where the grain grows on from
    local = np.array([[3.0, 3.0, 1.0], [3.0, 3.0 + 1e-12, 1.0]])
    local = np.vstack([local, [3.0 + 1e-12, 3.0, 1.0]])
    _, centers = _get_new_envelopes(local, np.full(3, 10.0), reach=1.0)
    assert_array_equal(np.argmax(np.abs(centers), axis=1), 0)
    assert_array_equal(centers[1:], centers[:1].repeat(2, axis=0))


def test_origin_of_a_block_must_be_three_whole_numbers_of_points():
    given = dict(
        dimensions=[3, 1, 4],
        melted=np.arange(12) % 4 > 0,
        liquidus_time=np.where(np.arange(12) % 4 > 0, 1.0e-3, np.nan),
        cooling_rate=1.0e5,
    )
    expected = grow_upright(**given)[0]
    assert_array_equal(grow_upright(**given, origin=[3, -2, 0])[0], expected)
    assert_array_equal(grow_upright(**given, origin=[3.0, -2.0, 0.0])[0], expected)
    for origin in ([0.9, 0, 0], [1, 2], 5, [np.nan, 0, 0]):
        with pytest.raises(ValueError, match="three whole numbers of points"):
            grow_upright(**given, origin=origin)


def test_large_envelope_is_cut_down_to_its_nearest_corner():
    # Next to the +x corner of an envelope with half diagonal 10, and to its -y one
    local = np.array([[9.5, 0.4, 0.0], [0.4, -9.5, 0.0]])
    sizes, centers = _get_new_envelopes(local, np.full(2, 10.0), reach=1.0)
    # Along the edge toward y the point lies 0.045 of the edge from the corner: that
    # part is kept, and no more than the reach of the rest. Toward z it lies nearer,
    # and the larger of the two counts
    edge = 10.0 * np.sqrt(2)
    expected = (0.045 * edge + 1.0) / np.sqrt(2)
    assert_allclose(sizes, expected)
    # The new envelope has the corner of the old one
    assert_allclose(centers, [[10.0 - expected, 0, 0], [0, -(10.0 - expected), 0]])


def test_envelope_far_larger_than_the_reach_keeps_only_the_reach():
    local = np.array([[30.0, 30.0, 30.0]])
    sizes, _ = _get_new_envelopes(local, np.array([100.0]), reach=1.0)
    assert_allclose(sizes, np.sqrt(2))


def test_undercooling_of_a_speed_inverts_the_tip_speed():
    assert_allclose(_get_undercooling(tip_speed, 0.05), undercooling_for(0.05))


def test_warns_when_the_grid_is_too_coarse_for_grains_to_compete():
    # A grain tilted by 20 degrees trails by 5.4 micrometres at 1e5 K/m and by 0.27
    # at 2e6 K/m. The spacing is 2.5
    material, melted = melted_bar()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        SolidificationModel(tip_speed)(material)
    steep = material.extract("cooling_rate").components * 20
    material = material.create_fields({"cooling_rate": Scalar(steep, "pe")})
    with pytest.warns(UserWarning, match="trails an aligned one by 2.71e-07 m"):
        SolidificationModel(tip_speed)(material)


def test_warning_of_a_coarse_grid_leaves_out_points_that_did_not_melt():
    material, melted = melted_bar()
    rng = np.random.default_rng(0)
    melted = melted & (rng.random(len(melted)) < 0.4)
    times = material.extract("liquidus_time").components.ravel()
    rates = material.extract("cooling_rate").components.ravel() * 20
    material = material.create_fields({"cooling_rate": np.where(melted, rates, np.nan)})
    messages = []
    # Without a cooling rate a point did not melt, whatever its liquidus time is
    for others in (np.nan, times - 0.6 * SPACING / PULL_SPEED):
        new = {"liquidus_time": np.where(melted, times, others)}
        with pytest.warns(UserWarning, match="trails an aligned one by") as caught:
            SolidificationModel(tip_speed)(material.create_fields(new))
        messages.append([str(each.message) for each in caught])
    assert messages[0] == messages[1]


def test_jump_of_the_liquidus_time_is_not_taken_for_a_slope():
    # Along x the liquidus time rises by 1 ms a point, and jumps by 1 s halfway
    grid = _Grid(np.array([8, 1, 1]), np.array([SPACING] * 3))
    liquidus_time = 1.0e-3 * np.arange(8.0) + np.where(np.arange(8) > 3, 1.0, 0.0)
    slope = _get_liquidus_slope(grid, liquidus_time)
    assert_allclose(slope[:, 0], 1.0e-3 / SPACING)
    assert_allclose(slope[:, 1:], 0.0)

    # Nor at the edge of the melt, where there is a difference to one side only
    at_edge = np.where(np.arange(8) > 0, liquidus_time, np.nan)
    at_edge[1] -= 1.0
    slope = _get_liquidus_slope(grid, at_edge)
    assert_allclose(slope[1:, 0], 1.0e-3 / SPACING)
    assert_allclose(slope[0], 0.0)

    # A point at a turn of the liquidus time, such as the last to freeze, has none
    slope = _get_liquidus_slope(grid, np.abs(np.arange(8.0) - 4))
    assert slope[4, 0] == 0.0


def test_slopes_along_an_axis_follow_from_its_own_line_only():
    """Against the rules for one line, written out for each of them in turn."""

    def get_slope(line, i):
        known = [i - 1 >= 0 and np.isfinite(line[i - 1])]
        known.append(i + 1 < len(line) and np.isfinite(line[i + 1]))
        if not np.isfinite(line[i]) or not any(known):
            return 0.0
        if all(known):
            steps = [line[i] - line[i - 1], line[i + 1] - line[i]]
        else:
            # To one side only: also the next step to that side, if there is one
            way = 1 if known[1] else -1
            places = [i + way * n for n in range(3) if 0 <= i + way * n < len(line)]
            steps = way * np.diff(line[places])
            steps = steps[np.isfinite(steps)]
        if min(steps) < 0 < max(steps) or 0 in steps:
            return 0.0
        return min(steps, key=abs)

    rng = np.random.default_rng(0)
    dimensions, spacing = np.array([7, 6, 5]), np.array([2e-6, 3e-6, 5e-6])
    for share in (0.0, 0.3, 0.7):
        times = rng.integers(0, 6, dimensions) * rng.random(dimensions)
        times[rng.random(dimensions) < share] = np.nan
        slope = _get_liquidus_slope(_Grid(dimensions, spacing), times.ravel())
        for axis in range(3):
            expected = [
                [get_slope(line, i) for i in range(len(line))]
                for line in np.moveaxis(times, axis, -1).reshape(-1, dimensions[axis])
            ]
            others = np.delete(dimensions, axis)
            expected = np.reshape(expected, (*others, dimensions[axis]))
            expected = np.moveaxis(expected, -1, axis) / spacing[axis]
            assert_array_equal(slope[:, axis], expected.ravel())


def test_edge_of_the_melt_takes_after_its_nearest_solid_neighbors():
    rng = np.random.default_rng(1)
    dimensions, spacing = np.array([6, 7, 5]), np.array([1e-6] * 3)
    grid = _Grid(dimensions, spacing)
    ids = get_ids(dimensions)
    assert_array_equal(grid.ids, ids)
    for chances in ([0.1, 0.8, 0.1], [0.02, 0.9, 0.08], [0.0, 1.0, 0.0]):
        # Solid, liquid and absent
        state = rng.choice([0, 1, 3], len(ids), p=chances).astype(np.int8)
        points, parents = _find_edge_of_melt(grid, state)
        away = np.abs(ids[:, None] - ids).max(axis=2)
        has_solid = ((away == 1) & (state == 0)).any(axis=1)
        assert_array_equal(points, np.flatnonzero((state == 1) & has_solid))
        for point, parent in zip(points, parents):
            beside = np.flatnonzero((away[point] == 1) & (state == 0))
            distances = np.sum((ids[beside] - ids[point]) ** 2, axis=1)
            assert parent in beside[distances == distances.min()]


def test_orientations_by_grain_and_by_point_give_the_same_grains():
    rng = np.random.default_rng(2)
    dimensions = [12, 10, 8]
    z = get_ids(dimensions)[:, 2]
    rows = rng.integers(0, 20, len(z))
    # The numbers of the grains have gaps, and the table is in no order
    numbers = rng.permutation(100)[:20]
    orientations = Orientation.random(20, rng=rng)
    fields = {
        "grain": numbers[rows],
        "liquidus_time": np.where(z > 1, 1e-3 * z, np.nan),
        "cooling_rate": np.where(z > 1, 1e3, np.nan),
    }
    material = Material(dimensions=dimensions, spacing=[SPACING] * 3)
    material = material.create_fields(fields)
    by_grain = material.create_regional_fields(
        "grain", {"grain": numbers, "orientation": orientations}
    )
    by_point = material.create_fields({"orientation": orientations[rows]})
    # A grain without points, and in this table without an orientation
    spare = by_grain.create_regional_fields(
        "grain", {"grain": numbers, "phase": np.ones(20, dtype=int)}
    ).update_regional_field("grain", {"grain": [200], "phase": [1]})
    model = SolidificationModel(tip_speed)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        one, two, three = model(by_grain), model(by_point), model(spare)
    assert len(np.unique(one.extract("grain")[z > 1])) > 5
    assert_array_equal(one.extract("grain"), three.extract("grain"))
    for label in ("grain", "capture_time", "capture_undercooling"):
        assert_array_equal(one.extract(label), two.extract(label))
    assert_array_equal(
        one.extract("orientation").rotation_matrix,
        two.extract("orientation").rotation_matrix,
    )


class LawWithAnEnd:
    """The power law up to a speed, as the growth laws of an alloy end."""

    def __init__(self, top_speed, has_undercooling=True):
        self.top = (undercooling_for(top_speed), top_speed)
        self.asked = []
        if has_undercooling:
            self.undercooling = self._get_undercooling

    def __call__(self, undercooling):
        self.asked.append(np.max(undercooling))
        return tip_speed(np.minimum(undercooling, self.top[0]))

    def _get_undercooling(self, speed):
        assert np.all(np.asarray(speed) <= self.top[1])
        return undercooling_for(np.asarray(speed))


@pytest.mark.parametrize("has_undercooling", [True, False])
def test_undercooling_of_a_law_with_an_end_is_found_within_the_law(has_undercooling):
    law = LawWithAnEnd(0.06, has_undercooling)
    assert_allclose(_get_undercooling(law, 0.05), undercooling_for(0.05), rtol=1e-9)
    assert_allclose(_get_undercooling(law, 0.06), law.top[0], rtol=1e-9)
    assert _get_undercooling(law, 0.07) == np.inf
    assert np.all(np.array(law.asked) <= law.top[0])
    if has_undercooling:
        assert law.asked == []


@pytest.mark.parametrize(
    "top_speed, who", [(0.052, "a grain tilted by 20 degrees"), (0.04, "aligned")]
)
def test_warns_when_the_front_is_faster_than_the_growth_law_covers(top_speed, who):
    # The front moves at 0.05 m/s, and a grain tilted by 20 degrees needs 0.0532
    material, melted = melted_bar()
    with pytest.warns(UserWarning) as caught:
        SolidificationModel(LawWithAnEnd(top_speed))(material)
    messages = [str(warning.message) for warning in caught]
    assert any("has no undercooling" in m and who in m for m in messages)


def test_counts_the_points_that_became_solid_above_the_end_of_the_law():
    material, melted = melted_bar()
    law = LawWithAnEnd(0.04)
    with pytest.warns(UserWarning, match="where the growth law ends") as caught:
        result = SolidificationModel(law)(material)
    undercooling = result.extract("capture_undercooling")[melted]
    num_above = np.sum(undercooling > law.top[0])
    assert 0 < num_above
    assert any(
        f"{num_above} of {np.sum(melted)} melted points" in str(warning.message)
        for warning in caught
    )


def test_front_faster_than_the_law_is_reported_on_every_run():
    # With the filters of Python as they are outside of pytest, where a warning from
    # one place is shown once
    material, melted = melted_bar()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        for _ in range(2):
            SolidificationModel(LawWithAnEnd(0.04))(material)
    messages = [str(warning.message) for warning in caught]
    assert sum("has no undercooling" in message for message in messages) == 2
    assert sum("where the growth law ends" in message for message in messages) == 2


def test_law_with_an_end_that_covers_the_front_gives_no_warning_of_it():
    material, melted = melted_bar()
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        SolidificationModel(LawWithAnEnd(1.0))(material)


@dataclasses.dataclass(frozen=True)
class StrictLaw:
    """A law that refuses undercoolings above its end unless told to hold there."""

    top_speed: float
    above: str = "raise"

    @property
    def top(self):
        return undercooling_for(self.top_speed), self.top_speed

    def __call__(self, undercooling):
        if self.above == "raise" and np.any(undercooling > self.top[0] * (1 + 1e-12)):
            raise ValueError("above the end of the law")
        return tip_speed(np.minimum(undercooling, self.top[0]))

    def undercooling(self, speed):
        speed = np.asarray(speed, dtype=float)
        return np.where(speed > self.top_speed, np.inf, undercooling_for(speed))


def test_trial_steps_do_not_ask_a_strict_law_past_its_end():
    # The front needs 0.05 m/s. Trial steps overshoot, but the growth itself stays
    # below the end of the law, so a law that raises above its end is not tripped
    material, melted = melted_bar(tilts=(0, 0))
    result = SolidificationModel(StrictLaw(0.08))(material)
    undercooling = result.extract("capture_undercooling")[melted]
    assert np.max(undercooling) < undercooling_for(0.08)
    expected = SolidificationModel(tip_speed)(material)
    same = expected.extract("capture_undercooling")[melted]
    assert_allclose(undercooling, same)


def test_front_faster_than_a_strict_law_is_refused_by_the_law():
    # In a gradient of 1e7 K/m, so that the front falls behind within the bar
    material, melted = melted_bar(tilts=(0, 0))
    steep = material.extract("cooling_rate").components * 100
    material = material.create_fields({"cooling_rate": Scalar(steep, "pe")})
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        with pytest.raises(ValueError, match="above the end of the law"):
            SolidificationModel(StrictLaw(0.04))(material)


def test_warns_of_melted_points_without_known_conditions():
    material, melted = melted_bar()
    z = get_positions(material.dimensions, SPACING)[:, 2]
    unknown = z > 35.5 * SPACING
    liquidus_time = material.extract("liquidus_time").components.copy()
    liquidus_time[unknown] = np.nan
    material = material.create_fields(
        {
            "liquidus_time": Scalar(liquidus_time, "pe"),
            "melt_count": melted.astype(int),
        }
    )
    with pytest.warns(UserWarning, match=f"{np.sum(unknown)} points were melted"):
        result = SolidificationModel(tip_speed)(material)
    assert np.all(np.isnan(result.extract("capture_time")[unknown]))


def test_point_melted_twice_with_one_known_event_is_regrown_without_a_warning():
    material, melted = melted_bar()
    material = material.create_fields({"melt_count": 2 * melted.astype(int)})
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = SolidificationModel(tip_speed)(material)
    assert np.all(np.isfinite(result.extract("capture_time")[melted]))


def test_needs_the_solidification_conditions():
    material, _ = melted_bar()
    with pytest.raises(Exception):
        SolidificationModel(tip_speed)(material.remove_field("cooling_rate"))


def test_obeys_the_laws_of_a_model():
    # A tilted grain moves sideways as it grows, so what happens at the side of a box
    # reaches into it. Here by less than two points, which the size law leaves out
    material, _ = melted_bar(num_z=20, num_melted=10, tilts=(0, 10))
    report = check_model(
        SolidificationModel(tip_speed),
        material,
        # A refined grid has steps in liquidus time in place of a slope. The finer
        # grid is checked with the tests of the boundary angle at two spacings. A
        # finer time step moves single points of a boundary to the other grain: see
        # test_finer_time_step_gives_nearly_the_same_answer
        skip=["grid", "time"],
    )
    report.assert_ok()


def test_finer_time_step_gives_nearly_the_same_answer():
    material, melted = melted_bar()
    coarse = SolidificationModel(tip_speed, step_fraction=0.2)(material)
    fine = SolidificationModel(tip_speed, step_fraction=0.1)(material)
    changed = coarse.extract("grain") != fine.extract("grain")
    assert np.mean(changed[melted]) < 0.03
    assert_allclose(
        coarse.extract("capture_undercooling")[melted].mean(),
        fine.extract("capture_undercooling")[melted].mean(),
        rtol=0.02,
    )


def nucleating_model(mean=5.0, spread=0.0, density=1.0e15, seed=1):
    return SolidificationModel(
        tip_speed,
        site_density=density,
        nucleation_undercooling=mean,
        nucleation_spread=spread,
        seed=seed,
    )


def run_quietly(model, material):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return model(material)


def get_grains(model, material):
    return run_quietly(model, material).extract("grain")


def test_seed_starts_at_its_undercooling_if_it_is_still_liquid():
    # A column that freezes upward at 0.05 m/s, with a front at about 45 K. One seed
    # starts at 5 K, long before the front is there, and one would start at 500 K
    dimensions = [3, 3, 60]
    z = get_positions(dimensions, SPACING)[:, 2]
    early = np.ravel_multi_index([1, 1, 30], dimensions)
    late = np.ravel_multi_index([1, 1, 50], dimensions)
    rate = 2.0e6 * PULL_SPEED
    crystal, capture_time, undercooling = grow_upright(
        dimensions,
        z > 0.5 * SPACING,
        z / PULL_SPEED,
        rate,
        seeds=[early, late],
        seed_undercoolings=[5.0, 500.0],
    )
    assert crystal[early] == early
    assert_allclose(undercooling[early], 5.0)
    assert_allclose(capture_time[early], z[early] / PULL_SPEED + 5.0 / rate)
    assert np.sum(crystal == early) > 1
    # The front took the other seed before it could start
    assert crystal[late] != late
    assert undercooling[late] < 100.0


def test_seed_cannot_start_above_the_liquidus():
    with pytest.raises(ValueError, match="undercooling of 0 or more"):
        grow_upright(
            [2, 2, 2], [True] * 8, np.zeros(8), 1.0, seeds=[0], seed_undercoolings=[-1]
        )


def test_grains_nucleate_at_as_many_sites_as_the_density_gives():
    # The sites become active at 5 K, far below the undercooling of the front, so a
    # grain forms at each. 37.5 sites are expected in the melt of this bar
    material, melted = melted_bar(num_z=60, num_melted=50)
    expected = 1.0e15 * np.sum(melted) * SPACING**3
    counts = []
    for seed in range(8):
        result = run_quietly(nucleating_model(seed=seed), material)
        grain = result.extract("grain")
        new = np.unique(grain[grain > 2])
        counts.append(len(new))
        assert_array_equal(new, 3 + np.arange(len(new)))
        assert np.all(grain[~melted] <= 2)
    # The mean of 8 Poisson numbers, to within 4 standard deviations
    assert abs(np.mean(counts) - expected) < 4 * np.sqrt(expected / 8)


def test_new_grain_forms_at_the_undercooling_of_its_site():
    material, melted = melted_bar(num_z=60, num_melted=50)
    result = run_quietly(nucleating_model(mean=5.0, spread=0.0), material)
    grain = result.extract("grain")
    undercooling = result.extract("capture_undercooling")
    for new in np.unique(grain[grain > 2]):
        # The first point of the grain is its site
        assert_allclose(np.min(undercooling[grain == new]), 5.0, rtol=1e-9)

    spread = run_quietly(nucleating_model(mean=5.0, spread=1.0), material)
    grain = spread.extract("grain")
    undercooling = spread.extract("capture_undercooling")
    starts = [np.min(undercooling[grain == g]) for g in np.unique(grain[grain > 2])]
    assert 0.5 < np.std(starts) < 1.5
    assert_allclose(np.mean(starts), 5.0, atol=4 / np.sqrt(len(starts)))


def test_no_grains_nucleate_if_the_front_is_there_first():
    # The front is at about 45 K or below, and the sites become active at 200 K
    material, melted = melted_bar(num_z=60, num_melted=50)
    without = SolidificationModel(tip_speed)(material)
    result = nucleating_model(mean=200.0, spread=1.0)(material)
    assert_array_equal(result.extract("grain"), without.extract("grain"))
    assert_allclose(result.extract("capture_time"), without.extract("capture_time"))


def test_nucleation_is_the_same_for_the_same_seed_and_not_for_another():
    material, melted = melted_bar(num_z=60, num_melted=50)
    first = run_quietly(nucleating_model(seed=3), material)
    again = run_quietly(nucleating_model(seed=3), material)
    other = run_quietly(nucleating_model(seed=4), material)
    assert_array_equal(first.extract("grain"), again.extract("grain"))
    assert np.any(first.extract("grain") != other.extract("grain"))


def test_new_grains_have_orientations_of_their_own():
    material, melted = melted_bar(num_z=60, num_melted=50)
    result = run_quietly(nucleating_model(), material)
    grain = result.extract("grain")
    rotations = result.extract("orientation").rotation_matrix
    new = np.unique(grain[grain > 2])
    firsts = np.array([rotations[grain == g][0] for g in new])
    for g, first in zip(new, firsts):
        assert_allclose(rotations[grain == g] - first, 0.0, atol=1e-12)
    # Rotations, and no two alike
    products = firsts @ firsts.transpose(0, 2, 1)
    assert_allclose(products - np.eye(3), 0.0, atol=1e-12)
    assert_allclose(np.linalg.det(firsts), 1.0)
    assert len(np.unique(np.round(firsts.reshape(len(new), 9), 6), axis=0)) == len(new)


def test_new_grains_join_the_table_of_orientations_of_grains():
    by_point, melted = melted_bar(num_z=60, num_melted=50)
    by_grain = with_orientations_of_grains(by_point)
    expected = run_quietly(nucleating_model(), by_point)
    result = run_quietly(nucleating_model(), by_grain)
    assert_array_equal(result.extract("grain"), expected.extract("grain"))
    assert_allclose(
        result.extract("orientation").rotation_matrix,
        expected.extract("orientation").rotation_matrix,
        atol=1e-12,
    )
    table = result.extract_regional_field("grain")
    assert len(table) == len(np.unique(expected.extract("grain")))


def test_nucleation_follows_the_luck_of_the_points_and_uses_it_up():
    material = with_luck(melted_bar(num_z=60, num_melted=50)[0])
    luck = material.extract("luck")
    model = nucleating_model(seed=None)
    first = run_quietly(model, material)
    again = run_quietly(model, material)
    assert_array_equal(first.extract("grain"), again.extract("grain"))
    assert np.any(first.extract("grain") > 2)
    assert np.all(first.extract("luck") != luck)
    # Without nucleation the luck is left alone
    plain = SolidificationModel(tip_speed)(material)
    assert_array_equal(plain.extract("luck"), luck)


def test_site_density_needs_an_undercooling_and_cannot_be_negative():
    with pytest.raises(ValueError, match="give nucleation_undercooling"):
        SolidificationModel(tip_speed, site_density=1e15)
    with pytest.raises(ValueError, match="numbers of 0 or more"):
        SolidificationModel(tip_speed, site_density=-1.0, nucleation_undercooling=5.0)


@pytest.mark.parametrize(
    "inputs",
    [
        {"site_density": np.nan, "nucleation_undercooling": 5.0},
        {"site_density": 1e15, "nucleation_undercooling": np.nan},
        {"site_density": 1e15, "nucleation_undercooling": -5.0},
        {"site_density": 1e15, "nucleation_undercooling": 5.0, "nucleation_spread": -1},
        {"site_density": 0.0, "nucleation_spread": np.nan},
    ],
)
def test_nucleation_inputs_that_are_not_numbers_of_0_or_more_are_refused(inputs):
    with pytest.raises(ValueError, match="of 0 or more"):
        SolidificationModel(tip_speed, **inputs)


def test_new_grain_does_not_take_the_number_of_a_grain_with_no_points_left():
    # Grain 3 has a row in the table of the grains but no points, as after it was
    # melted away in an earlier run
    material, melted = melted_bar(num_z=60, num_melted=50)
    rotations = material.extract("orientation").rotation_matrix[[0, -1, 0]]
    material = material.remove_field("orientation")
    grain = material.extract("grain").copy()
    grain[0] = 3
    of_grains = {"grain": [1, 2, 3], "orientation": Orientation(rotations, "p")}
    material = material.create_fields({"grain": grain})
    material = material.create_regional_fields("grain", of_grains)
    material = material.create_fields({"grain": np.where(grain == 3, 1, grain)})
    assert 3 not in set(material.extract("grain"))

    result = run_quietly(nucleating_model(), material)
    new = np.unique(result.extract("grain"))
    assert new[2] == 4
    table = result.extract_regional_field("grain")
    assert not table["grain"].duplicated().any()
    assert result.extract("orientation").rotation_matrix.shape[1:] == (3, 3)


def bar_under_powder(num_z=40, num_melted=24, num_powder=6):
    """
    The melted bar with powder above the melt that did not melt, in a placeholder
    grain 9 of its own orientation. The melt cools from the top down, so that the
    powder would be the first to grow into it if it were solid.
    """
    material, melted = melted_bar(num_z=num_z, num_melted=num_melted + num_powder)
    z = get_positions([16, 3, num_z], SPACING)[:, 2]
    powder = z > (num_z - num_powder - 0.5) * SPACING
    melted = melted & ~powder
    grain = np.where(powder, 9, material.extract("grain"))
    rotations = np.array(material.extract("orientation").rotation_matrix)
    rotations[powder] = rotation("y", 45)
    liquidus_time = np.where(melted, (z.max() - z) / PULL_SPEED, np.nan)
    cooling_rate = np.where(melted, GRADIENT * PULL_SPEED, np.nan)
    orientation = Orientation(rotations, "p")
    material = with_conditions(
        material, liquidus_time, cooling_rate, grain=grain, orientation=orientation
    )
    return material, melted, powder


def bar_with_island():
    """The bar under powder, with one melted point walled in by the powder."""
    material, melted, powder = bar_under_powder()
    z = get_positions(material.dimensions, SPACING)[:, 2]
    island = np.arange(len(z)) == np.nonzero(z > 38.5 * SPACING)[0][0]
    liquidus_time = np.array(material.extract("liquidus_time").components)[:, 0]
    cooling_rate = np.array(material.extract("cooling_rate").components)[:, 0]
    liquidus_time[island], cooling_rate[island] = 0.0, GRADIENT * PULL_SPEED
    material = with_conditions(material, liquidus_time, cooling_rate)
    return material, melted, powder, island


def test_powder_that_did_not_melt_does_not_grow_into_the_melt():
    material, melted, powder = bar_under_powder()
    # As solid, the powder is the first to grow, and takes most of the melt
    as_solid = get_grains(SolidificationModel(tip_speed), material)
    assert np.mean(as_solid[melted] == 9) > 0.5

    with_powder = material.create_fields({"solid": np.where(powder, 0, 1)})
    result = run_quietly(SolidificationModel(tip_speed), with_powder)
    grain = result.extract("grain")
    assert set(grain[melted]) == {1, 2}
    # The powder is as it was, also in what the model adds
    assert np.all(grain[powder] == 9)
    assert_array_equal(result.extract("solid"), np.where(powder, 0, 1))
    assert np.all(np.isnan(result.extract("capture_time")[powder]))
    assert np.all(np.isfinite(result.extract("capture_time")[melted]))


def test_melted_powder_is_liquid_and_solid_once_a_grain_has_it():
    # All of the melt was powder before
    material, melted, powder = bar_under_powder()
    with_powder = material.create_fields({"solid": np.where(powder | melted, 0, 1)})
    result = run_quietly(SolidificationModel(tip_speed), with_powder)
    assert set(result.extract("grain")[melted]) == {1, 2}
    assert_array_equal(result.extract("solid"), np.where(powder, 0, 1))


def test_share_of_a_point_that_a_surface_cuts_and_unreached_powder_are_kept():
    material, melted, powder, island = bar_with_island()
    # Half solid in the melt, and the island was powder too
    solid = np.where(powder, 0.0, np.where(melted, 0.5, 1.0))
    material = material.create_fields({"solid": solid})
    result = run_quietly(SolidificationModel(tip_speed), material)
    assert_array_equal(result.extract("solid"), solid)
    assert result.extract("grain")[island][0] == 9
    assert np.isnan(result.extract("capture_time")[island][0])


def test_points_with_a_share_of_metal_below_one_grow_into_the_melt():
    # The unmelted points above the melt are cut by a surface: half solid
    material, melted, top = bar_under_powder()
    halved = material.create_fields({"solid": np.where(top, 0.5, 1.0)})
    result = run_quietly(SolidificationModel(tip_speed), halved)
    as_solid = get_grains(SolidificationModel(tip_speed), material)
    grain = result.extract("grain")
    assert np.mean(grain[melted] == 9) > 0.5
    assert_array_equal(grain, as_solid)
    assert_array_equal(result.extract("solid"), np.where(top, 0.5, 1.0))


@pytest.mark.parametrize("values", [[-0.5, 1.0], [1.0, 2.0], [0.0, 0.0]])
def test_field_solid_out_of_range_or_zero_everywhere_is_refused(values):
    material, melted, powder = bar_under_powder()
    wrong = material.create_fields({"solid": np.where(powder, *values)})
    with pytest.raises(ValueError, match='field "solid"'):
        run_quietly(SolidificationModel(tip_speed), wrong)


def test_field_solid_keeps_its_type():
    material, melted, powder = bar_under_powder()
    for dtype in (np.int64, bool):
        solid = np.where(powder | melted, 0, 1).astype(dtype)
        result = run_quietly(
            SolidificationModel(tip_speed), material.create_fields({"solid": solid})
        )
        after = result.extract("solid")
        assert after.dtype == dtype
        assert_array_equal(after, np.where(powder, 0, 1))


def test_unreached_solid_point_stays_solid_and_the_next_run_grows_from_it():
    # The island was solid before, in place of powder
    material, melted, powder, island = bar_with_island()
    solid = np.where(powder & ~island, 0, 1)
    material = material.create_fields({"solid": solid})
    with pytest.warns(UserWarning, match="1 melted points were not reached"):
        result = SolidificationModel(tip_speed)(material)
    assert_array_equal(result.extract("solid"), solid)
    assert result.extract("grain")[island][0] == 9

    # Next, the powder around the island melts, and freezes from the island outward
    z = get_positions(material.dimensions, SPACING)[:, 2]
    around = powder & ~island & (z > 37.5 * SPACING)
    liquidus_time = np.where(around, 1.0, np.nan)
    cooling_rate = np.where(around, GRADIENT * PULL_SPEED, np.nan)
    again = with_conditions(result, liquidus_time, cooling_rate)
    after = run_quietly(SolidificationModel(tip_speed), again)
    assert np.all(after.extract("grain")[around] == 9)
    assert np.all(after.extract("solid")[around] == 1)
    assert np.all(np.isfinite(after.extract("capture_time")[around]))


def test_solid_given_by_region_is_read_and_left_alone():
    material, melted, powder = bar_under_powder()
    grain = material.extract("grain")
    by_region = material.create_fields(
        {"part": np.where(powder, 2, 1)}
    ).create_regional_fields("part", {"part": [1, 2], "solid": [1, 0]})
    result = run_quietly(SolidificationModel(tip_speed), by_region)
    assert set(result.extract("grain")[melted]) == {1, 2}
    assert_array_equal(result.extract("solid"), np.where(powder, 0, 1))
    assert "solid" in result.get_fields()
    assert_array_equal(result.extract("grain")[powder], grain[powder])


def test_melted_powder_with_solid_given_by_region_is_refused():
    material, melted, powder = bar_under_powder()
    by_region = material.create_fields(
        {"part": np.where(powder | melted, 2, 1)}
    ).create_regional_fields("part", {"part": [1, 2], "solid": [1, 0]})
    with pytest.raises(ValueError, match="Give it by point"):
        run_quietly(SolidificationModel(tip_speed), by_region)


def test_warning_says_how_many_points_without_known_conditions_have_no_metal():
    material, melted, powder = bar_under_powder()
    # Powder that was liquid once and froze in a jump, which leaves no event
    melt_count = np.where(melted | powder, 1, 0)
    material = material.create_fields(
        {"melt_count": melt_count, "solid": np.where(powder, 0, 1)}
    )
    with pytest.warns(UserWarning, match="have no metal") as record:
        SolidificationModel(tip_speed)(material)
    message = next(str(w.message) for w in record if "no metal" in str(w.message))
    assert message.startswith(f"{np.sum(powder)} points were melted without known")
    assert f" {np.sum(powder)} of them have no metal" in message
    assert "past the Material" in message

    # Without powder among them, the warning is as before
    all_solid = material.create_fields({"solid": np.ones(len(melt_count))})
    with pytest.warns(UserWarning, match="without known conditions") as record:
        SolidificationModel(tip_speed)(all_solid)
    assert not any("no metal" in str(w.message) for w in record)


def test_no_grain_nucleates_in_powder_and_none_grows_from_it():
    material, melted, powder = bar_under_powder()
    with_powder = material.create_fields({"solid": np.where(powder, 0, 1)})
    model = nucleating_model(density=3.0e14)
    result = run_quietly(model, with_powder)
    grain = result.extract("grain")
    assert np.all(grain[powder] == 9)
    assert 9 not in set(grain[melted])
    assert grain.max() > 9


def test_field_of_ones_for_solid_changes_nothing():
    material, melted = melted_bar()
    model = nucleating_model()
    plain = run_quietly(model, material)
    all_solid = material.create_uniform_field("solid", 1)
    result = run_quietly(model, all_solid)
    for label in ("grain", "capture_time", "capture_undercooling"):
        assert_array_equal(result.extract(label), plain.extract(label))
    assert "solid" not in plain.get_fields()


def test_new_grains_are_numbered_after_the_largest_grain_of_the_points():
    # Without a table of the grains, and with a gap in the numbers
    material, melted = melted_bar(num_z=60, num_melted=50)
    grain = material.extract("grain")
    material = material.create_fields({"grain": np.where(grain == 2, 7, grain)})
    result = run_quietly(nucleating_model(), material)
    numbers = np.unique(result.extract("grain"))
    assert_array_equal(numbers[:3], [1, 7, 8])
    assert_array_equal(numbers[2:], 8 + np.arange(len(numbers) - 2))


def test_new_grains_get_rows_in_a_table_of_grains_without_orientations():
    material, melted = melted_bar(num_z=60, num_melted=50)
    material = material.create_regional_fields(
        "grain", {"grain": [1, 2], "phase": ["a", "b"]}
    )
    result = run_quietly(nucleating_model(), material)
    grain = result.extract("grain")
    assert np.max(grain) > 2
    assert set(result.extract_regional_field("grain")["grain"]) >= set(grain)
    assert len(result.extract("phase")) == len(grain)


def test_column_of_whole_numbers_in_the_table_of_grains_becomes_floats():
    material, melted = melted_bar(num_z=60, num_melted=50)
    material = material.create_regional_fields(
        "grain", {"grain": [1, 2], "twins": [3, 4]}
    )
    result = run_quietly(nucleating_model(), material)
    table = result.extract_regional_field("grain")
    assert table["twins"].dtype == float
    assert_array_equal(table["twins"].to_numpy()[:2], [3.0, 4.0])
    assert np.all(np.isnan(table["twins"].to_numpy()[2:]))


def with_grain_labels_of_text(material):
    labels = np.where(material.extract("grain") == 1, "a", "b")
    return material.create_fields({"grain": labels})


def test_grain_labels_of_text_work_without_nucleation():
    material, melted = melted_bar()
    result = SolidificationModel(tip_speed)(with_grain_labels_of_text(material))
    assert set(result.extract("grain")) == {"a", "b"}


def test_nucleation_needs_grain_labels_that_are_whole_numbers():
    material, melted = melted_bar(num_z=60, num_melted=50)
    with pytest.raises(ValueError, match="whole numbers as grain labels"):
        run_quietly(nucleating_model(), with_grain_labels_of_text(material))


def test_seed_changes_nucleation_with_luck_too():
    material = with_luck(melted_bar(num_z=60, num_melted=50)[0])
    grains = [
        get_grains(nucleating_model(seed=seed), material) for seed in (None, 1, 2)
    ]
    assert np.any(grains[0] != grains[1])
    assert np.any(grains[1] != grains[2])


def get_many_sites(density, spread=1.0):
    num_points, volume = 200000, SPACING**3
    model = nucleating_model(mean=5.0, spread=spread, density=density)
    luck = np.random.default_rng(0).random(num_points)
    return model._get_sites(luck, np.ones(num_points, dtype=bool), volume), num_points


def test_point_has_a_site_with_the_chance_of_one_or_more_in_its_volume():
    # One site a point on average: 63.2% of the points have one or more, not all
    (sites, _, _), num_points = get_many_sites(1.0 / SPACING**3)
    assert_allclose(len(sites) / num_points, 1 - np.exp(-1.0), atol=0.005)
    (sites, _, _), num_points = get_many_sites(0.05 / SPACING**3)
    assert_allclose(len(sites) / num_points, 1 - np.exp(-0.05), atol=0.002)


def test_undercoolings_of_the_sites_are_normally_distributed():
    from scipy.stats import kstest

    (_, undercoolings, _), _ = get_many_sites(0.2 / SPACING**3, spread=1.0)
    assert len(undercoolings) > 30000
    assert kstest(undercoolings - 5.0, "norm").pvalue > 0.001
    assert_allclose(np.mean(undercoolings), 5.0, atol=0.03)
    assert_allclose(np.std(undercoolings), 1.0, atol=0.03)


class TurnedDraws(SolidificationModel):
    """The model, with the orientations of its new grains turned as by the turn law."""

    def _get_sites(self, luck, melted, volume):
        sites, undercoolings, rotations = super()._get_sites(luck, melted, volume)
        return sites, undercoolings, TURN.rotation_matrix @ rotations


def test_turned_material_with_turned_draws_gives_the_turned_grains():
    # A nucleating model fails the turn law only because the orientations of new
    # grains are drawn in the axes of the Material. With the draws turned too, the
    # grains are the same but for single points at ties
    material = with_luck(melted_bar(num_z=20, num_melted=10, tilts=(0, 10))[0])
    inputs = dict(site_density=3e15, nucleation_undercooling=5.0, nucleation_spread=1.0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = check_model(
            SolidificationModel(tip_speed, **inputs),
            material,
            models={"turn": TurnedDraws(tip_speed, **inputs)},
            skip=["grid", "time", "repeat", "keeps_inputs", "shift", "size"],
        )
    report.assert_ok()


def test_nucleating_model_obeys_the_laws_of_a_model():
    material = with_luck(melted_bar(num_z=20, num_melted=10, tilts=(0, 10))[0])
    model = SolidificationModel(
        tip_speed, site_density=3e15, nucleation_undercooling=5.0, nucleation_spread=1.0
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = check_model(
            model,
            material,
            # The orientation of a new grain is drawn in the axes of the Material, so
            # a turned Material gets another draw of the same distribution, and not
            # the turned grains. For "grid" and "time" see the test without nucleation
            skip=["grid", "time", "turn"],
        )
    report.assert_ok()


def test_choice_between_envelopes_at_equal_depth_favors_no_direction():
    # Two envelopes that reach a point at once, one from each side along an axis of
    # the grid. The one with the lower number of the mixing wins
    rng = np.random.default_rng(0)
    sizes = (60, 50, 40)
    captured = np.column_stack([rng.integers(1, size, 20000) for size in sizes])
    for offset in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 1, 0], [1, 0, 1], [1, 1, 1]):
        ahead = _mix(*(captured + offset).T, *captured.T)
        behind = _mix(*(captured - offset).T, *captured.T)
        # Half, within four standard errors of 20000 draws
        assert abs(np.mean(ahead < behind) - 0.5) < 4 * 0.5 / np.sqrt(20000), offset


def test_mixing_is_the_same_for_the_same_places_and_takes_places_below_zero():
    first, same, other = _mix(
        *np.array([[3, -2, 7, 4, -2, 7], [3, -2, 7, 4, -2, 7], [3, -2, 7, 4, -2, 8]]).T
    )
    assert first == same
    assert first != other
    assert first >= 0


def test_point_joins_the_deepest_envelope_then_the_one_that_covers_it_most():
    best = np.full(4, -np.inf)
    nearly = 1.0e-3
    # Point 2 has three envelopes: the second is deepest by more than the tolerance.
    # Point 0 has three that are equally deep within it: the one that covers the
    # point most wins, whatever the mixed numbers say
    captured = np.array([2, 2, 2, 0, 0, 0])
    depth = np.array([1.0, 1.5, 1.0, 2.0, 2.0 + 4.0e-4, 2.0 - 4.0e-4])
    cover = np.array([9.0, 0.1, 9.0, 0.5, 0.2, 0.9])
    mixed = np.array([5, 9, 1, 1, 0, 7])
    assert_array_equal(_choose(captured, depth, cover, mixed, nearly, best), [5, 1])
    assert np.all(np.isneginf(best))
    # Equally deep and covered alike: the lowest mixed number decides
    cover = np.array([9.0, 0.1, 9.0, 0.9, 0.9 - 4.0e-4, 0.9])
    assert_array_equal(_choose(captured, depth, cover, mixed, nearly, best), [4, 1])
    # In whatever order the envelopes come
    order = np.array([5, 3, 1, 4, 0, 2])
    mixed, captured, depth, cover = (v[order] for v in (mixed, captured, depth, cover))
    chosen = _choose(captured, depth, cover, mixed, nearly, best)
    assert_array_equal(order[chosen], [4, 1])


def test_choice_between_envelopes_does_not_hang_on_the_last_digit():
    # Two grains of the same orientation side by side reach the points between
    # them at the same depth, but for rounding. Shifted by a part of a spacing in
    # time, which changes the rounding, the same points go to the same grains
    material, melted = melted_bar(tilts=(20, 20))
    model = SolidificationModel(tip_speed)
    plain = model(material).extract("grain")
    times = np.array(material.extract("liquidus_time").components)
    shifted = material.create_fields({"liquidus_time": Scalar(times + 0.1237, "pe")})
    assert_array_equal(model(shifted).extract("grain"), plain)


def random_grains(kind, seed=0):
    """
    A melt over grains of random orientation, four points wide: a flat front in a
    sheet ("2d") or a block ("3d"), or a melt pool that passes twice ("pool"), the
    second time beside the first, so that part of the first is melted again.
    """
    rng = np.random.default_rng(seed)
    dimensions = {"2d": [64, 1, 40], "3d": [16, 16, 18], "pool": [30, 24, 12]}[kind]
    spacing = 5.0e-6
    material = Material(dimensions=dimensions, spacing=[spacing] * 3)
    num_points = material.num_points
    ids = get_ids(dimensions)
    x, y, z = (ids * spacing).T
    gradient = 1.0e7
    liquidus_time = np.full((num_points, 2), np.nan)
    melt_count = np.zeros(num_points, dtype=int)
    if kind == "pool":
        speed, top = 0.2, (dimensions[2] - 1) * spacing
        for center in (9.5 * spacing, 14.5 * spacing):
            radius = np.hypot(y - center, top - z)
            inside = radius < 8 * spacing
            time = x / speed + (8 * spacing - radius) / (0.3 * speed)
            time = time + 1.0e-3 * melt_count.max()
            liquidus_time[inside, melt_count[inside]] = time[inside]
            melt_count[inside] += 1
    else:
        speed = 0.05
        inside = ids[:, 2] >= 4
        liquidus_time[inside, 0] = z[inside] / speed
        melt_count[inside] = 1
    cooling_rate = np.where(np.isfinite(liquidus_time), gradient * speed, np.nan)
    grain = np.unique(ids // 4, axis=0, return_inverse=True)[1].ravel() + 1
    angles = rng.uniform(0, 2 * np.pi, (grain.max(), 3))
    orientations = Orientation.from_euler_angles(angles)
    rotations = np.asarray(orientations.rotation_matrix)[grain - 1]
    return material.create_fields(
        {
            "grain": grain,
            "orientation": Orientation(rotations, "p"),
            "liquidus_time": Scalar(liquidus_time, "pe"),
            "cooling_rate": Scalar(cooling_rate, "pe"),
            "melt_count": melt_count,
        }
    )


def disturb(material, size, seed=7):
    """The same conditions with each number changed by about ``size`` of itself."""
    rng = np.random.default_rng(seed)
    fields = {}
    for label in ["liquidus_time", "cooling_rate"]:
        values = np.asarray(material.extract(label).components)
        noise = rng.uniform(-1, 1, values.shape)
        fields[label] = Scalar(values * (1 + size * noise), "pe")
    return material.create_fields(fields)


@pytest.mark.parametrize("kind", ["2d", "3d", "pool"])
@pytest.mark.parametrize("size", [1.0e-12, 1.0e-10])
def test_grains_do_not_hang_on_the_last_digits_of_the_conditions(kind, size):
    # Conditions from another machine, a GPU or a faster way to the same numbers
    # differ in the last digits. With envelopes that tie, as those of one grain do
    # all the time, that used to move a tenth of the melted points to another grain
    material = random_grains(kind)
    model = SolidificationModel(tip_speed)
    expected = get_grains(model, material)
    found = get_grains(model, disturb(material, size))
    melted = material.extract("melt_count") > 0
    before = material.extract("grain")
    # Grains do compete here: many points end in a grain that was not under them
    assert np.mean(expected[melted] != before[melted]) > 0.2
    assert_array_equal(found, expected)


def test_grains_with_nucleation_and_luck_do_not_hang_on_the_last_digits():
    material = random_grains("3d", seed=1)
    luck = np.random.default_rng(3).random(material.num_points)
    material = material.create_fields({"luck": luck})
    model = SolidificationModel(
        tip_speed,
        site_density=2.0e14,
        nucleation_undercooling=20.0,
        nucleation_spread=5.0,
    )
    expected = run_quietly(model, material)
    found = run_quietly(model, disturb(material, 1.0e-10))
    grain = expected.extract("grain")
    assert np.sum(grain > material.extract("grain").max()) > 20
    assert_array_equal(found.extract("grain"), grain)
    assert_array_equal(found.extract("luck"), expected.extract("luck"))


def test_grains_do_not_depend_on_the_number_of_threads():
    # A front of 1200 points, which the threads share between them in blocks
    ids = get_ids([40, 30, 8])
    melted = ids[:, 2] >= 2
    angles = np.random.default_rng(2).uniform(0, 2 * np.pi, (80, 3))
    matrices = Orientation.from_euler_angles(angles).rotation_matrix
    grain = np.unique(ids // 4, axis=0, return_inverse=True)[1].ravel() % 80
    num_threads = get_num_threads()
    results = []
    for num in (1, num_threads):
        set_num_threads(num)
        try:
            result = grow_grains(
                dimensions=[40, 30, 8],
                spacing=[5.0e-6] * 3,
                melted=melted,
                liquidus_time=ids[:, 2] * 5.0e-6 / 0.05,
                cooling_rate=np.full(len(ids), 5.0e5),
                rotations=np.asarray(matrices)[grain],
                tip_speed=tip_speed,
            )
        finally:
            set_num_threads(num_threads)
        results.append(result)
    assert np.all(results[0][0] >= 0)
    for one, many in zip(*results):
        assert_array_equal(many, one)


def grow_tracks(kind, law=tip_speed):
    """
    The number of points of each grain that has any, and the undercoolings.

    "melted again": four tracks side by side, and four across them that melt the upper
    layers again. "cold seeds": liquid that is coldest far from the solid, where seeds
    wait for the undercooling at which they start.
    """
    dimensions = [40, 30, 9]
    ids = get_ids(dimensions)
    x, y, z = ids.T
    rng = np.random.default_rng(3)
    is_lower = z < 5
    start = np.where(is_lower, y // 8 * 4e-4, 2e-3 + x // 10 * 4e-4)
    time = start + (np.where(is_lower, x, y) / 1.0 + z / 0.2) * 5.0e-6
    noise = 1.0e-7 * rng.random(len(ids))
    grain = np.unique(ids // 5, axis=0, return_inverse=True)[1].ravel()
    melted, seeds = z >= 2, {}
    if kind == "cold seeds":
        time, melted = x / 2.5 * 5.0e-6, x < 38
    cooling_rate = 5.0e5 * (1 + 0.2 * rng.random(len(ids)))
    angles = rng.uniform(0, 2 * np.pi, (grain.max() + 13, 3))
    matrices = np.asarray(Orientation.from_euler_angles(angles).rotation_matrix)
    if kind == "cold seeds":
        points = np.sort(rng.choice(np.flatnonzero(melted), 12, replace=False))
        grain[points] = grain.max() + 1 + np.arange(12)
        # The coldest wait the longest, while others grow
        undercoolings = np.linspace(60.0, 5.0, 12)
        seeds = {"seeds": points, "seed_undercoolings": undercoolings}
    crystal, _, undercooling = grow_grains(
        dimensions=dimensions,
        spacing=[5.0e-6] * 3,
        melted=melted,
        liquidus_time=time + noise,
        cooling_rate=cooling_rate,
        rotations=matrices[grain],
        tip_speed=law,
        **seeds,
    )
    num_points = np.bincount(grain[crystal[melted]])
    return num_points[num_points > 0], undercooling[melted]


@pytest.mark.parametrize(
    "kind, num_points, mean, largest",
    [
        (
            "melted again",
            [
                119,
                251,
                59,
                200,
                383,
                43,
                337,
                111,
                307,
                121,
                230,
                172,
                154,
                138,
                96,
                233,
                246,
                51,
                303,
                214,
                69,
                310,
                335,
                60,
                149,
                226,
                80,
                262,
                86,
                52,
                242,
                229,
                161,
                47,
                493,
                54,
                198,
                212,
                111,
                270,
                41,
                87,
                210,
                132,
                80,
                48,
                321,
                67,
            ],
            29.69256178391024,
            117.62451301023891,
        ),
        (
            "cold seeds",
            [
                144,
                50,
                61,
                115,
                120,
                144,
                66,
                42,
                121,
                105,
                69,
                85,
                3921,
                1507,
                1053,
                686,
                690,
                233,
                166,
                350,
                233,
                276,
                22,
                1,
            ],
            86.85168222321182,
            123.01563050028548,
        ),
    ],
)
def test_grains_of_tracks_are_those_stored(kind, num_points, mean, largest):
    # The results of the loops before they were compiled, written as arrays
    found, undercooling = grow_tracks(kind)
    assert_array_equal(found, num_points)
    assert_allclose(np.mean(undercooling), mean, rtol=1.0e-6)
    assert_allclose(np.max(undercooling), largest, rtol=1.0e-6)


@pytest.mark.parametrize("peak", [40.0, 70.0])
@pytest.mark.parametrize("kind", ["melted again", "cold seeds"])
@pytest.mark.parametrize(
    "above", [lambda part: 0.0 * part, lambda part: part**-2.0], ids=["zero", "slower"]
)
def test_law_that_decreases_is_refused(kind, peak, above):
    def law(undercooling):
        undercooling = np.asarray(undercooling)
        beyond = np.maximum(undercooling / peak, 1.0)
        speed = tip_speed(np.minimum(undercooling, peak))
        return np.where(undercooling > peak, speed * above(beyond), speed)

    with pytest.raises(ValueError, match="must not decrease with undercooling"):
        grow_tracks(kind, law)


@pytest.mark.parametrize("kind", ["melted again", "cold seeds"])
def test_law_that_holds_its_speed_but_for_rounding_is_taken(kind):
    def law(undercooling):
        speed = tip_speed(np.minimum(undercooling, 50.0))
        return speed * (1 + 1.0e-12 * np.cos(1.0e3 * np.asarray(undercooling)))

    _, undercooling = grow_tracks(kind, law)
    assert np.max(undercooling) > 50.0


@pytest.mark.parametrize("kind", ["melted again", "cold seeds"])
def test_law_with_a_dip_is_refused(kind):
    # It rises again above the dip, so a run goes through if nothing refuses it
    def law(undercooling):
        undercooling = np.asarray(undercooling)
        is_dip = (undercooling > 70.0) & (undercooling < 77.0)
        return tip_speed(undercooling) * np.where(is_dip, 0.5, 1.0)

    with pytest.raises(ValueError, match="must not decrease with undercooling"):
        grow_tracks(kind, law)


@pytest.mark.parametrize("value, match", [(np.nan, "not a number"), (np.inf, "inf")])
def test_law_without_a_speed_at_the_front_is_refused(value, match):
    def law(undercooling):
        return np.where(np.asarray(undercooling) > 70.0, value, tip_speed(undercooling))

    with pytest.raises(ValueError, match=match):
        solidification_model._LawSoFar().add_front(
            np.array([60.0, 80.0]), law([60, 80])
        )
    if np.isnan(value):
        with pytest.raises(ValueError, match=match):
            grow_tracks("melted again", law)


@pytest.mark.parametrize("kind", ["melted again", "cold seeds"])
@pytest.mark.parametrize("limit", [3.0, 70.0])
@pytest.mark.parametrize(
    "value, match", [(np.inf, "is infinite at"), (1e300, "1e.300")]
)
def test_law_that_is_too_fast_where_the_front_gets_is_refused(
    kind, limit, value, match
):
    # The time once stood still here, so the law stops a run that does not end
    end = monotonic() + 60

    def law(undercooling):
        if monotonic() > end:
            pytest.fail("the model did not stop within 60 s")
        return np.where(
            np.asarray(undercooling) > limit, value, tip_speed(undercooling)
        )

    with pytest.raises(ValueError, match=match):
        grow_tracks(kind, law)


@pytest.mark.parametrize("kind", ["melted again", "cold seeds"])
def test_infinite_speed_that_only_trial_steps_ask_for_changes_nothing(
    kind, monkeypatch
):
    class Recorded(solidification_model._LawSoFar):
        tried, reached = [], []

        def add(self, undercooling, speed):
            self.tried.append(undercooling)
            super().add(undercooling, speed)

        def add_front(self, undercoolings, speeds):
            self.reached.append(np.max(undercoolings, initial=0.0))
            super().add_front(undercoolings, speeds)

    monkeypatch.setattr(solidification_model, "_LawSoFar", Recorded)
    expected = grow_tracks(kind, tip_speed)
    limit = max(Recorded.reached)
    assert max(Recorded.tried) > limit

    def law(undercooling):
        return np.where(
            np.asarray(undercooling) > limit, np.inf, tip_speed(undercooling)
        )

    for found, wanted in zip(grow_tracks(kind, law), expected):
        assert_array_equal(found, wanted)


def test_reading_once_gives_what_the_material_gives():
    material, _ = melted_bar()
    n = material.num_points
    material = material.create_fields(
        {
            "whole": np.arange(n),
            "small": np.arange(n, dtype=np.int32),
            "single": np.linspace(0, 1, n, dtype=np.float32),
            "yes": np.arange(n) % 2 == 0,
            "name": np.array(["a", "b"])[np.arange(n) % 2],
        }
    )
    grains = np.unique(np.asarray(material.extract("grain")))
    material = material.create_regional_fields(
        "grain", {"grain": grains, "size": grains * 0.5}
    )
    read = solidification_model._ReadOnce(material)
    for label in material.get_fields().columns:
        found, expected = read.extract(label), material.extract(label)
        assert type(found) is type(expected)
        found, expected = [
            np.asarray(getattr(each, "components", each)) if label != "orientation"
            else each.rotation_matrix
            for each in (found, expected)
        ]  # fmt: skip
        assert found.dtype == expected.dtype
        assert_array_equal(found, expected)
    assert_array_equal(read.extract(["x", "size"]), material.extract(["x", "size"]))
    # What a model writes into a field that it read stays its own
    read.extract("whole")[:] = -1
    assert_array_equal(read.extract("whole"), np.arange(n))
    assert_array_equal(material.extract("whole"), np.arange(n))


def test_a_run_joins_the_tables_of_the_material_once(monkeypatch):
    material, _ = melted_bar()
    calls, join = [], Material.get_fields
    monkeypatch.setattr(
        Material, "get_fields", lambda self: calls.append(1) or join(self)
    )
    SolidificationModel(tip_speed, site_density=1e13, nucleation_undercooling=30.0)(
        material
    )
    assert len(calls) == 1


def test_pairs_of_a_law_are_compared_with_their_neighbors_in_any_order():
    law = solidification_model._LawSoFar()
    for undercooling, speed in [(50, 5.0), (90, 9.0), (70, 7.0), (70, 7.0), (60, 6.0)]:
        law.add(undercooling, speed)
    law.add(61, 6.0)
    for undercooling, speed in [(65, 5.9), (65, 7.1), (95, 8.9), (40, 5.1)]:
        with pytest.raises(ValueError, match="must not decrease"):
            law.add(undercooling, speed)
    # The last trial step may overshoot to where a law that rises has no end
    law.add(500, np.inf)


def get_jump_warnings(run):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        run()
    messages = [str(each.message) for each in caught]
    return [message for message in messages if "speed jumps" in message]


# At 70 K the law gives 0.49 m/s, and 0.0058 m/s at 30 K. The last case takes 7 times as many
# steps as the law without a jump
@pytest.mark.parametrize(
    "place, speed, num_warnings",
    [(70.0, 0.0, 0), (70.0, 2.4, 0), (70.0, 15.0, 1), (30.0, 3.0, 1)],
)
def test_warns_once_of_a_law_that_jumps(place, speed, num_warnings):
    def law(undercooling):
        slow = tip_speed(undercooling)
        return np.where(np.asarray(undercooling) > place, np.maximum(slow, speed), slow)

    messages = get_jump_warnings(lambda: grow_tracks("melted again", law))
    assert len(messages) == num_warnings
    for message in messages:
        assert f"to {speed:.3g} m/s" in message


@pytest.mark.parametrize("step_fraction", [0.05, 0.02])
def test_start_of_a_growth_law_from_an_alloy_is_no_jump(monkeypatch, step_fraction):
    # In a steep gradient the speed rises more than 10 times within 0.1% of the undercooling
    # there, but is still slow above that, so the run is no longer
    law = growth_law(ALLOYS["Ni-5Nb"], 1.0e7)
    speed, dimensions = 2.0e-4, [3, 3, 30]
    z = get_ids(dimensions)[:, 2]

    def run():
        grow_upright(
            dimensions,
            z >= 1,
            z * SPACING / speed,
            1.0e7 * speed,
            tip_speed=law,
            step_fraction=step_fraction,
        )

    assert not get_jump_warnings(run)
    # The front does reach that place
    monkeypatch.setattr(solidification_model, "_FAST", 0.0)
    assert len(get_jump_warnings(run)) == 1


def test_law_that_is_zero_everywhere_is_refused():
    with pytest.raises(ValueError, match="zero, or too low"):
        grow_tracks("melted again", lambda undercooling: 0.0 * undercooling)


def test_small_front_runs_on_few_threads_and_a_large_one_on_those_allowed():
    def count(front):
        return get_num_threads()

    most = get_num_threads()
    share_out = solidification_model._share_out
    assert share_out(count, np.zeros(10)) == 1
    assert share_out(count, np.zeros(600)) == min(2, most)
    assert share_out(count, np.zeros(10**6)) == most
    assert get_num_threads() == most
    try:
        set_num_threads(1)
        assert share_out(count, np.zeros(10**6)) == 1
    finally:
        set_num_threads(most)

    def fail(front):
        raise RuntimeError

    with pytest.raises(RuntimeError):
        share_out(fail, np.zeros(10))
    assert get_num_threads() == most


def test_loops_are_compiled_without_a_place_for_the_cache(monkeypatch):
    def refuse(cache=False, **options):
        if cache:
            raise RuntimeError("cannot cache function: no locator available")
        return lambda function: function

    monkeypatch.setattr(solidification_model, "njit", refuse)
    assert solidification_model._compile()(len) is len


def make_random_melt(seed):
    """Inputs of ``grow_grains``: another shape of the isotherms for each seed."""
    rng = np.random.default_rng(seed)
    dimensions = rng.integers(3, [26, 22, 14])
    spacing = rng.choice([2.0e-6, 2.5e-6, 5.0e-6], 3)
    ids = get_ids(dimensions)
    x, y, z = (ids * spacing).T
    direction = rng.normal(size=3)
    time = [
        (ids * spacing) @ direction / np.linalg.norm(direction),
        # Tracks side by side, both sides of a track, and no gradient at all
        ids[:, 1] // 5 * 1.0e-4 + x + z / 3,
        z - np.abs(y - y.mean()),
        np.zeros(len(ids)),
    ][seed % 4] / 0.5
    if seed % 3 == 0:
        time = time + 2.0e-6 * rng.random(len(ids))
    melted = rng.random(len(ids)) < 0.95
    # Some crystals lie along the axes, so that several of their corners are level
    angles = rng.uniform(0, 2 * np.pi, (40, 3))
    angles[::3] = np.pi / 4 * rng.integers(0, 3, (len(angles[::3]), 3))
    matrices = np.asarray(Orientation.from_euler_angles(angles).rotation_matrix)
    seeds = rng.choice(np.flatnonzero(melted), 10)
    return dict(
        dimensions=dimensions,
        spacing=spacing,
        melted=melted,
        liquidus_time=time,
        cooling_rate=1.0e6 * (1 + 0.3 * rng.random(len(ids))),
        rotations=matrices[(ids // 3 @ [1, 7, 49]) % 40],
        tip_speed=tip_speed,
        seeds=seeds,
        seed_undercoolings=rng.choice([0.0, 10.0, 25.0], len(seeds)),
        sharing_distance=[0.0, 5.0e-7][seed % 2],
    )


def stored(name):
    """A case that was found by trying many, with its numbers as they were."""
    with np.load(Path(__file__).parent / "solidification_gpu_cases.npz") as file:
        fields = {
            key[len(name) + 1 :]: file[key] for key in file if key.startswith(name)
        }
    rotations = fields.pop("rotations")[fields.pop("grain")]
    fields["step_fraction"] = float(fields["step_fraction"])
    return {**fields, "rotations": rotations, "tip_speed": tip_speed}


def make_flat_columns():
    """
    Columns that freeze at random times, each nearly at once, with all crystals along
    the axes. Where two neighbors of a column freeze together, one axis of its crystal
    lies exactly across the slope of the liquidus time, which is next to nothing.
    """
    ids = get_ids([6, 6, 4])
    time = np.random.default_rng(287).random((6, 6)).round(2)
    return dict(
        dimensions=[6, 6, 4],
        spacing=[1.0e-6] * 3,
        melted=ids[:, 2] > 0,
        liquidus_time=1.0e-4 * time[ids[:, 0], ids[:, 1]] + 2.0e-12 * ids[:, 2],
        cooling_rate=np.full(len(ids), 1.0e6),
        rotations=np.broadcast_to(np.eye(3), (len(ids), 3, 3)),
        tip_speed=lambda undercooling: 1.0e-5 * undercooling**2,
    )


def test_corner_that_never_moves_ahead_is_no_division_by_zero():
    melt = make_flat_columns()
    _, capture_time, _ = grow_grains(**melt)
    assert np.all(np.isfinite(capture_time[melt["melted"]]))


@pytest.mark.parametrize("start", [0.0, 1.0e5])
@pytest.mark.parametrize("melt", [*range(8), "zero_corner", "rounding", "columns"])
def test_envelope_is_looked_at_before_it_can_reach_something_new(
    monkeypatch, melt, start
):
    # Every envelope is looked at, and put at the largest size at which it is left alone.
    # Then another look must still find nothing new, also if nothing holds it back any
    # more. Late times have few digits left for the small differences between them, and
    # envelopes that are made smaller do not cover the points that their centers are in
    if melt == "columns":
        melt = make_flat_columns()
    else:
        melt = stored(melt) if isinstance(melt, str) else make_random_melt(melt)
    melt["liquidus_time"] = melt["liquidus_time"] + start
    share_out, num_compared = solidification_model._share_out, []
    quiet_size = solidification_model._QUIET_SIZE

    def find_pairs(front, time, soon, points):
        """Which envelopes reach which points, and the front that is left."""
        most = solidification_model._MOST_REACHED * len(front)
        reached = solidification_model._Reached.make(most)
        args = front.copy(), time, soon, points, reached
        num, num_left, _ = share_out(solidification_model._find_reached, *args)
        pairs = set(zip(reached.captors[:num], reached.captured[:num]))
        return pairs, args[0][:num_left]

    def copy(points, **changes):
        names = ("state", "covered", "tip_time", "kept")
        copies = {name: getattr(points, name).copy() for name in names}
        return points._replace(**copies, **changes)

    def look_again(front, points):
        points.kept[front, quiet_size] = -1.0
        points.covered[front] = 0

    def compare(loop, front, *args):
        if loop is solidification_model._find_reached:
            time, soon, points, _ = args
            for part in (1.0, 0.3):
                first = copy(points, sizes=part * points.sizes)
                look_again(front, first)
                known, left = find_pairs(front, time, soon, first)
                if len(left) == 0:
                    continue
                limits = first.kept[left, quiet_size]
                can_grow = (limits > first.sizes[left]) & np.isfinite(limits)
                first.sizes[left[can_grow]] = limits[can_grow]
                num_compared.append(np.sum(can_grow))
                for sharing_distance in (points.sharing_distance, np.inf):
                    alone = copy(first, sharing_distance=sharing_distance)
                    again = copy(first, sharing_distance=sharing_distance)
                    look_again(left, again)
                    left_alone, _ = find_pairs(left, time, soon, alone)
                    looked_at, _ = find_pairs(left, time, soon, again)
                    assert left_alone <= looked_at <= left_alone | known
        return share_out(loop, front, *args)

    monkeypatch.setattr(solidification_model, "_share_out", compare)
    grow_grains(**melt)
    assert sum(num_compared) > 100


@pytest.mark.parametrize("seed", range(24))
def test_envelopes_that_are_left_alone_have_reached_nothing_new(monkeypatch, seed):
    melt = make_random_melt(seed)
    share_out = solidification_model._share_out

    def look_at_all(loop, front, *args):
        if loop is solidification_model._find_reached:
            points = args[2]
            quiet_size = points.kept[:, solidification_model._QUIET_SIZE]
            quiet_size[front] = -1.0
            points.covered[front] = 0
        return share_out(loop, front, *args)

    found = grow_grains(**melt)
    monkeypatch.setattr(solidification_model, "_share_out", look_at_all)
    for each, expected in zip(found, grow_grains(**melt)):
        assert_array_equal(each, expected)
    assert np.isfinite(found[1]).sum() > 20


def test_seed_that_is_given_twice_grows_once():
    melt = make_random_melt(4)
    seeds, undercoolings = melt["seeds"], melt["seed_undercoolings"]
    expected = grow_grains(**melt)
    melt.update(seeds=np.repeat(seeds, 2), seed_undercoolings=np.repeat(undercoolings, 2))  # fmt: skip
    for each, other in zip(grow_grains(**melt), expected):
        assert_array_equal(each, other)


def test_every_bit_of_the_liquid_neighbors_has_its_place():
    # The loop over the front takes a bit apart by a product that wraps around
    for place in range(32):
        product = (1 << place) * int(_DE_BRUIJN) % 2**32
        assert _PLACE_OF_BIT[product >> 27] == place
    assert_array_equal(_OFFSETS[_OPPOSITE], -_OFFSETS)


def test_origin_at_half_a_spacing_goes_up_for_every_block_of_a_grid():
    # A block cut out higher up has its origin at a half but for rounding
    for spacing in (1.0e-6, 2.5e-6, 5.0e-6):
        for start in (0.5, -3.5, 0.25, 0.0):
            first = Material(
                dimensions=[2, 2, 2],
                spacing=[spacing] * 3,
                origin=[start * spacing] * 3,
            )
            for layers in range(60):
                block = Material(
                    dimensions=[2, 2, 2],
                    spacing=first.spacing,
                    origin=first.origin + np.multiply([0, layers, 3 * layers], spacing),
                )
                moved = _get_origin(block) - _get_origin(first)
                assert_array_equal(moved, [0, layers, 3 * layers])
    assert_array_equal(_get_origin(first), [0, 0, 0])


def crop(material, start, stop):
    """The block of the Material from ``start`` up to ``stop``, with its origin."""
    dimensions = np.asarray(material.dimensions)
    ids = get_ids(dimensions)
    inside = np.all((ids >= start) & (ids < stop), axis=1)
    block = Material(
        dimensions=np.subtract(stop, start),
        spacing=material.spacing,
        origin=material.origin + np.multiply(start, material.spacing),
    )
    fields = {}
    for label in ["grain", "orientation", "liquidus_time", "cooling_rate"]:
        values = material.extract(label)
        fields[label] = values[inside]
    return block.create_fields(fields), inside


def with_last_conditions(material, origin=(0.0, 0.0, 0.0)):
    """The Material with only the last freezing of each point, at this origin."""
    fields = {"grain": material.extract("grain")}
    fields["orientation"] = material.extract("orientation")
    for label in ["liquidus_time", "cooling_rate"]:
        last = np.nanmax(material.extract(label).components, axis=1)
        fields[label] = Scalar(last[:, np.newaxis], "pe")
    moved = Material(
        dimensions=material.dimensions,
        spacing=material.spacing,
        origin=np.multiply(origin, material.spacing),
    )
    return moved.create_fields(fields)


@pytest.mark.parametrize("kind", ["2d", "pool"])
@pytest.mark.parametrize("origin", [(0, 0, 0), (0.5, 0.5, 0.5), (-2.5, 7, 1.5)])
def test_block_cut_out_of_the_material_gives_the_grains_of_the_whole(kind, origin):
    # As Hot Swap runs the model: on the melt with a layer of points around it. The
    # choice between equal envelopes is made from places in the whole Material. An
    # origin at half a spacing is rounded alike for the whole and for the block
    material = with_last_conditions(random_grains(kind), origin)
    melted = np.isfinite(material.extract("liquidus_time").components[:, 0])
    dimensions = np.asarray(material.dimensions)
    ids = get_ids(dimensions)
    start = np.maximum(ids[melted].min(axis=0) - 1, 0)
    stop = np.minimum(ids[melted].max(axis=0) + 2, dimensions)
    assert np.any(start > 0) and np.any(start % 2 == 1)
    block, inside = crop(material, start, stop)
    model = SolidificationModel(tip_speed)
    whole = get_grains(model, material)
    part = get_grains(model, block)
    assert_array_equal(part, whole[inside])


def with_noisy_conditions(material, melted, liquidus_time, cooling_rate, size):
    noise = np.random.default_rng(77).uniform(-1, 1, material.num_points)
    liquidus_time = np.where(melted, liquidus_time * (1 + size * noise), np.nan)
    cooling_rate = np.where(melted, cooling_rate, np.nan)
    return material.create_fields(
        {
            "liquidus_time": Scalar(liquidus_time[:, np.newaxis], "pe"),
            "cooling_rate": Scalar(cooling_rate[:, np.newaxis], "pe"),
        }
    )


def mirrored_pool(size=0.0):
    """
    A melt pool over grains that are mirror images of each other across its middle:
    every tip on one side has a twin on the other that is level with it.
    """
    dimensions = np.array([24, 25, 12])
    spacing, speed, middle = 5.0e-6, 0.2, 12
    material = Material(dimensions=dimensions, spacing=[spacing] * 3)
    ids = get_ids(dimensions)
    x, y, z = (ids * spacing).T
    radius = np.hypot(y - middle * spacing, (dimensions[2] - 1) * spacing - z)
    melted = radius < 9 * spacing
    liquidus_time = x / speed + (9 * spacing - radius) / (0.3 * speed)
    side = np.abs(ids[:, 1] - middle)
    cells = np.column_stack([ids[:, 0] // 4, (side + 2) // 4, ids[:, 2] // 4])
    cell = np.unique(cells, axis=0, return_inverse=True)[1].ravel()
    angles = np.random.default_rng(0).uniform(0, 2 * np.pi, (cell.max() + 1, 3))
    rotations = np.asarray(Orientation.from_euler_angles(angles).rotation_matrix)[cell]
    mirror = np.diag([1.0, -1.0, 1.0])
    right = ids[:, 1] > middle
    rotations[right] = mirror @ rotations[right] @ mirror
    grain = np.unique(rotations.reshape(-1, 9), axis=0, return_inverse=True)[1]
    material = material.create_fields(
        {"grain": grain.ravel() + 1, "orientation": Orientation(rotations, "p")}
    )
    cooling_rate = 1.0e7 * speed
    return with_noisy_conditions(material, melted, liquidus_time, cooling_rate, size)


@pytest.mark.parametrize("size", [1.0e-14, 1.0e-10])
def test_grains_that_lead_together_do_not_hang_on_the_last_digits(size):
    # Two grains whose tips are level both lead: rounding does not pick one. And
    # of two points that cool together, neither waits for the next time step
    model = SolidificationModel(tip_speed)
    expected = get_grains(model, mirrored_pool())
    found = get_grains(model, mirrored_pool(size))
    assert_array_equal(found, expected)


def diagonal_melt(size=0.0):
    """
    A sheet that cools along its diagonal, over crystals of which most have their
    axes along the grid: two of their corners lead level.
    """
    dimensions = np.array([28, 1, 28])
    spacing, speed = 5.0e-6, 0.05
    material = Material(dimensions=dimensions, spacing=[spacing] * 3)
    ids = get_ids(dimensions)
    melted = ids[:, 0] + ids[:, 2] >= 8
    liquidus_time = (ids[:, 0] + ids[:, 2]) * spacing / np.sqrt(2) / speed
    cell = np.unique((ids[:, 0] - ids[:, 2] + 28) // 4, return_inverse=True)[1].ravel()
    turns = [
        np.eye(3),
        rotation("y", 90),
        rotation("x", 90),
        rotation("z", 90),
        rotation("y", 20),
        rotation("y", -25),
    ]
    chosen = np.random.default_rng(1).integers(0, len(turns), cell.max() + 1)
    rotations = np.array(turns)[chosen][cell]
    material = material.create_fields(
        {"grain": cell + 1, "orientation": Orientation(rotations, "p")}
    )
    cooling_rate = 1.0e7 * speed
    return with_noisy_conditions(material, melted, liquidus_time, cooling_rate, size)


def test_level_corners_do_not_hang_on_the_last_digits():
    model = SolidificationModel(tip_speed)
    expected = get_grains(model, diagonal_melt())
    found = get_grains(model, diagonal_melt(1.0e-10))
    assert_array_equal(found, expected)


@pytest.mark.parametrize("nucleating", [False, True])
@pytest.mark.parametrize("size", [1.0e-12, 1.0e-10])
def test_melt_without_a_gradient_does_not_hang_on_the_last_digits(size, nucleating):
    # All of the melt cools at once and grows from the grains around it
    material = random_grains("3d")
    melted = material.extract("melt_count") > 0
    fields = {
        "liquidus_time": Scalar(np.where(melted, 1.0e-3, np.nan)[:, None], "pe"),
        "cooling_rate": Scalar(np.where(melted, 1.0e5, np.nan)[:, None], "pe"),
    }
    material = material.create_fields(fields).remove_field("melt_count")
    more = {}
    if nucleating:
        more = dict(
            site_density=2.0e14,
            nucleation_undercooling=20.0,
            nucleation_spread=5.0,
            seed=5,
        )
    model = SolidificationModel(tip_speed, **more)
    expected = get_grains(model, material)
    found = get_grains(model, disturb(material, size))
    if nucleating:
        assert np.sum(expected > material.extract("grain").max()) > 20
    assert_array_equal(found, expected)


def widen_beside_a_tilted_grain(sharing_distance, spacing, tilt=30):
    """
    Lean in degrees of the boundary of an aligned grain and one that leans away.

    At 2e6 K/m and a tilt of 30 degrees the second trails by 0.63 micrometres.
    """
    width, height = 100.0e-6, 150.0e-6
    dimensions = [int(round(width / spacing)), 2, int(round(height / spacing))]
    num_points = int(np.prod(dimensions))
    x, _, z = get_positions(dimensions, spacing).T
    column = (x > 0.5 * width - 0.5 * spacing).astype(int)
    crystal, _, _ = grow_grains(
        dimensions,
        [spacing] * 3,
        melted=z > 0.5 * spacing,
        liquidus_time=z / PULL_SPEED,
        cooling_rate=np.full(num_points, 2.0e6 * PULL_SPEED),
        rotations=np.array([np.eye(3), rotation("y", tilt)])[column],
        tip_speed=tip_speed,
        sharing_distance=sharing_distance,
    )
    grain = column[crystal].reshape(dimensions)
    width_of_left = (grain == 0).sum(axis=0).mean(axis=0) * spacing
    z = np.arange(dimensions[2]) * spacing
    steady = (z > 0.2 * height) & (z < 0.95 * height)
    steady &= width_of_left < width - 2 * spacing
    slope = np.polyfit(z[steady], width_of_left[steady], 1)[0]
    return np.rad2deg(np.arctan(slope))


def get_trailing_distance(tilt, gradient=2.0e6):
    needed = undercooling_for(PULL_SPEED / np.cos(np.deg2rad(tilt)))
    return (needed - undercooling_for(PULL_SPEED)) / gradient


def test_grain_that_trails_by_less_than_the_distance_keeps_part_of_the_opening():
    distance = get_trailing_distance(30)
    leans = [
        widen_beside_a_tilted_grain(part * distance, 2.0e-6) for part in (0, 0.5, 1.1)
    ]
    # The leader fills less of the opening the larger the distance is
    assert leans[0] > leans[1] > leans[2] > 0.0
    assert leans[0] - leans[2] > 4.0
    # Where two grains grow toward each other there is no opening to share
    lean = widen_beside_a_tilted_grain(1.1 * distance, 2.0e-6, tilt=-30)
    assert_allclose(lean, 0.0, atol=0.5)


def test_sharing_distance_is_a_length_and_not_a_number_of_points():
    distance = 1.1 * get_trailing_distance(30)
    coarse = widen_beside_a_tilted_grain(distance, 2.0e-6)
    fine = widen_beside_a_tilted_grain(distance, 1.0e-6)
    assert_allclose(fine, coarse, atol=2.0)
    # The same number of points on the finer grid is half the distance, and does less
    assert widen_beside_a_tilted_grain(0.5 * distance, 1.0e-6) > fine + 2.5


def test_point_joins_the_envelope_that_covers_it_most_within_the_sharing_distance():
    best = np.full(1, -np.inf)
    captured = np.zeros(3, dtype=int)
    depth, cover = np.array([2.0, 1.8, 1.0]), np.array([0.1, 0.5, 0.9])
    mixed = np.arange(3)
    for distance, expected in [(0.0, 0), (0.1, 0), (0.3, 1), (1.5, 2)]:
        chosen = _choose(captured, depth, cover, mixed, 1.0e-6, best, distance)
        assert_array_equal(chosen, [expected])


@pytest.mark.parametrize("kind", ["2d", "3d", "pool"])
def test_sharing_distance_of_zero_changes_nothing_and_a_larger_one_moves_boundaries(
    kind,
):
    material = random_grains(kind)
    plain = run_quietly(SolidificationModel(tip_speed), material)
    # A distance below that which counts as none anyway is as good as zero
    for distance in (0, 1.0e-12):
        model = SolidificationModel(tip_speed, sharing_distance=distance)
        found = run_quietly(model, material)
        for label in ("grain", "capture_time", "capture_undercooling"):
            assert_array_equal(found.extract(label), plain.extract(label))
    model = SolidificationModel(tip_speed, sharing_distance=5.0e-7)
    moved = get_grains(model, material) != plain.extract("grain")
    assert np.mean(moved[material.extract("melt_count") > 0]) > 0.02


@pytest.mark.parametrize("kind", ["2d", "3d", "pool"])
def test_grains_that_share_do_not_hang_on_the_last_digits(kind):
    material = random_grains(kind)
    model = SolidificationModel(tip_speed, sharing_distance=5.0e-7)
    expected = get_grains(model, material)
    assert_array_equal(get_grains(model, disturb(material, 1.0e-10)), expected)


def test_sharing_distance_changes_nothing_without_a_thermal_gradient():
    # All the liquid cools at once, so no grain is ahead of another
    dimensions = [12, 12, 12]
    material = random_grains("3d")
    rotations = np.asarray(material.extract("orientation").rotation_matrix)
    num_points = int(np.prod(dimensions))
    results = [
        grow_grains(
            dimensions,
            [5.0e-6] * 3,
            melted=get_ids(dimensions)[:, 2] >= 4,
            liquidus_time=np.zeros(num_points),
            cooling_rate=np.full(num_points, 1.0e6),
            rotations=rotations[:num_points],
            tip_speed=tip_speed,
            sharing_distance=distance,
        )
        for distance in (0.0, 1.0e-6)
    ]
    for shared, plain in zip(results[1], results[0]):
        assert_array_equal(shared, plain)


def test_model_with_a_sharing_distance_obeys_the_laws_of_a_model():
    material, _ = melted_bar(num_z=20, num_melted=10, tilts=(0, 10))
    model = SolidificationModel(tip_speed, sharing_distance=1.0e-6)
    # For "grid" and "time" see the test without a sharing distance
    check_model(model, material, skip=["grid", "time"]).assert_ok()


def test_point_that_two_grains_reach_together_goes_to_the_one_that_covers_it_most():
    # Two grains side by side with a column between them that cools much later, so
    # that both have grown over its points when these reach the liquidus. Neither
    # gets there first, and only the choice between envelopes decides. The left
    # one is turned about the direction of cooling: it leads, but reaches sideways
    # with an edge. The right one trails, and reaches sideways with a corner
    dimensions, spacing = [3, 1, 4], 2.0e-6
    ids = get_ids(dimensions)
    x, z = ids[:, 0], ids[:, 2]
    turned, tilted = rotation("z", 45), rotation("x", 10)
    seeds = np.nonzero((x != 1) & (z == 0))[0]
    for part, winner in [(0.0, 0), (1.5, 2)]:
        crystal, _, _ = grow_grains(
            dimensions,
            [spacing] * 3,
            melted=np.ones(len(ids), dtype=bool),
            liquidus_time=(z + 40.0 * (x == 1)) * spacing / PULL_SPEED,
            cooling_rate=np.full(len(ids), 2.0e6 * PULL_SPEED),
            rotations=np.where((x < 1)[:, None, None], turned, tilted),
            tip_speed=tip_speed,
            seeds=seeds,
            sharing_distance=part * get_trailing_distance(10),
        )
        assert_array_equal(x[crystal[x == 1]], winner)


@pytest.mark.parametrize("distance", [-1.0e-7, np.nan, np.inf, None, "1e-7"])
def test_sharing_distance_that_is_not_a_length_is_refused(distance):
    with pytest.raises(ValueError, match="sharing_distance must be a length in m"):
        SolidificationModel(tip_speed, sharing_distance=distance)


def test_warns_of_a_sharing_distance_in_micrometres():
    material, _ = melted_bar(num_z=20, num_melted=10)
    with pytest.warns(UserWarning, match="longer than the longest side"):
        SolidificationModel(tip_speed, sharing_distance=0.3)(material)
    with warnings.catch_warnings(record=True) as shown:
        warnings.simplefilter("always")
        SolidificationModel(tip_speed, sharing_distance=3.0e-7)(material)
    assert not [w for w in shown if "sharing_distance" in str(w.message)]

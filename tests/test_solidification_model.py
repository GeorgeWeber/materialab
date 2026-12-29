"""SolidificationModel against growth shapes and speeds with known answers."""

import numpy as np
import pytest
from materialite import Material
from materialite.model_laws import check_model
from materialite.models.solidification_model import SolidificationModel, grow_grains
from materialite.tensor import Orientation, Scalar
from numpy.testing import assert_allclose, assert_array_equal

# The tip speed law of the convolution models: v = A * undercooling ** B
A, B = 1.09e-10, 5.23
SPACING = 2.5e-6
GRADIENT = 1.0e5
PULL_SPEED = 0.05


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


def get_positions(dimensions, spacing):
    ids = np.unravel_index(np.arange(np.prod(dimensions)), dimensions)
    return np.column_stack(ids) * spacing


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


def get_front_undercooling(tilt, spacing):
    _, positions, _, undercooling = grow_columns(
        [tilt], spacing, width=6 * spacing, height=300.0e-6, num_y=6, gradient=2.0e6
    )
    z = positions[:, 2]
    steady = (z > 0.6 * z.max()) & (z < 0.95 * z.max())
    return undercooling[steady].mean()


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


@pytest.mark.parametrize("tilt", [0, 30])
def test_front_settles_at_the_undercooling_that_keeps_up_with_the_isotherms(tilt):
    # A grain tilted from the gradient must grow faster along its <100> to keep up
    expected = undercooling_for(PULL_SPEED / np.cos(np.deg2rad(tilt)))
    coarse = get_front_undercooling(tilt, 2.5e-6)
    fine = get_front_undercooling(tilt, 1.25e-6)

    assert_allclose(coarse, expected, rtol=0.08)
    assert_allclose(fine, expected, rtol=0.04)
    assert abs(fine - expected) < abs(coarse - expected)


def test_boundary_between_like_grains_grows_straight_up():
    assert_allclose(get_boundary_angle(0, 0), 0.0, atol=0.1)


@pytest.mark.parametrize("tilt", [30, -30], ids=["diverging", "converging"])
def test_better_aligned_grain_overgrows_its_neighbor(tilt):
    # The aligned grain grows ahead of the tilted one, and sideways over it
    angle = get_boundary_angle(0, tilt)
    assert 8.0 < angle < 20.0
    # The mirror image leans the other way by as much
    assert_allclose(get_boundary_angle(-tilt, 0), -angle, atol=0.5)


@pytest.mark.parametrize("tilts", [(0, 30), (0, -30)])
def test_boundary_angle_does_not_depend_on_the_grid(tilts):
    coarse = get_boundary_angle(*tilts, spacing=2.5e-6)
    fine = get_boundary_angle(*tilts, spacing=1.25e-6)
    assert_allclose(fine, coarse, atol=1.0)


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
    material = material.create_fields(
        {
            "grain": grain,
            "orientation": Orientation(rotations, "p"),
            "liquidus_time": Scalar(liquidus_time[:, np.newaxis], "pe"),
            "cooling_rate": Scalar(cooling_rate[:, np.newaxis], "pe"),
        }
    )
    return material, melted


def test_melt_takes_the_grains_and_orientations_under_it():
    material, melted = melted_bar()
    result = SolidificationModel(tip_speed)(material)

    grain = np.asarray(result.extract("grain"))
    before = np.asarray(material.extract("grain"))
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

    capture_time = np.asarray(result.extract("capture_time"))
    undercooling = np.asarray(result.extract("capture_undercooling"))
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


def test_melt_with_no_solid_around_it_stays_liquid_and_warns():
    material, melted = melted_bar(num_z=10, num_melted=10)
    assert np.all(melted)
    with pytest.warns(UserWarning, match="not reached by any grain"):
        result = SolidificationModel(tip_speed)(material)
    assert_array_equal(result.extract("grain"), -1)


def test_material_that_did_not_melt_is_returned_as_it_was():
    material, _ = melted_bar()
    nothing = np.full((material.num_points, 1), np.nan)
    material = material.create_fields(
        {"liquidus_time": Scalar(nothing, "pe"), "cooling_rate": Scalar(nothing, "pe")}
    )
    result = SolidificationModel(tip_speed)(material)
    assert_array_equal(result.extract("grain"), material.extract("grain"))
    assert_allclose(
        result.extract("orientation").rotation_matrix,
        material.extract("orientation").rotation_matrix,
    )


def test_needs_the_solidification_conditions():
    material, _ = melted_bar()
    with pytest.raises(Exception):
        SolidificationModel(tip_speed)(material.remove_field("cooling_rate"))


def test_obeys_the_laws_of_a_model():
    material, _ = melted_bar(num_z=24, num_melted=16)
    report = check_model(
        SolidificationModel(tip_speed),
        material,
        models={"time": SolidificationModel(tip_speed, step_fraction=0.1)},
        # A refined grid has steps in liquidus time in place of a slope. The finer
        # grid is checked with test_boundary_angle_does_not_depend_on_the_grid
        skip=["grid"],
    )
    report.assert_ok()

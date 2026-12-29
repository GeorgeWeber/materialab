import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.spatial import cKDTree

from materialite import Material, Orientation
from materialite.structure import (
    _chance_within,
    _symmetry,
    component_fraction,
    describe_grains,
    disorientation,
    fiber_fraction,
    find_grains,
    grain_boundaries,
    mean_intercepts,
    pole_figure,
    texture_index,
)


def blocks(dimensions, block, spacing=(1, 1, 1)):
    """Material cut into boxes with ``block`` points per side, numbered as grains."""
    material = Material(dimensions=dimensions, spacing=spacing)
    ids = material.fields[["x_id", "y_id", "z_id"]].to_numpy() // block
    counts = -(-np.array(dimensions) // block)
    grain = (ids[:, 0] * counts[1] + ids[:, 1]) * counts[2] + ids[:, 2]
    return material.create_fields({"grain": grain})


def periodic_voronoi(rng, size, num_grains):
    """Voronoi grains that continue across the faces, from seeds placed at random."""
    material = Material(dimensions=[size] * 3)
    points = material.fields[["x", "y", "z"]].to_numpy() + 0.5
    seeds = rng.random((num_grains, 3)) * size
    grain = cKDTree(seeds, boxsize=size).query(points)[1]
    return material.create_fields({"grain": grain})


def with_orientations(material, orientations, label="grain"):
    grains = np.unique(material.extract(label))
    return material.create_regional_fields(
        label, pd.DataFrame({label: grains, "orientation": orientations})
    )


def about(axis, degrees):
    return Orientation.from_axis_angle(axis, np.radians(degrees))


# Grains


def test_symmetry_groups():
    for unit_cell, number in [("cubic", 24), ("hexagonal", 12)]:
        group = _symmetry(unit_cell)
        assert len(group) == number
        assert_allclose(
            group @ group.transpose(0, 2, 1),
            np.tile(np.eye(3), (number, 1, 1)),
            atol=1e-12,
        )
        assert_allclose(np.linalg.det(group), 1.0)
        # All different, and the product of any two is in the group again
        flat = np.round(group.reshape(number, 9), 9)
        assert len(np.unique(flat, axis=0)) == number
        products = np.round(np.einsum("aij, bjk -> abik", group, group), 9).reshape(
            -1, 9
        )
        assert len(np.unique(np.vstack([flat, products]), axis=0)) == number
    with pytest.raises(ValueError, match="unit cell"):
        _symmetry("triclinic")


def test_boxes_have_known_size_and_shape():
    # Boxes of 4 x 6 x 12 points with spacing 0.5, 1, 0.25: sides 2, 6, 3
    material = blocks([8, 12, 24], [4, 6, 12], spacing=[0.5, 1.0, 0.25])

    grains = describe_grains(material, "grain")

    assert_array_equal(grains["grain"], np.arange(8))
    assert_array_equal(grains["num_points"], 288)
    assert_allclose(grains["volume"], 36.0)
    assert_allclose(grains["diameter"], (6.0 * 36.0 / np.pi) ** (1.0 / 3.0))
    # A box with side L has the second moment L^2 / 12, an ellipsoid with axis L has L^2 / 20
    scale = np.sqrt(20.0 / 12.0)
    assert_allclose(grains["axis_1"], 6.0 * scale)
    assert_allclose(grains["axis_2"], 3.0 * scale)
    assert_allclose(grains["axis_3"], 2.0 * scale)
    assert_allclose(grains["aspect_ratio"], 1.0 / 3.0)
    assert_allclose(
        np.abs(grains[["long_x", "long_y", "long_z"]]),
        np.tile([0, 1, 0], (8, 1)),
        atol=1e-12,
    )
    assert grains["on_border"].all()


def test_tilted_ellipsoid():
    # An ellipsoid with axes 40, 24, 16 and its long axis along [1, 1, 0]
    material = Material(dimensions=[48, 48, 48])
    points = material.fields[["x", "y", "z"]].to_numpy() - 23.5
    axes = np.array([[1, 1, 0], [-1, 1, 0], [0, 0, np.sqrt(2)]]) / np.sqrt(2)
    inside = (((points @ axes.T) / [20.0, 12.0, 8.0]) ** 2).sum(axis=1) <= 1.0
    material = material.create_fields({"grain": inside.astype(int)})

    grain = describe_grains(material, "grain").iloc[1]

    assert not grain["on_border"]
    assert grain["volume"] == pytest.approx(4.0 / 3.0 * np.pi * 20 * 12 * 8, rel=0.01)
    assert grain["diameter"] == pytest.approx(
        2.0 * (20 * 12 * 8) ** (1.0 / 3.0), rel=0.01
    )
    assert_allclose(
        grain[["axis_1", "axis_2", "axis_3"]].to_numpy(float),
        [40.0, 24.0, 16.0],
        rtol=0.01,
    )
    assert grain["aspect_ratio"] == pytest.approx(0.4, rel=0.02)
    long_axis = grain[["long_x", "long_y", "long_z"]].to_numpy(float)
    assert abs(long_axis @ axes[0]) == pytest.approx(1.0, abs=1e-4)


def test_grain_across_periodic_face():
    material = blocks([12, 12, 12], [4, 12, 12])
    shifted = material.create_fields(
        {
            "grain": np.roll(
                material.extract("grain").reshape(12, 12, 12), 2, axis=0
            ).ravel()
        }
    )

    whole = describe_grains(material, "grain", periodic=True)
    across = describe_grains(shifted, "grain", periodic=True)
    cut = describe_grains(shifted, "grain")

    columns = ["volume", "diameter", "axis_1", "axis_2", "axis_3", "aspect_ratio"]
    assert_allclose(across[columns], whole[columns])
    assert not across["on_border"].any()
    # Without periodicity, the grain across the face is two pieces far apart
    assert cut["axis_1"].max() > 1.4 * whole["axis_1"].max()
    assert cut["on_border"].all()


def test_flat_material_is_described_in_its_plane():
    material = blocks([20, 30, 1], [10, 30, 1], spacing=[1.0, 1.0, 5.0])

    grains = describe_grains(material, "grain")

    assert_allclose(grains["volume"], 300.0)
    assert_allclose(grains["diameter"], 2.0 * np.sqrt(300.0 / np.pi))
    # A rectangle with side L has the second moment L^2 / 12, an ellipse with axis L has L^2 / 16
    assert_allclose(grains["axis_1"], 30.0 * np.sqrt(16.0 / 12.0))
    assert_allclose(grains["axis_2"], 10.0 * np.sqrt(16.0 / 12.0))
    assert_allclose(grains["axis_3"], 0.0, atol=1e-12)
    assert_allclose(grains["aspect_ratio"], 1.0 / 3.0)


def test_description_can_become_regional_fields():
    material = blocks([8, 8, 8], [4, 4, 4])

    material = material.create_regional_fields(
        "grain", describe_grains(material, "grain")
    )

    assert_allclose(material.extract("diameter"), (6.0 * 64.0 / np.pi) ** (1.0 / 3.0))


def test_voronoi_grain_sizes():
    # Mean volume is exact. The scatter of Poisson-Voronoi volumes is known from
    # simulations: standard deviation 0.42 of the mean.
    material = periodic_voronoi(np.random.default_rng(0), 64, 800)

    grains = describe_grains(material, "grain", periodic=True)

    assert len(grains) == 800
    assert grains["volume"].mean() == pytest.approx(64**3 / 800)
    assert grains["volume"].std() / grains["volume"].mean() == pytest.approx(
        0.42, abs=0.03
    )
    assert grains["aspect_ratio"].between(0.2, 1.0).all()
    # No direction is preferred
    long_axes = grains[["long_x", "long_y", "long_z"]].to_numpy()
    assert_allclose((long_axes**2).mean(axis=0), 1.0 / 3.0, atol=0.04)


def test_intercepts_of_layers():
    # Layers 3 points thick along z, with spacing 0.5: intercept 1.5 along z, none across
    material = blocks([6, 8, 12], [6, 8, 3], spacing=[1.0, 2.0, 0.5])

    intercepts = mean_intercepts(material, "grain")
    periodic = mean_intercepts(material, "grain", periodic=True)

    assert intercepts == pytest.approx({"x": 6.0, "y": 16.0, "z": 1.5})
    assert periodic == pytest.approx({"x": 6.0, "y": 16.0, "z": 1.5})


def test_intercepts_of_voronoi_grains():
    # For Poisson-Voronoi grains, boundary area per volume is 2.91 n^(1/3) with n grains per
    # volume, and the mean intercept is 2 / (area per volume) in every direction
    material = periodic_voronoi(np.random.default_rng(1), 96, 200)

    intercepts = mean_intercepts(material, "grain", periodic=True)

    # Pieces shorter than the spacing are missed, which makes the intercept about 3% too long
    expected = 2.0 / (2.91 * (200 / 96**3) ** (1.0 / 3.0))
    assert_allclose(list(intercepts.values()), expected, rtol=0.05)
    assert np.mean(list(intercepts.values())) > expected


def test_intercept_of_flat_material():
    intercepts = mean_intercepts(blocks([20, 30, 1], [10, 30, 1]), "grain")

    assert intercepts["x"] == pytest.approx(10.0)
    assert intercepts["y"] == pytest.approx(30.0)
    assert np.isnan(intercepts["z"])


def test_find_grains_separates_pieces_with_the_same_value():
    # A checkerboard of two values has 8 blocks, which touch only at edges and corners
    material = blocks([8, 8, 8], [4, 4, 4])
    ids = material.fields[["x_id", "y_id", "z_id"]].to_numpy() // 4
    material = material.create_fields({"spin": ids.sum(axis=1) % 2})

    found = find_grains(material, "spin")

    assert_array_equal(found.extract("grain"), material.extract("grain"))


def test_find_grains_across_periodic_faces():
    material = blocks([12, 4, 4], [3, 4, 4])
    material = material.create_fields({"spin": material.extract("grain") % 3})

    separate = find_grains(material, "spin").extract("grain")
    joined = find_grains(material, "spin", periodic=[True, False, False]).extract(
        "grain"
    )

    assert len(np.unique(separate)) == 4
    # The first and the last block have the same spin and touch across the face
    assert len(np.unique(joined)) == 3
    assert joined[0] == joined[-1]


def test_points_in_any_order():
    material = blocks([4, 6, 8], [2, 3, 4])
    shuffled = material.copy()
    shuffled.fields = shuffled.fields.sample(
        frac=1.0, random_state=0, ignore_index=True
    )

    pd.testing.assert_frame_equal(
        describe_grains(shuffled, "grain"), describe_grains(material, "grain")
    )
    assert mean_intercepts(shuffled, "grain") == mean_intercepts(material, "grain")
    found = find_grains(shuffled, "grain").fields.sort_values(["x_id", "y_id", "z_id"])
    assert_array_equal(found["grain"], material.extract("grain"))


# Misorientation


def test_disorientation_of_known_pairs():
    identity = Orientation.identity()

    # Rotations that are symmetry rotations of a cube make no difference
    assert disorientation(identity, about([0, 0, 1], 90)) == pytest.approx(
        0.0, abs=1e-4
    )
    assert disorientation(identity, about([1, 1, 1], 120)) == pytest.approx(
        0.0, abs=1e-4
    )
    assert disorientation(identity, about([0, 0, 1], 30)) == pytest.approx(30.0)
    assert disorientation(identity, about([0, 0, 1], 60)) == pytest.approx(30.0)
    # A twin: 60 degrees about <111>, which is also 180 degrees about <111>
    assert disorientation(identity, about([1, 1, 1], 60)) == pytest.approx(60.0)
    assert disorientation(identity, about([1, 1, 1], 180)) == pytest.approx(60.0)
    # The largest possible angle for cubic crystals
    largest = np.degrees(np.arccos((2.0 * np.sqrt(2.0) - 1.0) / 4.0))
    axis = [1.0, 1.0, np.sqrt(2.0) - 1.0]
    assert disorientation(identity, about(axis, largest)) == pytest.approx(largest)
    assert largest == pytest.approx(62.8, abs=0.01)

    assert disorientation(identity, about([0, 0, 1], 60), "hexagonal") == pytest.approx(
        0.0, abs=1e-4
    )
    assert disorientation(identity, about([0, 0, 1], 40), "hexagonal") == pytest.approx(
        20.0
    )
    assert disorientation(identity, about([1, 0, 0], 90), "hcp") == pytest.approx(90.0)


def test_disorientation_does_not_depend_on_the_axes_or_the_order():
    rng = np.random.default_rng(0)
    first, second, turn = (Orientation.random(200, rng=rng) for _ in range(3))
    group = _symmetry("cubic")
    relabeled = Orientation(first.rotation_matrix @ group[rng.integers(24, size=200)])

    angles = disorientation(first, second)

    assert angles.shape == (200,)
    assert_allclose(disorientation(second, first), angles)
    assert_allclose(disorientation(relabeled, second), angles)
    # Turning the Material turns both crystals
    turned = [
        Orientation(turn.rotation_matrix @ o.rotation_matrix) for o in (first, second)
    ]
    assert_allclose(disorientation(*turned), angles)
    assert_allclose(
        disorientation(first[0], second), disorientation(first[0].repeat(200), second)
    )


def test_random_pairs_follow_mackenzie():
    # Mackenzie (1958): cubic crystals at random have a mean disorientation of 40.74 degrees,
    # none above 62.8, and a share of 24 (angle - sin(angle)) / pi below an angle up to 45
    rng = np.random.default_rng(0)
    angles = disorientation(
        Orientation.random(200000, rng=rng), Orientation.random(200000, rng=rng)
    )

    assert angles.mean() == pytest.approx(40.74, abs=0.1)
    assert angles.max() < 62.8
    for angle in [15.0, 30.0, 45.0]:
        radians = np.radians(angle)
        expected = 24.0 * (radians - np.sin(radians)) / np.pi
        assert _chance_within(angle, _symmetry("cubic")) == pytest.approx(expected)
        assert (angles < angle).mean() == pytest.approx(expected, rel=0.03)

    hexagonal = disorientation(
        Orientation.random(200000, rng=rng),
        Orientation.random(200000, rng=rng),
        "hexagonal",
    )
    assert hexagonal.max() < 93.85
    assert (hexagonal < 30.0).mean() == pytest.approx(
        _chance_within(30.0, _symmetry("hcp")), rel=0.03
    )


def test_boundaries_of_layers():
    # Three layers of 4 x 5 points with spacing 1 x 2, turned by 0, 20, and 50 degrees about z
    material = blocks([4, 5, 9], [4, 5, 3], spacing=[1.0, 2.0, 0.5])
    orientations = Orientation.from_list([about([0, 0, 1], a) for a in (0, 20, 50)])
    material = with_orientations(material, orientations)

    boundaries = grain_boundaries(material, "grain")
    periodic = grain_boundaries(material, "grain", periodic=True)

    assert_array_equal(boundaries[["first", "second"]], [[0, 1], [1, 2]])
    assert_allclose(boundaries["area"], 40.0)
    assert_allclose(boundaries["misorientation"], [20.0, 30.0])
    assert_array_equal(periodic[["first", "second"]], [[0, 1], [0, 2], [1, 2]])
    assert_allclose(periodic["area"], 40.0)
    assert_allclose(periodic["misorientation"], [20.0, 40.0, 30.0])


def test_boundaries_with_orientations_by_point():
    material = blocks([4, 4, 8], [4, 4, 4])
    by_grain = Orientation.from_list([about([1, 0, 0], 10), about([1, 0, 0], 35)])
    spread = np.where(np.arange(material.num_points) % 2, 1.0, -1.0)
    by_point = [
        about([1, 0, 0], [10, 35][g] + s)
        for g, s in zip(material.extract("grain"), spread)
    ]

    regional = grain_boundaries(with_orientations(material, by_grain), "grain")
    pointwise = grain_boundaries(
        material.create_fields({"orientation": by_point}), "grain"
    )
    without = grain_boundaries(material, "grain", orientation_label=None)

    assert_allclose(regional["misorientation"], 25.0)
    # The orientations in each grain are 1 degree to either side of its average
    assert_allclose(pointwise["misorientation"], 25.0)
    assert list(without) == ["first", "second", "area"]
    assert_allclose(without["area"], 16.0)


def test_boundaries_of_voronoi_grains():
    rng = np.random.default_rng(2)
    material = periodic_voronoi(rng, 96, 200)
    material = with_orientations(material, Orientation.random(200, rng=rng))

    boundaries = grain_boundaries(material, "grain", periodic=True)

    # Poisson-Voronoi grains have 15.5 neighbors on average
    assert 2 * len(boundaries) / 200 == pytest.approx(15.5, abs=0.7)
    # Faces of points overcount the area of boundaries in all directions by 1.5 times
    expected = 1.5 * 2.91 * (200 / 96**3) ** (1.0 / 3.0) * 96**3
    assert boundaries["area"].sum() == pytest.approx(expected, rel=0.05)
    mean = np.average(boundaries["misorientation"], weights=boundaries["area"])
    assert mean == pytest.approx(40.74, abs=1.5)


# Texture


def test_pole_figure_without_texture():
    orientations = Orientation.random(200000, rng=np.random.default_rng(0))

    for pole, unit_cell in [
        ([1, 0, 0], "cubic"),
        ([1, 1, 1], "cubic"),
        ([1, 2, 3], "cubic"),
        ([0, 0, 1], "hcp"),
    ]:
        density, polar, azimuth = pole_figure(
            orientations, pole, unit_cell, num_polar=6, num_azimuth=12
        )
        assert density.shape == (6, 12)
        assert density.mean() == pytest.approx(1.0)
        assert_allclose(density, 1.0, atol=0.08)
    assert_allclose(polar[[0, -1]], [0.0, 90.0])
    assert_allclose(azimuth[[0, -1]], [0.0, 360.0])
    # Rings of equal area
    assert_allclose(np.diff(np.cos(np.radians(polar))), -1.0 / 6.0)


def test_pole_figure_of_a_single_crystal():
    # Crystal x along [1, 1, 1] of the Material: polar angle 54.7, azimuth 45
    crystal = Orientation.from_miller_indices([-1, -1, 2], [1, 1, 1]).inv
    assert_allclose(crystal.rotation_matrix @ [1, 0, 0], np.ones(3) / np.sqrt(3))

    density, polar, azimuth = pole_figure(
        crystal, [1, 0, 0], num_polar=9, num_azimuth=36
    )

    # Crystal z is along [-1, -1, 2], which counts as [1, 1, -2]: polar angle 35.3, azimuth 225.
    # Crystal y is along [-1, 1, 0], in the xy plane
    i, j = np.nonzero(density)
    assert_array_equal(
        np.sort(np.searchsorted(polar, [35.26, 54.74, 89.99]) - 1), np.sort(i)
    )
    for angle, where in [(35.26, 225.0), (54.74, 45.0)]:
        ring = np.searchsorted(polar, angle) - 1
        piece = j[i == ring][0]
        assert azimuth[piece] <= where <= azimuth[piece + 1]
    # Three <100> poles in three bins
    assert_allclose(np.sort(density.ravel())[-3:], 9 * 36 / 3)
    assert np.count_nonzero(density) == 3


def test_pole_figure_weights_a_material_by_volume():
    # Grain 0 has three times the volume of grain 1. Its c axis is along z, the other's along x
    material = blocks([8, 4, 4], [6, 4, 4])
    orientations = Orientation.from_list([Orientation.identity(), about([0, 1, 0], 90)])
    material = with_orientations(material, orientations)

    density, _, _ = pole_figure(
        material, [0, 0, 1], "hexagonal", num_polar=3, num_azimuth=4
    )

    assert density[0].sum() == pytest.approx(0.75 * 12)
    assert density[2].sum() == pytest.approx(0.25 * 12)
    assert density[1].sum() == 0.0


def test_fiber_fraction():
    rng = np.random.default_rng(0)
    random = Orientation.random(200000, rng=rng)
    # <100> along z, turned about z by any angle
    turns = np.c_[rng.random(1000) * 2.0 * np.pi, np.zeros((1000, 2))]
    fiber = Orientation.from_euler_angles(turns)

    for direction, number in [([1, 0, 0], 3), ([1, 1, 0], 6), ([1, 1, 1], 4)]:
        expected = number * (1.0 - np.cos(np.radians(10.0)))
        assert fiber_fraction(
            random, direction, [0.3, -1.0, 0.5], 10.0
        ) == pytest.approx(expected, rel=0.03)
    assert fiber_fraction(random, [0, 0, 1], [1, 0, 0], 10.0, "hcp") == pytest.approx(
        1.0 - np.cos(np.radians(10.0)), rel=0.05
    )
    assert fiber_fraction(fiber, [1, 0, 0], [0, 0, 1], 1.0) == 1.0
    assert fiber_fraction(fiber, [1, 0, 0], [0, 0, -2], 1.0) == 1.0
    assert fiber_fraction(fiber, [1, 1, 1], [0, 0, 1], 54.0) == 0.0
    assert fiber_fraction(fiber, [1, 1, 1], [0, 0, 1], 55.0) == 1.0
    # About 2 x 2 degrees of 90 have <100> near x as well
    assert fiber_fraction(fiber, [1, 0, 0], [1, 0, 0], 2.0) == pytest.approx(
        4.0 / 90.0, abs=0.02
    )
    with pytest.raises(ValueError, match="direction"):
        fiber_fraction(fiber, [0, 0, 0], [1, 0, 0])


def test_fiber_fraction_of_a_material_by_volume():
    material = blocks([8, 4, 4], [6, 4, 4])
    orientations = Orientation.from_list([Orientation.identity(), about([1, 1, 0], 45)])
    by_grain = with_orientations(material, orientations)
    by_point = material.create_fields(
        {"orientation": [orientations[int(g)] for g in material.extract("grain")]}
    )

    for m in (by_grain, by_point):
        assert fiber_fraction(m, [1, 0, 0], [0, 0, 1], 5.0) == pytest.approx(0.75)
        assert component_fraction(m, about([1, 1, 0], 43), 5.0) == pytest.approx(0.25)
    with pytest.raises(ValueError, match="texture is not a field"):
        fiber_fraction(material, [1, 0, 0], [0, 0, 1], orientation_label="texture")
    with pytest.raises(ValueError, match="not a field of orientations"):
        fiber_fraction(material, [1, 0, 0], [0, 0, 1], orientation_label="grain")


def test_component_fraction():
    rng = np.random.default_rng(0)
    random = Orientation.random(200000, rng=rng)
    goss = Orientation.from_miller_indices([0, 1, 1], [1, 0, 0])
    # Goss as symmetry writes it, and up to 12 degrees away from it
    near = [
        Orientation(
            about(rng.normal(size=3), 12.0 * rng.random()).rotation_matrix
            @ goss.rotation_matrix
            @ s
        )
        for s in _symmetry("cubic")
    ]

    for tolerance in [10.0, 15.0, 30.0]:
        expected = _chance_within(tolerance, _symmetry("cubic"))
        assert component_fraction(random, goss, tolerance) == pytest.approx(
            expected, rel=0.06
        )
    assert component_fraction(random, goss, 15.0) == pytest.approx(0.023, abs=0.002)
    assert component_fraction(Orientation.from_list(near), goss, 12.0) == 1.0
    assert (
        component_fraction(Orientation.from_list(near), Orientation.identity(), 12.0)
        == 0.0
    )
    with pytest.raises(ValueError, match="single orientation"):
        component_fraction(random, random)


def test_texture_index():
    rng = np.random.default_rng(0)
    random = Orientation.random(1500, rng=rng)
    crystal = Orientation.random(rng=rng)
    scatter = np.radians(rng.random(1000) * 3.0)
    single = Orientation.from_list(
        [
            Orientation(
                Orientation.from_axis_angle(rng.normal(size=3), a).rotation_matrix
                @ crystal.rotation_matrix
            )
            for a in scatter
        ]
    )
    # Half the crystals near one orientation, half at random: half the pairs can't be alike,
    # and a quarter are alike for sure
    mixed = Orientation.from_list([*single[:500], *random[:500]])

    largest = 1.0 / _chance_within(10.0, _symmetry("cubic"))
    assert largest == pytest.approx(148.0, abs=0.1)
    assert texture_index(random) == pytest.approx(1.0, abs=0.05)
    assert texture_index(single) == pytest.approx(largest)
    assert texture_index(mixed) == pytest.approx(0.25 * largest, rel=0.03)
    assert texture_index(random, 30.0, "hexagonal") == pytest.approx(1.0, abs=0.02)
    with pytest.raises(ValueError, match="at most 45 degrees"):
        texture_index(random, 50.0)
    with pytest.raises(ValueError, match="at least 2"):
        texture_index(crystal)


def test_texture_index_with_many_orientations_and_volumes():
    rng = np.random.default_rng(0)
    many = Orientation.random(3000, rng=rng)
    # Two grains that are alike with 1/4 of the volume each, and one that differs with 1/2
    material = blocks([8, 4, 4], [2, 4, 4])
    material = material.create_fields(
        {"grain": np.minimum(material.extract("grain"), 2)}
    )
    orientations = Orientation.from_list(
        [Orientation.identity(), about([1, 0, 0], 90), about([1, 2, 3], 40)]
    )
    by_grain = with_orientations(material, orientations)
    by_point = material.create_fields(
        {"orientation": [orientations[int(g)] for g in material.extract("grain")]}
    )

    largest = 1.0 / _chance_within(10.0, _symmetry("cubic"))
    assert texture_index(many, 20.0) == pytest.approx(1.0, abs=0.03)
    # Pairs of grains weigh 1/16 (alike), 1/8, and 1/8
    assert texture_index(by_grain) == pytest.approx(0.2 * largest)
    # Pairs of points in the same grain count as well: the alike grains are one set of 64 points
    alike = 64 * 63 / 2 + 64 * 63 / 2
    assert texture_index(by_point) == pytest.approx(alike / (128 * 127 / 2) * largest)

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose, assert_array_equal
from scipy.spatial import cKDTree

from materialite import Material, Orientation
from materialite.get_ipf_colors import get_ipf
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
    # With 800 grains, the scatter of this number from seed to seed is about 0.015
    assert grains["volume"].std() / grains["volume"].mean() == pytest.approx(
        0.42, abs=0.06
    )
    assert grains["aspect_ratio"].between(0.0, 1.0).all()
    assert grains["aspect_ratio"].mean() == pytest.approx(0.60, abs=0.05)
    # No direction is preferred
    long_axes = grains[["long_x", "long_y", "long_z"]].to_numpy()
    assert_allclose((long_axes**2).mean(axis=0), 1.0 / 3.0, atol=0.06)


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

    # Crystal z is along [-1, -1, 2]: polar angle 35.3, azimuth 225. Crystal y is along
    # [-1, 1, 0], in the xy plane: half at azimuth 135 and half at 315
    expected = np.zeros((9, 36))
    for angle, where, share in [
        (54.74, 45.0, 1.0),
        (35.26, 225.0, 1.0),
        (90.0, 135.0, 0.5),
        (90.0, 315.0, 0.5),
    ]:
        ring = np.searchsorted(polar, angle) - 1
        piece = np.searchsorted(azimuth, where) - 1
        expected[ring, piece] = share * 9 * 36 / 3
    assert_allclose(density, expected)


def test_pole_below_the_plane_counts_at_the_opposite_direction():
    # The c axis along [2, 3, -6] is the pole [-2, -3, 6]: polar angle 31.0, azimuth 236.3
    c_axis = np.array([2.0, 3.0, -6.0]) / 7.0
    crystal = Orientation.from_miller_indices(c_axis, [3, -2, 0]).inv
    assert_allclose(crystal.rotation_matrix @ [0, 0, 1], c_axis)

    density, polar, azimuth = pole_figure(
        crystal, [0, 0, 1], "hexagonal", num_polar=9, num_azimuth=36
    )

    i, j = np.argwhere(density)[0]
    assert np.count_nonzero(density) == 1
    assert polar[i] < 31.0 < polar[i + 1]
    assert azimuth[j] < 236.31 < azimuth[j + 1]


def test_pole_figure_of_many_orientations_in_parts():
    # More orientations than are handled at once
    orientations = Orientation.random(250000, rng=np.random.default_rng(0))

    density, _, _ = pole_figure(orientations, [1, 1, 0], num_polar=4, num_azimuth=8)
    first, _, _ = pole_figure(orientations[:100], [1, 1, 0], num_polar=4, num_azimuth=8)
    rest, _, _ = pole_figure(orientations[100:], [1, 1, 0], num_polar=4, num_azimuth=8)

    assert_allclose(density, (100 * first + 249900 * rest) / 250000)
    assert_allclose(density, 1.0, atol=0.05)
    with pytest.raises(ValueError, match="at least one bin"):
        pole_figure(orientations, [1, 1, 0], num_polar=0)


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
    with pytest.raises(ValueError, match="single Orientation"):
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


# Found in review


def test_symmetry_is_the_one_used_for_inverse_pole_figures():
    identity = Orientation.identity()

    # Hexagonal: two-fold axes along the a axis (x) and every 30 degrees from it
    for angle in [0.0, 30.0, 60.0, 90.0]:
        axis = [np.cos(np.radians(angle)), np.sin(np.radians(angle)), 0.0]
        assert disorientation(identity, about(axis, 180), "hcp") == pytest.approx(
            0.0, abs=1e-4
        )
    # A half turn about an axis 15 degrees from x is a half turn about x and 30 degrees about c
    axis = [np.cos(np.radians(15.0)), np.sin(np.radians(15.0)), 0.0]
    assert disorientation(identity, about(axis, 180), "hcp") == pytest.approx(30.0)

    # Symmetry rotations don't change where a direction is in the inverse pole figure
    rng = np.random.default_rng(0)
    orientations = Orientation.random(50, rng=rng)
    for unit_cell in ["cubic", "hexagonal"]:
        group = _symmetry(unit_cell)
        rewritten = Orientation(
            orientations.rotation_matrix @ group[rng.integers(len(group), size=50)]
        )
        assert_allclose(
            get_ipf([0.2, 0.5, 1.0], rewritten, unit_cell)[0],
            get_ipf([0.2, 0.5, 1.0], orientations, unit_cell)[0],
            atol=1e-9,
        )
        assert_allclose(
            disorientation(orientations, rewritten, unit_cell), 0.0, atol=1e-4
        )


def test_fiber_fraction_takes_crystal_and_material_directions_apart():
    # A crystal direction is at rotation matrix @ direction in the Material
    rng = np.random.default_rng(0)
    crystal = about([3, -1, 2], 50)
    matrix = crystal.rotation_matrix

    for direction in ([1, 0, 0], [1, 1, 0], [1, 1, 1], [1, 2, 3]):
        direction = np.array(direction, dtype=float)
        assert fiber_fraction(crystal, direction, matrix @ direction, 0.01) == 1.0
        assert fiber_fraction(crystal, direction, matrix.T @ direction, 5.0) == 0.0
    # The same for a pole figure: the pole is where the fiber fraction finds it
    density, polar, azimuth = pole_figure(
        crystal, [0, 0, 1], "hcp", num_polar=9, num_azimuth=36
    )
    i, j = np.argwhere(density)[0]
    x, y, z = matrix @ [0, 0, 1]
    assert polar[i] < np.degrees(np.arccos(z)) < polar[i + 1]
    assert azimuth[j] < np.degrees(np.arctan2(y, x)) % 360.0 < azimuth[j + 1]


def test_texture_index_weighs_both_grains_of_a_pair_when_pairs_are_picked():
    # 1050 grains of 3 points near one orientation and 1050 grains of 1 point at random: too
    # many to use all pairs. Both of a pair are near the orientation with a chance of 0.75^2
    rng = np.random.default_rng(0)
    crystal = Orientation.random(rng=rng)
    near = [
        about(rng.normal(size=3), 3.0 * rng.random()).rotation_matrix
        @ crystal.rotation_matrix
        for _ in range(1050)
    ]
    random = Orientation.random(1050, rng=rng).rotation_matrix
    material = Material(dimensions=[4200, 1, 1])
    grain = np.r_[np.repeat(np.arange(1050), 3), np.arange(1050, 2100)]
    material = with_orientations(
        material.create_fields({"grain": grain}), Orientation([*near, *random])
    )

    chance = _chance_within(10.0, _symmetry("cubic"))
    expected = (0.75**2 + (1.0 - 0.75**2) * chance) / chance
    assert texture_index(material) == pytest.approx(expected, rel=0.02)
    # A different choice of pairs gives nearly the same
    other = texture_index(material, rng=np.random.default_rng(5))
    assert other == pytest.approx(expected, rel=0.02)
    assert other != texture_index(material)


def test_two_points_along_a_periodic_axis():
    # Two layers of one point: each touches the other on both sides
    material = blocks([2, 4, 4], [1, 4, 4])

    assert_allclose(grain_boundaries(material, "grain", None)["area"], [16.0])
    periodic = grain_boundaries(material, "grain", None, periodic=True)
    assert_allclose(periodic["area"], [32.0])
    assert mean_intercepts(material, "grain", periodic=True)["x"] == pytest.approx(1.0)
    grains = describe_grains(material, "grain", periodic=True)
    assert not grains["on_border"].any()
    assert_allclose(grains["axis_3"], np.sqrt(20.0 / 12.0))
    # The same two layers twice are the same structure
    twice = blocks([4, 4, 4], [1, 4, 4])
    twice = twice.create_fields({"grain": twice.extract("grain") % 2})
    assert_allclose(
        grain_boundaries(twice, "grain", None, periodic=True)["area"], [64.0]
    )
    assert len(np.unique(find_grains(twice, "grain").extract("grain"))) == 4
    assert (
        len(np.unique(find_grains(material, "grain", periodic=True).extract("grain")))
        == 2
    )
    with pytest.raises(ValueError, match="periodic should be"):
        describe_grains(material, "grain", periodic=[True, False])
    with pytest.raises(ValueError, match="periodic should be"):
        mean_intercepts(material, "grain", periodic="yes")


def test_find_grains_from_orientations():
    # Every point has its own Orientation object. Blocks 0 and 2 have the same orientation.
    material = blocks([12, 4, 4], [4, 4, 4])
    angles = np.array([10.0, 20.0, 10.0])[material.extract("grain")]
    material = material.create_fields(
        {"orientation": [about([0, 0, 1], a) for a in angles]}
    )

    found = find_grains(material, "orientation")
    joined = find_grains(material, "orientation", periodic=True)

    assert_array_equal(found.extract("grain"), material.extract("grain"))
    assert len(np.unique(joined.extract("grain"))) == 2
    for function in (describe_grains, mean_intercepts, grain_boundaries):
        with pytest.raises(ValueError, match="numbers or text that name the grains"):
            function(material, "orientation")
    with pytest.raises(ValueError, match="numbers or text that name the grains"):
        find_grains(material.create_fields({"name": [object()] * 192}), "name")


def test_find_grains_keeps_fields_by_region_in_step():
    material = blocks([8, 4, 4], [2, 4, 4])
    material = material.create_fields({"grain": material.extract("grain") % 2})
    material = with_orientations(
        material, Orientation.from_list([about([0, 0, 1], a) for a in (0, 20)])
    )

    with pytest.raises(ValueError, match="has fields by region"):
        find_grains(material, "grain", "grain")
    found = find_grains(material, "grain", "piece")
    assert len(np.unique(found.extract("piece"))) == 4
    assert_allclose(grain_boundaries(found, "piece")["misorientation"], 20.0)
    with pytest.raises(ValueError, match="orientation is a field by region"):
        find_grains(material, "orientation", "piece")
    with pytest.raises(ValueError, match="spin is not a field"):
        find_grains(material, "spin", "piece")


def test_boundaries_when_symmetry_writes_the_points_of_a_grain_differently():
    # Two grains 22 degrees apart about z. Every point is written in a way picked at random
    # from the 24 that symmetry allows, and is up to 1 degree away from its grain
    rng = np.random.default_rng(0)
    material = blocks([4, 4, 8], [4, 4, 4])
    group = _symmetry("cubic")
    by_point = [
        Orientation(
            about(rng.normal(size=3), rng.random()).rotation_matrix
            @ about([0, 0, 1], [5.0, 27.0][g]).rotation_matrix
            @ group[rng.integers(24)]
        )
        for g in material.extract("grain")
    ]
    material = material.create_fields({"orientation": by_point})

    boundaries = grain_boundaries(material, "grain")

    assert_allclose(boundaries["misorientation"], 22.0, atol=0.3)
    hexagonal = material.create_fields(
        {
            "orientation": [
                Orientation(
                    about([1, 0, 0], [5.0, 27.0][g]).rotation_matrix
                    @ _symmetry("hcp")[rng.integers(12)]
                )
                for g in material.extract("grain")
            ]
        }
    )
    assert_allclose(
        grain_boundaries(hexagonal, "grain", unit_cell="hcp")["misorientation"], 22.0
    )


def test_voronoi_grains_of_a_material_repeat_one_point_early():
    # create_voronoi(periodic=True) repeats after one point less than the Material has
    material = Material(dimensions=[25, 25, 25]).create_voronoi(
        40, rng=np.random.default_rng(0), periodic=True
    )
    regions = material.extract("region").reshape(25, 25, 25)
    assert_array_equal(regions[0], regions[-1])

    whole = describe_grains(material[:24, :24, :24], periodic=True)

    assert whole["volume"].sum() == 24**3
    assert not whole["on_border"].any()
    # Grains across the faces are whole. A few thin tips are pieces of their own, because
    # they touch their grain only at edges of points
    cut = find_grains(material[:24, :24, :24], "region")
    pieces = find_grains(material[:24, :24, :24], "region", periodic=True)
    assert len(np.unique(cut.extract("grain"))) > 60
    assert 40 <= len(np.unique(pieces.extract("grain"))) < 48


def test_clear_errors():
    material = blocks([4, 4, 4], [2, 4, 4])
    orientations = Orientation.random(10, rng=np.random.default_rng(0))

    with pytest.raises(ValueError, match="Give two Orientations"):
        disorientation(orientations, np.eye(3))
    with pytest.raises(ValueError, match="same number of orientations"):
        disorientation(orientations, orientations[:4])
    with pytest.raises(ValueError, match="single Orientation"):
        component_fraction(orientations, np.eye(3))
    with pytest.raises(ValueError, match="not ndarray"):
        fiber_fraction(np.eye(3), [1, 0, 0], [0, 0, 1])
    with pytest.raises(ValueError, match="unit cell"):
        texture_index(orientations, unit_cell="triclinic")
    with pytest.raises(ValueError, match="orientation is not a field"):
        grain_boundaries(material, "grain")
    with pytest.raises(ValueError, match="grain is not a field of orientations"):
        grain_boundaries(material, "grain", "grain")


# Found in the second review


def test_grains_named_by_text_or_by_numbers_kept_as_objects():
    material = blocks([8, 4, 4], [2, 4, 4], spacing=[1.0, 2.0, 0.5])
    numbers = material.extract("grain")
    expected = describe_grains(material, "grain")
    expected_boundaries = grain_boundaries(material, "grain", None)
    names = np.array(["ferrite", "austenite", "martensite", "bainite"])
    order = np.argsort(names)

    for label, values in [
        ("text", names[numbers]),
        ("category", pd.Categorical(names[numbers])),
        ("object", numbers.astype(object)),
    ]:
        named = material.create_fields({label: values})
        grains = describe_grains(named, label)
        boundaries = grain_boundaries(named, label, None)
        found = find_grains(named, label)
        by_name = label != "object"

        assert list(grains[label]) == (sorted(names) if by_name else [0, 1, 2, 3])
        pd.testing.assert_frame_equal(
            grains.drop(columns=label),
            expected.iloc[order if by_name else slice(None)]
            .drop(columns="grain")
            .reset_index(drop=True),
        )
        assert_allclose(boundaries["area"], expected_boundaries["area"])
        if by_name:
            touching = {
                frozenset(pair)
                for pair in zip(boundaries["first"], boundaries["second"])
            }
            assert touching == {frozenset(names[[i, i + 1]]) for i in range(3)}
        assert_array_equal(found.extract("grain"), numbers)
        assert mean_intercepts(named, label) == mean_intercepts(material, "grain")
    # Tensors and arrays are still refused
    for values in [list(Orientation.random(128)), [np.zeros(2)] * 128]:
        with pytest.raises(ValueError, match="numbers or text that name the grains"):
            describe_grains(material.create_fields({"other": values}), "other")


def test_find_grains_takes_orientations_as_equal_despite_rounding():
    # The same two orientations at every point, with noise in the last decimals and with
    # -0 for 0, as different ways to compute a matrix give
    rng = np.random.default_rng(0)
    material = blocks([8, 4, 4], [4, 4, 4])
    matrices = [np.eye(3), about([0, 0, 1], 90).rotation_matrix.round(12) + 0.0]
    by_point = []
    for i, g in enumerate(material.extract("grain")):
        matrix = matrices[g] + 1.0e-15 * rng.normal(size=(3, 3))
        if i % 2:
            matrix = np.where(np.abs(matrix) < 1.0e-12, -0.0, matrix)
        by_point.append(Orientation(matrix))
    assert np.signbit(by_point[1].rotation_matrix).any()
    material = material.create_fields({"orientation": by_point})

    found = find_grains(material, "orientation", "piece")

    assert_array_equal(found.extract("piece"), material.extract("grain"))


def test_periodic_as_numbers_and_a_single_point():
    material = blocks([4, 4, 8], [4, 4, 2])
    expected = grain_boundaries(material, "grain", None, periodic=[False, False, True])

    for periodic in ([0, 0, 1], np.array([0, 0, 1]), (False, False, True)):
        boundaries = grain_boundaries(material, "grain", None, periodic=periodic)
        pd.testing.assert_frame_equal(boundaries, expected)
    assert mean_intercepts(material, "grain", periodic=1) == mean_intercepts(
        material, "grain", periodic=True
    )
    for periodic in (2, [0, 1], [0.0, 1.0, 0.0], "yes", None):
        with pytest.raises(ValueError, match="periodic should be"):
            grain_boundaries(material, "grain", None, periodic=periodic)

    point = Material(dimensions=[1, 1, 1]).create_fields({"grain": [7]})
    point = with_orientations(point, [Orientation.identity()])
    boundaries = grain_boundaries(point, "grain")
    assert len(boundaries) == 0
    assert list(boundaries) == ["first", "second", "area", "misorientation"]
    with pytest.raises(ValueError, match="single point"):
        describe_grains(point, "grain")
    assert len(np.unique(find_grains(point, "grain", "piece").extract("piece"))) == 1


def test_average_orientation_with_a_spread_of_a_few_degrees():
    # Points up to 4 degrees from their grain, in any direction: the average is within 1
    rng = np.random.default_rng(0)
    material = blocks([6, 6, 12], [6, 6, 6])
    by_point = [
        Orientation(
            about(rng.normal(size=3), 4.0 * rng.random()).rotation_matrix
            @ about([1, 1, 0], [0.0, 30.0][g]).rotation_matrix
        )
        for g in material.extract("grain")
    ]
    material = material.create_fields({"orientation": by_point})

    boundaries = grain_boundaries(material, "grain")

    assert_allclose(boundaries["misorientation"], 30.0, atol=1.0)

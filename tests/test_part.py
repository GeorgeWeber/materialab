# Copyright 2025 United States Government as represented by the Administrator of the
# National Aeronautics and Space Administration.  All Rights Reserved.
#
# The Materialite platform is licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.


import numpy as np
import pytest
import pyvista as pv
from materialite import Material, Order4SymmetricTensor, Part, Sphere, reroll
from materialite.models import GrainCoarseningModel
from materialite.models.grain_coarsening_model import (
    UNKNOWN,
    _do_flips_from_luck,
    _get_offsets,
)
from materialite.models.small_strain_fft import Elastic, LoadSchedule, SmallStrainFFT
from scipy import ndimage

REGION = [[0, 9], [-5, 4], [20, 29]]


def make_grains(material, size=5):
    return material.create_voronoi(material.num_points / size**3, label="grain")


def pull(material):
    law = Elastic(Order4SymmetricTensor.from_cubic_constants(250, 140, 120))
    load = LoadSchedule.from_constant_uniaxial_strain_rate(1.0, "z")
    model = SmallStrainFFT(load, end_time=0.001, constitutive_model=law)
    return material.assign_random_orientations("grain").run(model)


def grow(material, sweeps=5):
    model = GrainCoarseningModel(num_flip_attempts=sweeps * material.num_points)
    return material.run(model)


def crop_whole(part, border=25):
    # Calculate much more than the region, and crop the result
    low, high = np.transpose(REGION)
    return (
        part._calculate(low - border, high + border).crop(*REGION).remove_field("known")
    )


def assert_equal(material1, material2):
    fields1, fields2 = material1.get_fields(), material2.get_fields()
    assert list(fields1) == list(fields2)
    for label in fields1.drop(columns="orientation", errors="ignore"):
        np.testing.assert_array_equal(fields1[label], fields2[label], label)
    if "orientation" in fields1:
        np.testing.assert_array_equal(
            material1.extract("orientation").rotation_matrix,
            material2.extract("orientation").rotation_matrix,
        )


@pytest.mark.parametrize("seed", [0, 1, 2])
def test_crop_is_the_same_as_cropping_the_whole(seed):
    part = Part(seed=seed).run(make_grains).run(grow)
    part = part.run(lambda m: m.assign_random_orientations("grain"))
    region = part.crop(*REGION)
    assert_equal(region, crop_whole(part))
    assert len(np.unique(region.extract("grain"))) > 5
    np.testing.assert_array_equal(region.origin, [0, -5, 20])


def test_same_function_runs_on_an_ordinary_material():
    material = Material(dimensions=[10, 10, 10]).run(make_grains, size=4).run(grow)
    assert len(np.unique(material.extract("grain"))) <= 16


def test_random_integer_field_and_free_flips():
    part = Part().run(lambda m: m.create_random_integer_field("grain", 2, 6))
    part = part.run(
        lambda m: m.run(
            GrainCoarseningModel(
                num_flip_attempts=2 * m.num_points, max_grain_id=6, only_neighbors=False
            )
        )
    )
    region = part.crop(*REGION)
    assert_equal(region, crop_whole(part))
    assert set(np.unique(region.extract("grain"))) <= set(range(6))


def test_grain_growth_can_stop_and_continue():
    material = Part().run(make_grains).crop(*REGION)
    once = grow(material, sweeps=6)
    assert_equal(grow(grow(material, sweeps=2), sweeps=4), once)
    assert np.any(once.extract("grain") != material.extract("grain"))


def test_grain_growth_for_part_of_a_sweep():
    material = Part().run(make_grains).crop(*[[0, 29]] * 3)
    half, whole = [
        grow(material, sweeps).state["successful_flip_attempts"] for sweeps in (0.5, 1)
    ]
    assert 0.45 * whole < half < 0.75 * whole


def test_grain_growth_seed_gives_other_luck():
    material = Part().run(make_grains).crop(*REGION)
    grains = []
    for seed in (None, 1, 2):
        model = GrainCoarseningModel(num_flip_attempts=5000, seed=seed)
        grains.append(material.run(model).extract("grain"))
    assert np.any(grains[0] != grains[1]) and np.any(grains[1] != grains[2])


@pytest.mark.parametrize(
    "size, seed", [(20, 0), (20, 1), (20, 2), (11, 20093), (16, 20096)]
)
def test_grains_almost_as_large_as_the_region_or_larger(size, seed):
    # With size 20, the first borders don't reach another grain. With 11 and 16, the
    # region settles once and then changes again
    part = Part(seed=seed).run(make_grains, size=size)
    whole = part._calculate(np.full(3, -50), np.full(3, 61))
    region = [[0, 11]] * 3
    np.testing.assert_array_equal(
        part.crop(*region).extract("grain"), whole.crop(*region).extract("grain")
    )


@pytest.mark.parametrize(
    "size, seed, first",
    [(11.499370228903587, 660, [-565, -3200, 777]), (28.2, 734, [687, -2941, 1191])],
)
def test_grain_growth_that_settles_and_changes_again(size, seed, first):
    part = Part(seed=seed).run(make_grains, size=size).run(grow)
    first = np.array(first)
    region = np.transpose([first, first + 11])
    whole = part._calculate(first - 43, first + 54).crop(*region)
    np.testing.assert_array_equal(
        part.crop(*region).extract("grain"), whole.extract("grain")
    )


@pytest.mark.parametrize("sweeps", [0, 0.5, 2])
@pytest.mark.parametrize(
    "options",
    [
        {},
        {"kbTs": 1.0},
        {"only_neighbors": False},
        {"neighborhood_distance": 2},
    ],
)
def test_known_points_are_the_same_in_a_larger_box(sweeps, options):
    def grow(material):
        attempts = sweeps * material.num_points
        model = GrainCoarseningModel(num_flip_attempts=attempts, **options)
        return material.run(model, mobility_label="mobility")

    part = Part(seed=4).run(make_grains, size=7)
    part = part.run(lambda m: m.create_fields({"mobility": m.extract("luck") ** 0.2}))
    part = part.run(grow)
    if sweeps:
        part = part.run(grow)
    whole = part._calculate(np.full(3, -28), np.full(3, 28))
    for border in (9, 14):
        box = part._calculate(np.full(3, -border), np.full(3, border))
        known = box.extract("known")
        assert 0.005 < np.mean(known) < 0.9
        same = whole.crop(*[[-border, border]] * 3).extract("grain")
        np.testing.assert_array_equal(box.extract("grain")[known], same[known])


@pytest.mark.parametrize(
    "start",
    [
        # Grains that are known up to the faces of the box
        lambda m: m.create_random_integer_field("grain", 2),
        # The random grains that growth starts from if there are none
        lambda m: m,
        # Grains that don't look at the unknown points of an earlier step
        lambda m: m.create_voronoi(m.num_points / 12**3, label="old").run(make_grains),
    ],
)
def test_known_points_with_other_grains(start):
    for sweeps in (0, 1, 2):
        part = Part(seed=1).run(start)
        if sweeps:
            part = part.run(grow, sweeps=sweeps)
        whole = part._calculate(np.full(3, -28), np.full(3, 28))
        for border in (5, 9, 14):
            box = part._calculate(np.full(3, -border), np.full(3, border))
            known = box.extract("known")
            same = whole.crop(*[[-border, border]] * 3)
            for label in set(box.get_fields()) & {"old", "grain"}:
                np.testing.assert_array_equal(
                    box.extract(label)[known], same.extract(label)[known]
                )


@pytest.mark.parametrize("max_spin, kbTs", [(None, 1e-8), (2, 1e-8), (2, 50.0)])
@pytest.mark.parametrize("share_of_pores", [0, 0.3, 0.9])
def test_known_spins_hold_whatever_is_outside(max_spin, kbTs, share_of_pores):
    # Many tiny boxes, because the rare cases are at the faces
    rng = np.random.default_rng(0)
    offsets, inside = _get_offsets(np.sqrt(3)), (slice(3, 9),) * 3
    for _ in range(1000):
        grain, luck = rng.integers(2, size=(12, 12, 12)), rng.random((12, 12, 12))
        is_solid = rng.random((12, 12, 12)) >= share_of_pores
        whole, box = [
            _do_flips_from_luck(
                grain[part].flatten(),
                np.ones(grain[part].size),
                luck[part].ravel(),
                is_solid[part].ravel() if share_of_pores else None,
                grain[part].shape,
                offsets,
                3.0,
                max_spin,
                kbTs,
                is_box,
            )[0].reshape(grain[part].shape)
            for part, is_box in ((..., False), (inside, True))
        ]
        known = box != UNKNOWN
        np.testing.assert_array_equal(box[known], whole[inside][known])


def test_steps_that_look_at_each_point_and_a_filter_from_the_user():
    def smooth(material):
        field = material.extract("luck").reshape(material.dimensions)
        field = ndimage.uniform_filter(field, 5).ravel().round(9)
        return material.create_fields({"smooth": field, "low": field < 0.45})

    for part in (
        Part().run(lambda m: m.create_fields({"low": m.extract("luck") < 0.3})),
        Part().run(make_grains).run(smooth),
    ):
        region = part.crop(*REGION)
        assert_equal(region, crop_whole(part))
        assert 0 < np.mean(region.extract("low")) < 1


def test_seed_and_place_change_luck():
    luck = Part().crop(*REGION).extract("luck")
    assert np.all(luck != Part(seed=1).crop(*REGION).extract("luck"))
    assert np.all(luck != Part().crop([1, 10], *REGION[1:]).extract("luck"))


def test_error_if_a_number_does_not_follow_from_the_number_of_points():
    attempts = GrainCoarseningModel(num_flip_attempts=1000)
    for part in (
        Part().run(lambda m: m.create_voronoi(50)),
        Part().run(make_grains).run(attempts),
    ):
        with pytest.raises(ValueError, match="fixed number"):
            part.crop([0, 5], [0, 5], [0, 5])
    # Rounding is no problem
    Part().run(lambda m: m.create_voronoi(m.num_points // 125)).crop(*REGION)


@pytest.mark.parametrize(
    "step",
    [
        lambda m: m.insert_feature(Sphere(radius=3, centroid=m.center), {"pore": 1}),
        lambda m: m.create_fields({"a": m.extract("z") > m.center[2]}),
        lambda m: m.create_fields({"a": m.extract("z_id") % 2}),
        lambda m: m.create_fields({"a": m.extract("z_id") % 3}),
        lambda m: m.create_fields({"a": np.full(m.num_points, m.dimensions[2] % 2)}),
    ],
)
def test_error_if_a_step_depends_on_the_place_of_the_box(step):
    with pytest.raises(ValueError, match="number that depends on the box"):
        Part().run(step).crop(*REGION)


@pytest.mark.parametrize("spacing", [0.02, 0.05, 0.3])
def test_step_that_uses_the_position(spacing):
    # The limit is exactly at a layer of points
    part = Part(spacing=spacing).run(
        lambda m: m.create_fields({"plate": m.extract("z") < 8 * spacing})
    )
    for first in (-7, 0, 5):
        z = spacing * np.array([first, first + 12])
        plate = part.crop([0, spacing], [0, spacing], z).extract("plate")
        np.testing.assert_array_equal(plate[:13], np.arange(first, first + 13) < 8)


def test_error_if_grains_are_much_larger_than_the_region():
    for seed in range(3):
        with pytest.raises(ValueError, match="much larger than the region"):
            Part(seed=seed).run(make_grains, size=150).crop([0, 5], [0, 5], [0, 5])


def test_each_step_uses_up_its_luck():
    material = Part().crop(*REGION)
    for step in (
        make_grains,
        grow,
        lambda m: m.create_random_integer_field("a", 5),
    ):
        luck = step(material).extract("luck")
        assert np.all(luck != material.extract("luck"))


def test_grains_from_luck_are_like_other_grains():
    # As many grains, and the walls between them get smaller at the same speed
    def get_walls(material):
        grain = material.extract("grain").reshape(material.dimensions)
        return np.mean([np.mean(np.diff(grain, axis=i) != 0) for i in range(3)])

    speeds = []
    for material, options in (
        (Material(dimensions=[48, 48, 48]), {"rng": np.random.default_rng(0)}),
        (Part().crop(*[[0, 47]] * 3), {}),
    ):
        num_grains = material.num_points / 125
        material = material.create_voronoi(num_grains, label="grain", **options)
        assert abs(len(np.unique(material.extract("grain"))) / num_grains - 1) < 0.1
        speeds.append(1 - get_walls(grow(material, sweeps=4)) / get_walls(material))
    np.testing.assert_allclose(speeds, 0.038, atol=0.006)


def test_orientations_have_no_preferred_direction():
    part = Part().run(lambda m: m.create_random_integer_field("grain", 10**6))
    region = part.crop(*[[0, 14]] * 3).assign_random_orientations("grain")
    rotations = region.extract("orientation").rotation_matrix
    np.testing.assert_allclose(np.mean(rotations, axis=0), 0, atol=0.05)
    np.testing.assert_allclose(np.mean(rotations**2, axis=0), 1 / 3, atol=0.03)


def test_orientations_depend_on_the_seed_of_the_part():
    grain = lambda m: m.create_random_integer_field("grain", 3)
    orientations = [
        Part(seed=seed)
        .run(grain)
        .run(lambda m: m.assign_random_orientations("grain"))
        .crop(*REGION)
        .extract("orientation")
        .rotation_matrix
        for seed in (0, 1)
    ]
    first, second = [np.unique(o.round(9), axis=0) for o in orientations]
    assert len(first) == len(second) == 3
    assert np.all(np.abs(first[:, None] - second).max(axis=(2, 3)) > 0.01)
    # Also when the region gets its orientations after it is cropped
    region = Part(seed=1).run(grain).crop(*REGION).assign_random_orientations("grain")
    rotations = region.extract("orientation").rotation_matrix
    np.testing.assert_array_equal(rotations, orientations[1])


@pytest.mark.parametrize("seed", [3, 16])
def test_step_that_uses_the_whole_box_is_noticed_later(seed):
    # The region stays the same once or twice while the box grows, and then changes
    def step(material):
        value = reroll(material.extract("luck"), 5)
        return material.create_fields({"a": value > value.mean()})

    with pytest.raises(ValueError, match="number that depends on the box"):
        Part(seed=seed).run(step).crop(*[[0, 9]] * 3)


def test_error_if_a_step_has_its_own_random_numbers():
    rng = np.random.default_rng(0)
    for step in (
        lambda m: m.create_voronoi(m.num_points / 125, rng=rng),
        lambda m: m.create_voronoi(m.num_points / 125, periodic=True),
        lambda m: m.create_fields({"new_grain": rng.random(m.num_points) < 0.0005}),
    ):
        with pytest.raises(ValueError, match="luck of the points"):
            Part().run(step).crop(*REGION)


@pytest.mark.parametrize("size", [5, 40])
def test_stress_raises_error_before_the_box_gets_large(size, monkeypatch):
    boxes = []
    calculate = Part._calculate
    monkeypatch.setattr(
        Part,
        "_calculate",
        lambda *args, **kwargs: boxes.append(args) or calculate(*args, **kwargs),
    )
    part = Part(seed=1).run(make_grains, size=size).run(pull)
    with pytest.raises(ValueError, match="Crop first, then run it"):
        part.crop(*REGION)
    assert len(boxes) < (3 if size == 5 else 8)
    # What the error says to do
    region = Part(seed=1).run(make_grains, size=size).crop(*REGION).run(pull)
    assert "stress" in region.get_fields()


def test_other_steps_that_feel_the_whole_box():
    for step in (
        lambda m: m.create_fields({"a": m.extract("luck") / m.extract("luck").mean()}),
        lambda m: m.create_fields({"a": np.random.rand(m.num_points)}),
    ):
        with pytest.raises(ValueError, match="feels the whole box"):
            Part().run(step).crop(*REGION)


def test_steps_are_added_to_a_new_part():
    part = Part()
    with_grains = part.run(make_grains, size=4)
    assert "grain" not in part.crop(*REGION).get_fields()
    assert "grain" in with_grains.crop(*REGION).get_fields()


def test_shape_from_file(tmp_path):
    pv.Sphere(2.0, theta_resolution=60, phi_resolution=60).save(tmp_path / "ball.stl")
    part = Part(str(tmp_path / "ball.stl"), spacing=0.1)
    region = part.crop([0, 2.5], [-1, 1], [0.05, 1])
    np.testing.assert_allclose(region.origin, [0, -1, 0.1])
    np.testing.assert_array_equal(region.dimensions, [26, 21, 10])
    radius = np.linalg.norm(region.extract(["x", "y", "z"]), axis=1)
    inside = region.extract("inside")
    assert np.all(inside[radius < 1.98]) and not np.any(inside[radius > 2.0])


def test_sample():
    ball = pv.Sphere(2.0, theta_resolution=60, phi_resolution=60)
    part = Part(ball, spacing=0.1).run(make_grains, size=3)
    regions = list(part.sample(5, size=1))
    assert len({tuple(region.origin) for region in regions}) == 5
    for region in regions:
        assert np.all(region.extract("inside"))
        np.testing.assert_array_equal(region.dimensions, [11, 11, 11])
    other = next(part.sample(1, size=1, seed=1))
    assert tuple(other.origin) not in {tuple(region.origin) for region in regions}
    # Each region is the crop at its place
    x, y, z = np.transpose([regions[0].min_corner, regions[0].max_corner])
    assert_equal(regions[0], part.crop(x, y, z))
    with pytest.raises(ValueError, match="No place"):
        next(Part(ball, spacing=0.5).sample(1, size=3))


def test_sample_from_an_endless_block():
    first, second = Part().run(make_grains).sample(2, size=9)
    assert first.num_points == second.num_points == 1000
    assert np.all(first.extract("luck") != second.extract("luck"))


def test_region_outside_the_shape():
    part = Part(pv.Cube(x_length=4, y_length=4, z_length=4), spacing=0.25)
    with pytest.raises(ValueError, match="outside the shape"):
        part.run(make_grains).crop([3, 4], [0, 1], [0, 1])
    with pytest.warns(UserWarning, match="Only 50% of the region is inside"):
        region = part.crop([1.25, 3], [0, 1], [0, 1])
    assert np.mean(region.extract("inside")) == 0.5


@pytest.mark.parametrize("spacing", [20, 1e-4])
def test_shape_and_spacing_in_different_units(spacing):
    part = Part(pv.Cube(x_length=4, y_length=4, z_length=4), spacing=spacing)
    for get_region in (
        lambda: part.crop([0, 1], [0, 1], [0, 1]),
        lambda: next(part.sample(1, size=1)),
    ):
        with pytest.raises(ValueError, match="points.*same units"):
            get_region()


def test_open_shape_raises_error():
    with pytest.raises(ValueError, match="closed"):
        Part(pv.Plane())


def test_error_if_a_step_changes_the_points():
    with pytest.raises(ValueError, match="changed the points"):
        Part().run(lambda m: m.crop_by_id([0, 3])).crop(*REGION)


def test_reroll():
    luck = reroll(0.5, np.arange(100_000))
    assert np.all((luck >= 0) & (luck < 1)) and len(np.unique(luck)) == len(luck)
    np.testing.assert_array_equal(luck, reroll(0.5, np.arange(100_000)))
    for numbers in (luck, reroll(luck, 0), reroll(luck, 1)):
        counts, _ = np.histogram(numbers, 10, (0, 1))
        np.testing.assert_allclose(counts, 10_000, rtol=0.05)
    assert abs(np.corrcoef(luck, reroll(luck, 1))[0, 1]) < 0.02

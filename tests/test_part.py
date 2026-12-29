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


import materialite.part as part_module
import numpy as np
import pytest
import pyvista as pv
from materialite import Material, Order4SymmetricTensor, Part, reroll
from materialite.models import GrainCoarseningModel
from materialite.models.small_strain_fft import Elastic, LoadSchedule, SmallStrainFFT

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
    return part._calculate(low - border, high + border).crop(*REGION)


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


def test_seed_and_place_change_luck():
    luck = Part().crop(*REGION).extract("luck")
    assert np.all(luck != Part(seed=1).crop(*REGION).extract("luck"))
    assert np.all(luck != Part().crop([1, 10], *REGION[1:]).extract("luck"))


def test_error_if_grains_depend_on_the_size_of_the_box():
    for step in (
        lambda m: m.create_voronoi(50),
        lambda m: m.create_voronoi(50, rng=np.random.default_rng(0)),
    ):
        with pytest.raises(ValueError, match="still changes"):
            Part().run(step).crop([0, 5], [0, 5], [0, 5])


def test_error_if_a_step_has_its_own_random_numbers():
    rng = np.random.default_rng(0)
    for step in (
        lambda m: m.create_voronoi(50, rng=rng, periodic=True),
        lambda m: m.create_fields({"new_grain": rng.random(m.num_points) < 0.0005}),
    ):
        with pytest.raises(ValueError, match="luck of the points"):
            Part().run(step).crop(*REGION)


@pytest.mark.parametrize("size", [5, 40])
def test_stress_raises_error_before_the_box_gets_large(size, monkeypatch):
    boxes = []
    calculate = Part._calculate
    monkeypatch.setattr(
        Part, "_calculate", lambda *args: boxes.append(args) or calculate(*args)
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


def get_stiffness(material):
    stress = pull(material).extract("stress").cartesian[:, 2, 2]
    return stress.mean() / 0.001


def test_measure_stiffness():
    # 226.9 +- 0.1 is the average of 40 cubes, 64 points wide
    part = Part().run(make_grains)
    result = part.measure(get_stiffness, within=0.05, sizes=(8, 16))
    assert abs(result.value - 226.9) < result.error < 0.05 * result.value
    assert str(result).startswith(f"{result.value:.4g} +- ")


def test_measure_curve():
    part = Part().run(make_grains)

    def get_shares(material):
        luck = material.extract("luck")
        return [np.mean(luck < limit) for limit in (0.2, 0.5, 1)]

    result = part.measure(get_shares, within=0.05, seed=1)
    assert np.all(np.abs(result.value - [0.2, 0.5, 1]) <= result.error)
    assert result.error[2] == 0 and np.max(result.error) <= 0.05
    again = part.measure(get_shares, within=0.05, seed=1)
    np.testing.assert_array_equal(again.value, result.value)


def test_measure_does_not_stop_before_it_has_seen_something():
    # One point in 5,000 is a pore. The first cubes have none, and agree exactly
    part = Part()
    result = part.measure(lambda m: 1 - 100 * np.mean(m.extract("luck") < 2e-4))
    assert result.size > 8
    assert abs(result.value - 0.98) <= result.error <= 0.01


def test_measure_in_a_thin_shape():
    plate = pv.Box([0, 100, 0, 100, 0, 20]).triangulate()
    result = Part(plate).measure(lambda m: m.extract("z").mean(), within=0.2)
    assert result.size <= 16 and abs(result.value - 10) < result.error
    with pytest.raises(ValueError, match="No place"):
        Part(plate).measure(get_stiffness, sizes=(32, 64))


def test_measure_refuses_a_property_that_is_not_finite():
    with pytest.raises(ValueError, match="not finite"):
        Part().measure(lambda m: np.nan)


class FakePart(Part):
    """Cubes with a made-up property that is 1 for a cube as large as the part."""

    def __init__(self, power, effect=0.05, spread=0.05, seed=0):
        super().__init__()
        self.rng = np.random.default_rng(seed)
        self.power, self.effect, self.spread = power, effect, spread

    def get_mean(self, size):
        # What is missing at this size, with a factor of 2^power for every doubling
        if self.power == 0:
            return 1 - self.effect * np.log2(1e6 / size)
        return 1 - self.effect * (16 / size) ** self.power

    def sample(self, num_regions, size, seed):
        size = int(size) + 1
        spread = self.spread * (16 / size) ** 1.5
        for _ in range(num_regions):
            whole = self.get_mean(size) + spread * self.rng.standard_normal()
            change = self.get_mean(size) - self.get_mean(size / 2)
            blocks = whole - change + 0.2 * spread * self.rng.standard_normal()
            yield whole, blocks


@pytest.fixture
def use_fake_blocks(monkeypatch):
    monkeypatch.setattr(part_module, "_cut_into_blocks", lambda cube: [cube[1:]])


@pytest.mark.parametrize("power, effect", [(1, 0.05), (2, 0.1), (3, 0.1), (3, 0)])
def test_error_holds_the_truth_as_often_as_it_says(use_fake_blocks, power, effect):
    results = [
        FakePart(power, effect, seed=seed).measure(lambda cube: cube[0], within=0.02)
        for seed in range(50)
    ]
    assert all(result.error <= 0.02 * result.value for result in results)
    assert sum(abs(result.value - 1) <= result.error for result in results) >= 45


def test_maximum_is_not_settled(use_fake_blocks):
    # The property changes by as much with every doubling, up to the size of the part
    with pytest.warns(UserWarning, match="changes with the size"):
        result = FakePart(power=0).measure(lambda cube: cube[0], within=0.05)
    assert abs(result.value - 1) <= result.error and result.error > 0.2

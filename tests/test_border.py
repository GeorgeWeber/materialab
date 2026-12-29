import numpy as np
import pytest
from materialite import KeyedRandom, Material
from materialite.border import Bordered, add_border, check_border, find_border
from materialite.models import (
    GrainCoarseningModel,
    LaserPath,
    RosenthalSolidificationModel,
    VoronoiGrains,
)
from numpy.testing import assert_allclose, assert_array_equal
from scipy.ndimage import convolve1d, maximum_filter


@pytest.fixture
def window():
    return Material([6, 5, 4], origin=[1000, -50, 3]).create_uniform_field("seed", 1)


def luck(material):
    # One random number per point
    return (
        KeyedRandom.from_material(material, "luck")
        .random()
        .reshape(material.dimensions)
    )


def grow_grains(material):
    material = material.run(VoronoiGrains(grain_size=3))
    return material.run(GrainCoarseningModel(sweeps=3, keyed=True))


def test_add_border(window):
    larger = add_border(window, [[1, 2], [0, 3], [4, 0]])
    assert_array_equal(larger.dimensions, [9, 8, 8])
    assert_array_equal(larger.origin, [999, -50, -1])
    assert_array_equal(larger.extract("seed"), 1)


def test_add_border_non_uniform_field(window):
    window = window.create_fields({"grain": np.arange(window.num_points)})
    with pytest.raises(ValueError, match="grain"):
        add_border(window, 1)


@pytest.mark.parametrize("border", [2, [2, 0, 1], [[1, 2], [0, 3], [4, 0]]])
def test_bordered_returns_window(window, border):
    def model(material):
        return material.create_fields({"double": 2 * material.extract("x")})

    result = window.run(Bordered(model, border))
    assert_array_equal(result.dimensions, window.dimensions)
    assert_array_equal(result.origin, window.origin)
    assert_array_equal(result.extract("double"), 2 * window.extract("x"))


@pytest.mark.parametrize("reach", [0, 1, 3, 8])
def test_find_known_border(window, reach):
    def largest_nearby(material):
        numbers = (10**6 * luck(material)).astype(int)
        return material.create_fields(
            {"largest": maximum_filter(numbers, 2 * reach + 1).ravel()}
        )

    # The largest number is often nearer than the reach, so test many windows
    search = find_border(largest_nearby, window, "largest", num_windows=30)
    assert search.border == reach
    assert_array_equal(search.check, 0)
    assert f"{reach} points is wide enough" in str(search)


def test_find_border_on_some_sides(window):
    def largest_below(material):
        numbers = luck(material)
        largest = [
            numbers[:, :, max(0, i - 3) : i + 1].max(axis=2)
            for i in range(len(numbers.T))
        ]
        return material.create_fields({"largest": np.stack(largest, axis=2).ravel()})

    sides = [[0, 0], [0, 0], [1, 0]]
    search = find_border(largest_below, window, "largest", num_windows=20, sides=sides)
    assert search.border == 3


def test_no_border_for_infinite_memory(window):
    def count_below(material):
        is_odd = np.cumsum(luck(material) > 0.5, axis=2) % 2
        return material.create_fields({"is_odd": is_odd.ravel()})

    search = find_border(count_below, window, "is_odd", max_border=16)
    assert search.border is None
    # Two stand-ins differ in half of the columns
    assert_allclose(search.limit, 0.25, atol=0.08)
    assert "does not forget" in str(search)


def test_no_border_for_unkeyed_random_numbers(window):
    def unkeyed(material):
        return material.create_random_integer_field("grain", 0, 100)

    search = find_border(unkeyed, window, "grain", max_border=8)
    assert search.border is None
    assert "different answers for the same material" in str(search)


def test_no_border_for_answer_that_depends_on_box(window):
    def seeded_for_the_box(material):
        rng = np.random.default_rng(3)
        return material.create_random_integer_field("grain", 0, 100, rng=rng)

    search = find_border(seeded_for_the_box, window, "grain", max_border=8)
    assert search.border is None
    assert "depends on the box" in str(search)


def test_predicted_border_for_long_range_interaction(window):
    def attract(material):
        distance = np.abs(np.arange(-200, 201))
        weights = 1 / np.maximum(distance, 1) ** 2.0
        pull = convolve1d(luck(material) - 0.5, weights, axis=2, mode="constant")
        return material.create_fields({"pull": pull.ravel()})

    search = find_border(
        attract,
        window,
        "pull",
        relative_tolerance=0.001,
        max_border=16,
        sides=[0, 0, 1],
    )
    assert search.border is None
    assert "is falling" in str(search)
    assert np.all(np.diff([e.mean() for e in search.errors.values()]) < 0)

    search = find_border(
        attract, window, "pull", relative_tolerance=0.2, max_border=16, sides=[0, 0, 1]
    )
    assert search.border <= 16
    assert search.check.max() <= 0.2


def test_check_border_agrees_with_true_error(window):
    border = 1

    def error_in_whole(seed):
        whole = Material([16, 16, 16], origin=[0, 0, 0])
        whole = whole.create_uniform_field("seed", seed)
        blank = whole[5:11, 5:11, 5:11]
        window = blank.run(Bordered(grow_grains, border)).extract("grain")
        truth = grow_grains(whole)[5:11, 5:11, 5:11].extract("grain")
        return np.mean(window != truth)

    window = Material([6, 6, 6]).create_uniform_field("seed", 1)
    estimate = check_border(grow_grains, window, "grain", border, num_windows=30)
    truth = np.array([error_in_whole(seed) for seed in range(30)])

    uncertainty = np.sqrt((estimate.var() + truth.var()) / 30)
    assert truth.mean() > 0.05
    assert abs(estimate.mean() - truth.mean()) < 4 * uncertainty


def test_grain_coarsening_window_is_part_of_whole():
    whole = Material([30, 28, 26], origin=[7, 0, -90]).create_uniform_field("seed", 5)
    window = whole[12:18, 11:17, 10:16]

    result = window.run(Bordered(grow_grains, 9))
    expected = grow_grains(whole)[12:18, 11:17, 10:16]

    assert len(np.unique(expected.extract("grain"))) > 1
    assert_array_equal(result.extract("grain"), expected.extract("grain"))


def test_rosenthal_window_is_part_of_whole():
    spacing = [5.0e-6] * 3
    laser_path = LaserPath.single_line_scan(
        start=[-1.0e-4, 0, 0], end=[5.0e-4, 0, 0], velocity=0.96, power=150.0
    )
    model = RosenthalSolidificationModel(
        laser_path,
        thermophysical_properties={
            "conductivity": 29.6,
            "diffusivity": 4.79e-6,
            "absorptivity": 0.46,
            "melt_temperature": 1609.0,
        },
        solidification_properties={"prefactor": 1.2e-5, "exponent": 2.6},
        time_step_duration=5.2e-6,
        smoothing_steps=1,
        keyed=True,
    )

    def melt(material):
        return material.run(VoronoiGrains(grain_size=4)).run(model)

    whole = Material([12, 70, 40], origin=[0, -1.75e-4, -1.95e-4], spacing=spacing)
    whole = whole.create_uniform_field("seed", 2)
    window = whole[3:9, 30:40, 34:40]

    # Every melted point is in the material, so only the surroundings below differ
    result = window.run(Bordered(melt, [[3, 3], [30, 30], [25, 0]])).extract("grain")
    expected = melt(whole)[3:9, 30:40, 34:40].extract("grain")
    solid = whole.run(VoronoiGrains(grain_size=4))[3:9, 30:40, 34:40].extract("grain")

    assert np.mean(solid != expected) > 0.4
    assert_array_equal(result, expected)


def test_error_for_model_that_changes_the_points(window):
    def trim(material):
        return luck_field(material).crop_by_id(x=(1, 100))

    def luck_field(material):
        return material.create_fields({"luck": luck(material).ravel()})

    with pytest.raises(ValueError, match="points it was given"):
        window.run(Bordered(trim, 2))


def test_relative_tolerance_is_a_fraction(window):
    with pytest.raises(ValueError, match="not in the units of the field"):
        find_border(grow_grains, window, "grain", relative_tolerance=1.0)

# Copyright 2026 Brodan Richter
#
# Licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

import copy
import pickle
import re
import warnings

import numpy as np
import pytest
from gpu_check import needs_gpu
from materialite.hot_swap import (
    AutomatonSolidification,
    ConvolutionTemperature,
    FiniteDifferenceTemperature,
    HotSwap,
    PottsCoarsening,
    RodgersSolidification,
)
from materialite.models import (
    LaserPath,
    RosenthalTemperature,
    SolidificationConditions,
    SolidificationModel,
)
from test_hot_swap import (
    LIQUIDUS,
    PROPERTIES,
    SOURCES,
    SPACING,
    grains,
    laser_and_wait,
    recorded,
)
from test_hot_swap import tip_speed

from materialite import Material, Orientation

pytestmark = pytest.mark.filterwarnings("ignore:A grain tilted by 20 degrees")


def automaton(**more):
    return AutomatonSolidification(SolidificationModel(tip_speed, **more))


def finite_difference():
    path = LaserPath.single_line_scan(
        start=[3e-5, 5e-5, 5.5e-5], end=[9e-5, 5e-5, 5.5e-5], velocity=0.5, power=25.0
    )
    return FiniteDifferenceTemperature(
        path,
        4e-6,
        25e-6,
        cooling_time=4e-4,
        heat_of_fusion=1.5e9,
        solidus_temperature=1533.0,
        liquidus_temperature=LIQUIDUS,
    )


ALL_SOURCES = {**SOURCES, "finite difference": finite_difference}


def assert_same_fields(new, expected, fields, where=slice(None)):
    for field in fields:
        values = [m.extract(field) for m in (new, expected)]
        values = [getattr(v, "components", v)[where] for v in values]
        np.testing.assert_array_equal(*values, err_msg=field)


@pytest.mark.parametrize("source", ["rosenthal", "convolution"])
def test_one_melt_grows_as_in_the_model_by_itself(source):
    material = grains([24, 20, 12], 30)
    conditions = SolidificationConditions(SOURCES[source](), LIQUIDUS)
    expected = SolidificationModel(tip_speed)(conditions(material))
    new = HotSwap(SOURCES[source](), LIQUIDUS, automaton())(material)
    assert np.isfinite(new.extract("capture_time")).sum() > 1000
    assert_same_fields(new, expected, ["grain", "capture_time"])
    np.testing.assert_array_equal(
        new.extract("orientation").rotation_matrix,
        expected.extract("orientation").rotation_matrix,
    )


@pytest.mark.parametrize("origin", [(0, 0, 0), (5, 3, 7)])
def test_block_of_the_melt_breaks_ties_as_the_whole_material_does(origin):
    # The model gets the melt with one layer of points around it, here a block that
    # starts at (0, 6, 3). Envelopes that reach a point equally deep are told apart
    # by a number made from places in space, so the block has to say where it is,
    # and that includes where the Material itself starts
    start = np.multiply(origin, SPACING)
    material = Material(dimensions=[36, 36, 16], spacing=[SPACING] * 3, origin=start)
    material = material.create_voronoi(
        num_regions=120, label="grain", rng=np.random.default_rng(1)
    ).assign_random_orientations(region_label="grain", rng=np.random.default_rng(2))

    def source():
        x, y, z = start + np.multiply([0, 17.5, 15], SPACING)
        path = LaserPath.single_line_scan(
            start=[x - 4e-4, y, z],
            end=[x + 35 * SPACING + 4e-4, y, z],
            velocity=0.5,
            power=40,
        )
        return RosenthalTemperature(path, time_step=2e-6)

    conditions = SolidificationConditions(source(), LIQUIDUS)
    expected = SolidificationModel(tip_speed)(conditions(material))
    new = HotSwap(source(), LIQUIDUS, automaton())(material)
    melted = np.isfinite(expected.extract("capture_time"))
    ids = np.column_stack(np.unravel_index(np.flatnonzero(melted), [36, 36, 16]))
    np.testing.assert_array_equal(np.maximum(ids.min(axis=0) - 1, 0), [0, 6, 3])
    np.testing.assert_array_equal(new.extract("grain"), expected.extract("grain"))


CONDITIONS = (
    "liquidus_time", "cooling_rate", "thermal_gradient", "front_speed", "melt_count"
)  # fmt: skip


def two_tracks():
    """The second one melts a part of the first again."""
    path = LaserPath(
        start_positions=[[3e-5, 4e-5, 5.5e-5], [3e-5, 5.5e-5, 5.5e-5]],
        end_positions=[[9e-5, 4e-5, 5.5e-5], [9e-5, 5.5e-5, 5.5e-5]],
        start_times=[0.0, 5e-4],
        end_times=[1.2e-4, 6.2e-4],
        powers=[25.0, 25.0],
    )
    return FiniteDifferenceTemperature(path, 4e-6, 25e-6, cooling_time=4e-4)


@pytest.mark.parametrize("source", [*ALL_SOURCES, "two tracks"])
def test_the_conditions_are_those_of_solidification_conditions(source):
    make = {**ALL_SOURCES, "two tracks": two_tracks}[source]
    material = grains([24, 20, 12], 30)
    expected = SolidificationConditions(make(), LIQUIDUS)(material)
    plain = HotSwap(make(), LIQUIDUS, automaton())(material)
    new = HotSwap(make(), LIQUIDUS, automaton(), record_conditions=True)(material)
    most = {"two tracks": 2}.get(source, 1)
    assert new.extract("melt_count").max() == most
    assert_same_fields(new, expected, CONDITIONS)
    # Nothing else changes, and nobody gets them unasked
    assert set(new.get_fields()) - set(plain.get_fields()) == set(CONDITIONS)
    assert_same_fields(new, plain, ["grain", "capture_time"])


def test_powder_that_gets_hot_has_no_conditions():
    material = grains([24, 20, 12], 30)
    powder = material.extract("z_id") == 11
    material = material.create_fields({"solid": np.where(powder, 0.0, 1.0)})
    new = HotSwap(finite_difference(), solidification=automaton(), record_conditions=True)
    new = new(material)
    assert new.extract("melt_count")[powder].max() == 0
    assert np.all(np.isnan(new.extract("front_speed")[powder]))
    # The metal below keeps the conditions that the temperatures give it
    expected = SolidificationConditions(finite_difference(), LIQUIDUS)(material)
    assert_same_fields(new, expected, ["melt_count", "front_speed"], ~powder)
    assert np.nanmax(new.extract("front_speed")) > 0


def test_the_model_can_be_given_by_itself():
    material = grains([24, 20, 12], 30)
    # With nucleation, so that the random numbers count too
    model = SolidificationModel(tip_speed, site_density=1e14, nucleation_undercooling=5.0)
    # The liquidus is that of the source
    direct = HotSwap(finite_difference(), solidification=model, seed=3)
    wrapped = HotSwap(finite_difference(), LIQUIDUS, AutomatonSolidification(model), seed=3)
    direct, wrapped = direct(material), wrapped(material)
    assert np.isfinite(direct.extract("capture_time")).sum() > 300
    assert_same_fields(direct, wrapped, ["grain", "capture_time"])


@pytest.mark.parametrize("source", ALL_SOURCES)
def test_works_with_every_source_and_with_coarsening(source, recwarn):
    material = grains([24, 20, 12], 30)
    # Much faster than in a real alloy, so that it shows in this short time
    potts = PottsCoarsening(Q=285e3, K_0=900.0, K_MC=0.27695)
    new = HotSwap(ALL_SOURCES[source](), LIQUIDUS, automaton(), potts)(material)
    before, after = material.extract("grain"), new.extract("grain")
    froze = np.isfinite(new.extract("capture_time"))
    assert 300 < froze.sum() < material.num_points
    assert np.any(before[~froze] != after[~froze])
    assert not [w for w in recwarn if "before they melted" in str(w.message)]


def column_beside_a_hot_spot(temperatures_of_top, seconds=1e-3):
    """
    A column of eight points beside one that stays liquid, with nothing in between.

    It freezes from the top, where one point stays solid. The lower half cools once. The
    upper half, between that and the solid, has the temperatures given.
    """
    material = Material(dimensions=[3, 1, 8], spacing=[SPACING] * 3)
    x, z = material.extract("x_id"), material.extract("z_id")
    material = material.create_fields({"grain": np.where(x == 0, z, 10 + z)})
    material = material.create_fields({"solid": np.where(x == 1, 0.0, 1.0)})
    material = material.create_uniform_field("orientation", Orientation.identity())
    column = (x == 0) & (z < 7)
    all_temperatures = []
    for step, top in enumerate(temperatures_of_top):
        temperature = np.full(24, 1000.0)
        cooling = 1700.0 - 2.0 * z if step == 0 else 1500.0 - 2.0 * z
        temperature[column] = np.where(z >= 4, top - 2.0 * z, cooling)[column]
        temperature[(x == 2) & (z == 7)] = 1700.0
        all_temperatures.append(temperature)
    times = seconds * np.arange(len(temperatures_of_top))
    return material, recorded(times, *all_temperatures), column, z


@pytest.mark.filterwarnings("ignore:1 points were still liquid")
def test_metal_that_melts_again_grows_from_metal_that_froze_before():
    """The hot spot keeps the melt alive, so the model must not wait for its end."""
    tops = [1700.0, 1500.0, 1400.0, 1700.0, 1500.0, 1400.0]
    material, source, column, z = column_beside_a_hot_spot(tops)
    new = HotSwap(source, LIQUIDUS, automaton())(material)
    capture_time = new.extract("capture_time")
    lower, upper = column & (z < 4), column & (z >= 4)
    assert np.all((capture_time[lower] > 0) & (capture_time[lower] < 1.1e-3))
    assert np.all((capture_time[upper] > 3e-3) & (capture_time[upper] < 4.1e-3))
    assert np.all(new.extract("grain")[column] == 7)
    # Without the second melting, all of it has frozen in the first cooling
    material, source, column, _ = column_beside_a_hot_spot(tops[:3])
    once = HotSwap(source, LIQUIDUS, automaton())(material)
    assert np.all(once.extract("capture_time")[column] < 1.1e-3)


@pytest.mark.filterwarnings("ignore:1 points were still liquid")
def test_metal_that_gets_hot_in_no_time_grows_from_metal_that_froze_before():
    # The upper half gets hot in a jump, so that no step ends with it above the liquidus
    tops = [1700.0, 1500.0, 1400.0, 1700.0, 1500.0, 1400.0]
    material, source, column, z = column_beside_a_hot_spot(tops)
    source.times = 1e-3 * np.array([0, 1, 2, 2, 3, 4])
    new = HotSwap(source, LIQUIDUS, automaton())(material)
    capture_time = new.extract("capture_time")
    lower, upper = column & (z < 4), column & (z >= 4)
    assert np.all((capture_time[lower] > 0) & (capture_time[lower] < 1.1e-3))
    assert np.all((capture_time[upper] > 2e-3) & (capture_time[upper] < 3.1e-3))
    assert np.all(new.extract("grain")[column] == 7)


@pytest.mark.filterwarnings("ignore:4 points were still liquid")
def test_metal_that_melts_again_and_stays_liquid_gets_the_grain_in_between():
    material, source, column, z = column_beside_a_hot_spot([1700.0, 1500.0, 1700.0])
    new = HotSwap(source, LIQUIDUS, automaton())(material)
    # The grain at the top had taken all of the column before it melted again
    assert np.all(new.extract("grain")[column] == 7)
    is_known = np.isfinite(new.extract("capture_time")[column])
    np.testing.assert_array_equal(is_known, z[column] < 4)


def test_each_warning_of_the_model_shows_once_with_its_largest_numbers():
    material = grains([16, 16, 16], 20)
    x, z = material.extract("x_id"), material.extract("z_id")
    # Three melts of 3, 8 and 2 layers, with a time between them in which all is solid
    hot = [
        np.where((x >= low) & (x < high), 1700.0 + 5 * z, 1400.0)
        for low, high in ((0, 3), (4, 12), (13, 15))
    ]
    source = recorded(
        1e-3 * np.arange(6), hot[0], 1400.0, hot[1], 1400.0, hot[2], 1400.0
    )

    simulate = HotSwap(source, LIQUIDUS, automaton())
    for _ in range(2):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("default")
            simulate(material)
        messages = [str(w.message) for w in caught]
        assert len(messages) == 1
        assert "A grain tilted" in messages[0] and "3 times" in messages[0]

    # Of a law, each time that the model asks it
    sizes = []

    def speed(undercooling):
        sizes.append(np.size(undercooling))
        warnings.warn(f"{sizes[-1]} points are above the end of the law.")
        return tip_speed(undercooling)

    simulate = HotSwap(
        source, LIQUIDUS, AutomatonSolidification(SolidificationModel(speed))
    )
    with pytest.warns(UserWarning) as caught:
        simulate(material)
    messages = [str(w.message) for w in caught if "end of the law" in str(w.message)]
    assert len(messages) == 1 and len(set(sizes)) > 3
    assert messages[0].startswith(f"{max(sizes)} points")
    assert f"{len(sizes)} times" in messages[0]


def test_the_warning_of_a_coarse_grid_shows_the_smallest_distance(monkeypatch):
    material = grains([16, 8, 16], 20)
    x, z = material.extract("x_id"), material.extract("z_id")
    # The second melt cools ten times as fast from the same temperatures
    hot = [
        np.where((x >= low) & (x < low + 6), 1700.0 + 5 * z, 1400.0) for low in (0, 9)
    ]
    source = recorded([0, 1e-3, 2e-3, 2.1e-3], hot[0], 1400.0, hot[1], 1400.0)
    alone = []
    warn = warnings.warn

    def watch(message, *more, **settings):
        alone.append(str(message))
        warn(message, *more, **settings)

    monkeypatch.setattr(warnings, "warn", watch)
    with pytest.warns(UserWarning, match="A grain tilted") as caught:
        HotSwap(source, LIQUIDUS, automaton())(material)
    distances = [
        float(re.search(r"one by (\S+) m", text)[1]) for text in alone if "tilted" in text
    ]
    assert len(set(distances)) == 2
    (shown,) = [str(w.message) for w in caught if "tilted" in str(w.message)]
    assert f"one by {min(distances):.3g} m" in shown
    assert "2 times. This is the one with the smallest numbers" in shown


@pytest.mark.parametrize(
    "duplicate", [copy.deepcopy, lambda model: pickle.loads(pickle.dumps(model))]
)
def test_a_simulation_can_be_copied_after_a_run(duplicate):
    material = grains([8, 8, 8], 10)
    hot = np.where(material.extract("x_id") < 4, 1700.0, 1400.0)
    model = SolidificationModel(tip_speed)
    simulate = HotSwap(recorded([0, 1e-3], hot, 1400.0), LIQUIDUS, model)
    new = simulate(material)
    again = duplicate(simulate)(material)
    np.testing.assert_array_equal(new.extract("grain"), again.extract("grain"))


class Failing:
    """Melts and freezes a block, and then has no more temperatures to give."""

    def get_temperatures(self, material):
        hot = np.where(material.extract("x_id") < 4, 1700.0, 1400.0)
        yield 0.0, hot + 5 * material.extract("z_id")
        yield 1e-3, np.full(material.num_points, 1400.0)
        raise RuntimeError("the source broke")


def test_the_warnings_of_the_model_show_also_if_the_source_fails():
    simulate = HotSwap(Failing(), LIQUIDUS, automaton())
    with pytest.warns(UserWarning, match="A grain tilted") as caught:
        with pytest.raises(RuntimeError, match="the source broke"):
            simulate(grains([8, 8, 8], 10))
    assert len(caught) == 1


def test_the_warnings_of_the_model_show_also_if_it_fails_itself():
    calls = []

    def speed(undercooling):
        calls.append(1)
        warnings.warn("The law has a limit.")
        if len(calls) > 3:
            raise RuntimeError("the law broke")
        return tip_speed(undercooling)

    material = grains([8, 8, 8], 10)
    hot = np.where(material.extract("x_id") < 4, 1700.0, 1400.0)
    source = recorded([0, 1e-3], hot, 1400.0)
    simulate = HotSwap(
        source, LIQUIDUS, AutomatonSolidification(SolidificationModel(speed))
    )
    with pytest.warns(UserWarning, match="has a limit. .The model said this 4 times"):
        with pytest.raises(RuntimeError, match="the law broke"):
            simulate(material)


def test_liquid_that_no_grain_reaches_keeps_its_grain():
    material = grains([8, 8, 8], 10)
    # An island in powder
    is_metal = np.all(np.abs(material.extract(["x_id", "y_id", "z_id"]) - 3.5) < 2, 1)
    material = material.create_fields({"solid": is_metal.astype(float)})
    source = recorded([0, 1e-3, 2e-3], 1700.0, 1500.0, 1400.0)
    with pytest.warns(UserWarning) as caught:
        new = HotSwap(source, LIQUIDUS, automaton())(material)
    messages = [str(w.message) for w in caught]
    assert any("64 points were still liquid" in message for message in messages)
    assert any("64 melted points were not reached" in message for message in messages)
    np.testing.assert_array_equal(new.extract("grain"), material.extract("grain"))
    assert np.all(np.isnan(new.extract("capture_time")))


def test_no_grain_grows_from_points_that_are_not_there():
    material = Material(dimensions=[8, 8, 20], spacing=[SPACING] * 3)
    height = material.extract("z_id")
    # Grain 3 is on top of the melt, in powder
    grain = np.select([height < 4, height < 14], [1, 2], 3)
    material = material.create_fields(
        {"grain": grain, "solid": np.where(height < 14, 1.0, 0.0)}
    )
    material = material.assign_random_orientations(region_label="grain")
    hot = np.where((height >= 4) & (height < 14), 1700.0, 1500.0)
    source = recorded([0, 1e-3], hot, 1500.0)
    new = HotSwap(source, LIQUIDUS, automaton())(material)
    np.testing.assert_array_equal(new.extract("grain"), np.where(height < 14, 1, 3))


def nucleating():
    return automaton(site_density=2e15, nucleation_undercooling=5.0)


@pytest.mark.parametrize("by_grain", [True, False])
def test_new_grains_get_numbers_orientations_and_rows_in_the_table(by_grain):
    material = grains([16, 16, 16], 20)
    if not by_grain:
        fields = {name: material.extract(name) for name in ("grain", "orientation")}
        material = Material(dimensions=[16] * 3, spacing=[SPACING] * 3)
        material = material.create_fields(fields)
    old = material.extract("grain")
    # Two melts with a time between them in which all is solid
    left = material.extract("x_id") < 8
    hot = [np.where(side, 1700.0, 1400.0) for side in (left, ~left)]
    source = recorded([0, 1e-3, 2e-3, 3e-3], hot[0], 1400.0, hot[1], 1400.0)
    material = material.create_fields({"solid": np.ones(material.num_points)})
    new = HotSwap(source, LIQUIDUS, nucleating(), seed=5)(material)
    grain = new.extract("grain")

    is_new = grain > old.max()
    assert is_new[left].sum() > 100 and is_new[~left].sum() > 100
    rotations = new.extract("orientation").rotation_matrix
    numbers, first, inverse = np.unique(grain, return_index=True, return_inverse=True)
    np.testing.assert_allclose(rotations, rotations[first][inverse.reshape(-1)])
    # No two of the new grains are alike, also not one of each melt
    kinds = np.unique(rotations[first][numbers > old.max()].round(6), axis=0)
    assert len(kinds) == np.sum(numbers > old.max())
    if by_grain:
        table = new.extract_regional_field("grain")
        assert table["grain"].is_unique
        assert set(numbers) <= set(table["grain"])

    again = HotSwap(source, LIQUIDUS, nucleating(), seed=5)(material)
    np.testing.assert_array_equal(again.extract("grain"), grain)
    other = HotSwap(source, LIQUIDUS, nucleating(), seed=6)(material)
    assert np.any(other.extract("grain") != grain)


def test_new_grains_are_those_of_the_model_by_itself():
    material = grains([12, 12, 12], 20)
    hot = np.where(material.extract("z_id") > 0, 1700.0, 1500.0)
    source = recorded([0, 1e-3], hot, 1400.0)
    conditions = SolidificationConditions(source, LIQUIDUS)
    seed = int(np.random.default_rng(5).integers(2**32))
    model = SolidificationModel(
        tip_speed, site_density=2e15, nucleation_undercooling=5.0, seed=seed
    )
    expected = model(conditions(material))
    new = HotSwap(source, LIQUIDUS, nucleating(), seed=5)(material)
    old_grains, new_grains = (
        np.unique(m.extract("grain")).size for m in (material, new)
    )
    assert new_grains > old_grains + 20
    np.testing.assert_array_equal(new.extract("grain"), expected.extract("grain"))
    np.testing.assert_array_equal(
        new.extract("orientation").rotation_matrix,
        expected.extract("orientation").rotation_matrix,
    )


def test_new_grains_do_not_take_the_numbers_of_grains_far_away():
    material = Material(dimensions=[24, 8, 8], spacing=[SPACING] * 3)
    x = material.extract("x_id")
    material = material.create_fields({"grain": np.where(x < 14, 0, x)})
    material = material.assign_random_orientations(region_label="grain")
    melts = (x > 0) & (x < 10)
    source = recorded([0, 1e-3], np.where(melts, 1700.0, 1500.0), 1400.0)
    grain = HotSwap(source, LIQUIDUS, nucleating())(material).extract("grain")
    assert np.sum(grain[melts] > 23) > 50
    assert set(grain[melts & (grain <= 23)]) <= {0}


def test_new_grains_need_whole_numbers():
    material = grains([8, 8, 8], 5)
    fields = {
        "grain": material.extract("grain") + 0.5,
        "orientation": material.extract("orientation"),
    }
    material = Material(dimensions=[8] * 3, spacing=[SPACING] * 3).create_fields(fields)
    hot = np.where(material.extract("z_id") > 2, 1700.0, 1500.0)
    source = recorded([0, 1e-3], hot, 1400.0)
    with pytest.raises(ValueError, match="whole numbers as grain labels"):
        HotSwap(source, LIQUIDUS, nucleating())(material)


def gpu_convolution():
    from materialite.models.convolution_gpu_model import ConvolutionGPUModel

    model = ConvolutionGPUModel(
        z_range=12, thermophysical_props=PROPERTIES, progress_bar=False
    )
    return ConvolutionTemperature(model, laser_and_wait(grains([24, 20, 12], 30)))


def gpu_finite_difference():
    source = finite_difference()
    source.device = "gpu"
    return source


@needs_gpu
@pytest.mark.parametrize(
    "on_gpu, on_cpu",
    [
        (gpu_finite_difference, finite_difference),
        (gpu_convolution, SOURCES["convolution"]),
    ],
)
def test_solidification_conditions_take_a_source_on_the_gpu(on_gpu, on_cpu):
    # Such a source gives CuPy arrays. The conditions are found on the CPU
    material = grains([24, 20, 12], 30)
    found = SolidificationConditions(on_gpu(), LIQUIDUS)(material)
    expected = SolidificationConditions(on_cpu(), LIQUIDUS)(material)
    count = expected.extract("melt_count")
    assert np.sum(count > 0) > 500
    np.testing.assert_array_equal(found.extract("melt_count"), count)
    for label in ["liquidus_time", "cooling_rate"]:
        np.testing.assert_allclose(
            found.extract(label).components,
            expected.extract(label).components,
            rtol=1e-6,
        )


@needs_gpu
def test_gpu_gives_the_grains_of_the_cpu():
    material = grains([24, 20, 12], 30)

    def run(device):
        source = SOURCES["rosenthal"]()
        simulate = HotSwap(source, LIQUIDUS, nucleating(), device=device)
        return simulate(material)

    on_cpu, on_gpu = run("cpu"), run("gpu")
    assert_same_fields(on_gpu, on_cpu, ["grain", "capture_time"])


def with_powder(material):
    """The two highest layers are powder, with grains of their own numbers."""
    powder = material.extract("z_id") >= 10
    return material.create_fields({"solid": np.where(powder, 0.0, 1.0)}), powder


@pytest.mark.parametrize("source", ["rosenthal", "convolution", "finite difference"])
def test_powder_melts_as_in_the_model_by_itself(source):
    material, powder = with_powder(grains([24, 20, 12], 30))
    conditions = SolidificationConditions(ALL_SOURCES[source](), LIQUIDUS)
    expected = SolidificationModel(tip_speed)(conditions(material))
    new = HotSwap(
        ALL_SOURCES[source](), LIQUIDUS, automaton(), record_conditions=True, melt_powder=True
    )(material)
    solid = new.extract("solid")
    assert solid[powder].sum() > 200 and np.all(solid[~powder] == 1)
    fields = ["grain", "solid", "capture_time", "melt_count", "cooling_rate"]
    assert_same_fields(new, expected, fields)


@pytest.mark.parametrize("rule", [automaton, lambda: RodgersSolidification(tip_speed)])
def test_metal_from_powder_keeps_its_solid_when_the_second_track_melts_it(rule):
    """The temperatures end with the laser, so a part of the melt never freezes."""
    old = grains([24, 20, 12], 30).extract("grain")
    material, powder = with_powder(Material([24, 20, 12], spacing=[SPACING] * 3))
    powder_grain = old.max() + 1
    material = material.create_fields({"grain": np.where(powder, powder_grain, old)})
    material = material.assign_random_orientations("grain", rng=np.random.default_rng(3))
    source = two_tracks()
    source.cooling_time = 0.0
    with pytest.warns(UserWarning, match="still liquid"):
        new = HotSwap(source, LIQUIDUS, rule(), melt_powder=True)(material)
    is_metal = new.extract("grain") != powder_grain
    again = powder & is_metal & np.isnan(new.extract("capture_time"))
    assert again.sum() > 100
    np.testing.assert_array_equal(new.extract("solid"), is_metal)


def test_powder_that_goes_away_before_it_is_grown_is_not_grown_later():
    """It waits for a hot spot, is taken away, and then melts and stays liquid."""
    material = Material(dimensions=[4, 1, 1], spacing=[SPACING] * 3)
    material = material.create_fields(
        {"grain": np.array([0, 5, 6, 7]), "solid": np.array([1.0, 0.0, 0.0, 1.0])}
    )
    material = material.create_uniform_field("orientation", Orientation.identity())
    source = recorded(
        1e-3 * np.arange(5),
        np.array([1000.0, 1700, 1000, 1700]),
        np.array([1000.0, 1500, 1000, 1700]),
        np.array([1000.0, np.nan, 1000, 1700]),
        np.array([1000.0, 1700, 1000, 1700]),
        np.array([1000.0, 1700, 1000, 1700]),
    )
    with pytest.warns(UserWarning, match="still liquid"):
        new = HotSwap(source, LIQUIDUS, automaton(), melt_powder=True)(material)
    assert_same_fields(new, material, ["solid", "grain"])


def test_powder_does_not_melt_unasked():
    material, powder = with_powder(grains([24, 20, 12], 30))
    new = HotSwap(finite_difference(), solidification=automaton())(material)
    assert_same_fields(new, material, ["solid"])
    assert_same_fields(new, material, ["grain"], powder)

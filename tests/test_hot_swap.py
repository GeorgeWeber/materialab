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

from types import SimpleNamespace

import numpy as np
import pytest
from cupy_stand_in import load_gpu_model
from gpu_check import needs_gpu
from materialite.hot_swap import driver, neighbors, potts, rodgers
from materialite.hot_swap import (
    ConvolutionTemperature,
    DirectionalTemperature,
    HotSwap,
    Rule,
    PottsCoarsening,
    RodgersSolidification,
    UniformTemperature,
)
from materialite.hot_swap.driver import ABSENT, LIQUID
from materialite.models import FieldTemperature, LaserPath, RosenthalTemperature
from materialite.models import convolution_steps
from materialite.models.convolution_model import ConvolutionModel, LaserBeam
from numba import get_num_threads, set_num_threads

from materialite import Material, Orientation, Scalar

LIQUIDUS = 1609.0
SPACING = 5e-6
PROPERTIES = {
    "thermal_diffusivity": 5e-6,
    "melt_temperature": LIQUIDUS,
    "volumetric_specific_heat": 2e6,
    "power_absorptivity": 0.5,
}
LATENT_HEAT = {
    "vapor_temperature": 3200.0,
    "heat_of_fusion": 1.2e9,
    "heat_of_vapor": 4.0e10,
    "melt_range": 70.0,
    "vapor_range": 10.0,
}


def tip_speed(undercooling):
    return 1.09e-10 * undercooling**5.23


def grains(dimensions, number, spacing=SPACING):
    material = Material(dimensions=dimensions, spacing=[spacing] * 3)
    material = material.create_voronoi(
        num_regions=number, label="grain", rng=np.random.default_rng(1)
    )
    return material.assign_random_orientations(
        region_label="grain", rng=np.random.default_rng(2)
    )


def rosenthal():
    path = LaserPath.single_line_scan(
        start=[0, 5e-5, 5.5e-5], end=[9e-4, 5e-5, 5.5e-5], velocity=0.5, power=40
    )
    return RosenthalTemperature(path, time_step=4e-6)


def laser_and_wait(material, beam_class=LaserBeam, margin=0):
    """One line, up to a margin in points, and then a wait with the laser off."""
    laser = beam_class(
        material,
        laser_velocity=0.5,
        beam_x_radius=25e-6,
        beam_y_radius=25e-6,
        beam_z_radius=25e-6,
        z_start=material.dimensions[2],
    )
    line = np.arange(margin, material.dimensions[0] - margin, 0.9) * SPACING
    x = np.append(line, np.full(40, line[-1]))
    power = np.append(np.full(len(line), 40.0), np.zeros(40))
    time = np.cumsum(np.append(np.full(len(line), 9e-6), np.full(40, 2e-5)))
    one = np.ones(len(x))
    top = material.dimensions[2] * SPACING
    laser.import_beam_path(x, 5e-5 * one, top * one, time, power, 0 * one, 0 * one)
    return laser


def convolution(enthalpy_props=None):
    more = {} if enthalpy_props is None else {"enthalpy_props": enthalpy_props}
    model = ConvolutionModel(
        z_range=12, thermophysical_props=PROPERTIES, progress_bar=False, **more
    )
    return ConvolutionTemperature(model, laser_and_wait(grains([24, 20, 12], 30)))


def recorded(times, *temperatures):
    """A source that gives these temperatures, one number or array for each time."""
    return Recorded(times, temperatures)


class Recorded:
    def __init__(self, times, temperatures):
        self.times, self.temperatures = times, temperatures

    def get_temperatures(self, material):
        for time, temperature in zip(self.times, self.temperatures):
            yield time, np.broadcast_to(temperature, material.num_points)


SOURCES = {
    "rosenthal": rosenthal,
    "directional": lambda: DirectionalTemperature(2e6, 0.1, LIQUIDUS),
    "convolution": convolution,
    "convolution with latent heat": lambda: convolution(LATENT_HEAT),
}
COARSENING = {
    "none": lambda: None,
    # Much faster than in a real alloy, so that it shows in this short time
    "potts": lambda: PottsCoarsening(Q=285e3, K_0=900.0, K_MC=0.27695),
}


@pytest.mark.parametrize("coarsening", COARSENING)
@pytest.mark.parametrize("source", SOURCES)
def test_any_combination_runs(source, coarsening, recwarn):
    material = grains([24, 20, 12], 30)
    simulate = HotSwap(
        SOURCES[source](),
        LIQUIDUS,
        RodgersSolidification(tip_speed),
        COARSENING[coarsening](),
    )
    new = simulate(material)

    assert not [w for w in recwarn if "still liquid" in str(w.message)]
    before, after = material.extract("grain"), new.extract("grain")
    melted = np.isfinite(new.extract("capture_time"))
    assert 300 < melted.sum() < material.num_points
    assert np.mean(before[melted] != after[melted]) > 0.1
    # Only coarsening touches the metal that stayed solid
    assert np.any(before[~melted] != after[~melted]) == (coarsening == "potts")
    assert set(np.unique(after)) <= set(np.unique(before))


@pytest.mark.parametrize("source", SOURCES)
def test_melting_needs_a_solidification_part(source):
    simulate = HotSwap(SOURCES[source](), LIQUIDUS, coarsening=COARSENING["potts"]())
    with pytest.raises(ValueError, match="no solidification part"):
        simulate(grains([24, 20, 12], 30))


def test_nothing_changes_without_parts_and_melting():
    material = grains([8, 8, 8], 10)
    new = HotSwap(recorded([0, 1], 300.0, 1500.0), LIQUIDUS)(material)
    np.testing.assert_array_equal(new.extract("grain"), material.extract("grain"))
    assert np.all(np.isnan(new.extract("capture_time")))


def test_same_seed_gives_the_same_grains_and_another_seed_does_not():
    material = grains([16, 16, 16], 30)

    def run(seed):
        source = DirectionalTemperature(2e6, 0.1, LIQUIDUS)
        rule = RodgersSolidification(tip_speed)
        return HotSwap(source, LIQUIDUS, rule, seed=seed)(material).extract("grain")

    np.testing.assert_array_equal(run(3), run(3))
    assert np.mean(run(3) != run(4)) > 0.05


@pytest.mark.parametrize("points_per_step", [0.5, 0.1])
@pytest.mark.parametrize("spacing", [5e-6, 2.5e-6])
def test_front_follows_the_isotherm_at_the_undercooling_of_the_growth_law(
    spacing, points_per_step
):
    gradient, speed = 1e6, 0.1
    material = Material(dimensions=[8, 8, 70], spacing=[spacing] * 3)
    material = material.create_uniform_field("grain", 1)
    material = material.create_uniform_field("orientation", Orientation.identity())
    source = DirectionalTemperature(
        gradient, speed, LIQUIDUS, end_time=100 * spacing / speed, steps_per_point=10
    )
    rule = RodgersSolidification(tip_speed, points_per_step=points_per_step)
    new = HotSwap(source, LIQUIDUS, rule)(material)

    height = np.arange(40, 60)
    time = new.extract("capture_time").reshape(8, 8, 70)[:, :, height].mean((0, 1))
    undercooling = gradient * (2.5 * spacing + speed * time - height * spacing)
    expected = (speed / 1.09e-10) ** (1 / 5.23)
    # A point is captured whole, so the front is only known to one point
    assert abs(undercooling.mean() - expected) < gradient * spacing


def test_well_aligned_grain_overgrows_a_tilted_one():
    material = Material(dimensions=[24, 6, 60], spacing=[SPACING] * 3)
    grain = np.where(material.extract("x_id") < 12, 1, 2)
    tilted = Orientation.from_euler_angles([[0, 0, 0], [0, np.pi / 4, 0]])
    material = material.create_fields({"grain": grain})
    material = material.create_regional_fields(
        "grain", {"grain": [1, 2], "orientation": tilted}
    )
    source = DirectionalTemperature(2e6, 0.1, LIQUIDUS)
    new = HotSwap(source, LIQUIDUS, RodgersSolidification(tip_speed))(material)

    share = np.mean(new.extract("grain").reshape(24, 6, 60) == 1, axis=(0, 1))
    assert share[0] == 0.5
    assert share[-1] > 0.6


def one_point_per_second(undercooling):
    """The distance in points that a tip travels is then the time in s."""
    return np.full_like(undercooling, SPACING)


def freeze_around_a_corner(distance):
    """Which points of a cube freeze in one step around its one solid corner."""
    material = Material(dimensions=[2, 2, 2], spacing=[SPACING] * 3)
    material = material.create_uniform_field("orientation", Orientation.identity())
    material = material.create_fields({"grain": np.arange(8)})
    # The same temperature everywhere at the end, so a tip has the same reach all around
    source = recorded([0, distance], np.append(1500.0, np.full(7, 1700.0)), 1500.0)
    rule = RodgersSolidification(
        one_point_per_second, smoothing=0, points_per_step=np.inf
    )
    new = HotSwap(source, LIQUIDUS, rule)(material)
    return np.isfinite(new.extract("capture_time")).reshape(2, 2, 2)


@pytest.mark.filterwarnings("ignore:.*still liquid")
@pytest.mark.parametrize(
    "distance, farthest",
    [(0.99, 0), (1.01, 1), (1.40, 1), (1.42, 2), (1.72, 2), (1.74, 3)],
)
def test_a_neighbor_reaches_a_point_only_over_the_distance_between_them(
    distance, farthest
):
    """1 to a face neighbor, the root of 2 to an edge and of 3 to a corner neighbor."""
    number_of_steps = np.indices((2, 2, 2)).sum(axis=0)
    expected = (number_of_steps > 0) & (number_of_steps <= farthest)
    np.testing.assert_array_equal(freeze_around_a_corner(distance), expected)


@pytest.mark.filterwarnings("ignore:.*still liquid")
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_reach_shrinks_with_the_angle_of_the_crystal_to_the_gradient(axis):
    # The columns are the directions of the crystal axes in the Material
    axes = Orientation.from_euler_angles([0.3, 0.6, 0.9]).rotation_matrix
    direction = np.eye(3)[axis]
    crystals = [axes, axes.T]
    cosines = [max(abs(column @ direction) for column in R.T) for R in crystals]
    if axis != 2:  # This rotation and its inverse are alike about z
        assert abs(cosines[0] - cosines[1]) > 0.05

    dimensions = np.where(direction, 2, 1)
    material = Material(dimensions=dimensions, spacing=[SPACING] * 3)
    for crystal, cosine in zip(crystals, cosines):
        solid = material.create_uniform_field(
            "orientation", Orientation.from_rotation_matrix(crystal)
        )
        solid = solid.create_uniform_field("grain", 1)
        for reach in (0.99, 1.01):
            source = recorded([0, reach / cosine], [1500.0, 1700.0], [1500.0, 1600.0])
            rule = RodgersSolidification(one_point_per_second, points_per_step=np.inf)
            new = HotSwap(source, LIQUIDUS, rule)(solid)
            froze = np.isfinite(new.extract("capture_time"))
            np.testing.assert_array_equal(froze, [False, reach > 1])


def test_distance_starts_again_after_the_solid_neighbor_melted():
    material = Material(dimensions=[1, 1, 3], spacing=[SPACING] * 3)
    material = material.create_uniform_field("orientation", Orientation.identity())
    material = material.create_uniform_field("grain", 1)
    # The middle point melts after the top one has 0.6 of the way behind it
    source = recorded(
        [0, 0.6, 1.2, 2.3, 2.9, 3.5],
        [1500.0, 1500.0, 1700.0],
        [1500.0, 1500.0, 1600.0],
        [1500.0, 1700.0, 1600.0],
        *[1500.0] * 3,
    )
    rule = RodgersSolidification(one_point_per_second, points_per_step=np.inf)
    new = HotSwap(source, LIQUIDUS, rule)(material)
    np.testing.assert_allclose(new.extract("capture_time"), [np.nan, 2.3, 3.5])


def test_slope_is_exact_for_a_parabola_and_from_what_is_there_at_an_edge():
    x = np.arange(8.0)
    x[[0, 6]] = np.nan  # Of the points 1 to 5, and 7 alone
    slope = rodgers._get_slope(
        np, np.pad(x**2, 2, constant_values=np.nan), np.arange(2, 10), 1
    )
    np.testing.assert_allclose(slope[1:6], 2 * x[1:6])
    assert slope[7] == 0
    pair = np.array([np.nan, np.nan, 3.0, 7.0, np.nan, np.nan])
    np.testing.assert_allclose(rodgers._get_slope(np, pair, np.array([2, 3]), 1), 4)


@pytest.mark.parametrize("speed", [np.inf, np.nan, -1.0])
def test_growth_law_must_give_a_speed(speed):
    source = DirectionalTemperature(2e6, 0.1, LIQUIDUS)
    rule = RodgersSolidification(lambda undercooling: np.full_like(undercooling, speed))
    with pytest.raises(ValueError, match="finite number of zero or above"):
        HotSwap(source, LIQUIDUS, rule)(grains([6, 6, 12], 8))


def test_convolution_source_ends_at_the_temperature_of_the_model():
    material = grains([24, 20, 12], 30)
    for enthalpy_props in (None, LATENT_HEAT):
        source = convolution(enthalpy_props)
        *_, (_, last) = source.get_temperatures(material)
        model = source.model
        model.auto_assign_fields = True
        model.save_history = False
        model.time_steps = len(source.laser.x_pos) - 2
        expected = model.run(material, laser_and_wait(material), "temperature")
        np.testing.assert_allclose(last, expected.extract("temperature"), rtol=1e-12)


def test_potts_grains_grow_at_the_rate_of_the_model_constant():
    # test_grain_growth_law.py finds an area per grain that grows by 0.5 to 0.65 per
    # try in the same setting. One run scatters by about 0.04, so this takes four
    tries, temperature = 40, 1400.0
    rule = PottsCoarsening(Q=2e5, K_0=1e-3, K_MC=0.3)
    source = recorded([0, tries / rule.get_rate(temperature, SPACING)], 1400.0, 1400.0)
    material = Material(dimensions=[150, 150, 1], spacing=[SPACING] * 3)
    material = material.create_fields({"grain": np.arange(material.num_points)})
    rates = []
    for seed in range(4):
        first = HotSwap(source, LIQUIDUS, coarsening=rule, seed=2 * seed)(material)
        second = HotSwap(source, LIQUIDUS, coarsening=rule, seed=2 * seed + 1)(first)
        area = [
            material.num_points / len(np.unique(new.extract("grain")))
            for new in (first, second)
        ]
        rates.append((area[1] - area[0]) / tries)
    assert 0.5 < np.mean(rates) < 0.65


def test_each_pick_is_one_turn_and_no_point_has_two_at_once(monkeypatch):
    """Which of two writes to one place stays is not defined on a GPU."""
    picked, turns = [], []
    take_turns = neighbors._take_turns

    class Watched(PottsCoarsening):
        def _pick_points(self, state, number):
            picked.append(super()._pick_points(state, number))
            return picked[-1]

    def watch(xp, grain, points, *more):
        turns.append(points)
        assert len(np.unique(points)) == len(points)
        take_turns(xp, grain, points, *more)

    monkeypatch.setattr(neighbors, "_take_turns", watch)
    # So close to the liquidus no point lets its turn pass
    temperature = LIQUIDUS - 1e-9
    rule = Watched(Q=2e5, K_0=1e-3, K_MC=0.3, in_groups=False)
    source = recorded(
        [0, 3 / rule.get_rate(LIQUIDUS, SPACING)], temperature, temperature
    )
    HotSwap(source, LIQUIDUS, coarsening=rule)(grains([8, 8, 8], 60))
    assert len(turns) > len(picked)
    np.testing.assert_array_equal(
        np.sort(np.concatenate(turns)), np.sort(np.concatenate(picked))
    )


def test_long_steps_can_give_the_grains_that_they_gave_before(monkeypatch):
    """The numbers are from the version that had no in_groups."""
    material = Material(dimensions=[10, 10, 10], spacing=[5e-6] * 3)
    material = material.create_fields({"grain": np.arange(1000)})
    source = recorded([0, 5.0], 1400.0, 1400.0)

    def run(**more):
        rule = PottsCoarsening(Q=285e3, K_0=0.2994, K_MC=0.27695, **more)
        new = HotSwap(source, 1609.0, coarsening=rule, seed=3)(material)
        return new.extract("grain")

    in_groups = run()
    np.testing.assert_array_equal(in_groups, run(in_groups=True))
    monkeypatch.setattr(potts, "coarsen_in_groups", None)
    one_by_one = run(in_groups=False)
    assert np.any(one_by_one != in_groups)
    assert len(np.unique(one_by_one)) == 100
    assert np.sum(one_by_one * np.arange(1000)) == 328385031
    first = [112, 112, 12, 112, 305, 17, 17, 17, 119, 119, 112, 112]
    np.testing.assert_array_equal(one_by_one[:12], first)


def test_a_long_step_coarsens_as_much_as_many_short_ones():
    """A long one runs on the loop of GrainCoarseningModel, a short one point by point."""
    rule = PottsCoarsening(Q=285e3, K_0=0.2994, K_MC=0.27695)
    material = Material(dimensions=[40, 40, 40], spacing=[SPACING] * 3)
    material = material.create_fields({"grain": np.arange(material.num_points)})
    x = material.extract("x_id")
    temperature = np.where(x < 20, 1400.0, 1550.0)
    time = 10 / rule.get_rate(1550.0, SPACING)
    short = np.linspace(0, time, 41)
    assert rule.get_rate(LIQUIDUS, SPACING) * short[1] < 1
    numbers = []
    for times in ([0, time], short):
        source = recorded(times, *[temperature] * len(times))
        new = HotSwap(source, LIQUIDUS, coarsening=rule)(material).extract("grain")
        numbers.append([len(np.unique(new[part])) for part in (x < 20, x >= 20)])
    # From seed to seed, both numbers scatter by about 1 %
    np.testing.assert_allclose(*numbers, rtol=0.05)
    assert numbers[0][0] > 3 * numbers[0][1]


@pytest.mark.parametrize("dimensions", [[2, 1, 1], [1, 2, 1], [1, 1, 2]])
def test_neighbors_take_turns(dimensions):
    """Two points that change at the same time only swap their grains."""

    class ChangeAll(Rule):
        def advance(self, state, step):
            neighbors.try_neighbors(state, np.flatnonzero(state.grain >= 0))

    material = Material(dimensions=dimensions, spacing=[SPACING] * 3)
    material = material.create_fields({"grain": [1, 2]})
    source = recorded([0, 1], 300.0, 300.0)
    new = HotSwap(source, LIQUIDUS, coarsening=ChangeAll())(material)
    assert len(np.unique(new.extract("grain"))) == 1


def test_coarsening_follows_the_temperature_of_each_point():
    material = Material(dimensions=[40, 40, 10], spacing=[SPACING] * 3)
    material = material.create_fields({"grain": np.arange(material.num_points)})
    is_hot = material.extract("x_id") < 20
    temperature = np.where(is_hot, 1500.0, 1000.0)
    rule = PottsCoarsening(Q=285e3, K_0=0.2994, K_MC=0.27695)
    time = 5 / rule.get_rate(1500.0, SPACING)
    source = recorded([0, time], temperature, temperature)
    new = HotSwap(source, LIQUIDUS, coarsening=rule)(material).extract("grain")
    changed = new != material.extract("grain")
    assert changed[is_hot].mean() > 0.7
    assert changed[~is_hot].mean() < 0.01


def test_liquid_at_a_jump_or_at_the_end_gets_its_old_grain_back():
    material = grains([8, 8, 8], 10)
    hot = np.where(material.extract("z_id") > 3, 1700.0, 1500.0)
    rule = RodgersSolidification(tip_speed)
    for source, message in (
        (
            recorded([0, 1e-5, 1e-5, 2e-5], 300.0, hot, 300.0, 300.0),
            "256 points fell from the liquidus",
        ),
        (recorded([0, 1e-5], 300.0, hot), "256 points were still liquid"),
    ):
        with pytest.warns(UserWarning, match=message) as caught:
            new = HotSwap(source, LIQUIDUS, rule)(material)
        assert len(caught) == 1
        np.testing.assert_array_equal(new.extract("grain"), material.extract("grain"))
        assert np.all(np.isnan(new.extract("capture_time")))


@pytest.mark.parametrize("source", ["rosenthal", "directional", "convolution"])
def test_a_repeated_time_changes_nothing_if_the_temperature_stays(source, recwarn):
    material = grains([24, 20, 12], 30)
    times, temperatures = zip(*SOURCES[source]().get_temperatures(material))
    rule = RodgersSolidification(tip_speed)

    def run(copies):
        history = recorded(
            np.repeat(times, copies), *np.repeat(temperatures, copies, axis=0)
        )
        return HotSwap(history, LIQUIDUS, rule)(material)

    once, twice = run(1), run(2)
    assert np.isfinite(once.extract("capture_time")).sum() > 300
    for field in ("grain", "capture_time"):
        np.testing.assert_array_equal(twice.extract(field), once.extract(field))
    assert not [w for w in recwarn if "before they melted" in str(w.message)]


def test_second_run_keeps_the_capture_time_of_points_it_does_not_melt():
    material = grains([8, 8, 12], 10)
    height = material.extract("z_id")

    def melt_above(lowest):
        hot = np.where(height >= lowest, 1700.0, 1500.0)
        source = recorded([0, 1e-3, 1e-2], hot, 1560.0, 1500.0)
        return HotSwap(source, LIQUIDUS, RodgersSolidification(tip_speed))

    first = melt_above(4)(material)
    second = melt_above(8)(first)
    old, new = first.extract("capture_time"), second.extract("capture_time")
    np.testing.assert_array_equal(new[height < 8], old[height < 8])
    assert np.isnan(new[height < 4]).all() and np.isfinite(new[height >= 4]).all()
    assert np.any(new[height >= 8] != old[height >= 8])


@pytest.mark.parametrize("how", ["solid", "temperature"])
def test_no_grain_grows_from_points_that_are_not_there(how):
    material = Material(dimensions=[8, 8, 20], spacing=[SPACING] * 3)
    height = material.extract("z_id")
    # Grain 3 is on top of the melt, in powder or in a layer to come
    grain = np.select([height < 4, height < 14], [1, 2], 3)
    material = material.create_fields({"grain": grain})
    material = material.assign_random_orientations(region_label="grain")
    hot = np.where((height >= 4) & (height < 14), 1700.0, 1500.0)
    cold = np.where(hot > LIQUIDUS, 1560.0, 1500.0)
    is_there = height < 14
    if how == "solid":
        material = material.create_fields({"solid": is_there.astype(float)})
    else:
        hot, cold = (np.where(is_there, T, np.nan) for T in (hot, cold))
    source = recorded([0, 1e-4, 2e-3], hot, cold, cold)
    new = HotSwap(source, LIQUIDUS, RodgersSolidification(tip_speed))(material)
    np.testing.assert_array_equal(new.extract("grain"), np.where(is_there, 1, 3))


def test_layer_that_arrives_brings_its_grains():
    material = grains([6, 6, 6], 8)
    lower = np.where(material.extract("z_id") < 3, 400.0, np.nan)
    source = recorded([0, 1, 2], lower, 400.0, 400.0)
    rule = PottsCoarsening(Q=285e3, K_0=0.0, K_MC=0.3)
    new = HotSwap(source, LIQUIDUS, coarsening=rule)(material)
    np.testing.assert_array_equal(new.extract("grain"), material.extract("grain"))


@pytest.mark.parametrize("by_grain", [True, False])
def test_orientations_stay_with_their_grains(by_grain):
    material = grains([16, 16, 16], 20)
    if not by_grain:
        orientation = material.extract("orientation")
        plain = Material(dimensions=[16] * 3, spacing=[SPACING] * 3)
        material = plain.create_fields(
            {"grain": material.extract("grain"), "orientation": orientation}
        )
    source = DirectionalTemperature(2e6, 0.1, LIQUIDUS)
    rule = RodgersSolidification(tip_speed)
    new = HotSwap(source, LIQUIDUS, rule, COARSENING["potts"]())(material)

    old_grain, grain = material.extract("grain"), new.extract("grain")
    assert np.any(old_grain != grain)
    first = {g: np.flatnonzero(old_grain == g)[0] for g in np.unique(old_grain)}
    expected = material.extract("orientation").rotation_matrix[
        [first[g] for g in grain]
    ]
    np.testing.assert_allclose(
        new.extract("orientation").rotation_matrix, expected, atol=1e-12
    )


def test_refuses_what_does_not_fit():
    source, rule = DirectionalTemperature(1e6, 0.1, 1700.0), RodgersSolidification
    with pytest.raises(ValueError, match="1700.0 K"):
        HotSwap(source, LIQUIDUS)
    with pytest.raises(TypeError, match="get_temperatures"):
        HotSwap(300.0, LIQUIDUS)
    with pytest.raises(TypeError, match="Rule or None"):
        HotSwap(source, 1700.0, solidification=tip_speed)
    material = grains([6, 6, 6], 8)
    no_orientation = Material(dimensions=[6] * 3, spacing=[SPACING] * 3)
    no_orientation = no_orientation.create_fields({"grain": material.extract("grain")})
    with pytest.raises(AttributeError, match="crystal orientations"):
        HotSwap(source, 1700.0, rule(tip_speed))(no_orientation)
    mixed = no_orientation.create_fields(
        {"orientation": Orientation.random(216, rng=np.random.default_rng(0))}
    )
    with pytest.raises(ValueError, match="one orientation each"):
        HotSwap(source, 1700.0, rule(tip_speed))(mixed)
    with pytest.raises(ValueError, match="must not decrease"):
        HotSwap(recorded([1, 0], 300.0, 300.0), LIQUIDUS)(material)


def test_a_part_of_your_own_gets_short_steps_and_the_liquid():
    class FreezeAll(Rule):
        def start(self, state):
            self.durations = []

        def longest_step(self, state, step):
            return 0.3

        def advance(self, state, step):
            self.durations.append(step.duration)
            assert bool((state.grain[step.undercooled] == LIQUID).all())
            state.grain[step.undercooled] = 0

    part = FreezeAll()
    source = recorded([0, 1, 2], 1700.0, 1500.0, 1500.0)
    new = HotSwap(source, LIQUIDUS, part)(grains([6, 6, 6], 8))
    np.testing.assert_allclose(part.durations, [0.3, 0.3, 0.3, 0.1] * 2)
    # 1609 K is passed after 0.455 s, in the second of the short steps
    np.testing.assert_allclose(new.extract("capture_time"), 0.6)


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=needs_gpu)])
def test_a_part_of_your_own_gets_all_liquid_points_in_order(device):
    class FreezeSome(Rule):
        def longest_step(self, state, step):
            check(state, step)
            return 0.3

        def advance(self, state, step):
            check(state, step)
            state.grain[step.undercooled[::3]] = 0

    def check(state, step):
        expected = state.xp.flatnonzero(state.grain == LIQUID)
        assert step.liquid.tolist() == expected.tolist()
        numbers.append(len(expected))

    numbers, rng = [], np.random.default_rng(0)
    fields = rng.uniform(1400.0, 1800.0, (6, 216))
    # Some points go away and come back, some are powder, and time stands still once
    fields[rng.random(fields.shape) < 0.1] = np.nan
    material = grains([6, 6, 6], 8).create_fields({"solid": rng.integers(2, size=216)})
    source = Recorded([0, 1, 2, 2, 3, 4], fields)
    HotSwap(source, LIQUIDUS, FreezeSome(), melt_powder=True, device=device)(material)
    assert min(numbers) > 0 and len(set(numbers)) > 5


def test_a_point_that_appears_has_its_temperature_in_every_piece_of_the_step():
    class Watch(Rule):
        def longest_step(self, state, step):
            return 0.3

        def advance(self, state, step):
            inside = state.grain.reshape(8, 5, 5)[2:-2, 2, 2] >= 0
            both = step.before, step.temperature
            # Copies, because the driver writes over its arrays in later steps
            steps.append([each.reshape(8, 5, 5)[2:-2, 2, 2].copy() for each in both])
            assert inside.tolist() == [True, True, True, False]

    steps = []
    # The second point appears, the last one goes away, and the others change
    before, after = [1000.0, np.nan, 1500.0, 1200.0], [1100.0, 900.0, 1400.0, np.nan]
    HotSwap(recorded([0, 1], before, after), LIQUIDUS, coarsening=Watch()).run(
        grains([4, 1, 1], 4)
    )
    assert len(steps) == 4
    for number, (at_start, at_end) in enumerate(steps):
        end = min(0.3 * (number + 1), 1.0)
        for temperature, time in ((at_start, 0.3 * number), (at_end, end)):
            expected = [1000 + 100 * time, 900.0, 1500 - 100 * time]
            np.testing.assert_allclose(temperature[:3], expected, rtol=1e-12)


@pytest.mark.parametrize("longest", [np.inf, 0.3])
def test_a_rule_must_copy_the_temperatures_that_it_keeps(longest):
    class Keep(Rule):
        def start(self, state):
            self.copies, self.arrays, self.expected = [], [], []

        def longest_step(self, state, step):
            return longest

        def advance(self, state, step):
            self.copies.append(step.temperature.copy())
            self.arrays.append(step.temperature)
            self.expected.append(1000.0 + 100.0 * step.end)

    keep = Keep()
    source = recorded([0, 1, 2, 3, 4], *(1000.0 + 100.0 * k for k in range(5)))
    HotSwap(source, LIQUIDUS, coarsening=keep)(grains([3, 3, 3], 2))
    assert len(keep.expected) == (4 if longest == np.inf else 16)
    for copy, expected in zip(keep.copies, keep.expected):
        np.testing.assert_allclose(copy[np.isfinite(copy)], expected, rtol=1e-12)
    # The driver goes on writing in few arrays, so those of early steps have changed
    assert len({id(array) for array in keep.arrays}) <= 4
    first = keep.arrays[0]
    assert not np.any(np.isclose(first[np.isfinite(first)], keep.expected[0]))


@pytest.fixture(params=[None, 1, 3])
def threads(request, monkeypatch):
    """Without threads, and with blocks of points on one thread and on up to three."""
    if request.param is None:
        yield
        return
    most = get_num_threads()
    monkeypatch.setattr(driver, "_FEWEST_FOR_THREADS", 0)
    monkeypatch.setattr(convolution_steps, "_POINTS_PER_THREAD", 1)
    set_num_threads(min(request.param, most))
    yield
    set_num_threads(most)


# Less than a block, whole blocks and a part of one more
@pytest.mark.parametrize("num", [0, 5000, 2 * driver._BLOCK, 2 * driver._BLOCK + 9])
@pytest.mark.parametrize("share", [0.0, 0.05, 1.0])
def test_compiled_looks_at_every_point_find_what_numpy_finds(threads, share, num):
    rng = np.random.default_rng(0)
    temperature = rng.uniform(1400.0, 1800.0, num)
    other = rng.uniform(1400.0, 1800.0, num)
    grain = np.where(rng.random(num) < 0.5, 3, LIQUID)
    temperature[::7] = LIQUIDUS
    changed = rng.random(num) < share
    changed[:1] = changed[-1:] = share > 0
    temperature[changed] = rng.choice([np.nan, np.inf, -np.inf], np.sum(changed))
    grain[rng.random(num) < share] = ABSENT

    found = driver._find_changed_presence(np, temperature, grain)
    is_there, is_absent = np.isfinite(temperature), grain == ABSENT
    expected = np.flatnonzero((is_there & is_absent) | (~is_there & ~is_absent))
    np.testing.assert_array_equal(found, expected)

    found = driver._find_melting(np, temperature, LIQUIDUS, grain)
    expected = np.flatnonzero((temperature >= LIQUIDUS) & (grain >= 0))
    np.testing.assert_array_equal(found, expected)

    found = np.empty(num)
    driver._go_part_of_the_way(other, temperature, 0.3, found)
    np.testing.assert_array_equal(found, 0.3 * (temperature - other) + other)


@pytest.mark.parametrize("num", [0, 5000, 2 * driver._BLOCK, 2 * driver._BLOCK + 9])
@pytest.mark.parametrize("hot", ["none", "first", "last", "some", "all"])
def test_hot_powder_is_split_off_as_in_numpy(threads, hot, num):
    rng = np.random.default_rng(0)
    temperature = rng.uniform(300.0, 1600.0, 2 * num)
    temperature[rng.random(2 * num) < 0.1] = np.nan
    points = rng.choice(2 * num, num, replace=False) if num else np.zeros(0, int)
    some = points[rng.random(num) < 0.3]
    found = {"none": [], "first": points[:3], "last": points[-3:], "some": some}
    temperature[found.get(hot, points)] = LIQUIDUS
    is_hot = temperature[points] >= LIQUIDUS
    expected, rest = points[is_hot], points[~is_hot]
    # The rest may come in any order, and the list that is given may change
    found, left = driver._split_off_hot(np, temperature, points, LIQUIDUS)
    np.testing.assert_array_equal(found, expected)
    np.testing.assert_array_equal(np.sort(left), np.sort(rest))
    expected = temperature.copy()
    expected[left] = np.nan
    driver._take_away(temperature, left)
    np.testing.assert_array_equal(temperature, expected)


def test_any_hot_points_of_a_short_list_are_split_off():
    for number in range(2**6):
        is_hot = np.array([bool(number >> bit & 1) for bit in range(6)])
        temperature = np.where(is_hot, 1700.0, 300.0)
        points = np.arange(6)
        found, left = driver._split_off_hot(np, temperature, points, LIQUIDUS)
        np.testing.assert_array_equal(found, np.flatnonzero(is_hot))
        np.testing.assert_array_equal(np.sort(left), np.flatnonzero(~is_hot))


@pytest.mark.parametrize("more", [-1, 0])
def test_threads_start_at_the_number_of_points_that_pays(more, monkeypatch):
    num = driver._FEWEST_FOR_THREADS + more
    temperature, grain = np.full(num, 300.0), np.zeros(num, dtype=int)
    calls, out = [], np.empty(num)

    def count(name):
        loop = getattr(driver, name)
        monkeypatch.setattr(
            driver, name, lambda *args: calls.append(name) or loop(*args)
        )

    names = ["_find_on_threads", "_go_part_of_the_way_on_threads", "_copy_on_threads"]
    names += ["_find_hot_blocks", "_take_away_on_threads"]
    for name in names:
        count(name)
    driver._find_melting(np, temperature, LIQUIDUS, grain)
    driver._find_changed_presence(np, temperature, grain)
    driver._go_part_of_the_way(temperature, temperature, 0.5, out)
    driver._copy(temperature.reshape(-1, 1, 1), out.reshape(-1, 1, 1))
    driver._split_off_hot(np, temperature, np.arange(num), LIQUIDUS)
    driver._take_away(temperature, np.arange(num))
    # Two of them look for points
    assert calls == ([] if more < 0 else [names[0], *names])


def test_points_that_change_in_one_block_only_are_found(threads):
    num = 3 * driver._BLOCK
    temperature, grain = np.full(num, 300.0), np.zeros(num, dtype=int)
    places = np.array([driver._BLOCK, driver._BLOCK + 5, 2 * driver._BLOCK - 1])
    temperature[places] = 1700.0
    found = driver._find_melting(np, temperature, LIQUIDUS, grain)
    np.testing.assert_array_equal(found, places)
    temperature[places] = np.nan
    found = driver._find_changed_presence(np, temperature, grain)
    np.testing.assert_array_equal(found, places)


@pytest.mark.parametrize("dimensions", [(1, 1, 1), (7, 5, 3)])
def test_the_rim_around_the_temperatures_stays_as_it_is(threads, dimensions):
    given = np.random.default_rng(0).random(np.prod(dimensions))
    wide = [n + 2 * driver.RIM for n in dimensions]
    state = SimpleNamespace(dimensions=dimensions)
    new = np.full(np.prod(wide), np.nan)
    HotSwap(rosenthal(), LIQUIDUS)._add_rim(state, given, new)
    expected = np.pad(given.reshape(dimensions), driver.RIM, constant_values=np.nan)
    np.testing.assert_array_equal(new.reshape(wide), expected)


def test_recorded_history_gives_the_same_grains_as_the_live_source():
    material = grains([24, 20, 12], 30)
    times, temperatures = zip(*rosenthal().get_temperatures(material))
    history = Scalar(np.array(temperatures).T, "pt")
    rule = RodgersSolidification(tip_speed)
    live = HotSwap(rosenthal(), LIQUIDUS, rule)(material)
    again = HotSwap(FieldTemperature(times, "history"), LIQUIDUS, rule)(
        material.create_fields({"history": history})
    )
    np.testing.assert_array_equal(live.extract("grain"), again.extract("grain"))


def test_same_grain_statistics_as_the_convolution_microstructure_model():
    """
    Both follow the rule of Rodgers et al., in separate code and with other random
    numbers. At the same time steps the number of grains and the amount of boundary in
    the melted metal agree. Over 48 seeds in a somewhat larger box there were 193.7 and
    194.9 connected pieces of grain, with a standard error of the difference of 3.

    The laser stays two beam radii inside the box. Nearer to a side, the other model
    adds metal outside of the box, and grains grow in from there.
    """
    micro = load_gpu_model("convolution_microstructure_model")
    heat = load_gpu_model("convolution_gpu_model")
    dimensions, num_grains, runs = [36, 22, 12], 250, 10
    found = []
    for seed in range(runs):
        rng = np.random.default_rng(seed)
        material = Material(dimensions=dimensions, spacing=[SPACING] * 3)
        material = material.create_voronoi(
            num_regions=num_grains, label="grain", rng=rng
        )
        numbers = np.unique(material.extract("grain"), return_inverse=True)[1] + 1
        orientations = Orientation.random(num_grains + 1, rng=rng)
        material = material.create_fields(
            {
                "grain": numbers,
                "orientation": orientations[numbers],
                "temperature": np.full(material.num_points, 300.0),
            }
        )
        laser = laser_and_wait(material, micro.LaserBeam, margin=10)
        old = micro.ConvolutionMicrostructureGPUModel(
            save_history=False,
            time_steps=len(laser.x_pos) - 2,
            z_range=12,
            max_spin=num_grains,
            seed=seed,
            orientations=orientations,
            thermophysical_props=PROPERTIES,
        ).run(material, laser, "temperature", "grain")
        source = ConvolutionTemperature(
            heat.ConvolutionGPUModel(z_range=12, thermophysical_props=PROPERTIES),
            laser_and_wait(material, heat.LaserBeam, margin=10),
        )
        new = HotSwap(
            source,
            LIQUIDUS,
            RodgersSolidification(tip_speed, points_per_step=np.inf),
            PottsCoarsening(Q=285e3, K_0=0.2994, K_MC=0.27695),
            seed=seed,
        )(material)
        melted = np.isfinite(new.extract("capture_time")).reshape(dimensions)
        row = []
        for result in (old, new):
            grain = np.asarray(result.extract("grain")).reshape(dimensions)
            both = melted[1:] & melted[:-1]
            row.append(
                [
                    len(np.unique(grain[melted])),
                    np.mean((grain[1:] != grain[:-1])[both]),
                ]
            )
        found.append(row)
    old, new = np.mean(found, axis=0)
    np.testing.assert_allclose(new, old, rtol=0.05)


@pytest.mark.parametrize("device", ["cpu", pytest.param("gpu", marks=needs_gpu)])
def test_no_grain_grows_through_a_gap_in_a_long_hold(device):
    material = Material(dimensions=[12, 12, 13], spacing=[SPACING] * 3)
    z = material.extract("z_id")
    material = material.create_fields(
        {
            "grain": np.where(z == 6, -7, np.arange(material.num_points)),
            "solid": np.where(z == 6, 0, 1),
        }
    )
    rule = PottsCoarsening(Q=285e3, K_0=0.2994, K_MC=0.27695)
    source = recorded([0, 20 / rule.get_rate(1500.0, SPACING)], 1500.0, 1500.0)
    simulate = HotSwap(source, LIQUIDUS, coarsening=rule, device=device)
    old, new = material.extract("grain"), simulate(material).extract("grain")
    assert np.all(new[z == 6] == -7)
    for side in (z < 6, z > 6):
        assert set(new[side]) < set(old[side])
        assert len(set(new[side])) < side.sum() / 4


@needs_gpu
def test_a_long_hold_gives_the_same_grains_on_a_gpu():
    rule = PottsCoarsening(Q=285e3, K_0=0.2994, K_MC=0.27695)
    material = grains([24, 20, 12], 500)
    temperature = 1400.0 + 5 * material.extract("x_id")
    source = recorded([0, 20.0], temperature, temperature)
    on_cpu, on_gpu = (
        HotSwap(source, LIQUIDUS, coarsening=rule, device=d)(material).extract("grain")
        for d in ("cpu", "gpu")
    )
    np.testing.assert_array_equal(on_gpu, on_cpu)


@needs_gpu
@pytest.mark.parametrize("few", [0, 10**9])
@pytest.mark.parametrize("source", SOURCES)
def test_gpu_gives_the_grains_of_the_cpu(monkeypatch, source, few):
    monkeypatch.setattr(neighbors, "_FEW", few)
    material = grains([24, 20, 12], 30)

    def run(device):
        rule = RodgersSolidification(tip_speed)
        simulate = HotSwap(
            SOURCES[source](), LIQUIDUS, rule, COARSENING["potts"](), device=device
        )
        return simulate(material).extract("grain")

    on_gpu = run("gpu")
    np.testing.assert_array_equal(on_gpu, run("gpu"))
    # A power may differ in its last digit, which can tip a close call
    assert np.mean(run("cpu") != on_gpu) < 0.01


@needs_gpu
def test_convolution_on_the_gpu_gives_the_temperature_of_the_cpu():
    from materialite.models.convolution_gpu_model import ConvolutionGPUModel
    from materialite.models.convolution_gpu_model import LaserBeam as GPULaserBeam

    material = grains([24, 20, 12], 30)
    model = ConvolutionGPUModel(z_range=12, thermophysical_props=PROPERTIES)
    source = ConvolutionTemperature(model, laser_and_wait(material, GPULaserBeam))
    pairs = zip(
        source.get_temperatures(material), convolution().get_temperatures(material)
    )
    for (time, on_gpu), (expected_time, on_cpu) in pairs:
        assert time == pytest.approx(expected_time)
        np.testing.assert_allclose(on_gpu.get(), on_cpu, rtol=1e-6)
    rule = RodgersSolidification(tip_speed)
    new = HotSwap(source, LIQUIDUS, rule, device="gpu")(material)
    assert np.isfinite(new.extract("capture_time")).sum() > 300


def test_a_liquidus_that_nobody_gives_is_an_error():
    with pytest.raises(ValueError, match="this RosenthalTemperature has none"):
        HotSwap(rosenthal())
    assert HotSwap(DirectionalTemperature(1e6, 0.1, 1500.0)).liquidus_temperature == 1500


def test_what_a_simulation_needs_can_be_imported_from_one_place():
    from materialite import hot_swap, models

    names = "Beam BeamShape FieldTemperature LaserPath Metal RosenthalTemperature".split()
    for name in names:
        assert getattr(hot_swap, name) is getattr(models, name)
    assert hot_swap.SolidificationModel is models.SolidificationModel


def test_a_uniform_temperature_follows_its_times():
    material = grains([3, 3, 3], 2)
    source = UniformTemperature([0, 10, 20, 20], [300, 310, 310, 400], largest_change=4)
    times, temperatures = zip(*source.get_temperatures(material))
    # Three steps up, one for the hold and one for the jump
    np.testing.assert_allclose(times, [0, 10 / 3, 20 / 3, 10, 20, 20])
    assert [t.shape for t in temperatures] == [(27,)] * 6
    expected = [300, 300 + 10 / 3, 300 + 20 / 3, 310, 310, 400]
    np.testing.assert_allclose([t[0] for t in temperatures], expected)
    assert all(np.ptp(t) == 0 for t in temperatures)


def test_a_hold_coarsens_as_with_a_recorded_history():
    material = grains([16, 16, 16], 200)
    ends = np.array([0.0, 60.0])
    recorded_hold = recorded(ends, 1400.0, 1400.0)
    potts = PottsCoarsening(Q=285e3, K_0=0.2994, K_MC=0.27695)
    new, old = [
        HotSwap(source, LIQUIDUS, coarsening=potts)(material).extract("grain")
        for source in (UniformTemperature(ends, [1400, 1400]), recorded_hold)
    ]
    np.testing.assert_array_equal(new, old)
    assert len(np.unique(new)) < len(np.unique(material.extract("grain")))


@pytest.mark.parametrize(
    "arguments, message",
    [
        (([0], [300]), "two or more times"),
        (([0, 1], [300]), "one temperature for each"),
        (([1, 0], [300, 300]), "do not decrease"),
        (([0, 1], [20, -5]), "in K"),
        (([0, 1], [300, np.nan]), "must be numbers"),
        (([0, 1], [300, 400], 0), "largest_change"),
    ],
)
def test_a_uniform_temperature_that_cannot_be_is_an_error(arguments, message):
    with pytest.raises(ValueError, match=message):
        UniformTemperature(*arguments)


def powder_on_a_plate():
    """A column of four points, the upper two of powder with a grain of its own."""
    material = Material(dimensions=[1, 1, 4], spacing=[SPACING] * 3)
    material = material.create_fields(
        {"grain": np.array([1, 1, 7, 7]), "solid": np.array([1.0, 1.0, 0.0, 0.0])}
    )
    return material.create_uniform_field("orientation", Orientation.identity())


def melt_powder(source, **more):
    rule = RodgersSolidification(lambda undercooling: 0.0 * undercooling + 1.0)
    return HotSwap(source, LIQUIDUS, rule, melt_powder=True, **more)(powder_on_a_plate())


def test_powder_becomes_metal_where_it_melts_and_freezes():
    hot, cold = np.array([1000.0, 1500, 1700, 1500]), np.full(4, 1000.0)
    new = melt_powder(recorded([0, 1e-3, 2e-3, 3e-3], cold, hot, cold, cold))
    # The highest point never melted
    np.testing.assert_array_equal(new.extract("solid"), [1, 1, 1, 0])
    np.testing.assert_array_equal(new.extract("grain"), [1, 1, 1, 7])
    assert np.isfinite(new.extract("capture_time")).tolist() == [False, False, True, False]
    # Metal from powder melts and freezes again as any metal
    new = melt_powder(recorded(1e-3 * np.arange(6), cold, hot, cold, hot, cold, cold))
    np.testing.assert_array_equal(new.extract("solid"), [1, 1, 1, 0])
    np.testing.assert_array_equal(new.extract("grain"), [1, 1, 1, 7])


@pytest.mark.parametrize(
    "times, last, message",
    [([0, 1e-3], [], "still liquid"), ([0, 1e-3, 1e-3], [1000.0], "in no time")],
)
def test_molten_powder_that_does_not_freeze_is_powder_again(times, last, message):
    hot, cold = np.array([1000.0, 1500, 1700, 1700]), np.full(4, 1000.0)
    last = [np.full(4, value) for value in last]
    with pytest.warns(UserWarning, match=message):
        new = melt_powder(recorded(times, cold, hot, *last))
    np.testing.assert_array_equal(new.extract("solid"), [1, 1, 0, 0])
    np.testing.assert_array_equal(new.extract("grain"), [1, 1, 7, 7])
    if last:
        # And it can melt again later
        source = recorded([0, 1e-3, 1e-3, 2e-3, 3e-3, 4e-3], cold, hot, *last, hot, cold, cold)
        with pytest.warns(UserWarning, match=message):
            new = melt_powder(source)
        np.testing.assert_array_equal(new.extract("solid"), [1, 1, 1, 1])
        np.testing.assert_array_equal(new.extract("grain"), [1, 1, 1, 1])


def test_metal_from_powder_stays_metal_when_it_is_liquid_or_away_at_the_end():
    hot, cold = np.array([1000.0, 1500, 1700, 1700]), np.full(4, 1000.0)
    away = np.where(np.arange(4) > 1, np.nan, 1000.0)
    times = 1e-3 * np.arange(5)
    with pytest.warns(UserWarning, match="still liquid"):
        new = melt_powder(recorded(times, cold, hot, cold, cold, hot))
    gone = melt_powder(recorded(times, cold, hot, cold, cold, away))
    for result in (new, gone):
        np.testing.assert_array_equal(result.extract("solid"), 1)
        np.testing.assert_array_equal(result.extract("grain"), 1)


def test_powder_that_melts_has_a_temperature_at_the_start_and_the_end_of_each_step():
    class Watch(RodgersSolidification):
        pieces = 0

        def longest_step(self, state, step):
            return 0.3e-3

        def advance(self, state, step):
            is_liquid = state.grain == LIQUID
            assert np.all(np.isfinite(step.before[is_liquid]))
            assert np.all(np.isfinite(step.temperature[is_liquid]))
            self.pieces += int(is_liquid.sum() > 0)
            super().advance(state, step)

    hot, cold = np.array([1000.0, 1500, 1700, 1700]), np.full(4, 1000.0)
    rule = Watch(lambda undercooling: 0.0 * undercooling + 1.0)
    source = recorded([0, 1e-3, 2e-3, 3e-3], cold, hot, cold, cold)
    new = HotSwap(source, LIQUIDUS, rule, melt_powder=True)(powder_on_a_plate())
    assert rule.pieces > 4
    np.testing.assert_array_equal(new.extract("solid"), 1)


def test_metal_from_powder_has_the_time_at_which_it_froze_now():
    hot, cold = np.array([1000.0, 1500, 1700, 1700]), np.full(4, 1000.0)
    material = powder_on_a_plate().create_uniform_field("capture_time", 5.0)
    rule = RodgersSolidification(lambda undercooling: 0.0 * undercooling + 1.0)
    source = recorded([0, 1e-3, 2e-3, 3e-3], cold, hot, cold, cold)
    new = HotSwap(source, LIQUIDUS, rule, melt_powder=True)(material)
    np.testing.assert_array_equal(new.extract("capture_time")[:2], 5.0)
    assert np.all(new.extract("capture_time")[2:] < 3.1e-3)


def test_molten_powder_needs_a_solid_field_by_point_and_a_way_to_freeze():
    hot = np.full(4, 1700.0)
    with pytest.raises(ValueError, match="powder melted, and there is no solidification"):
        HotSwap(
            recorded([0, 1], np.array([1000.0] * 3 + [1700.0]), hot),
            LIQUIDUS,
            melt_powder=True,
        )(powder_on_a_plate())
    material = powder_on_a_plate().remove_field("solid")
    material = material.create_regional_fields("grain", {"grain": [1, 7], "solid": [1.0, 0.0]})
    with pytest.raises(ValueError, match="given by region"):
        HotSwap(recorded([0, 1], hot, hot), LIQUIDUS, melt_powder=True)(material)


@pytest.mark.parametrize("name", ["capture_time", "front_speed"])
def test_a_result_that_is_there_by_region_is_an_error_before_the_run(name):
    class Never:
        def get_temperatures(self, material):
            raise AssertionError("The run has started.")

    material = grains([4, 4, 4], 3)
    labels = np.unique(material.extract("grain"))
    material = material.create_regional_fields(
        "grain", {"grain": labels, name: np.ones(len(labels))}
    )
    simulate = HotSwap(Never(), LIQUIDUS, record_conditions=True)
    with pytest.raises(ValueError, match=f"its own {name}.*by region, for each 'grain'"):
        simulate(material)
    # The way out that the message names
    with pytest.raises(AssertionError, match="has started"):
        simulate(material.remove_field(name, "grain"))
    if name != "capture_time":
        with pytest.raises(AssertionError, match="has started"):
            HotSwap(Never(), LIQUIDUS)(material)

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


"""A furnace cycle after a print. Micrometres, seconds and MPa."""

import warnings

import numpy as np
import pytest
from materialite.hot_swap import (
    FieldTemperature,
    HeatTreatment,
    HotSwap,
    RodgersSolidification,
    TemperatureForStress,
    UniformTemperature,
)
from materialite.models import (
    BoundaryMigrationModel,
    Coupled,
    NucleationModel,
    RecordedTemperature,
    RecoveryModel,
)
from materialite.models.small_strain_fft import (
    IsotropicElasticPlastic,
    LoadSchedule,
    Meltable,
    SmallStrainFFT,
    voce,
)

from materialite import Material, Order2SymmetricTensor, Scalar

ENERGY = 0.8  # of a boundary
RADIUS = 0.5
HOLD = UniformTemperature([0, 100], [1400, 1400])


def mobility(temperature):
    return 1.0e-2 * np.exp(-3.0e4 * (1 / temperature - 1 / 1400))


def treat(material, furnace=HOLD, boundary_mobility=mobility, **options):
    settings = {"subgrain_radius": RADIUS, "sites_per_area": 0.0, "periodic": True}
    settings.update(options)
    model = HeatTreatment(furnace, boundary_mobility, ENERGY, **settings)
    return material.run(model)


def make_grains(size=16, number=30, **fields):
    material = Material(dimensions=[size] * 3)
    material = material.create_voronoi(
        number, "grain", periodic=True, rng=np.random.default_rng(1)
    )
    material = material.assign_random_orientations(
        "grain", rng=np.random.default_rng(2)
    )
    values = {k: np.full(material.num_points, v) for k, v in fields.items()}
    return material.create_fields(values) if values else material


def get(material, label):
    values = material.extract(label)
    return np.asarray(getattr(values, "components", values))


def get_travel(furnace):
    """The mobility added up over the time of the furnace."""
    times = np.linspace(furnace.times[0], furnace.times[-1], 200001)
    values = mobility(np.interp(times, furnace.times, furnace.temperatures))
    return np.sum(0.5 * (values[1:] + values[:-1]) * np.diff(times))


def test_without_stored_energy_grains_grow_as_the_mobility_of_the_furnace_says():
    material = make_grains()
    furnace = UniformTemperature([0, 50, 300, 400], [300, 1450, 1450, 300])
    treated = treat(material, furnace)
    alone = material.run(
        BoundaryMigrationModel(get_travel(furnace), ENERGY, 1.0, periodic=True)
    )

    grain = treated.extract("grain")
    assert len(set(grain)) < 30
    assert np.mean(grain == alone.extract("grain")) > 0.995
    assert not np.any(treated.extract("is_recrystallized"))


@pytest.mark.parametrize("exponent", [0.0, 0.5, 1.0])
def test_recovery_over_a_furnace_cycle_equals_one_run(exponent):
    material = make_grains(size=4, number=1, stored_energy=2.0)
    furnace = UniformTemperature([0, 50, 300, 400], [300, 1450, 1450, 300])
    treated = treat(
        material, furnace, recovery_exponent=exponent, subgrain_mobility_ratio=0.2
    )
    alone = material.run(
        RecoveryModel(0.2 * get_travel(furnace), 1.0, RADIUS, exponent)
    )

    for label in ("stored_energy", "subgrain_radius"):
        values, expected = get(treated, label), get(alone, label)
        np.testing.assert_allclose(values, expected, rtol=1e-4)
    assert alone.extract("subgrain_radius")[0] > 2 * RADIUS


@pytest.mark.parametrize("largest_growth", [10.0, 0.2])
def test_number_of_new_grains_does_not_depend_on_the_steps(largest_growth):
    # Boundaries stay where they are, and new grains start large enough for the grid
    material = make_grains(number=12, stored_energy=0.6)
    grown = material.run(RecoveryModel(3.0, 1.0, RADIUS, 0.0))
    sites = NucleationModel(ENERGY, 0.005, RADIUS, periodic=True)
    expected = sites.expected_number(grown)
    started = []
    for seed in range(12):
        treated = treat(
            material,
            boundary_mobility=lambda T: 1e-8,
            subgrain_mobility_ratio=3e6,
            sites_per_area=0.005,
            largest_growth=largest_growth,
            seed=seed,
        )
        history = treated.state["heat_treatment"]
        assert history["num_too_small"][-1] < 1e-6
        started.append(history["num_grains"][-1] - 12)
    # New grains take a little of the metal in which later ones could start
    assert 2 < expected < 5
    assert 0.5 * expected < np.mean(started) < 1.6 * expected


def test_new_grains_appear_when_they_have_grown_to_the_size_of_the_grid():
    # Far above the critical radius of 0.2, a ball grows by mobility * energy * time
    material = make_grains(number=12, stored_energy=8.0)
    options = {"sites_per_area": 0.002, "subgrain_mobility_ratio": 1e-6}
    early = treat(material, UniformTemperature([0, 28], [1400, 1400]), **options)
    waiting = early.state["heat_treatment"]["num_too_small"][-1]
    sites = NucleationModel(ENERGY, 0.002, RADIUS, periodic=True)
    np.testing.assert_allclose(waiting, sites.expected_number(material), rtol=0.05)
    assert not np.any(early.extract("is_recrystallized"))

    late = treat(material, UniformTemperature([0, 60], [1400, 1400]), **options)
    assert np.any(late.extract("is_recrystallized"))

    # They go on growing in a second cycle, and none starts twice
    later = treat(early, UniformTemperature([0, 5], [1400, 1400]), **options)
    still_waiting = later.state["heat_treatment"]["num_too_small"][-1]
    np.testing.assert_allclose(still_waiting, waiting, rtol=0.01)
    later = treat(early, UniformTemperature([0, 32], [1400, 1400]), **options)
    assert np.any(later.extract("is_recrystallized"))


@pytest.mark.parametrize("energy", [1.5, 3.0, 6.0])
def test_time_until_new_grains_appear_is_exact(energy):
    # dr/dt = mobility * (energy - 2 * ENERGY / r), from 1.2 critical radii to 2.5 spacings
    critical = 2 * ENERGY / energy
    first, last = 1.2 * critical, 2.5
    way = last - first + critical * np.log((last - critical) / (first - critical))
    exact = way / (mobility(1400) * energy)
    treated = treat(
        make_grains(number=12, stored_energy=energy),
        UniformTemperature([0, 1.5 * exact], [1400, 1400]),
        sites_per_area=0.005,
        subgrain_mobility_ratio=1e-9,
    )
    history = treated.state["heat_treatment"]
    waiting = history["num_too_small"]
    gone = np.argmax(waiting < 1e-3 * waiting[0])
    np.testing.assert_allclose(history["time"][gone], exact, rtol=1e-3)


def test_new_grains_that_start_during_a_step_have_grown_for_half_of_it():
    energy, time = 3.0, 20.0
    treated = treat(
        make_grains(number=12, stored_energy=energy),
        UniformTemperature([0, time], [1400, 1400]),
        sites_per_area=0.001,
        largest_growth=10.0,
    )
    assert len(treated.state["heat_treatment"]["time"]) == 2  # one step
    critical = 2 * ENERGY / energy
    first = 1.2 * critical
    _, radius, _ = treated.state["small_grains"]["groups"].T
    way = radius - first + critical * np.log((radius - critical) / (first - critical))
    whole = mobility(1400) * energy * time
    np.testing.assert_allclose(way, [whole, whole / 2])


def test_no_boundary_passes_more_than_two_points_in_a_step():
    treated = treat(
        make_grains(number=12, stored_energy=3.0), subgrain_mobility_ratio=1e-9
    )
    steps = np.diff(treated.state["heat_treatment"]["time"])
    np.testing.assert_allclose(np.max(steps) * mobility(1400) * 3.0, 2.0)


def test_other_grains_take_the_places_of_new_ones():
    material = Material(dimensions=[16, 6, 6])
    deformed = material.extract("x") >= 6
    material = material.create_fields(
        {"grain": 1 * deformed, "stored_energy": 1.5 * deformed}
    )
    treated = treat(
        material,
        UniformTemperature([0, 130], [1400, 1400]),
        sites_per_area=0.01,
        subgrain_mobility_ratio=1e-9,
    )
    history = treated.state["heat_treatment"]
    left = history["stored_energy"] / history["stored_energy"][0]
    assert left[-1] < 0.8
    waiting = history["num_too_small"]
    np.testing.assert_allclose(waiting / waiting[0], left, rtol=1e-3)


def test_new_grains_do_not_stall_in_short_steps():
    material = make_grains(number=12, stored_energy=6.0)
    share = []
    for number in (1, 64):
        times = np.linspace(0, 105, number + 1)
        furnace = UniformTemperature(times, np.full(number + 1, 1400.0))
        treated = treat(
            material, furnace, sites_per_area=0.01, subgrain_mobility_ratio=1e-6
        )
        share.append(np.mean(treated.extract("is_recrystallized")))
    assert share[0] > 0.5
    np.testing.assert_allclose(share[1], share[0], rtol=0.12)


def test_metal_deformed_between_two_cycles_starts_new_grains():
    options = {"sites_per_area": 0.03, "subgrain_mobility_ratio": 1e-6}
    cold = UniformTemperature([0, 1], [300, 300])
    first = treat(make_grains(number=12, stored_energy=1.5), cold, **options)
    deformed = first.create_fields({"stored_energy": np.full(16**3, 6.0)})
    fresh = make_grains(number=12, stored_energy=6.0)
    waiting = [
        treat(x, cold, **options).state["heat_treatment"]["num_too_small"][0]
        for x in (first, deformed, fresh)
    ]
    assert waiting[0] < 0.2 * waiting[2]
    np.testing.assert_allclose(waiting[1], waiting[2], rtol=1e-6)

    # Without cell_energy a run starts afresh, here in metal without any stored energy
    empty = first.remove_field("cell_energy").remove_field("stored_energy")
    afresh = treat(empty, cold, **options)
    assert afresh.state["heat_treatment"]["num_too_small"][0] == 0


def test_printed_energy_is_in_the_metal_that_froze_and_new_grains_have_none():
    x = make_grains().extract("x")
    froze = x < 8
    material = make_grains(
        capture_time=np.where(froze, 1e-3, np.nan), solid=1.0 * (x > 1)
    )
    # Too cold for anything to move
    cold = treat(material, UniformTemperature([0, 1], [300, 300]), printed_energy=3.0)
    np.testing.assert_allclose(get(cold, "cell_energy"), 3.0 * (froze & (x > 1)))
    assert not np.any(get(cold, "stored_energy"))

    treated = treat(
        material,
        UniformTemperature([0, 200], [1400, 1400]),
        printed_energy=3.0,
        sites_per_area=0.05,
    )
    new = treated.extract("is_recrystallized")
    history = treated.state["heat_treatment"]
    assert 0.1 < np.mean(new) < 0.9
    assert not np.any(get(treated, "cell_energy")[new])
    assert history["recrystallized"][-1] == np.mean(new[x > 1])
    assert history["time"][0] == 0 and history["time"][-1] == 200
    assert np.all(np.diff(history["time"]) > 0)
    assert np.all(np.diff(history["stored_energy"]) <= 0)


def test_a_cycle_can_be_split_in_two():
    froze = np.ones(16**3)
    material = make_grains(capture_time=froze, stored_energy=0.5)
    options = {"printed_energy": 1.0, "recovery_exponent": 0.5}
    whole = treat(material, **options)
    half = UniformTemperature([0, 50], [1400, 1400])
    twice = treat(treat(material, half, **options), half, **options)

    np.testing.assert_allclose(
        get(twice, "cell_energy") + get(twice, "stored_energy"),
        get(whole, "cell_energy") + get(whole, "stored_energy"),
        rtol=0.02,
        atol=0.02,
    )
    some = get(whole, "stored_energy") > 0
    share = get(whole, "cell_energy")[some] / get(whole, "stored_energy")[some]
    np.testing.assert_allclose(share, 2.0)


def count_orientations(material):
    """How many grains there are, and how many different orientations they have."""
    _, points = np.unique(material.extract("grain"), return_index=True)
    rotations = material.extract("orientation").rotation_matrix[points]
    return len(points), len(np.unique(rotations.reshape(-1, 9).round(6), axis=0))


def test_new_grains_of_a_second_cycle_have_other_orientations():
    # New grains start large enough for the grid, at the beginning of each cycle
    cold = UniformTemperature([0, 1], [300, 300])
    material = make_grains(size=10, number=8, stored_energy=0.8)
    in_both = 0
    for seed in range(12):
        options = {"sites_per_area": 0.03, "subgrain_radius": 2.0, "seed": seed}
        first = treat(material, cold, **options)
        deformed = first.create_fields({"stored_energy": np.full(10**3, 0.8)})
        second = treat(deformed, cold, **options)
        number, different = count_orientations(second)
        assert number == different
        in_both += all(np.any(x.extract("is_recrystallized")) for x in (first, second))
    assert in_both > 6


def test_two_halves_of_a_cycle_start_as_many_new_grains_as_one():
    material = make_grains(stored_energy=3.0)
    whole, split, in_both = [], [], 0
    for seed in range(5):
        options = {"sites_per_area": 0.01, "seed": seed}
        long = UniformTemperature([0, 200], [1400, 1400])
        whole.append(np.mean(treat(material, long, **options).extract("grain") > 29))
        half = UniformTemperature([0, 140], [1400, 1400])
        first = treat(material, half, **options)
        half = UniformTemperature([0, 60], [1400, 1400])
        second = treat(first, half, **options)
        in_both += all(np.any(x.extract("is_recrystallized")) for x in (first, second))
        split.append(np.mean(second.extract("grain") > 29))
    assert in_both >= 3
    np.testing.assert_allclose(np.mean(split), np.mean(whole), rtol=0.15)


def test_printed_energy_that_has_no_effect_is_named():
    material = make_grains(size=4, number=2, capture_time=1.0)
    cold = UniformTemperature([0, 1], [300, 300])
    without = treat(material, cold)
    treated = without
    for _ in range(2):
        with pytest.warns(UserWarning, match="printed_energy=3 has no effect"):
            treated = treat(treated, cold, printed_energy=3.0)
    assert not np.any(get(treated, "cell_energy"))
    afresh = without.remove_field("cell_energy")
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        treated = treat(afresh, cold, printed_energy=3.0)
        treated = treat(treated, cold, printed_energy=3.0)
        treated = treat(treated, cold)
        treated = treat(treated, cold, printed_energy=3.0)
    np.testing.assert_allclose(get(treated, "cell_energy"), 3.0)


@pytest.mark.parametrize("across", [1.0, 5.0])
def test_a_sheet_does_not_depend_on_its_thickness(across):
    times = []
    for thickness in (1.0, across):
        sheet = Material(dimensions=[1, 32, 32], spacing=[thickness, 1, 1])
        sheet = sheet.create_voronoi(20, "grain", rng=np.random.default_rng(1))
        sheet = sheet.create_fields({"stored_energy": np.full(32**2, 3.0)})
        treated = treat(
            sheet, sites_per_area=0.03 / thickness, subgrain_mobility_ratio=1e-6
        )
        times.append(treated.state["heat_treatment"]["time"])
    np.testing.assert_allclose(times[0], times[1])


METAL = {
    "modulus": 200e3,
    "shear_modulus": 77e3,
    "yield_stress": lambda T: np.interp(T, [300, 1000, 1500], [600, 500, 20]),
    "hardening_function": voce,
    "hardening_properties": {"tau_1": 100.0, "theta_0": 5000.0, "theta_1": 1000.0},
    "thermal_expansion_coefficients": Order2SymmetricTensor(
        [1.5e-5] * 3 + [0, 0, 0]
    ),
}


@pytest.fixture(scope="module")
def printed():
    """A block whose middle melts and freezes, with the stress that this leaves."""
    block = make_grains(size=8, number=6)
    distance = np.abs(block.extract("x") - 3.5)
    times = np.array([0, 1e-3, 2e-3, 3e-3, 4e-3])
    middle = np.array([300.0, 1200, 1800, 1200, 300])
    hot = 300 + (middle - 300) * np.exp(-((distance[:, None] / 3) ** 2))
    source = FieldTemperature(times, label="heat")
    block = block.create_fields({"heat": Scalar(hot, "pt")})
    rule = RodgersSolidification(lambda undercooling: 0.0 * undercooling + 1e5)
    frozen = block.run(HotSwap(source, 1600.0, rule))
    free = Order2SymmetricTensor.zero()
    held = LoadSchedule.from_constant_rates(free, free, np.array([0, 0, 1, 1, 1, 0]))
    model = Meltable(IsotropicElasticPlastic(**METAL), 1550.0)
    return frozen.run(
        Coupled(
            [
                RecordedTemperature(TemperatureForStress(source, block, 1600.0)),
                SmallStrainFFT(held, constitutive_model=model),
            ],
            end_time=4e-3,
            initial_time_increment=1e-4,
            max_time_increment=5e-4,
        ),
        remember=True,
        output_variables=["stored_energy"],
    )


def test_from_print_to_furnace(printed):
    froze = np.isfinite(printed.extract("capture_time"))
    assert 0.1 < np.mean(froze) < 0.9
    assert np.any(get(printed, "stored_energy") > 0)
    furnace = UniformTemperature([0, 50, 350, 400], [300, 1450, 1450, 300])
    treated = treat(
        printed,
        furnace,
        constitutive_model=IsotropicElasticPlastic(**METAL),
        printed_energy=2.0,
        sites_per_area=0.1,
    )

    history = treated.state["heat_treatment"]
    assert history["stress"][-1] < 0.3 * history["stress"][0]
    assert history["recrystallized"][-1] > 0
    # The metal is weak only once it is hot, and the first ramp ends there
    hot = np.searchsorted(history["time"], 50)
    assert history["stress"][hot] < 0.3 * history["stress"][0]
    # What hardening stored is what the memory holds, so a pull goes on from there
    hardening = get(treated, "stored_energy")
    pull = SmallStrainFFT(
        LoadSchedule.from_constant_uniaxial_strain_rate(1e-9, "x"),
        constitutive_model=IsotropicElasticPlastic(**METAL),
        end_time=1.0,
    )
    after = treated.run(pull, remember=True)
    np.testing.assert_allclose(
        get(after, "stored_energy"), hardening, atol=1e-3 * hardening.max()
    )


def test_stress_run_has_to_give_the_stored_energy(printed):
    with pytest.raises(ValueError, match="output_variables"):
        treat(
            printed.remove_field("stored_energy"),
            constitutive_model=IsotropicElasticPlastic(**METAL),
        )


@pytest.mark.parametrize(
    "options, error, words",
    [
        ({"furnace": 1400.0}, TypeError, "UniformTemperature"),
        ({"boundary_mobility": 1e-3}, TypeError, "function of the temperature"),
        ({"boundary_mobility": lambda T: -1.0}, ValueError, "0 or more"),
        ({"boundary_mobility": lambda T: np.ones(2)}, TypeError, "one number"),
        ({"printed_energy": -1.0}, ValueError, "printed_energy"),
        ({"printed_energy": "a"}, TypeError, "printed_energy must be a number"),
        ({"sites_per_area": None}, TypeError, "sites_per_area must be a number"),
        ({"printed_energy": 1.0}, ValueError, "no capture_time"),
        ({"largest_growth": 0.0}, ValueError, "largest_growth"),
        ({"subgrain_radius": 0.0}, ValueError, "subgrain_radius"),
        ({"constitutive_model": object()}, ValueError, "remember=True"),
    ],
)
def test_mistakes_are_named(options, error, words):
    with pytest.raises(error, match=words):
        treat(make_grains(size=4, number=2), **options)

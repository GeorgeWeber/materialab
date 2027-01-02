import numpy as np
import pytest
from materialite import (
    Material,
    Order2SymmetricTensor,
    Order4SymmetricTensor,
    Scalar,
    SlipSystem,
)
from materialite.models import Coupled, RecordedTemperature
from materialite.models.small_strain_fft import (
    Damageable,
    Elastic,
    ElasticViscoplastic,
    FlowModel,
    IsotropicElasticPlastic,
    LoadSchedule,
    Meltable,
    Multiphase,
    SmallStrainFFT,
    perfect_plasticity,
    voce,
)
from materialite.models.small_strain_fft.temperature_history import TemperatureHistory

ROOM, MELTING = 300.0, 1600.0
MODULUS, POISSON, EXPANSION = 200000.0, 0.3, 1.5e-5
YIELD = 400.0


def held():
    """A bar between fixed ends: no strain along z, every other stress is zero."""
    zero = Order2SymmetricTensor.zero()
    return LoadSchedule.from_constant_rates(zero, zero, np.array([1, 1, 0, 1, 1, 1]))


def block(num_points=2):
    material = Material(dimensions=[num_points] * 3)
    material = material.create_uniform_field("grain", 1)
    return material.assign_random_orientations(
        region_label="grain", rng=np.random.default_rng(0)
    )


def isotropic(yield_stress=YIELD):
    return IsotropicElasticPlastic(
        modulus=MODULUS,
        shear_modulus=MODULUS / (2 * (1 + POISSON)),
        yield_stress=yield_stress,
        hardening_function=perfect_plasticity,
        hardening_properties={},
        thermal_expansion_coefficients=Order2SymmetricTensor(
            [EXPANSION] * 3 + [0, 0, 0]
        ),
    )


def softening(value):
    """A strength that falls to a tenth of its value towards the melting temperature."""
    return lambda T: value * (1.0 - 0.9 * np.clip((T - ROOM) / 1300.0, 0.0, 1.0))


def crystal():
    return ElasticViscoplastic(
        stiffness=Order4SymmetricTensor.from_cubic_constants(
            243300.0, 156700.0, 117800.0
        ),
        slip_systems=SlipSystem.octahedral(),
        reference_slip_rate=1.0,
        rate_exponent=10.0,
        slip_resistance=softening(150.0),
        hardening_function=voce,
        hardening_properties={"tau_1": 50.0, "theta_0": 500.0, "theta_1": 50.0},
        thermal_expansion_coefficients=Order2SymmetricTensor(
            [EXPANSION] * 3 + [0, 0, 0]
        ),
    )


def creep(stress, state):
    """A flow rule written as usual, undefined where there is no stress at all."""
    mises = np.sqrt(1.5) * stress.dev.norm
    rate = (mises / state["resistance"]) ** 5
    return 1.5 * rate / mises * stress.dev, {"resistance": 5000.0 * rate}


def flow_model():
    return FlowModel(
        Order4SymmetricTensor.from_isotropic_constants(
            MODULUS, MODULUS / (2 * (1 + POISSON))
        ),
        creep,
        state={"resistance": softening(YIELD)(ROOM)},
        thermal_expansion_coefficients=Order2SymmetricTensor(
            [EXPANSION] * 3 + [0, 0, 0]
        ),
    )


def history(material, times, temperatures):
    values = np.tile(temperatures, (material.num_points, 1))
    return TemperatureHistory(Scalar(values, "pt"), np.array(times, dtype=float))


def heat(material, model, times, temperatures, step=0.02, **kwargs):
    solver = SmallStrainFFT(
        load_schedule=held(),
        temperature_history=history(material, times, temperatures),
        constitutive_model=model,
        end_time=times[-1],
        initial_time_increment=step,
    )
    return material.run(solver, **kwargs)


def stress_of(material):
    return material.extract("stress").components


@pytest.mark.parametrize("peak", [1700.0, 2500.0])
def test_a_held_bar_that_melts_ends_at_its_yield_stress(peak):
    material = block()
    model = Meltable(isotropic(), MELTING)
    result = heat(material, model, [0, 1, 2], [ROOM, peak, ROOM])
    np.testing.assert_allclose(stress_of(result)[:, 2], YIELD, rtol=1e-6)


@pytest.mark.parametrize("peak", [1700.0, 2500.0])
def test_metal_that_froze_is_free_of_stress_at_the_melting_temperature(peak):
    material = block()
    elastic = isotropic(yield_stress=1.0e9)
    result = heat(material, Meltable(elastic, MELTING), [0, 1, 2], [ROOM, peak, ROOM])
    expected = MODULUS * EXPANSION * (MELTING - ROOM)
    np.testing.assert_allclose(stress_of(result)[:, 2], expected, rtol=1e-6)
    # Without melting, an elastic bar goes back to where it was
    unmelted = heat(material, elastic, [0, 1, 2], [ROOM, peak, ROOM])
    np.testing.assert_allclose(stress_of(unmelted), 0.0, atol=1e-6)


def test_below_the_melting_temperature_nothing_changes():
    material = block()
    temperatures = [ROOM, MELTING - 200.0, ROOM]
    wrapped = heat(material, Meltable(crystal(), MELTING), [0, 1, 2], temperatures)
    plain = heat(material, crystal(), [0, 1, 2], temperatures)
    np.testing.assert_allclose(stress_of(wrapped), stress_of(plain), rtol=1e-12)


def two_phases():
    material = block(3).create_uniform_field("phase", 0)
    phase = np.where(material.extract("x") > 0, 0, 1)
    material = material.create_fields({"phase": phase})
    soft = Elastic(
        Order4SymmetricTensor.from_isotropic_constants(100000.0, 40000.0),
        Order2SymmetricTensor([EXPANSION] * 3 + [0, 0, 0]),
    )
    return material, lambda: Multiphase.from_material(
        material, "phase", [0, 1], [crystal(), soft]
    )


@pytest.mark.parametrize("case", ["isotropic", "crystal", "flow rule", "two phases"])
def test_melting_erases_what_came_before(case):
    if case == "two phases":
        material, model = two_phases()
    else:
        material = block()
        model = {"isotropic": isotropic, "crystal": crystal, "flow rule": flow_model}[
            case
        ]
    peak = 1900.0
    melted = heat(material, Meltable(model(), MELTING), [0, 1, 2], [ROOM, peak, ROOM])
    # Cooling at the same rate, from the melting temperature, without stress
    duration = (MELTING - ROOM) / (peak - ROOM)
    cooled = heat(material, model(), [0, duration], [MELTING, ROOM])
    np.testing.assert_allclose(
        stress_of(melted), stress_of(cooled), rtol=2e-2, atol=1.0
    )


@pytest.mark.parametrize("model", [isotropic, crystal, flow_model])
def test_two_runs_remember_what_froze(model):
    material = block()
    times, temperatures = [0, 1, 2, 3], [ROOM, 1900.0, 1100.0, ROOM]
    one = heat(material, Meltable(model(), MELTING), times, temperatures, step=0.05)
    first = heat(
        material,
        Meltable(model(), MELTING),
        [0, 1, 2],
        temperatures[:3],
        step=0.05,
        remember=True,
    )
    second = heat(
        first,
        Meltable(model(), MELTING),
        [0, 1],
        temperatures[2:],
        step=0.05,
        remember=True,
    )
    np.testing.assert_allclose(stress_of(second), stress_of(one), rtol=1e-3, atol=0.5)


class Samples:
    """A source of temperatures, all points alike, except those without one."""

    def __init__(self, times, temperatures, without=0):
        self.times, self.temperatures, self.without = times, temperatures, without

    def get_temperatures(self, material):
        for time, temperature in zip(self.times, self.temperatures):
            values = np.full(material.num_points, temperature)
            values[: self.without] = np.nan
            yield time, values


def play(material, source, end_time, step):
    solver = SmallStrainFFT(
        load_schedule=held(), constitutive_model=Meltable(isotropic(), MELTING)
    )
    return material.run(
        Coupled(
            [RecordedTemperature(source), solver],
            end_time=end_time,
            initial_time_increment=step,
        )
    )


def test_recorded_temperatures_act_as_a_history_does():
    material = block()
    times, temperatures = [0, 1, 2], [ROOM, 1900.0, ROOM]
    played = play(material, Samples(times, temperatures), 2.0, 0.02)
    told = heat(material, Meltable(isotropic(), MELTING), times, temperatures)
    np.testing.assert_allclose(stress_of(played), stress_of(told), atol=1e-6)


def test_no_step_passes_over_a_sample():
    # The melting lasts a tenth of a step
    material = block()
    source = Samples([0.0, 0.1, 0.2, 2.0], [ROOM, 1900.0, ROOM, ROOM])
    result = play(material, source, 2.0, 2.0)
    np.testing.assert_allclose(stress_of(result)[:, 2], YIELD, rtol=1e-6)


def test_points_without_a_temperature_stay_cold():
    material = block()
    source = Samples([0, 1], [ROOM, 500.0], without=2)
    model = RecordedTemperature(source)
    model.start(material)
    model.begin_step(0.0, 1.0, {})
    fields, _ = model.iterate({}, True)
    temperature = fields["temperature"].components
    np.testing.assert_allclose(temperature[:2], ROOM)
    np.testing.assert_allclose(temperature[2:], 500.0)


def test_it_needs_the_temperature():
    material = block()
    solver = SmallStrainFFT(
        load_schedule=held(), constitutive_model=Meltable(isotropic(), MELTING)
    )
    with pytest.raises(ValueError, match="needs the temperature"):
        material.run(solver)


def test_a_history_is_not_stepped_over():
    # The melting is shorter than the first step asked for
    material = block()
    result = heat(
        material,
        Meltable(isotropic(), MELTING),
        [0, 0.9, 1, 1.1, 2],
        [ROOM, ROOM, 1900.0, ROOM, ROOM],
        step=2.0,
    )
    np.testing.assert_allclose(stress_of(result)[:, 2], YIELD, rtol=1e-6)


def test_steps_grow_back_after_a_sample():
    class Counter:
        def __init__(self):
            self.steps = 0

        def start(self, material):
            return {}

        def begin_step(self, time, time_increment, fields):
            self.steps += 1

        def iterate(self, fields, settled):
            return {}, True

        def accept(self):
            return 1.0

        def outputs(self, output_variables, final):
            return {}

    # A sample just after another leaves a very short step between them
    source = Samples([0.0, 1.0, 1.0 + 1e-6, 10.0], [ROOM] * 4)
    counter = Counter()
    block().run(
        Coupled(
            [RecordedTemperature(source), counter],
            end_time=10.0,
            initial_time_increment=1.0,
        )
    )
    assert counter.steps < 15


def test_rounding_takes_no_step_of_its_own():
    # The last sample is one rounding error after the time of the first step
    steps = []

    class Recorder:
        def start(self, material):
            return {}

        def begin_step(self, time, time_increment, fields):
            steps.append(time_increment)

        def iterate(self, fields, settled):
            return {}, True

        def accept(self):
            return 1.0

        def outputs(self, output_variables, final):
            return {}

    source = Samples([0.0, np.nextafter(1.0, 2.0)], [ROOM, 500.0])
    block().run(
        Coupled(
            [RecordedTemperature(source), Recorder()],
            end_time=2.0,
            initial_time_increment=1.0,
        )
    )
    assert min(steps) > 0.5


def test_the_first_sample_is_at_the_start():
    source = Samples([0, 1], [ROOM, 500.0])
    solver = SmallStrainFFT(
        load_schedule=held(), constitutive_model=Meltable(isotropic(), MELTING)
    )
    coupled = Coupled(
        [RecordedTemperature(source), solver],
        start_time=0.5,
        end_time=1.0,
        initial_time_increment=0.1,
    )
    with pytest.raises(ValueError, match="first sample"):
        block().run(coupled)


def test_phases_are_wrapped_together():
    material, model = two_phases()
    with pytest.raises(NotImplementedError, match="whole model"):
        Multiphase.from_material(
            material,
            "phase",
            [0, 1],
            [Meltable(crystal(), MELTING), Meltable(isotropic(), MELTING)],
        )


def test_a_later_run_must_have_the_same_phases():
    material, model = two_phases()
    first = heat(
        material, Meltable(model(), MELTING), [0, 1], [ROOM, 500.0], remember=True
    )
    swapped = first.create_fields({"phase": 1 - first.extract("phase")})
    other = Multiphase.from_material(swapped, "phase", [0, 1], model().models)
    with pytest.raises(ValueError, match="every point"):
        heat(swapped, Meltable(other, MELTING), [0, 1], [500.0, ROOM], remember=True)


@pytest.mark.parametrize("model", [isotropic, crystal, flow_model])
def test_a_later_run_can_drop_or_add_meltable(model):
    times, temperatures = [0, 1, 2, 3], [ROOM, 1900.0, 1100.0, ROOM]
    one = heat(block(), Meltable(model(), MELTING), times, temperatures, step=0.05)
    first = heat(
        block(),
        Meltable(model(), MELTING),
        [0, 1, 2],
        temperatures[:3],
        step=0.05,
        remember=True,
    )
    # What froze is free of stress in its shape then, which the Material keeps
    second = heat(first, model(), [0, 1], temperatures[2:], step=0.05, remember=True)
    np.testing.assert_allclose(stress_of(second), stress_of(one), rtol=2e-3, atol=0.1)
    # And it can melt again later
    again = heat(second, Meltable(model(), MELTING), [0, 1], [ROOM, ROOM])
    plain = heat(second, model(), [0, 1], [ROOM, ROOM])
    np.testing.assert_allclose(stress_of(again), stress_of(plain), rtol=1e-9, atol=1e-6)


def test_metal_still_liquid_is_remembered_as_just_frozen():
    material = block()
    model = isotropic(yield_stress=1.0e9)
    times, temperatures = [0, 1, 2], [ROOM, 2000.0, ROOM]
    one = heat(material, Meltable(model, MELTING), times, temperatures)
    liquid = heat(
        material, Meltable(model, MELTING), [0, 1], temperatures[:2], remember=True
    )
    for later in (model, Meltable(model, MELTING)):
        two = heat(liquid, later, [0, 1], temperatures[1:])
        np.testing.assert_allclose(stress_of(two), stress_of(one), rtol=1e-6, atol=1e-6)


def test_a_temperature_jump_can_not_be_refined():
    first = heat(block(), isotropic(), [0, 1], [ROOM, 500.0], remember=True)
    with pytest.raises(ValueError, match="starts away from the temperature"):
        heat(
            first,
            isotropic(),
            [0, 1],
            [900.0, 900.0],
            stress_error_tolerance=0.01,
        )


def freezing_curve(temperature):
    """From no liquid at 1500 K to half liquid at the melting temperature."""
    return np.interp(temperature, [1500.0, MELTING], [0.0, 0.5])


@pytest.mark.parametrize("end", [1550.0, 1500.0, ROOM])
def test_the_solid_share_carries_the_stress_of_a_freezing_alloy(end):
    # Born where the metal is wholly liquid, and then the share 1 - f of the stress of a
    # bar held at both ends
    material = block()
    model = Meltable(
        isotropic(yield_stress=1.0e9), MELTING, liquid_fraction=freezing_curve
    )
    result = heat(material, model, [0, 1, 2], [ROOM, 1900.0, end])
    share = 1.0 - np.interp(end, [1500.0, MELTING], [0.0, 0.5])
    expected = share * MODULUS * EXPANSION * (MELTING - end)
    np.testing.assert_allclose(stress_of(result)[:, 2], expected, rtol=1e-6)


def test_the_tangent_of_a_partly_liquid_point_is_that_of_its_solid_share():
    model = Meltable(
        isotropic(yield_stress=1.0e9), MELTING, liquid_fraction=freezing_curve
    )
    stiffness = model.initialize(block().extract("orientation"))
    model.set_temperature(Scalar(1550.0))
    zero = Order2SymmetricTensor.zero().repeat(8)
    _, tangent, _ = model.calculate_stress_and_tangent(zero, zero, 1.0)
    np.testing.assert_allclose(tangent.components, 0.75 * stiffness.components)


def test_no_liquid_below_the_melting_temperature_changes_nothing():
    material = block()
    times, temperatures = [0, 1, 2], [ROOM, 1900.0, ROOM]
    plain = heat(material, Meltable(crystal(), MELTING), times, temperatures)
    model = Meltable(crystal(), MELTING, liquid_fraction=lambda temperature: 0.0)
    ranged = heat(material, model, times, temperatures)
    np.testing.assert_allclose(stress_of(ranged), stress_of(plain), rtol=1e-12)


@pytest.mark.parametrize("model", [crystal, flow_model])
def test_any_model_freezes_over_a_range(model):
    material = block()
    wrapped = Meltable(model(), MELTING, liquid_fraction=freezing_curve)
    result = heat(material, wrapped, [0, 1, 2], [ROOM, 1900.0, 1550.0])
    full = heat(material, Meltable(model(), MELTING), [0, 1, 2], [ROOM, 1900.0, 1550.0])
    # A quarter is still liquid, and metal this hot flows before it carries much more
    assert 0 < np.abs(stress_of(result)).max() < np.abs(stress_of(full)).max()


@pytest.mark.parametrize("fraction", [-0.1, 1.0])
def test_a_liquid_fraction_is_from_0_to_less_than_1(fraction):
    model = Meltable(isotropic(), MELTING, liquid_fraction=lambda temperature: fraction)
    with pytest.raises(ValueError, match="less than 1"):
        heat(block(), model, [0, 1], [ROOM, 400.0])


def test_damageable_goes_outside_a_freezing_range():
    with pytest.raises(ValueError, match="outside"):
        Meltable(Damageable(isotropic()), MELTING, liquid_fraction=freezing_curve)
    assert Meltable(Damageable(isotropic()), MELTING)

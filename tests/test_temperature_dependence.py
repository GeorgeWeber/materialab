import numpy as np
import pytest
from materialite.models import Coupled, HeatConduction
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
    linear,
    voce,
)
from materialite.models.small_strain_fft.temperature_dependence import PropertyTable
from materialite.models.small_strain_fft.temperature_history import TemperatureHistory
from numpy.testing import assert_allclose

from materialite import (
    Material,
    Order2SymmetricTensor,
    Order4SymmetricTensor,
    Orientation,
    Scalar,
    SlipSystem,
)

ROOM, PEAK = 300.0, 600.0
CUBIC = np.array([243.3e3, 156.7e3, 117.8e3])
CUBIC_SLOPES = np.array([-90.0, -45.0, -52.0])


def modulus(T):
    return 200e3 - 100.0 * (T - ROOM)


def expansion_coefficient(T):
    return 1.0e-5 * (1.0 + (T - ROOM) / 1000.0)


def expansion(T):
    return expansion_coefficient(T) * Order2SymmetricTensor.identity()


# The integral of the coefficient from ROOM to PEAK
PEAK_STRAIN = 1.0e-5 * (300.0 + 300.0**2 / 2000.0)


def stiffness(T):
    return Order4SymmetricTensor.from_cubic_constants(
        *(CUBIC + CUBIC_SLOPES * (T - ROOM))
    )


def metal(num_points=8, seed=None):
    material = Material(dimensions=[2, 2, 2])
    orientation = (
        Orientation.identity()
        if seed is None
        else Orientation.random(rng=np.random.default_rng(seed))
    )
    return material.create_uniform_field("orientation", orientation)


def held_in_z():
    """No strain along z, and no stress across it: a bar between fixed ends."""
    zero = Order2SymmetricTensor.zero()
    return LoadSchedule.from_constant_rates(zero, zero, np.array([1, 1, 0, 1, 1, 1]))


def history(times, temperatures, num_points=8):
    values = np.tile(np.asarray(temperatures, dtype=float), (num_points, 1))
    return TemperatureHistory(Scalar(values, "pt"), np.asarray(times, dtype=float))


def heated_and_cooled(model, material, load=None, peak=PEAK, **kwargs):
    """Stress after heating and after cooling again."""
    solver = SmallStrainFFT(
        load or held_in_z(),
        end_time=2.0,
        initial_time_increment=0.05,
        constitutive_model=model,
        temperature_history=history([0, 1, 2], [ROOM, peak, ROOM]),
    )
    stress = material.run(solver, output_times=[1.0, 2.0], **kwargs).extract("stress")
    return stress.components.mean(axis=0)


@pytest.mark.parametrize(
    "strength, slope, hardening",
    [(400.0, -0.3, 0.0), (250.0, -0.2, 0.0), (250.0, -0.2, 20000.0)],
)
def test_held_bar_whose_strength_falls_with_temperature(strength, slope, hardening):
    def yield_stress(T):
        return strength + slope * (T - ROOM)

    model = IsotropicElasticPlastic(
        modulus=modulus,
        shear_modulus=lambda T: modulus(T) / 2.6,
        yield_stress=yield_stress,
        hardening_function=linear,
        hardening_properties={"hardening_rate": hardening},
        thermal_expansion_coefficients=expansion,
    )
    hot, cold = heated_and_cooled(model, metal())

    # Heating compresses the bar until it yields
    flowed = (modulus(PEAK) * PEAK_STRAIN - yield_stress(PEAK)) / (
        modulus(PEAK) + hardening
    )
    assert_allclose(hot[2], -(yield_stress(PEAK) + hardening * flowed), rtol=1.0e-6)
    # Cooling stretches it, as far as the strength of the cold metal, which has
    # grown by what hardening added
    elastic = modulus(ROOM) * flowed
    limit = yield_stress(ROOM) + hardening * flowed
    if elastic <= limit:
        expected = elastic
    else:
        again = (modulus(ROOM) * flowed - limit) / (modulus(ROOM) + hardening)
        expected = limit + hardening * again
    assert_allclose(cold[2], expected, rtol=1.0e-6)


def test_changing_stiffness_keeps_the_elastic_strain():
    model = Elastic(stiffness, thermal_expansion_coefficients=expansion)

    hot, cold = heated_and_cooled(model, metal())

    c11, c12, _ = CUBIC + CUBIC_SLOPES * (PEAK - ROOM)
    along_cube_axis = (c11 - c12) * (c11 + 2 * c12) / (c11 + c12)
    assert_allclose(hot[2], -along_cube_axis * PEAK_STRAIN, rtol=1.0e-6)
    assert_allclose(cold, 0.0, atol=1.0e-6)


def test_free_expansion_of_an_anisotropic_crystal():
    def coefficients(T):
        return expansion_coefficient(T) * Order2SymmetricTensor(
            np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0])
        )

    material = metal(seed=1)
    free = LoadSchedule.from_constant_rates(
        Order2SymmetricTensor.zero(), Order2SymmetricTensor.zero(), np.ones(6)
    )
    solver = SmallStrainFFT(
        free,
        end_time=1.0,
        initial_time_increment=0.25,
        constitutive_model=Elastic(stiffness, coefficients),
        temperature_history=history([0, 1], [ROOM, PEAK]),
    )

    result = material.run(solver)

    crystal = Order2SymmetricTensor(
        PEAK_STRAIN * np.array([1.0, 2.0, 3.0, 0.0, 0.0, 0.0])
    )
    expected = crystal.rotate(material.extract("orientation")).components
    assert_allclose(result.extract("strain").components, expected, atol=1.0e-12)
    assert_allclose(result.extract("stress").components, 0.0, atol=1.0e-8)


def _isotropic(value):
    return IsotropicElasticPlastic(
        modulus=value(modulus),
        shear_modulus=value(lambda T: modulus(T) / 2.6),
        yield_stress=value(lambda T: 400.0 - 0.3 * (T - ROOM)),
        hardening_function=linear,
        hardening_properties={
            "hardening_rate": value(lambda T: 3000.0 - 2.0 * (T - ROOM))
        },
        thermal_expansion_coefficients=value(expansion),
    )


def _crystal(value):
    return ElasticViscoplastic(
        stiffness=value(stiffness),
        slip_systems=SlipSystem.octahedral(),
        reference_slip_rate=value(lambda T: 1.0),
        rate_exponent=value(lambda T: 12.0 - 0.01 * (T - ROOM)),
        slip_resistance=value(lambda T: 150.0 - 0.1 * (T - ROOM)),
        hardening_function=voce,
        hardening_properties={
            "tau_1": value(lambda T: 50.0 - 0.05 * (T - ROOM)),
            "theta_0": value(lambda T: 1450.0),
            "theta_1": 95.0,
        },
        thermal_expansion_coefficients=value(expansion),
    )


def _elastic(value):
    return Elastic(value(stiffness), value(expansion))


def _creep(stress, state):
    mises = np.sqrt(1.5) * stress.dev.norm
    strength = (
        400.0 - 0.3 * (state["temperature"] - ROOM) if "temperature" in state else 310.0
    )
    rate = (mises / strength) ** 10
    return 1.5 * rate / mises * stress.dev, {}


def _flow(value):
    return FlowModel(value(stiffness), _creep, None, value(expansion))


def _two_phases(value):
    return Multiphase(
        [0, 1],
        [_isotropic(value), _elastic(value)],
        [np.arange(4), np.arange(4, 8)],
        8,
    )


@pytest.mark.parametrize(
    "make_model", [_elastic, _isotropic, _crystal, _flow, _two_phases]
)
def test_at_one_temperature_functions_equal_their_values(make_model):
    stretched = LoadSchedule.from_constant_uniaxial_strain_rate(magnitude=0.005)
    results = []
    for value in [lambda f: f, lambda f: f(PEAK)]:
        solver = SmallStrainFFT(
            stretched,
            end_time=1.0,
            initial_time_increment=0.25,
            constitutive_model=make_model(value),
            temperature_history=history([0, 1], [PEAK, PEAK]),
        )
        results.append(metal(seed=2).run(solver).extract("stress").components)

    assert np.abs(results[1]).max() > 100.0
    # The first guesses differ, since the temperature is not known to initialize
    assert_allclose(results[0], results[1], rtol=1.0e-8, atol=1.0e-5)


def test_temperature_from_another_model_in_coupled():
    model = IsotropicElasticPlastic(
        modulus=modulus,
        shear_modulus=lambda T: modulus(T) / 2.6,
        yield_stress=lambda T: 400.0 - 0.3 * (T - ROOM),
        hardening_function=linear,
        hardening_properties={"hardening_rate": 0.0},
        thermal_expansion_coefficients=expansion,
    )
    heat = HeatConduction(1.0, initial_temperature=ROOM, source=PEAK - ROOM)
    coupled = Coupled(
        [heat, SmallStrainFFT(held_in_z(), constitutive_model=model)],
        end_time=1.0,
        initial_time_increment=0.1,
    )

    stress = metal().run(coupled).extract("stress").components

    assert_allclose(stress[:, 2], -310.0, rtol=1.0e-6)


@pytest.mark.parametrize("make_model", [_isotropic, _crystal])
def test_two_runs_equal_one_run(make_model):
    load = held_in_z()

    def run(material, start, end, temperatures, **kwargs):
        solver = SmallStrainFFT(
            load,
            start_time=start,
            end_time=end,
            initial_time_increment=0.05,
            constitutive_model=make_model(lambda f: f),
            temperature_history=history([0, 1, 2], temperatures),
        )
        return material.run(solver, **kwargs)

    temperatures = [ROOM, PEAK, ROOM]
    one = run(metal(), 0.0, 2.0, temperatures)
    half = run(metal(), 0.0, 1.0, temperatures, remember=True)
    two = run(half, 1.0, 2.0, temperatures)

    stress = one.extract("stress").components
    assert np.abs(stress).max() > 100.0
    assert_allclose(two.extract("stress").components, stress, rtol=1.0e-4, atol=1.0e-2)


def test_without_a_temperature_a_dependent_model_says_so():
    solver = SmallStrainFFT(
        LoadSchedule.from_constant_uniaxial_strain_rate(),
        end_time=1.0e-3,
        constitutive_model=Elastic(stiffness),
    )

    with pytest.raises(ValueError, match="no temperature"):
        metal().run(solver)


def test_damage_refuses_metal_that_melts():
    solver = SmallStrainFFT(
        LoadSchedule.from_constant_uniaxial_strain_rate(),
        end_time=1.0e-3,
        constitutive_model=Damageable(Meltable(Elastic(stiffness), PEAK)),
        temperature_history=history([0, 1], [ROOM, PEAK]),
    )

    with pytest.raises(NotImplementedError, match="Meltable"):
        metal().run(solver)


def test_a_law_is_only_asked_about_temperatures_that_occur():
    temperatures = np.array([301.0, 598.7])
    asked = []

    def law(T):
        asked.append(T)
        return T

    table = PropertyTable(law, "strength")
    assert_allclose(table(temperatures).components, temperatures)
    assert min(asked) == temperatures.min() and max(asked) == temperatures.max()


@pytest.mark.parametrize("value", [np.nan, 1.0j, np.array([1.0, 2.0])])
def test_a_property_that_is_not_a_number_or_a_tensor_is_named(value):
    table = PropertyTable(lambda T: value, "yield_stress")
    with pytest.raises(ValueError, match="yield_stress"):
        table(np.array([300.0]))


def test_a_peak_between_two_steps_is_not_missed():
    # The heat comes and goes within one step of the length asked for
    model = IsotropicElasticPlastic(
        modulus=modulus(ROOM),
        shear_modulus=modulus(ROOM) / 2.6,
        yield_stress=lambda T: 250.0 - 0.2 * (T - ROOM),
        hardening_function=linear,
        hardening_properties={"hardening_rate": 0.0},
        thermal_expansion_coefficients=expansion(ROOM),
    )
    solver = SmallStrainFFT(
        held_in_z(),
        constitutive_model=model,
        temperature_history=history(
            [0, 0.9, 1, 1.1, 2], [ROOM, ROOM, PEAK, ROOM, ROOM]
        ),
        end_time=2.0,
        initial_time_increment=2.0,
    )
    stress = metal().run(solver).extract("stress").components.mean(axis=0)
    # It yields hot, and on cooling it is stretched until it yields again
    assert_allclose(stress[2], 250.0, rtol=1.0e-6)

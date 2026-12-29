import numpy as np
import pytest  # Includes: tmp_path, mocker
from materialite.models.small_strain_fft import (
    IsotropicElasticPlastic,
    LoadSchedule,
    SmallStrainFFT,
    linear,
    perfect_plasticity,
    voce,
)
from materialite.models.small_strain_fft.temperature_history import TemperatureHistory
from numpy.testing import assert_allclose

from materialite import Material, Order2SymmetricTensor, Orientation, Scalar


@pytest.fixture
def material():
    sizes = [3, 3, 3]
    return (
        Material(dimensions=[8, 8, 8], sizes=sizes)
        .create_uniform_field("orientation", Orientation.identity())
        .create_uniform_field("phase", 1)
    )


@pytest.fixture
def load_schedule():
    return LoadSchedule.from_constant_uniaxial_strain_rate(direction="z")


def test_with_perfect_plasticity(material, load_schedule):
    expected_mean_stress_norm = 150.0
    modulus = 150000.0
    shear_modulus = 60000.0
    yield_stress = 150.0
    constitutive_model = IsotropicElasticPlastic(
        modulus, shear_modulus, yield_stress, perfect_plasticity, None
    )
    time_increment = 1.0e-4
    end_time = 15.0e-4
    num_time_steps = 15
    model = SmallStrainFFT(
        load_schedule=load_schedule,
        end_time=end_time,
        initial_time_increment=time_increment,
        constitutive_model=constitutive_model,
    )
    output_times = (np.arange(num_time_steps) + 1) * time_increment
    material = model(
        material,
        output_times=output_times,
    )
    stress = material.extract("stress")
    mean_stress_norm = stress[:, -1].mean().norm.components
    axial_stresses = stress.mean("p").components[:, 2]
    assert_allclose(mean_stress_norm, expected_mean_stress_norm)
    assert_allclose(axial_stresses[9:], expected_mean_stress_norm)


def test_time_incrementation_perfect_plasticity(material, load_schedule):
    expected_mean_stress_norm = 150.0
    modulus = 150000.0
    shear_modulus = 60000.0
    yield_stress = 150.0
    constitutive_model = IsotropicElasticPlastic(
        modulus, shear_modulus, yield_stress, perfect_plasticity, None
    )
    time_increment = 1.0e-4
    end_time = 15.0e-4
    num_time_steps = 15
    # Set the initial time increment to be larger than the first output time
    # to test that the model adjusts the time increment to hit the output time
    model = SmallStrainFFT(
        load_schedule=load_schedule,
        end_time=end_time,
        initial_time_increment=end_time,
        constitutive_model=constitutive_model,
    )
    output_times = (np.arange(num_time_steps) + 1) * time_increment
    material = model(
        material,
        output_times=output_times,
    )
    stress = material.extract("stress")
    mean_stress_norm = stress[:, -1].mean().norm.components
    axial_stresses = stress.mean("p").components[:, 2]
    assert_allclose(mean_stress_norm, expected_mean_stress_norm)
    assert_allclose(axial_stresses[9:], expected_mean_stress_norm)


def test_with_linear_hardening(material, load_schedule):
    expected_mean_stress_norm = 150.4966887
    modulus = 150000.0
    shear_modulus = 60000.0
    yield_stress = 150.0
    hardening_rate = 1000.0
    constitutive_model = IsotropicElasticPlastic(
        modulus, shear_modulus, yield_stress, linear, {"hardening_rate": hardening_rate}
    )
    time_increment = 1.0e-4
    end_time = 15.0e-4
    num_time_steps = 15
    model = SmallStrainFFT(
        load_schedule=load_schedule,
        end_time=end_time,
        initial_time_increment=time_increment,
        constitutive_model=constitutive_model,
    )
    output_times = np.round((np.arange(num_time_steps) + 1) * time_increment, 10)
    material = model(
        material,
        output_times=output_times,
        output_variables=["eq_plastic_strains"],
    )
    stress = material.extract("stress")
    mean_stress_norm = stress[:, -1].mean().norm.components
    axial_stresses = stress.mean("p").components[:, 2]
    plastic_strains = material.extract("eq_plastic_strains").mean("p").components
    assert_allclose(mean_stress_norm, expected_mean_stress_norm)
    assert_allclose(stress[:, -1].components[:, 2], axial_stresses[-1])
    assert_allclose(
        axial_stresses[12:], hardening_rate * plastic_strains[12:] + yield_stress
    )


def test_with_voce_hardening(material, load_schedule):
    expected_mean_stress_norm = 171.9750207
    modulus = 150000.0
    shear_modulus = 60000.0
    yield_stress = 150.0
    tau1 = 30.0
    theta0 = 10000.0
    theta1 = 100.0
    hardening_parameters = {"tau_1": tau1, "theta_0": theta0, "theta_1": theta1}
    constitutive_model = IsotropicElasticPlastic(
        modulus, shear_modulus, yield_stress, voce, hardening_parameters
    )
    time_increment = 1.0e-4
    end_time = 50.0e-4
    num_time_steps = 50
    model = SmallStrainFFT(
        load_schedule=load_schedule,
        end_time=end_time,
        initial_time_increment=time_increment,
        constitutive_model=constitutive_model,
    )
    output_times = np.round((np.arange(num_time_steps) + 1) * time_increment, 10)
    material = model(
        material,
        output_times=output_times,
        output_variables=["eq_plastic_strains"],
    )
    stress = material.extract("stress")
    mean_stress_norm = stress[:, -1].mean().norm.components
    axial_stresses = stress.mean("p").components[:, 2]
    plastic_strains = material.extract("eq_plastic_strains").mean("p").components
    integrated_voce = lambda x: yield_stress + (tau1 + theta1 * x) * (
        1 - np.exp(-x * np.abs(theta0 / tau1))
    )
    assert_allclose(mean_stress_norm, expected_mean_stress_norm)
    assert_allclose(stress[:, -1].components[:, 2], axial_stresses[-1])
    assert_allclose(axial_stresses[11:], integrated_voce(plastic_strains[11:]))


def power_law(properties, old_accumulated_slip, old_slip_resistances, rates, dt):
    # Infinitely steep at first yield, and written without any derivative
    plastic_strains = old_accumulated_slip + rates.abs * dt
    return Scalar(150.0 + 500.0 * plastic_strains.components**0.1, "p")


@pytest.mark.parametrize(
    "hardening_function, hardening_properties, law",
    [
        (linear, {"hardening_rate": 1.0e4}, lambda p: 150.0 + 1.0e4 * p),
        (
            voce,
            {"tau_1": 30.0, "theta_0": 1.0e4, "theta_1": 100.0},
            lambda p: 150.0 + (30.0 + 100.0 * p) * (1 - np.exp(-p * 1.0e4 / 30.0)),
        ),
        (power_law, None, lambda p: 150.0 + 500.0 * p**0.1),
    ],
)
def test_one_increment_ends_on_the_hardened_yield_stress(
    material, load_schedule, hardening_function, hardening_properties, law
):
    modulus = 150000.0
    constitutive_model = IsotropicElasticPlastic(
        modulus, 60000.0, 150.0, hardening_function, hardening_properties
    )
    model = SmallStrainFFT(
        load_schedule=load_schedule,
        end_time=0.02,
        constitutive_model=constitutive_model,
    )
    material = model(
        material,
        output_variables=["eq_plastic_strains", "yield_stresses"],
        global_tolerance=1.0e-10,
        linear_solver_tolerance=1.0e-12,
    )
    axial_stresses = material.extract("stress").components[:, 2]
    plastic_strains = material.extract("eq_plastic_strains").components
    yield_stresses = material.extract("yield_stresses").components
    assert_allclose(axial_stresses, law(plastic_strains), rtol=1.0e-8)
    assert_allclose(yield_stresses, law(plastic_strains), rtol=1.0e-8)
    assert_allclose(plastic_strains, 0.02 - axial_stresses / modulus, rtol=1.0e-8)


def test_point_without_deviatoric_strain_next_to_a_yielding_point():
    constitutive_model = IsotropicElasticPlastic(
        150000.0, 60000.0, 150.0, linear, {"hardening_rate": 1000.0}
    )
    stiffnesses = constitutive_model.initialize(Orientation.identity().repeat(2))
    strains = np.zeros((2, 6))
    strains[0, :3] = 1.0e-3
    strains[1, 5] = 1.0e-2
    strains = Order2SymmetricTensor(strains, "p")

    stresses, tangents, _ = constitutive_model.calculate_stress_and_tangent(
        strains, strains, 1.0
    )

    assert_allclose(stresses.components[0], (stiffnesses @ strains).components[0])
    assert_allclose(tangents.components[0], stiffnesses.components[0])
    assert np.all(np.isfinite(stresses.components))
    assert np.all(np.isfinite(tangents.components))
    assert np.all(
        np.isfinite(constitutive_model.state_variables["plastic_strains"].components)
    )


@pytest.mark.parametrize(
    "hardening_function, hardening_properties",
    [
        (linear, {"hardening_rate": 1.0e4}),
        (linear, {"hardening_rate": -1.0e4}),
        (voce, {"tau_1": 30.0, "theta_0": 1.0e4, "theta_1": 100.0}),
    ],
)
def test_tangent_is_the_derivative_of_the_stress(
    hardening_function, hardening_properties
):
    constitutive_model = IsotropicElasticPlastic(
        150000.0, 60000.0, 150.0, hardening_function, hardening_properties
    )
    constitutive_model.initialize(Orientation.identity().repeat(4))
    strains = np.random.default_rng(0).uniform(-5.0e-3, 5.0e-3, (4, 6))

    def stresses_and_tangents(x):
        x = Order2SymmetricTensor(x, "p")
        return constitutive_model.calculate_stress_and_tangent(x, x, 1.0)[:2]

    tangents = stresses_and_tangents(strains)[1].components
    step = 1.0e-7
    differences = [
        stresses_and_tangents(strains + step * direction)[0].components
        - stresses_and_tangents(strains - step * direction)[0].components
        for direction in np.eye(6)
    ]
    assert_allclose(
        tangents, np.stack(differences, axis=2) / (2 * step), rtol=0, atol=0.1
    )


def test_stiffness_is_elastic_when_the_load_stops_at_yield():
    # After a plastic step the stress lies on the yield surface, give or take a
    # rounding error. That error must not decide whether the point can unload
    law = IsotropicElasticPlastic(
        modulus=200e3,
        shear_modulus=77e3,
        yield_stress=300.0,
        hardening_function=perfect_plasticity,
        hardening_properties=None,
    )
    num_points = 200
    strains = Order2SymmetricTensor(
        np.random.default_rng(0).normal(scale=0.01, size=(num_points, 6))
    )
    stiffnesses = law.initialize(Orientation.identity().repeat(num_points))
    stresses, _, _ = law.calculate_stress_and_tangent(strains, None, 1.0)
    law.update_state_variables()

    same_stresses, tangents, _ = law.calculate_stress_and_tangent(strains, None, 1.0)

    assert_allclose(same_stresses.components, stresses.components, atol=1e-5)
    assert_allclose(tangents.components, stiffnesses.components)

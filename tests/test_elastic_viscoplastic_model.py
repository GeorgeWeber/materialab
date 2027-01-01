import numpy as np
import pandas as pd
import pytest  # Includes: tmp_path, mocker
from numpy.testing import assert_allclose

from materialite import (
    Material,
    Order2SymmetricTensor,
    Order4SymmetricTensor,
    Orientation,
    Scalar,
    SlipSystem,
    Sphere,
)
from materialite.models.small_strain_fft import (
    Elastic,
    ElasticViscoplastic,
    Multiphase,
    LoadSchedule,
    SmallStrainFFT,
    armstrong_frederick,
    linear,
    perfect_plasticity,
    voce,
)


@pytest.fixture
def stiffness_tensor():
    return Order4SymmetricTensor.from_voigt(
        np.array(
            [
                [160e3, 90e3, 66e3, 0, 0, 0],
                [90e3, 160e3, 66e3, 0, 0, 0],
                [66e3, 66e3, 181.7e3, 0, 0, 0],
                [0, 0, 0, 46.5e3, 0, 0],
                [0, 0, 0, 0, 46.5e3, 0],
                [0, 0, 0, 0, 0, 35e3],
            ]
        )
    )


@pytest.fixture
def material_no_defect():
    rng = np.random.default_rng(0)
    sizes = [3, 3, 3]
    return (
        Material(dimensions=[8, 8, 8], sizes=sizes)
        .create_voronoi(num_regions=10, rng=rng)
        .assign_random_orientations(rng=rng)
        .create_uniform_field("phase", 1)
    )


@pytest.fixture
def material_with_defect(material_no_defect):
    sizes = material_no_defect.sizes
    midpoint = sizes[2] / 2
    return material_no_defect.insert_feature(
        Sphere(radius=1, centroid=[midpoint, midpoint, midpoint]),
        fields={"phase": 2},
    )


@pytest.fixture
def evp_linear(stiffness_tensor):
    return ElasticViscoplastic(
        stiffness=stiffness_tensor,
        slip_systems=SlipSystem.octahedral(),
        reference_slip_rate=1.0,
        rate_exponent=10.0,
        slip_resistance=300.0,
        hardening_function=linear,
        hardening_properties={"hardening_rate": 10},
    )


@pytest.fixture
def evp_voce(stiffness_tensor):
    return ElasticViscoplastic(
        stiffness=stiffness_tensor,
        slip_systems=SlipSystem.octahedral(),
        reference_slip_rate=1.0,
        rate_exponent=10.0,
        slip_resistance=300.0,
        hardening_function=voce,
        hardening_properties={"tau_1": 100.0, "theta_0": 20000.0, "theta_1": 10.0},
    )


@pytest.fixture
def evp_af(stiffness_tensor):
    return ElasticViscoplastic(
        stiffness=stiffness_tensor,
        slip_systems=SlipSystem.octahedral(),
        reference_slip_rate=1.0,
        rate_exponent=10.0,
        slip_resistance=300.0,
        hardening_function=armstrong_frederick,
        hardening_properties={"direct_hardening": 10000.0, "dynamic_recovery": 15.0},
    )


@pytest.fixture
def evp_pp(stiffness_tensor):
    return ElasticViscoplastic(
        stiffness=stiffness_tensor,
        slip_systems=SlipSystem.octahedral(),
        reference_slip_rate=1.0,
        rate_exponent=10.0,
        slip_resistance=300.0,
        hardening_function=perfect_plasticity,
        hardening_properties=None,
    )


@pytest.fixture
def evp_defect(material_with_defect, evp_linear):
    phases = [1, 2]
    pore_model = Elastic(evp_linear.stiffness * 0.0)
    models = [evp_linear, pore_model]
    return Multiphase.from_material(
        material_with_defect,
        phase_label="phase",
        phases=phases,
        constitutive_models=models,
    )


@pytest.fixture
def load_schedule():
    return LoadSchedule.from_constant_uniaxial_strain_rate(direction="z")


def test_evp_with_linear_hardening_defect(
    material_with_defect, evp_defect, load_schedule
):
    # evpfft mean stress norm: 354.8037
    # expected_mean_stress_norm = 361.276725 (Willot)
    expected_mean_stress_norm = 358.71158
    model = SmallStrainFFT(
        load_schedule=load_schedule,
        end_time=4.0e-3,
        initial_time_increment=1.0e-3,
        constitutive_model=evp_defect,
    )
    material = model(material_with_defect, global_tolerance=1.0e-7)
    mean_stress_norm = material.extract("stress").mean().norm.components
    assert_allclose(mean_stress_norm, expected_mean_stress_norm)
    mean_strain = material.extract("strain").mean().components
    assert_allclose(mean_strain[2], 0.004)


def test_evp_with_voce_hardening(material_no_defect, evp_voce, load_schedule):
    # evpfft mean stress norm: 540.14502
    # expected_mean_stress_norm = 541.043871 (Willot)
    expected_mean_stress_norm = 540.741203

    model = SmallStrainFFT(
        load_schedule=load_schedule,
        end_time=5.0e-3,
        initial_time_increment=1.0e-3,
        constitutive_model=evp_voce,
    )
    material = model(material_no_defect, global_tolerance=1.0e-8)
    mean_stress_norm = material.extract("stress").mean().norm.components
    assert_allclose(mean_stress_norm, expected_mean_stress_norm)
    mean_strain = material.extract("strain").mean().components
    assert_allclose(mean_strain[2], 0.005)


def test_evp_with_af_hardening(material_no_defect, evp_af, load_schedule):
    # expected_mean_stress_norm = 539.345343 (Willot)
    expected_mean_stress_norm = 539.042705

    model = SmallStrainFFT(
        load_schedule=load_schedule,
        end_time=5.0e-3,
        initial_time_increment=1.0e-3,
        constitutive_model=evp_af,
    )
    material = model(material_no_defect, global_tolerance=1.0e-7)
    mean_stress_norm = material.extract("stress").mean().norm.components
    assert_allclose(mean_stress_norm, expected_mean_stress_norm)
    mean_strain = material.extract("strain").mean().components
    assert_allclose(mean_strain[2], 0.005)


def test_evp_with_no_hardening(material_no_defect, evp_pp, load_schedule):
    # evpfft mean stress norm: 441.6827
    # expected_mean_stress_norm = 442.608112 (Willot)
    expected_mean_stress_norm = 442.237486

    model = SmallStrainFFT(
        load_schedule=load_schedule,
        end_time=4.0e-3,
        initial_time_increment=1.0e-3,
        constitutive_model=evp_pp,
    )
    material = model(material_no_defect, global_tolerance=1.0e-7)
    mean_stress_norm = material.extract("stress").mean().norm.components
    assert_allclose(mean_stress_norm, expected_mean_stress_norm)
    mean_strain = material.extract("strain").mean().components
    assert_allclose(mean_strain[2], 0.004)


def test_strain_bcs(material_no_defect, evp_pp):
    # evpfft S33: 426.2354431
    # expected_S33 = 426.923816 (Willot)
    expected_S33 = 426.642215
    # expected_mean_stress_norm = 428.328875 (Willot)
    expected_mean_stress_norm = 428.031752
    velocity_gradient = Order2SymmetricTensor.from_strain_voigt(
        np.array([-0.35, -0.35, 1.0, 0, 0, 0])
    )
    stress_mask = np.zeros(6)

    load_schedule = LoadSchedule.from_constant_rates(
        strain_rate=velocity_gradient,
        stress_rate=Order2SymmetricTensor.zero(),
        stress_mask=stress_mask,
    )

    model = SmallStrainFFT(
        load_schedule=load_schedule,
        end_time=4.0e-3,
        initial_time_increment=1.0e-3,
        constitutive_model=evp_pp,
    )
    material = model(material_no_defect, global_tolerance=1.0e-7)
    mean_stress_norm = material.extract("stress").mean().norm.components
    assert_allclose(mean_stress_norm, expected_mean_stress_norm)
    S33 = material.extract("stress").mean().components[2]
    assert_allclose(S33, expected_S33)
    mean_strain = material.extract("strain").mean().components
    assert_allclose(mean_strain, velocity_gradient.components * 0.004, atol=1e-14)


class FailsOnce(Elastic):
    """Report a failed local solve on the second call, and record the strains."""

    def __init__(self, stiffness):
        super().__init__(stiffness)
        self.strains = []

    def calculate_stress_and_tangent(self, strain, guess_stress, time_increment):
        self.strains.append(strain.components.copy())
        if len(self.strains) == 2:
            return None, None, False
        return super().calculate_stress_and_tangent(
            strain, guess_stress, time_increment
        )


def test_retried_step_drops_failed_corrections(
    material_no_defect, stiffness_tensor, load_schedule
):
    constitutive_model = FailsOnce(stiffness_tensor)
    model = SmallStrainFFT(
        load_schedule=load_schedule,
        end_time=1.0e-3,
        constitutive_model=constitutive_model,
    )
    model(material_no_defect)
    # the first two calls belong to the failed step, the third starts the retry
    first_guess, _, retry_guess = constitutive_model.strains[:3]
    assert_allclose(retry_guess, first_guess / 2)


def rate_insensitive_model(slip_resistance=100.0):
    return ElasticViscoplastic(
        stiffness=Order4SymmetricTensor.from_cubic_constants(168e3, 121e3, 75e3),
        slip_systems=SlipSystem.octahedral(),
        reference_slip_rate=1.0,
        rate_exponent=30.0,
        slip_resistance=slip_resistance,
        hardening_function=perfect_plasticity,
        hardening_properties=None,
    )


def test_large_increment_recovers_by_halving(material_no_defect, load_schedule):
    model = SmallStrainFFT(
        load_schedule=load_schedule,
        end_time=4.0e-3,
        constitutive_model=rate_insensitive_model(),
    )
    material = model(material_no_defect)
    assert_allclose(material.extract("strain").mean().components[2], 4.0e-3)


def test_singular_matrix_is_only_absorbed_when_the_step_is_too_large(
    material_no_defect, mocker
):
    # Whether LAPACK raises on an ill-conditioned matrix depends on the processor,
    # so force it
    constitutive_model = rate_insensitive_model()
    constitutive_model.initialize(material_no_defect.extract("orientation"))
    num_points = material_no_defect.num_points
    strain = Order2SymmetricTensor([0, 0, 1.0e-3, 0, 0, 0]).repeat(num_points)
    small_stress = Order2SymmetricTensor([0, 0, 1.0e2, 0, 0, 0]).repeat(num_points)
    large_stress = Order2SymmetricTensor([0, 0, 1.0e4, 0, 0, 0]).repeat(num_points)
    mocker.patch("numpy.linalg.solve", side_effect=np.linalg.LinAlgError)

    result = constitutive_model.calculate_stress_and_tangent(
        strain, large_stress, 1.0e-3
    )
    assert result == (None, None, False)
    with pytest.raises(np.linalg.LinAlgError):
        constitutive_model.calculate_stress_and_tangent(strain, small_stress, 1.0e-3)


def test_singular_matrix_at_every_step_size_ends_with_an_error(
    material_no_defect, load_schedule, mocker
):
    model = SmallStrainFFT(
        load_schedule=load_schedule,
        end_time=4.0e-3,
        constitutive_model=rate_insensitive_model(slip_resistance=0.0),
    )
    mocker.patch("numpy.linalg.solve", side_effect=np.linalg.LinAlgError)
    with pytest.raises(ValueError, match="min time increment reached"):
        model(material_no_defect)


@pytest.mark.parametrize("num_points", [1, 2])
def test_hardening_far_from_the_solution_does_not_stall_the_local_solve(num_points):
    # Soft metal strained from rest: the first iterate is far above the solution, and
    # hardening with the slip rates found there would never let the iteration settle.
    # Unless stresses are kept within bounds, the matrices here are so close to singular
    # that success depends on the number of points and on the linear algebra library.
    model = ElasticViscoplastic(
        stiffness=Order4SymmetricTensor.from_cubic_constants(243300, 156700, 117800),
        slip_systems=SlipSystem.octahedral(),
        reference_slip_rate=1.0,
        rate_exponent=10.0,
        slip_resistance=4.5,
        hardening_function=voce,
        hardening_properties={"tau_1": 4.0, "theta_0": 120.0, "theta_1": 8.0},
    )
    model.initialize(Orientation(np.tile(np.eye(3), (num_points, 1, 1)), "p"))
    strain = Order2SymmetricTensor([0, 0, 0, 5.0e-3, 0, 0]).repeat(num_points)
    at_rest = Order2SymmetricTensor.zero().repeat(num_points)
    with np.errstate(over="ignore", invalid="ignore"):
        _, _, iterations = model.calculate_stress_and_tangent(strain, at_rest, 4.0e-5)
    assert iterations


@pytest.mark.parametrize("rate_exponent", [10.0, 20.0])
def test_a_stress_far_above_the_solution_is_not_crept_back_from(rate_exponent):
    # The guess is the elastic stress, many times what the metal can carry. Newton's
    # method alone takes a fraction of about 1 / rate_exponent off it each time: 27
    # iterations at 10, and more than the 60 allowed at 20.
    stiffness = Order4SymmetricTensor.from_cubic_constants(243300, 156700, 117800)
    model = ElasticViscoplastic(
        stiffness=stiffness,
        slip_systems=SlipSystem.octahedral(),
        reference_slip_rate=1.0,
        rate_exponent=rate_exponent,
        slip_resistance=100.0,
        hardening_function=perfect_plasticity,
        hardening_properties=None,
    )
    orientations = Orientation.random(20, rng=np.random.default_rng(0))
    model.initialize(orientations)
    strain = Order2SymmetricTensor([-0.005, -0.005, 0.01, 0, 0, 0]).repeat(20)
    guess = stiffness.rotate(orientations) @ strain

    stress, _, iterations = model.calculate_stress_and_tangent(strain, guess, 1.0e-2)

    assert iterations <= 15
    # Started from the answer, the iteration has nowhere to go
    again, _, iterations = model.calculate_stress_and_tangent(strain, stress, 1.0e-2)
    assert iterations <= 2
    assert_allclose(again.components, stress.components, atol=0.1)


def test_a_metal_that_softens_sharply_within_the_step_is_still_solved():
    # Keeping stresses within bounds leads two of these points astray
    def softening(
        properties, accumulated_slip, resistances, slip_rates, time_increment
    ):
        slip = (slip_rates.abs.sum("s") * time_increment).components[:, None]
        left = np.exp(-30.0 * slip)
        return Scalar(30.0 + (resistances.components - 30.0) * left, "ps")

    stiffness = Order4SymmetricTensor.from_cubic_constants(243300, 156700, 117800)
    model = ElasticViscoplastic(
        stiffness=stiffness,
        slip_systems=SlipSystem.octahedral(),
        reference_slip_rate=1.0,
        rate_exponent=20.0,
        slip_resistance=300.0,
        hardening_function=softening,
        hardening_properties=None,
    )
    orientations = Orientation.random(200, rng=np.random.default_rng(0))
    model.initialize(orientations)
    strain = Order2SymmetricTensor([-0.005, -0.005, 0.01, 0, 0, 0]).repeat(200)

    stress, _, _ = model.calculate_stress_and_tangent(
        strain, stiffness.rotate(orientations) @ strain, 1.0e-2
    )

    assert stress is not None
    assert model.state_variables["slip_resistances"].components.min() < 200.0

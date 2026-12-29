import numpy as np
import pytest
from materialite.models.small_strain_fft import (
    Elastic,
    ElasticViscoplastic,
    IsotropicElasticPlastic,
    LoadSchedule,
    Multiphase,
    SmallStrainFFT,
    armstrong_frederick,
    linear,
    perfect_plasticity,
    voce,
)
from materialite.models.small_strain_fft.step_control import StepErrorControl
from materialite.models.small_strain_fft.temperature_history import TemperatureHistory
from numpy.testing import assert_allclose, assert_array_equal

from materialite import (
    Material,
    Order2SymmetricTensor,
    Order4SymmetricTensor,
    Scalar,
    SlipSystem,
)

STIFFNESS = Order4SymmetricTensor.from_cubic_constants(168e3, 121e3, 75e3)
NUM_POINTS = 64


@pytest.fixture
def material():
    rng = np.random.default_rng(0)
    material = (
        Material(dimensions=[4, 4, 4])
        .create_voronoi(num_regions=6, rng=rng)
        .assign_random_orientations(rng=rng)
    )
    return material.create_fields(
        {"phase": 1 + np.asarray(material.extract("region")) % 2}
    )


def crystal(hardening_function=perfect_plasticity, hardening_properties=None):
    return ElasticViscoplastic(
        stiffness=STIFFNESS,
        slip_systems=SlipSystem.octahedral(),
        reference_slip_rate=1.0,
        rate_exponent=10.0,
        slip_resistance=100.0,
        hardening_function=hardening_function,
        hardening_properties=hardening_properties,
    )


def isotropic(yield_stress):
    return IsotropicElasticPlastic(
        200e3, 77e3, yield_stress, linear, {"hardening_rate": 2000.0}
    )


def two_phases(material, first, second):
    return Multiphase.from_material(material, "phase", [1, 2], [first, second])


MODELS = {
    "elastic": lambda material: Elastic(STIFFNESS),
    "crystal": lambda material: crystal(),
    "crystal linear": lambda material: crystal(linear, {"hardening_rate": 500.0}),
    "crystal voce": lambda material: crystal(
        voce, {"tau_1": 100.0, "theta_0": 2000.0, "theta_1": 10.0}
    ),
    "crystal armstrong frederick": lambda material: crystal(
        armstrong_frederick,
        {"direct_hardening": 2000.0, "dynamic_recovery": 10.0},
    ),
    "isotropic": lambda material: isotropic(200.0),
    "multiphase": lambda material: two_phases(material, crystal(), isotropic(300.0)),
    "nested multiphase": lambda material: nested(material),
}


def nested(material):
    first, second = material.get_region_indices(region_label="phase").values()
    every_other = [np.arange(0, len(first), 2), np.arange(1, len(first), 2)]
    inner = Multiphase([1, 2], [crystal(), Elastic(STIFFNESS)], every_other, len(first))
    return Multiphase([1, 2], [inner, isotropic(300.0)], [first, second], NUM_POINTS)


def solve(model, axial_strain):
    strain = Order2SymmetricTensor([0, 0, axial_strain, 0, 0, 0]).repeat(NUM_POINTS)
    guess = Order2SymmetricTensor([0, 0, 200.0, 0, 0, 0]).repeat(NUM_POINTS)
    stress, _, converged = model.calculate_stress_and_tangent(strain, guess, 1.0e-3)
    assert converged
    return stress.components


@pytest.mark.parametrize("name", MODELS)
def test_a_rejected_step_leaves_no_trace(material, name):
    def model_with_history():
        model = MODELS[name](material)
        model.initialize(material.extract("orientation"))
        solve(model, 2.5e-3)
        model.update_state_variables()
        return model

    model = model_with_history()
    control = StepErrorControl(0.01, model, None, 1.0e-9)
    control.save(dict(), 1.0)
    # A step that is thrown away after the model has committed it
    solve(model, 3.5e-3)
    model.update_state_variables()
    control.restore()

    assert_array_equal(solve(model, 2.8e-3), solve(model_with_history(), 2.8e-3))


def run(model, material, end_time=4.0e-3, load=None, tolerances={}, **arguments):
    solver = SmallStrainFFT(
        load_schedule=load or LoadSchedule.from_constant_uniaxial_strain_rate(),
        end_time=end_time,
        constitutive_model=model,
        **arguments,
    )
    return solver(material, **tolerances)


def mean_stress(result):
    return result.extract("stress").mean().components[2]


@pytest.mark.parametrize("tolerance", [0.01, 0.003])
def test_crystal_plasticity_meets_the_tolerance(material, tolerance):
    reference = mean_stress(
        run(crystal(), material, initial_time_increment=4.0e-3 / 200)
    )
    one_step = mean_stress(run(crystal(), material))
    result = mean_stress(
        run(crystal(), material, tolerances={"stress_error_tolerance": tolerance})
    )

    assert abs(one_step / reference - 1) > 3 * tolerance
    assert abs(result / reference - 1) < tolerance


def test_yielding_inside_one_half_of_a_step_is_not_missed(material):
    # With the first half elastic, one step and two halves give the same stress
    model = lambda: two_phases(material, isotropic(200.0), isotropic(400.0))
    end_time = 2.0e-3
    reference = run(
        model(), material, end_time, initial_time_increment=end_time / 200
    ).extract("stress")
    one_step = run(model(), material, end_time).extract("stress")
    halves = run(
        model(), material, end_time, initial_time_increment=end_time / 2
    ).extract("stress")
    result = run(
        model(), material, end_time, tolerances={"stress_error_tolerance": 0.003}
    ).extract("stress")

    def error(stress):
        difference = stress.components - reference.components
        return np.linalg.norm(difference) / np.linalg.norm(reference.components)

    norm = np.linalg.norm(one_step.components)
    assert np.linalg.norm(halves.components - one_step.components) < 1.0e-4 * norm
    assert error(one_step) > 0.009
    assert error(result) < 0.003


def test_elastic_loading_is_taken_in_one_step(material, mocker):
    model = Elastic(STIFFNESS)
    spy = mocker.spy(model, "update_state_variables")

    run(model, material, tolerances={"stress_error_tolerance": 0.001})

    # the two halves of one step
    assert spy.call_count == 2


def test_output_times_are_met(material):
    output_times = np.array([1.0e-3, 2.5e-3, 4.0e-3])
    result = run(
        crystal(),
        material,
        tolerances={"stress_error_tolerance": 0.01, "output_times": output_times},
    )

    strains = result.extract("strain").mean("p").components[:, 2]
    assert_allclose(strains, output_times)


def test_a_load_that_turns_around_is_followed(material):
    amplitude = Order2SymmetricTensor([0, 0, 4.0e-3, 0, 0, 0])
    load = LoadSchedule.from_cyclic_strain(amplitude, 1.0, np.array([1, 1, 0, 1, 1, 1]))
    reference = mean_stress(
        run(crystal(), material, 1.0, load, initial_time_increment=1.0 / 400)
    )
    result = mean_stress(
        run(
            crystal(),
            material,
            1.0,
            load,
            tolerances={"stress_error_tolerance": 0.01},
        )
    )

    assert_allclose(result, reference, rtol=0, atol=0.03 * abs(reference))


def test_a_model_without_state_variables_is_refused(material):
    class Stateless:
        def initialize(self, orientations):
            return STIFFNESS.rotate(orientations)

    with pytest.raises(ValueError, match="state_variables"):
        run(Stateless(), material, tolerances={"stress_error_tolerance": 0.01})


@pytest.mark.parametrize("tolerance", [0.0, -0.01, 1.0e-4])
def test_tolerances_the_solver_cannot_meet_are_refused(material, tolerance):
    with pytest.raises(ValueError, match="at least"):
        run(crystal(), material, tolerances={"stress_error_tolerance": tolerance})


def test_thermal_loading_meets_the_tolerance(material):
    num_points = material.num_points
    history = TemperatureHistory(
        Scalar(np.tile([0.0, 300.0, 100.0], (num_points, 1)), "pt"),
        np.array([0.0, 0.4, 1.0]),
    )
    load = LoadSchedule.from_constant_rates(
        Order2SymmetricTensor.zero(), Order2SymmetricTensor.zero(), np.zeros(6)
    )

    def stress(**arguments):
        model = ElasticViscoplastic(
            stiffness=STIFFNESS,
            slip_systems=SlipSystem.octahedral(),
            reference_slip_rate=1.0,
            rate_exponent=10.0,
            slip_resistance=100.0,
            hardening_function=perfect_plasticity,
            hardening_properties=None,
            thermal_expansion_coefficients=Order2SymmetricTensor(
                [1.0e-5, 1.4e-5, 2.0e-5, 0, 0, 0]
            ),
        )
        result = run(
            model, material, 1.0, load, temperature_history=history, **arguments
        )
        return result.extract("stress").components

    reference = stress(initial_time_increment=1.0 / 400)
    one_step = stress()
    result = stress(tolerances={"stress_error_tolerance": 0.01})

    assert np.linalg.norm(one_step - reference) > 0.02 * np.linalg.norm(reference)
    assert np.linalg.norm(result - reference) < 0.01 * np.linalg.norm(reference)


@pytest.mark.parametrize("name", ["crystal voce", "isotropic", "multiphase"])
def test_a_continued_run_restores_the_history_it_started_with(material, name, mocker):
    # Run to half the strain, keep the history, and continue to the full strain
    half = 2.0e-3
    reference = run(
        MODELS[name](material), material, 2 * half, initial_time_increment=half / 100
    ).extract("stress")

    first = run(
        MODELS[name](material),
        material,
        half,
        tolerances={"stress_error_tolerance": 0.003, "keep_history": True},
    )
    spy = mocker.spy(StepErrorControl, "restore")
    result = run(
        MODELS[name](material),
        first,
        half,
        tolerances={"stress_error_tolerance": 0.003},
    ).extract("stress")

    # Steps were thrown away in the second run, and going back to undeformed
    # material would leave an error of tens of percent
    assert spy.call_count > 0
    difference = np.linalg.norm(result.components - reference.components)
    assert difference < 0.003 * np.linalg.norm(reference.components)

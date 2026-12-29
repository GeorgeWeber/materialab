import numpy as np
import pytest
from materialite.models.small_strain_fft import (
    ElasticViscoplastic,
    LoadSchedule,
    Sensitivity,
    SmallStrainFFT,
    armstrong_frederick,
    linear,
    perfect_plasticity,
    voce,
)
from numpy.testing import assert_allclose

from materialite import (
    Material,
    Order4SymmetricTensor,
    Orientation,
    SlipSystem,
)

PARAMETERS = {
    "C11": 168e3,
    "C12": 121e3,
    "C44": 75e3,
    "reference_slip_rate": 1.0,
    "rate_exponent": 10.0,
    "slip_resistance": 100.0,
}

LATENT_MATRIX = 1.4 - 0.4 * np.eye(12) + 0.2 * np.triu(np.ones((12, 12)), 1)

LAWS = {
    "perfect": (perfect_plasticity, {}, {}),
    "linear": (linear, {"hardening_rate": 500.0}, {}),
    "voce": (voce, {"theta_0": 2000.0, "theta_1": 100.0, "tau_1": 60.0}, {}),
    "armstrong_frederick": (
        armstrong_frederick,
        {"direct_hardening": 2000.0, "dynamic_recovery": 15.0},
        {},
    ),
    "latent": (linear, {"hardening_rate": 500.0}, {"hardening_matrix": LATENT_MATRIX}),
}


def simulate(material, law, values, sensitivity=None):
    function, hardening, fixed = LAWS[law]
    model = ElasticViscoplastic(
        stiffness=Order4SymmetricTensor.from_cubic_constants(
            values["C11"], values["C12"], values["C44"]
        ),
        slip_systems=SlipSystem.octahedral(),
        reference_slip_rate=values["reference_slip_rate"],
        rate_exponent=values["rate_exponent"],
        slip_resistance=values["slip_resistance"],
        hardening_function=function,
        hardening_properties={**{k: values[k] for k in hardening}, **fixed} or None,
    )
    model.tolerance = 1.0e-12
    solver = SmallStrainFFT(
        load_schedule=LoadSchedule.from_constant_uniaxial_strain_rate(direction="z"),
        end_time=6.0e-3,
        initial_time_increment=1.0e-3,
        constitutive_model=model,
    )
    result = solver(
        material,
        sensitivity=sensitivity,
        global_tolerance=1.0e-10,
        strain_correction_tolerance=1.0e-10,
        linear_solver_tolerance=1.0e-11,
    )
    return result.extract("stress").components.mean(axis=0)


def central_difference(material, law, values, name):
    step = 1.0e-4 * values[name]
    upper = simulate(material, law, {**values, name: values[name] + step})
    lower = simulate(material, law, {**values, name: values[name] - step})
    return (upper - lower) / (2 * step)


@pytest.fixture
def single_point():
    rng = np.random.default_rng(3)
    return Material(dimensions=[1, 1, 1]).create_uniform_field(
        "orientation", Orientation.random(1, rng)
    )


@pytest.fixture
def polycrystal():
    rng = np.random.default_rng(0)
    return (
        Material(dimensions=[4, 4, 4])
        .create_voronoi(num_regions=6, rng=rng)
        .assign_random_orientations(rng=rng)
    )


@pytest.mark.parametrize("law", list(LAWS))
def test_gradients_match_finite_differences_at_a_point(single_point, law):
    values = {**PARAMETERS, **LAWS[law][1]}
    sensitivity = Sensitivity(list(values), linear_solver_tolerance=1.0e-12)

    stress = simulate(single_point, law, values, sensitivity)

    assert_allclose(sensitivity.stress[-1], stress)
    for k, name in enumerate(sensitivity.names):
        expected = central_difference(single_point, law, values, name)
        assert_allclose(
            sensitivity.d_stress[-1, k],
            expected,
            rtol=0,
            atol=1.0e-4 * np.abs(expected).max(),
            err_msg=name,
        )


def test_gradients_match_finite_differences_in_a_polycrystal(polycrystal):
    values = {**PARAMETERS, **LAWS["voce"][1]}
    names = ["C44", "slip_resistance", "theta_0"]
    sensitivity = Sensitivity(names, linear_solver_tolerance=1.0e-12)

    simulate(polycrystal, "voce", values, sensitivity)

    for k, name in enumerate(names):
        expected = central_difference(polycrystal, "voce", values, name)
        assert_allclose(
            sensitivity.d_stress[-1, k],
            expected,
            rtol=0,
            atol=1.0e-4 * np.abs(expected).max(),
            err_msg=name,
        )


def test_custom_direction_changes_several_inputs_together(single_point):
    values = {**PARAMETERS}
    sensitivity = Sensitivity(
        {"both": {"slip_resistance": 1.0, "reference_slip_rate": 0.5}}
        | {name: {name: 1.0} for name in ["slip_resistance", "reference_slip_rate"]}
    )

    simulate(single_point, "perfect", values, sensitivity)

    both, resistance, rate = sensitivity.d_stress[-1]
    assert_allclose(both, resistance + 0.5 * rate, atol=1.0e-6 * np.abs(both).max())


def test_unknown_parameter_is_rejected(single_point):
    with pytest.raises(ValueError, match="unknown material parameter"):
        simulate(single_point, "perfect", PARAMETERS, Sensitivity(["yield_stress"]))


def test_parameter_with_almost_no_effect_yet(polycrystal):
    """A nearly elastic step barely depends on hardening."""
    values = {**PARAMETERS, **LAWS["voce"][1], "slip_resistance": 1000.0}
    sensitivity = Sensitivity(["theta_0"], linear_solver_tolerance=1.0e-12)

    simulate(polycrystal, "voce", values, sensitivity)

    assert np.all(np.isfinite(sensitivity.d_stress))

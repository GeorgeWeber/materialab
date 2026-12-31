import numpy as np
import pytest
from numpy.testing import assert_allclose

from materialite import (
    Material,
    Order2SymmetricTensor,
    Order4SymmetricTensor,
    Orientation,
    Vector,
    fit,
)
from materialite.models.small_strain_fft import FlowModel, LoadSchedule, SmallStrainFFT

STRAINS = np.linspace(0.002, 0.01, 5)
TRUE = {"resistance": 200.0, "hardening": 3000.0, "exponent": 8.0}


@pytest.fixture
def material():
    return Material(dimensions=[2, 2, 2]).create_uniform_field(
        "orientation", Orientation.identity()
    )


def tensile_test(material, strain_rate, resistance, hardening, exponent):
    def flow_rule(stress, state):
        mises = np.sqrt(1.5) * stress.dev.norm
        rate = 1.0e-3 * (mises / state["resistance"]) ** exponent
        return 1.5 * rate / mises * stress.dev, {"resistance": hardening * rate}

    stiffness = Order4SymmetricTensor.from_isotropic_constants(200.0e3, 77.0e3)
    model = SmallStrainFFT(
        load_schedule=LoadSchedule.from_constant_uniaxial_strain_rate(strain_rate),
        end_time=STRAINS[-1] / strain_rate,
        initial_time_increment=STRAINS[0] / strain_rate,
        constitutive_model=FlowModel(
            stiffness, flow_rule, state={"resistance": resistance}
        ),
    )
    material = material.run(model, output_times=STRAINS / strain_rate)
    pull_direction = Order2SymmetricTensor.from_tensor_product(
        Vector([0, 0, 1]), Vector([0, 0, 1])
    )
    return material.extract("stress").mean("p") * pull_direction


def simulate(material, **numbers):
    return {
        "slow": tensile_test(material, 1.0e-4, **numbers),
        "fast": tensile_test(material, 1.0e-2, **numbers),
    }


def test_flow_rule_is_fitted_to_two_tensile_tests(material):
    rng = np.random.default_rng(0)
    measured = {
        test: stress.components + rng.normal(0, 1.0, len(STRAINS))
        for test, stress in simulate(material, **TRUE).items()
    }
    found = fit(
        simulate,
        measured,
        guess={"resistance": 300.0, "hardening": 1500.0, "exponent": 12.0},
        materials=[material],
        error=1.0,
    )
    for name, true in TRUE.items():
        low, high = found.ranges[name]
        assert low < true < high
        assert_allclose(found.values[name], true, rtol=0.2)
        assert found.determined[name]
    assert found.runs < 40

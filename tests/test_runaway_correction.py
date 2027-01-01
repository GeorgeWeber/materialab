import logging

import numpy as np
import pytest
from materialite.models.small_strain_fft import (
    IsotropicElasticPlastic,
    LoadSchedule,
    Multiphase,
    SmallStrainFFT,
    perfect_plasticity,
)
from numpy.testing import assert_allclose

from materialite import Material, Order2SymmetricTensor, Orientation


def block(phases):
    material = Material(dimensions=[2, 2, 2])
    material = material.create_uniform_field("orientation", Orientation.identity())
    return material.create_fields({"phase": np.array(phases)})


def perfectly_plastic(material, yield_stresses):
    models = [
        IsotropicElasticPlastic(200e3, 77e3, y, perfect_plasticity, None)
        for y in yield_stresses
    ]
    return Multiphase.from_material(material, "phase", [1, 2], models)


def run(material, yield_stresses, load, end_time, **arguments):
    solver = SmallStrainFFT(
        load_schedule=load,
        end_time=end_time,
        constitutive_model=perfectly_plastic(material, yield_stresses),
        **arguments,
    )
    return solver(material)


def stresses_and_strains(result):
    return result.extract("stress").components, result.extract("strain").components


def test_a_runaway_step_is_halved_at_once(caplog):
    # One correction of the first attempt is thousands of times the load
    material = block([2, 1, 1, 1, 1, 1, 1, 1])
    shear = LoadSchedule.from_constant_rates(
        Order2SymmetricTensor(np.array([0, 0, 0, 0, 0, 1.0])),
        Order2SymmetricTensor.zero(),
        np.zeros(6),
    )

    with caplog.at_level(logging.DEBUG, logger="SmallStrainFFT"):
        result = run(material, [300.0, 1000.0], shear, 0.02)
    messages = [r.getMessage() for r in caplog.records]
    iterations = sum(m.startswith("global iteration") for m in messages)
    halves = run(material, [300.0, 1000.0], shear, 0.02, initial_time_increment=0.01)

    assert "Runaway correction in macroloading loop" in messages
    assert iterations < 30
    for ours, expected in zip(
        stresses_and_strains(result), stresses_and_strains(halves)
    ):
        assert_allclose(ours, expected, rtol=1.0e-12)


def test_a_blown_up_iteration_is_not_accepted():
    # The blown-up iteration "converged" with zero stress and a strain of 1e17
    material = block([1, 1, 1, 2, 1, 1, 1, 2])
    shear = LoadSchedule.from_constant_rates(
        Order2SymmetricTensor(np.array([0, 0, 0, 0, 0, 1.0])),
        Order2SymmetricTensor.zero(),
        np.zeros(6),
    )

    stress, strain = stresses_and_strains(run(material, [100.0, 500.0], shear, 0.02))
    fine_stress, _ = stresses_and_strains(
        run(material, [100.0, 500.0], shear, 0.02, initial_time_increment=0.0002)
    )

    assert np.abs(strain).max() < 0.1
    assert_allclose(stress, fine_stress, rtol=0, atol=0.1 * np.abs(fine_stress).max())


@pytest.mark.parametrize("target", [330.0, 1000.0])
def test_a_stress_above_the_limit_load_is_refused(target):
    pull = LoadSchedule.from_constant_rates(
        Order2SymmetricTensor.zero(),
        Order2SymmetricTensor(np.array([0, 0, target, 0, 0, 0])),
        np.ones(6),
    )

    solver = SmallStrainFFT(
        load_schedule=pull,
        end_time=1.0,
        constitutive_model=IsotropicElasticPlastic(
            200e3, 77e3, 300.0, perfect_plasticity, None
        ),
    )

    with pytest.raises(ValueError, match="no converged solution"):
        solver(block([1] * 8))

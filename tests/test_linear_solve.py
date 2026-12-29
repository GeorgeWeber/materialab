import logging

import numpy as np
import pytest
from materialite.models.small_strain_fft import Elastic, LoadSchedule, SmallStrainFFT
from materialite.models.small_strain_fft.temperature_history import TemperatureHistory
from numpy.testing import assert_allclose

from materialite import (
    Material,
    Order2SymmetricTensor,
    Order4SymmetricTensor,
    Orientation,
    Scalar,
)

STIFFNESS = Order4SymmetricTensor.from_cubic_constants(168e3, 121e3, 75e3)


@pytest.fixture
def polycrystal():
    rng = np.random.default_rng(0)
    return (
        Material(dimensions=[8, 8, 8])
        .create_voronoi(num_regions=10, rng=rng)
        .assign_random_orientations(rng=rng)
    )


def linear_solver_iterations(caplog):
    prefix = "linear solver iterations: "
    messages = [record.getMessage() for record in caplog.records]
    return [int(m.removeprefix(prefix)) for m in messages if m.startswith(prefix)]


def test_equal_elastic_steps_do_not_iterate_on_rounding_error(polycrystal, caplog):
    # After a few equal steps the previous correction is already the exact one, so
    # the right-hand side of the linear system is only rounding error
    def stress(initial_time_increment, **tolerances):
        model = SmallStrainFFT(
            load_schedule=LoadSchedule.from_constant_uniaxial_strain_rate(),
            end_time=2.0e-3,
            initial_time_increment=initial_time_increment,
            constitutive_model=Elastic(STIFFNESS),
        )
        return model(polycrystal, **tolerances).extract("stress").components

    tightly_solved = stress(2.0e-3, linear_solver_tolerance=1.0e-12)
    caplog.set_level(logging.DEBUG, logger="SmallStrainFFT")
    ten_steps = stress(2.0e-4)

    iterations = linear_solver_iterations(caplog)
    assert len(iterations) >= 10
    assert max(iterations) < 30
    atol = 1.0e-9 * np.abs(tightly_solved).max()
    assert_allclose(ten_steps, tightly_solved, rtol=0, atol=atol)


def test_free_thermal_expansion_does_not_iterate_on_rounding_error(polycrystal, caplog):
    # The stress is small because large thermal and total strains cancel, so the
    # rounding error is larger than the stress alone would suggest
    num_points = polycrystal.num_points
    temperatures = Scalar(np.tile([0.0, 200.0], (num_points, 1)), "pt")
    model = SmallStrainFFT(
        load_schedule=LoadSchedule.from_constant_rates(
            Order2SymmetricTensor.zero(), Order2SymmetricTensor.zero(), np.ones(6)
        ),
        end_time=1.0,
        initial_time_increment=0.1,
        constitutive_model=Elastic(
            STIFFNESS,
            thermal_expansion_coefficients=Order2SymmetricTensor(
                [1.0e-5, 1.4e-5, 2.0e-5, 0, 0, 0]
            ),
        ),
        temperature_history=TemperatureHistory(temperatures, np.array([0.0, 1.0])),
    )
    caplog.set_level(logging.DEBUG, logger="SmallStrainFFT")
    model(polycrystal)

    iterations = linear_solver_iterations(caplog)
    assert len(iterations) >= 10
    assert max(iterations) < 30
    model(polycrystal, global_tolerance=1.0e-10)


@pytest.mark.parametrize("seed", range(12))
def test_hydrostatic_stress_meets_a_tight_tolerance(seed):
    # Cubic crystals strain equally in all directions under a hydrostatic stress, so
    # the first guess is exact. With no von Mises stress the error is measured against
    # a tiny stress that rounding cannot get below
    orientations = Orientation.random(6, rng=np.random.default_rng(seed))
    material = Material(dimensions=[6, 1, 1]).create_fields(
        {"orientation": orientations}
    )
    pressure = Order2SymmetricTensor([1.0, 1.0, 1.0, 0, 0, 0])
    model = SmallStrainFFT(
        load_schedule=LoadSchedule.from_constant_rates(
            Order2SymmetricTensor.zero(), pressure, np.ones(6)
        ),
        constitutive_model=Elastic(
            Order4SymmetricTensor.from_cubic_constants(243.3, 156.7, 117.8)
        ),
    )
    for global_tolerance in (1.0e-8, 1.0e-10):
        stress = model(material, global_tolerance=global_tolerance).extract("stress")
        assert_allclose(
            stress.components,
            np.tile(pressure.components, (6, 1)),
            rtol=0,
            atol=1.0e-12,
        )

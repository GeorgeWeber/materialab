import numpy as np
import pytest
from materialite.models.small_strain_fft import Elastic, LoadSchedule, SmallStrainFFT
from materialite.models.small_strain_fft.temperature_history import TemperatureHistory
from materialite.tensor import (
    Order2SymmetricTensor,
    Order4SymmetricTensor,
    Orientation,
    Scalar,
)
from numpy.testing import assert_allclose

from materialite import Material


@pytest.mark.parametrize(
    "time, time_increment, expected",
    [
        (1.0, 0.5, [50.0, 25.0]),  # inside one interval
        (1.5, 1.0, [100.0, 0.0]),  # across an interior time
        (0.5, 1.0, [50.0, 25.0]),  # starts before the history
        (2.5, 1.0, [50.0, -25.0]),  # ends after the history
        (0.0, 5.0, [200.0, 0.0]),  # covers the whole history
        (0.0, 1.0, [0.0, 0.0]),  # entirely before
        (3.0, 1.0, [0.0, 0.0]),  # entirely after
    ],
)
def test_temperature_increment(time, time_increment, expected):
    temperatures = Scalar(np.array([[100.0, 200.0, 300.0], [0.0, 50.0, 0.0]]))
    history = TemperatureHistory(temperatures, np.array([1.0, 2.0, 3.0]))

    increment = history.temperature_increment(time, time_increment)

    assert_allclose(increment.components, expected)


def test_simulation_can_run_past_end_of_temperature_history():
    alpha = 1.0e-5
    delta_temperature = 100.0
    material = Material([2, 2, 2]).create_uniform_field(
        "orientation", Orientation.identity()
    )
    temperatures = np.tile([0.0, delta_temperature], (material.num_points, 1))
    model = SmallStrainFFT(
        load_schedule=LoadSchedule.from_constant_rates(
            Order2SymmetricTensor.zero(), Order2SymmetricTensor.zero(), np.ones(6)
        ),
        end_time=2.0,
        initial_time_increment=0.4,
        constitutive_model=Elastic(
            Order4SymmetricTensor.from_isotropic_constants(
                modulus=100000.0, shear_modulus=40000.0
            ),
            Order2SymmetricTensor([alpha, alpha, alpha, 0, 0, 0]),
        ),
        temperature_history=TemperatureHistory(Scalar(temperatures), [0.0, 1.0]),
    )

    result = model(material)

    expected = alpha * delta_temperature * np.array([1, 1, 1, 0, 0, 0])
    assert_allclose(
        result.extract("thermal_strain").components,
        np.tile(expected, (material.num_points, 1)),
    )
    assert_allclose(result.extract("stress").components, 0, atol=1.0e-8)


def test_one_temperature_for_each_time_is_that_of_all_points():
    history = TemperatureHistory([100.0, 300.0], [0.0, 2.0])
    assert_allclose(history.temperature(1.0).components, 200.0)
    assert_allclose(history.temperature_increment(0.5, 1.0).components, 100.0)
    with pytest.raises(ValueError, match="one temperature for each time"):
        TemperatureHistory([100.0, 300.0], [0.0, 1.0, 2.0])

# Copyright 2026 Brodan Richter
#
# Licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

import warnings

import numpy as np
import pytest
from materialite.models import convolution_steps
from materialite.models.convolution_steps import (
    find_phases,
    heat_points,
    heat_points_with_enthalpy,
    melt_points,
    threads_for,
)
from materialite.models.discrete_gaussian import (
    discrete_gaussian_weights,
    smooth_window,
)
from numba import get_num_threads, set_num_threads
from scipy.ndimage import correlate1d

SHAPE = (23, 40, 50)
CAPACITY = 4.0e6
PHASES = np.arange(6)
# With a melting range of 50 K, and with one point for the melting and the boiling
CURVES = {
    "apart": [0.0, 1450.0, 1500.0, 2990.0, 3000.0, 1.0e9],
    "one place": [0.0, 1450.0, 1500.0, 1500.0, 1600.0, 1.0e9],
    "turns back": [0.0, 1450.0, 1500.0, 1480.0, 1510.0, 1.0e9],
    "turns back in enthalpy": [0.0, 1450.0, 1500.0, 2990.0, 3000.0, 1.0e9],
    "not a number": [0.0, 1450.0, np.nan, 2990.0, 3000.0, 1.0e9],
}
LATENT = np.array([0.0, 0.0, 1.5e9, 1.5e9, 4.0e10, 4.0e10])


@pytest.fixture(params=[1, 3])
def threads(request, monkeypatch):
    """Runs on one thread and on up to three, with any number of points."""
    most = get_num_threads()
    monkeypatch.setattr(convolution_steps, "_POINTS_PER_THREAD", 1)
    set_num_threads(min(request.param, most))
    yield
    set_num_threads(most)


@pytest.fixture
def curve(request):
    temperatures = np.array(CURVES[request.param])
    latent = -LATENT if request.param == "turns back in enthalpy" else LATENT
    return temperatures, temperatures * CAPACITY + latent


def random_points(low, high, seed, marks=()):
    """Points of a window in a larger array, with some at marked values."""
    rng = np.random.default_rng(seed)
    values = rng.uniform(low, high, SHAPE)
    marks = np.array([m for mark in marks for m in (mark, np.nextafter(mark, 0))])
    if len(marks):
        places = rng.choice(values.size, 20 * len(marks), replace=False)
        values.ravel()[places] = np.repeat(marks, 20)
    return values[:, :, 5:45]


def test_the_number_of_threads_is_as_before_after_an_error():
    before = get_num_threads()
    with pytest.raises(RuntimeError):
        with threads_for(1):
            assert get_num_threads() == 1
            raise RuntimeError
    assert get_num_threads() == before


@pytest.mark.parametrize("variance", [0.3, 6.0])
def test_heat_spreads_as_with_scipy(threads, variance):
    # Wider than one piece of a row, and with pieces that are not full
    values = random_points(300, 3000, 0)
    weights = discrete_gaussian_weights(variance)
    expected = values
    for axis, mode in enumerate(["constant", "constant", "reflect"]):
        expected = correlate1d(expected, weights, axis=axis, mode=mode, cval=300.0)
    np.testing.assert_array_equal(smooth_window(values, weights, 300.0), expected)


@pytest.mark.parametrize("is_on", [True, False])
def test_points_heat_and_melt_as_with_numpy(threads, is_on):
    temperature = random_points(300, 3000, 1)
    conducted = random_points(300, 3000, 2, marks=[1500.0])
    heating = random_points(0, 400, 3) * (conducted < 1499) if is_on else 0.0
    phase = np.full(temperature.shape, 7)

    heat_points(temperature, conducted, heating)
    melt_points(temperature, 1500, phase)

    np.testing.assert_array_equal(temperature, conducted + heating)
    np.testing.assert_array_equal(phase, np.where(temperature < 1500, 0, 1))
    assert np.any(temperature == 1500)


@pytest.mark.parametrize("is_on", [True, False])
@pytest.mark.parametrize("curve", CURVES, indirect=True)
def test_points_with_latent_heat_heat_as_with_numpy(threads, curve, is_on):
    temperatures, enthalpies = curve
    temperature = random_points(300, 2000, 4)
    conducted = random_points(300, 2000, 5)
    enthalpy = random_points(0, 6e10, 6)
    heating = random_points(0, 400, 7) if is_on else 0.0
    expected = enthalpy + (conducted - temperature + heating) * CAPACITY

    heat_points_with_enthalpy(
        temperature, enthalpy, conducted, heating, CAPACITY, enthalpies, temperatures
    )

    np.testing.assert_array_equal(enthalpy, expected)
    np.testing.assert_array_equal(
        temperature, np.interp(expected, enthalpies, temperatures)
    )


def test_a_latent_heat_that_is_not_a_number_gives_a_warning():
    temperature, enthalpy = np.full((4, 3, 2), 1600.0), np.full((4, 3, 2), 1.0e10)
    temperatures = np.array(CURVES["apart"])
    enthalpies = temperatures * CAPACITY + LATENT * np.nan
    with pytest.warns(RuntimeWarning, match="Some points have a temp"):
        heat_points_with_enthalpy(
            temperature, enthalpy, temperature, 0.0, CAPACITY, enthalpies, temperatures
        )


@pytest.mark.parametrize("is_latent", [True, False])
@pytest.mark.parametrize("broken", [np.nan, np.inf])
def test_a_temperature_that_is_not_finite_gives_a_warning(threads, broken, is_latent):
    temperature, conducted = np.full((2, 4, 3, 2), 300.0)
    enthalpy = temperature * CAPACITY
    temperatures = np.array(CURVES["apart"])
    curve = temperatures * CAPACITY + LATENT, temperatures

    def heat():
        if is_latent:
            heat_points_with_enthalpy(
                temperature, enthalpy, conducted, 0.0, CAPACITY, *curve
            )
        else:
            heat_points(temperature, conducted, 0.0)

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        heat()
    conducted[1, 2, 0] = conducted[3, 0, 1] = broken
    with pytest.warns(RuntimeWarning, match="Some points have a temp"):
        heat()


@pytest.mark.parametrize("curve", CURVES, indirect=True)
def test_temperature_and_phase_at_the_points_of_the_curve(threads, curve):
    temperatures, enthalpies = curve
    enthalpy = random_points(0, 6e10, 8, marks=np.nan_to_num(enthalpies[1:]))
    still = np.zeros(enthalpy.shape)
    temperature = np.zeros(enthalpy.shape)
    heat_points_with_enthalpy(
        temperature, enthalpy, still, 0.0, CAPACITY, enthalpies, temperatures
    )
    np.testing.assert_array_equal(
        temperature, np.interp(enthalpy, enthalpies, temperatures)
    )

    temperature = random_points(300, 4000, 9, marks=np.nan_to_num(temperatures[1:]))
    temperature[0, 0, :3] = np.inf, -5.0, 2.0e9
    phase = np.full(temperature.shape, 9.0)
    find_phases(temperature, temperatures, PHASES, phase)
    np.testing.assert_array_equal(
        phase, np.floor(np.interp(temperature, temperatures, PHASES))
    )

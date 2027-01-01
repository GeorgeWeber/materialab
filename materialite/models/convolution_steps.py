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

"""The loops over all points in a time step of the convolution model on a CPU.

They run on several threads, and each point is worked out on its own, so the results do
not depend on how many there are.
"""

from contextlib import contextmanager

import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads

# With fewer points than this, another thread takes longer to start than it saves
_POINTS_PER_THREAD = 20000


@contextmanager
def threads_for(num_points):
    """As many threads as pay for a number of points, and at most those Numba may use."""
    most = get_num_threads()
    set_num_threads(min(most, 1 + num_points // _POINTS_PER_THREAD))
    try:
        yield
    finally:
        set_num_threads(most)


def heat_points(temperature, conducted, heating):
    """The temperature after a time step: that after conduction, and the beam's rise.

    temperature is written to. heating is an array of the same shape, or 0.
    """
    heating = np.broadcast_to(np.asarray(heating, dtype=float), temperature.shape)
    with threads_for(temperature.size):
        _heat_points(temperature, conducted, heating)


def melt_points(temperature, melt_temperature, phase):
    """Write the phase of each point: 0 below the melt temperature, or else 1."""
    with threads_for(temperature.size):
        _melt_points(temperature, float(melt_temperature), phase)


def heat_points_with_enthalpy(
    temperature, enthalpy, conducted, heating, heat_capacity, enthalpies, temperatures
):
    """As ``heat_points``, where the heat goes into the enthalpy.

    enthalpies and temperatures are the points of the curve between the two.
    """
    if np.any(np.diff(temperatures) < 0):
        # Such a curve turns back, where vapor begins to form below the melt temperature.
        # What NumPy gives then depends on the points before, so leave it to NumPy
        enthalpy += (conducted - temperature + heating) * heat_capacity
        temperature[...] = np.interp(enthalpy, enthalpies, temperatures)
        return
    heating = np.broadcast_to(np.asarray(heating, dtype=float), temperature.shape)
    with threads_for(temperature.size):
        _heat_points_with_enthalpy(
            temperature, enthalpy, conducted, heating, float(heat_capacity),
            enthalpies, temperatures, _get_slopes(enthalpies, temperatures),
        )  # fmt: skip


def find_phases(temperature, temperatures, phases, phase):
    """Write the phase of each point: that at the last of the temperatures it has passed."""
    phases = np.asarray(phases, dtype=float)
    if np.any(np.diff(temperatures) < 0):
        phase[...] = np.floor(_interpolate_in_turn(temperature, temperatures, phases))
        return
    with threads_for(temperature.size):
        _find_phases(
            temperature, temperatures, phases, _get_slopes(temperatures, phases), phase
        )


def _get_slopes(places, values):
    """The slope of a curve after each of its points but the last."""
    # Two points may be at one place, and then no x is between them
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.diff(values) / np.diff(places)


@njit(cache=True, parallel=True)
def _heat_points(temperature, conducted, heating):
    num_x, num_y, num_z = temperature.shape
    for i in prange(num_x):
        for j in range(num_y):
            for k in range(num_z):
                temperature[i, j, k] = conducted[i, j, k] + heating[i, j, k]


@njit(cache=True, parallel=True)
def _melt_points(temperature, melt_temperature, phase):
    num_x, num_y, num_z = temperature.shape
    for i in prange(num_x):
        for j in range(num_y):
            for k in range(num_z):
                phase[i, j, k] = 0 if temperature[i, j, k] < melt_temperature else 1


@njit(cache=True, parallel=True)
def _heat_points_with_enthalpy(
    temperature, enthalpy, conducted, heating, heat_capacity, enthalpies, temperatures,
    slopes,
):  # fmt: skip
    num_x, num_y, num_z = temperature.shape
    for i in prange(num_x):
        for j in range(num_y):
            for k in range(num_z):
                rise = conducted[i, j, k] - temperature[i, j, k]
                rise += heating[i, j, k]
                enthalpy[i, j, k] += rise * heat_capacity
                temperature[i, j, k] = _interpolate(
                    enthalpy[i, j, k], enthalpies, temperatures, slopes
                )


@njit(cache=True, parallel=True)
def _find_phases(temperature, temperatures, phases, slopes, phase):
    num_x, num_y, num_z = temperature.shape
    for i in prange(num_x):
        for j in range(num_y):
            for k in range(num_z):
                phase[i, j, k] = np.floor(
                    _interpolate(temperature[i, j, k], temperatures, phases, slopes)
                )


@njit(cache=True)
def _interpolate_in_turn(x, places, values):
    return np.interp(x, places, values)


@njit(cache=True)
def _interpolate(x, places, values, slopes):
    """As ``np.interp`` for one x, with the same rounding. For a few places only."""
    if np.isnan(x):
        return x
    if x < places[0]:
        return values[0]
    last = len(places) - 1
    if x >= places[last]:
        return values[last]
    n = 0
    while x >= places[n + 1]:
        n += 1
    return slopes[n] * (x - places[n]) + values[n]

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

"""Temperature sources of Hot Swap, beside those of ``solidification_conditions``."""

import copy

import numpy as np
from materialite.models.metal_and_beam import warn_of_heat_per_mass


class DirectionalTemperature:
    """
    Directional solidification: a fixed thermal gradient that moves up at a fixed speed.

    The temperature is T = liquidus + gradient * (z - start - speed * t). The metal
    above the isotherm of the liquidus is liquid, and freezes from below as the
    isotherm passes. With no laser and no heat flow, this is the case to compare growth
    rules with theory.

    Parameters
    ----------
    gradient : float
        In K/m.
    speed : float
        Speed of the isotherms in m/s.
    liquidus_temperature : float
        In K.
    start : float, optional
        Height z in m of the liquidus isotherm at time 0. The default is three points
        above the bottom, which leaves three layers of solid to grow from.
    end_time : float, optional
        In s. By default, the time at which the isotherm is one and a half heights of
        the Material above its start.
    steps_per_point : float, default 2
        Number of temperatures given while the isotherm moves by one point.
    """

    # A straight line has no lower end, and the cold metal behind the front is not of
    # interest
    _LOWEST = 1.0

    def __init__(
        self,
        gradient,
        speed,
        liquidus_temperature,
        start=None,
        end_time=None,
        steps_per_point=2,
    ):
        if not (gradient > 0 and speed > 0):
            raise ValueError("The gradient and the speed must be above zero.")
        self.gradient = gradient
        self.speed = speed
        self.liquidus_temperature = liquidus_temperature
        self.start = start
        self.end_time = end_time
        self.steps_per_point = steps_per_point

    def get_temperatures(self, material):
        """Give each time and the temperature of every point at that time, in turn."""
        z = np.asarray(material.extract("z"), dtype=float)
        spacing = float(material.spacing[2])
        start = z.min() + 2.5 * spacing if self.start is None else self.start
        end = self.end_time
        if end is None:
            end = 1.5 * (np.ptp(z) + spacing) / self.speed
        number = int(np.ceil(end * self.speed / spacing * self.steps_per_point))
        for time in np.linspace(0.0, end, max(number, 1) + 1):
            above = z - start - self.speed * time
            rise = self.gradient * above
            yield time, np.maximum(self.liquidus_temperature + rise, self._LOWEST)


class UniformTemperature:
    """
    The same temperature at every point, that changes over time, as in a furnace.

    Parameters
    ----------
    times : array_like
        In s, not decreasing. A time given twice is a jump to the second temperature.
    temperatures : array_like
        Temperature in K at each time. It changes linearly from one to the next.
    largest_change : float, default 2.0
        Largest change in K between two temperatures that are given to the simulation.
        ``PottsCoarsening`` takes the temperature at the end of each step for all of it,
        so in heating and cooling it is off by up to this much. Near 1400 K, 2 K change
        the rate at which the grains of In718 grow by about 4 %.

    Notes
    -----
    ``PottsCoarsening`` does as much work per second of the treatment as at the liquidus,
    also when the metal is colder and little happens. So a hold of an hour takes 60 times
    as long to simulate as one of a minute, at any temperature.

    Examples
    --------
    Heat to 1400 K in 10 s, hold for a minute and quench. The coarsening constants are
    those of In718.

    >>> from materialite import Material
    >>> from materialite.hot_swap import HotSwap, PottsCoarsening, UniformTemperature
    >>> material = Material(dimensions=[20, 20, 20], spacing=[5e-6, 5e-6, 5e-6])
    >>> material = material.create_voronoi(num_regions=400, label="grain")
    >>> simulate = HotSwap(
    ...     UniformTemperature([0, 10, 70, 70], [300, 1400, 1400, 300]),
    ...     liquidus_temperature=1609.0,
    ...     coarsening=PottsCoarsening(Q=285000.0, K_0=0.2994, K_MC=0.27695),
    ... )
    >>> new = material.run(simulate)
    >>> len(set(new.extract("grain"))) < len(set(material.extract("grain")))
    True
    """

    def __init__(self, times, temperatures, largest_change=2.0):
        times = np.array(times, dtype=float)
        temperatures = np.array(temperatures, dtype=float)
        if times.ndim != 1 or times.shape != temperatures.shape or len(times) < 2:
            raise ValueError("Give two or more times, and one temperature for each.")
        if not np.all(np.isfinite(times)) or np.any(np.diff(times) < 0):
            raise ValueError("The times must be numbers that do not decrease.")
        if not np.all((temperatures > 0) & (temperatures < np.inf)):
            raise ValueError("The temperatures are in K, so they must be above zero.")
        if not largest_change > 0:
            raise ValueError("The largest_change must be above zero.")
        self.times = times
        self.temperatures = temperatures
        self.largest_change = largest_change

    def get_temperatures(self, material):
        """Give each time and the temperature of every point at that time, in turn."""
        times, temperatures = self.times, self.temperatures
        yield times[0], np.full(material.num_points, temperatures[0])
        for i in range(1, len(times)):
            number = 1
            if times[i] > times[i - 1]:
                change = abs(temperatures[i] - temperatures[i - 1])
                number = max(int(np.ceil(change / self.largest_change - 1e-9)), 1)
            steps = zip(
                np.linspace(times[i - 1], times[i], number + 1)[1:],
                np.linspace(temperatures[i - 1], temperatures[i], number + 1)[1:],
            )
            for time, temperature in steps:
                yield time, np.full(material.num_points, temperature)


class ConvolutionTemperature:
    """
    The temperature of a convolution model, on a CPU or a GPU.

    Parameters
    ----------
    model : ConvolutionModel or ConvolutionGPUModel
        The model with its thermal properties, and with latent heat if it has
        ``enthalpy_props``. Which of the two it is decides where the heat is computed.
        Its settings for fields, history and number of steps are not used.
    laser : LaserBeam
        The laser of the same module, with its path. The run ends with the path, so
        the path needs a wait with the laser off in which the metal can freeze.

    Notes
    -----
    Points above the layer that is being built are not there yet (NaN).
    """

    def __init__(self, model, laser):
        self.model = model
        self.laser = laser
        warn_of_heat_per_mass(
            getattr(model, "volumetric_specific_heat", None),
            getattr(model, "heat_of_fusion", None),
        )

    @property
    def liquidus_temperature(self):
        return self.model.melt_temperature

    def get_temperatures(self, material):
        """Give each time and the temperature of every point at that time, in turn."""
        model = copy.copy(self.model)
        laser = self.laser._with_time_steps(material)
        model.auto_assign_fields = True
        model.save_history = False
        model.time_steps = len(laser.x_pos) - 2
        model._initiate_temperature_simulation(material, laser, "temperature")
        model._initiate_enthalpy_method()
        model._update_z_domain(laser)
        take_step = (
            model._take_enthalpy_time_step
            if model.enthalpy_method
            else model._take_temperature_time_step
        )
        for _ in range(model.num_steps):
            layer = laser.get_current_beam_conditions()["layer_number"]
            if layer != model.current_layer:
                model._update_z_domain(laser)
                model.current_layer = layer
            take_step(laser)
            temperature = model._temperature.original_set.copy()
            temperature[:, :, max(model.z_upper, 0) :] = np.nan
            yield float(laser.get_time()), temperature.reshape(-1)
            model._update_time(laser)

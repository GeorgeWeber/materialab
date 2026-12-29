# Copyright 2025 United States Government as represented by the Administrator of the
# National Aeronautics and Space Administration.  All Rights Reserved.
#
# The Materialite platform is licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

"""
The thermal conditions under which each point of a Material solidified.

A temperature source gives the temperature of every point at a sequence of times.
``SolidificationConditions`` watches it and writes down, for each point and each time
the point freezes, when it cooled through the liquidus and how fast, and the thermal
gradient there. These are the inputs of a solidification model, and by themselves they
say which growth form and length scale to expect.
"""

import numpy as np
from materialite.models.model import Model
from materialite.tensor import Scalar, Vector


class RosenthalTemperature:
    """
    Temperature around a moving point source on the surface of a thick plate.

    The Rosenthal solution for a source at steady speed [1]_. Between scans, and above
    the height of the laser, the material is at the initial temperature.

    Parameters
    ----------
    laser_path : LaserPath
        Position and power of the laser over time.
    time_step : float
        Time between two temperatures, in s.
    conductivity : float
        Thermal conductivity in W/(m K).
    diffusivity : float
        Thermal diffusivity in m^2/s.
    absorptivity : float
        Fraction of the laser power that heats the material.
    initial_temperature : float
        Temperature far from the laser, in K.

    References
    ----------
    .. [1] D. Rosenthal, "The theory of moving sources of heat and its application to
       metal treatments", Transactions of the ASME 68, 849-866, 1946.
    """

    def __init__(
        self,
        laser_path,
        time_step,
        conductivity=10.0,
        diffusivity=5.0e-6,
        absorptivity=0.5,
        initial_temperature=300.0,
    ):
        self.laser_path = laser_path
        self.time_step = time_step
        self.conductivity = conductivity
        self.diffusivity = diffusivity
        self.absorptivity = absorptivity
        self.initial_temperature = initial_temperature

    def get_times(self, material):
        num_steps = int(np.ceil(self.laser_path.total_time / self.time_step)) + 1
        return np.arange(num_steps) * self.time_step

    def get_temperature(self, material, step):
        time = step * self.time_step
        points = material.extract(["x", "y", "z"])
        temperature = np.full(len(points), float(self.initial_temperature))
        scan = self.laser_path.get_scan_indices(time)
        if scan < 0:
            return temperature
        path = self.laser_path
        travel = path.end_positions[scan] - path.start_positions[scan]
        duration = path.end_times[scan] - path.start_times[scan]
        speed = np.linalg.norm(travel) / duration
        offset = points - path.get_position(time)
        ahead = offset @ (travel / np.linalg.norm(travel))
        # A point exactly under the laser would be infinitely hot
        distance = np.maximum(np.linalg.norm(offset, axis=1), 1.0e-12)
        rise = (
            self.absorptivity
            * path.powers[scan]
            / (2 * np.pi * self.conductivity * distance)
            * np.exp(-speed * (ahead + distance) / (2 * self.diffusivity))
        )
        spacing = np.min(material.spacing)
        deposited = offset[:, 2] <= 1.0e-6 * spacing
        temperature[deposited] += rise[deposited]
        return temperature


class FieldTemperature:
    """
    Temperature from a field of the Material with one column for each time.

    Parameters
    ----------
    times : array_like
        The time of each column, in s, increasing.
    label : str, default "temperature"
        Name of the field, a Scalar with dimensions points by times ("pt").
    """

    def __init__(self, times, label="temperature"):
        self.times = np.asarray(times, dtype=float)
        self.label = label

    def get_times(self, material):
        return self.times

    def get_temperature(self, material, step):
        temperatures = material.extract(self.label)
        temperatures = getattr(temperatures, "components", temperatures)
        if temperatures.shape[1] != len(self.times):
            raise ValueError(
                f"The field '{self.label}' has {temperatures.shape[1]} times, but "
                f"{len(self.times)} times were given."
            )
        return np.asarray(temperatures[:, step], dtype=float)


class SolidificationConditions(Model):
    """
    Record when and how each point of a Material solidifies.

    The model steps through the temperatures of a source. Whenever a point cools
    through the liquidus temperature, it records the conditions at that moment. A point
    that melts again gets a new record: one solidification event for each time it
    freezes. The temperatures themselves are not kept.

    Parameters
    ----------
    source : RosenthalTemperature, FieldTemperature or alike
        Anything with ``get_times(material)``, the times in s, and
        ``get_temperature(material, step)``, the temperature of every point in K at
        one of those times.
    liquidus_temperature : float
        Temperature in K below which the material starts to solidify.

    Notes
    -----
    The returned Material has these new fields. Values are NaN where a point never
    solidified.

    - ``liquidus_time``: Scalar, points by events. Time in s at which the point cooled
      through the liquidus in each of its solidification events.
    - ``cooling_rate``: Scalar, points by events. Cooling rate in K/s at that time.
    - ``thermal_gradient``: Vector. Temperature gradient in K/m at the last
      solidification of the point. It points from cold to hot, so a solidification
      front moves against it.
    - ``front_speed``: Scalar. Speed in m/s of the liquidus isotherm at the last
      solidification, which is the cooling rate divided by the size of the gradient.
    - ``melt_count``: Scalar. Number of times the point was liquid.

    Between two temperatures, the temperature of a point is taken to change linearly
    in time, and its gradient too. A point that melts and freezes again between two
    temperatures is missed, so the time step should be shorter than the time a melt
    pool takes to pass a point. Gradients are central differences on the grid, so the
    pool should be several points wide.

    Examples
    --------
    A single track with the liquidus temperature of In718, 1609 K. The thermal
    properties are the defaults of the source, not alloy data.

    >>> from materialite import Material
    >>> from materialite.models import LaserPath
    >>> from materialite.models.solidification_conditions import (
    ...     RosenthalTemperature,
    ...     SolidificationConditions,
    ... )
    >>> material = Material(dimensions=[80, 40, 20], spacing=[5e-6, 5e-6, 5e-6])
    >>> path = LaserPath.single_line_scan(
    ...     start=[0, 1e-4, 95e-6], end=[4e-4, 1e-4, 95e-6], velocity=0.5, power=100
    ... )
    >>> source = RosenthalTemperature(path, time_step=2e-6)
    >>> model = SolidificationConditions(source, liquidus_temperature=1609.0)
    >>> material = model(material)
    >>> speed = material.extract("front_speed")
    """

    def __init__(self, source, liquidus_temperature):
        self.source = source
        self.liquidus_temperature = liquidus_temperature

    def run(self, material):
        times = np.asarray(self.source.get_times(material), dtype=float)
        if len(times) < 2 or np.any(np.diff(times) <= 0):
            raise ValueError("The source must have at least two increasing times.")
        num_points = material.num_points
        liquidus = self.liquidus_temperature

        old = self._get_temperature(material, 0)
        old_gradient = None
        liquid = old >= liquidus
        melt_count = liquid.astype(np.int64)
        liquidus_time = np.full((num_points, 1), np.nan)
        cooling_rate = np.full((num_points, 1), np.nan)
        thermal_gradient = np.full((num_points, 3), np.nan)
        front_speed = np.full(num_points, np.nan)
        num_frozen = np.zeros(num_points, dtype=np.int64)

        for step in range(1, len(times)):
            new = self._get_temperature(material, step)
            new_gradient = None
            duration = times[step] - times[step - 1]
            melting = ~liquid & (new >= liquidus)
            freezing = np.nonzero(liquid & (new < liquidus))[0]
            melt_count[melting] += 1
            liquid = new >= liquidus

            if len(freezing):
                if old_gradient is None:
                    old_gradient = _get_gradient(material, old)
                new_gradient = _get_gradient(material, new)
                drop = old[freezing] - new[freezing]
                # Part of the step that passed before the point reached the liquidus
                part = (old[freezing] - liquidus) / drop
                rate = drop / duration
                gradient = (
                    old_gradient[freezing]
                    + part[:, np.newaxis]
                    * (new_gradient[freezing] - old_gradient[freezing])
                )
                event = num_frozen[freezing]
                if event.max() >= liquidus_time.shape[1]:
                    more = np.full((num_points, 1), np.nan)
                    liquidus_time = np.hstack([liquidus_time, more])
                    cooling_rate = np.hstack([cooling_rate, more])
                liquidus_time[freezing, event] = times[step - 1] + part * duration
                cooling_rate[freezing, event] = rate
                thermal_gradient[freezing] = gradient
                with np.errstate(divide="ignore", invalid="ignore"):
                    front_speed[freezing] = rate / np.linalg.norm(gradient, axis=1)
                num_frozen[freezing] += 1

            old, old_gradient = new, new_gradient

        return material.create_fields(
            {
                "liquidus_time": Scalar(liquidus_time, "pe"),
                "cooling_rate": Scalar(cooling_rate, "pe"),
                "thermal_gradient": Vector(thermal_gradient, "p"),
                "front_speed": front_speed,
                "melt_count": melt_count,
            }
        )

    def _get_temperature(self, material, step):
        temperature = np.asarray(self.source.get_temperature(material, step))
        if temperature.shape != (material.num_points,):
            raise ValueError(
                "The source must give one temperature for each point of the Material."
            )
        return temperature


def _get_gradient(material, temperature):
    dimensions = np.asarray(material.dimensions).astype(int)
    grid = temperature.reshape(dimensions)
    gradient = np.zeros((*dimensions, 3))
    for axis in range(3):
        # A direction with too few points has no gradient
        if dimensions[axis] >= 3:
            gradient[..., axis] = np.gradient(
                grid, material.spacing[axis], axis=axis, edge_order=2
            )
        elif dimensions[axis] == 2:
            gradient[..., axis] = np.gradient(grid, material.spacing[axis], axis=axis)
    return gradient.reshape(-1, 3)

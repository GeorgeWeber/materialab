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

    The Rosenthal solution for a source at steady speed [1]_. It holds while the laser
    moves along one scan. When a scan ends and the next does not start at the same
    time, the material is put back to the initial temperature at once, which is a jump
    and not a cooling: ``SolidificationConditions`` records no conditions for points
    that were still liquid then. So a scan must go on for at least the length of the
    melt pool past the points of interest. Where the next scan starts at the time the
    last one ends, the temperature jumps from that of the one to that of the other, and
    a point that is liquid in both stays liquid. Points above the height of the laser
    are not there yet and have no temperature (NaN).

    Parameters
    ----------
    laser_path : LaserPath
        Position and power of the laser over time.
    time_step : float
        Time between two temperatures, in s.
    conductivity : float, default 10.0
        Thermal conductivity in W/(m K). The default is a round number, not the
        property of an alloy.
    diffusivity : float, default 5.0e-6
        Thermal diffusivity in m^2/s. The default is a round number, not the property
        of an alloy.
    absorptivity : float, default 0.5
        Fraction of the laser power that heats the material.
    initial_temperature : float, default 300.0
        Temperature far from the laser, in K.
    use_gpu : bool, default False
        Whether to calculate the temperatures on a GPU, which needs CuPy. They are
        given as NumPy arrays either way.

    Notes
    -----
    On a GPU the temperatures differ from those of the CPU in the last digits, by
    less than 1 part in 10^12, since its exponential rounds differently.
    ``SolidificationModel`` does not settle ties between grains by the last digit:
    for one track, its grains from GPU and from CPU conditions were the same at
    every point. Before it had a rule for ties they differed at 0 to 8% of the
    melted points in five cases. Runs with several tracks can still differ, as
    the notes of ``SolidificationModel`` say.

    The temperature of a point does not depend on which other points are worked out.
    Before December 2026 it did, in the last digits and for scans slanted to the grid.
    Cooling rates of such scans differ from those before by a relative 5e-13 at 0.2 m/s,
    1.4e-11 at 1 m/s, 9e-11 at 5 m/s and 1e-9 at 20 m/s, at most, in the cases that were
    compared. A model that settles ties between grains by the last digit can then give
    points to another grain. ``SolidificationModel`` as it was at that time did so in 5
    of 38 slanted cases, for 1 to 23 points and at most 1.4% of the melted ones.

    ``RosenthalSolidificationModel`` shortens distances along z by its
    ``z_scale_factor`` (0.6 unless set) and caps the temperature at the melt
    temperature. This source does neither, so the two give different melt pools from
    the same properties.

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
        use_gpu=False,
    ):
        self.laser_path = laser_path
        self.time_step = time_step
        self.conductivity = conductivity
        self.diffusivity = diffusivity
        self.absorptivity = absorptivity
        self.initial_temperature = initial_temperature
        self.use_gpu = use_gpu

    def get_temperatures(self, material, liquidus_temperature=None):
        """
        Give each time and the temperature of every point at that time, in turn.

        A time at which the temperature jumps is given twice, with the temperature
        before and after: the end of a scan, with the laser on and off, or with the
        end of the one scan and the start of the next if that starts at the same time.

        With a ``liquidus_temperature``, only the points that a scan can bring to it
        are worked out, with those up to two spacings away, which the gradient at a
        point that freezes needs. The others get the initial temperature. This saves
        most of the time where the melt pool is small beside the Material.
        """
        path = self.laser_path
        xp = _get_array_module(self.use_gpu)
        points = np.ascontiguousarray(material.extract(["x", "y", "z"]).astype(float).T)
        device_points = xp.asarray(points)
        tolerance = 1.0e-6 * np.min(material.spacing)
        for scan in range(path.n_scans):
            start, end = path.start_times[scan], path.end_times[scan]
            is_last = scan == path.n_scans - 1
            height = path.start_positions[scan][2]
            off = np.where(
                points[2] <= height + tolerance, self.initial_temperature, np.nan
            )
            num_steps = int(np.ceil((end - start) / self.time_step - 1.0e-9))
            times = start + np.arange(num_steps) * self.time_step
            near = None
            if liquidus_temperature is not None:
                margin = 2 * np.max(material.spacing)
                near = self._get_near(points, scan, liquidus_temperature, margin)
            scan_points = device_points if near is None else xp.asarray(points[:, near])
            for time in [*times, end]:
                temperature = self._get_temperature(scan_points, scan, time, tolerance)
                temperature = temperature.get() if self.use_gpu else temperature
                if near is not None:
                    of_near, temperature = temperature, off.copy()
                    temperature[near] = of_near
                yield time, temperature
            if is_last or path.start_times[scan + 1] > end:
                yield end, off

    def _get_near(self, points, scan, temperature, margin):
        """
        Points that a scan can bring to a temperature, and those within a margin.

        None if that is most of the points, or if it cannot be told.
        """
        path = self.laser_path
        start, end = path.start_positions[scan], path.end_positions[scan]
        length = np.linalg.norm(end - start)
        if temperature <= self.initial_temperature or length == 0 or start[2] != end[2]:
            return None
        speed = length / (path.end_times[scan] - path.start_times[scan])
        # The bound is that of George Weber's lab in RosenthalSolidificationModel. The
        # rise at a distance R from the laser, of which x lies ahead of it, is
        # (temperature - initial) * farthest / R * exp(-speed * (x + R) / (2 a)), with
        # the diffusivity a. So R is at most farthest. The distance r from the line of
        # the scan has r^2 = (R + x) (R - x) <= 2 R u with u = x + R, which is at most
        # 2 farthest u exp(-speed * u / (2 a)). That is largest at u = 2 a / speed
        farthest = (
            self.absorptivity
            * path.powers[scan]
            / (2 * np.pi * self.conductivity)
            / (temperature - self.initial_temperature)
        )
        widest = np.sqrt(
            min(farthest**2, 4 * self.diffusivity * farthest / (np.e * speed))
        )
        farthest, widest = (1.000001 * (way + margin) for way in (farthest, widest))
        offset = points - start[:, np.newaxis]
        along = ((end - start) / length) @ offset
        near = (along >= -farthest) & (along <= length + farthest)
        near &= np.sum(offset**2, axis=0) - along**2 <= widest**2
        near = np.flatnonzero(near)
        return near if len(near) < points.shape[1] / 2 else None

    def _get_temperature(self, points, scan, time, tolerance):
        xp = _get_array_module(self.use_gpu)
        path = self.laser_path
        start, end = path.start_positions[scan], path.end_positions[scan]
        duration = path.end_times[scan] - path.start_times[scan]
        part = (time - path.start_times[scan]) / duration
        speed = np.linalg.norm(end - start) / duration
        position = start + part * (end - start)
        x, y, z = (points[axis] - float(position[axis]) for axis in range(3))
        # Written out, because a matrix product rounds differently from place to place
        # in an array, and a point should not depend on which others are worked out
        way = (end - start) / np.linalg.norm(end - start)
        way_x, way_y, way_z = (float(each) for each in way)
        ahead = x * way_x
        ahead += y * way_y
        ahead += z * way_z
        is_above = z > tolerance
        x *= x
        x += y * y
        x += z * z
        distance = xp.maximum(xp.sqrt(x, out=x), 1.0e-12, out=x)
        # The exponent, and then the temperature, in the array of the way ahead
        ahead += distance
        ahead *= -speed
        ahead /= 2 * self.diffusivity
        temperature = xp.exp(ahead, out=ahead)
        distance *= 2 * np.pi * self.conductivity
        temperature *= self.absorptivity * path.powers[scan] / distance
        temperature += self.initial_temperature
        temperature[is_above] = np.nan
        return temperature


def _get_array_module(use_gpu):
    if not use_gpu:
        return np
    try:
        import cupy
    except ImportError as error:
        raise ImportError("use_gpu=True needs CuPy and a GPU.") from error
    if not cupy.is_available():
        raise RuntimeError("use_gpu=True needs CuPy and a GPU. No GPU was found.")
    return cupy


class FieldTemperature:
    """
    Temperature from a field of the Material with one column for each time.

    Parameters
    ----------
    times : array_like
        The time of each column, in s. Two columns at exactly the same time mark a
        jump in temperature.
    label : str, default "temperature"
        Name of the field, a Scalar with dimensions points by times ("pt"). NaN marks
        a point that is not there yet.
    """

    def __init__(self, times, label="temperature"):
        self.times = np.asarray(times, dtype=float)
        self.label = label

    def get_temperatures(self, material):
        """Give each time and the temperature of every point at that time, in turn."""
        temperatures = material.extract(self.label)
        temperatures = np.asarray(getattr(temperatures, "components", temperatures))
        if temperatures.ndim != 2 or temperatures.shape[1] != len(self.times):
            raise ValueError(
                f"The field '{self.label}' must have one column for each of the "
                f"{len(self.times)} times, but its shape is {temperatures.shape}."
            )
        for step, time in enumerate(self.times):
            yield time, temperatures[:, step].astype(float)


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
        Anything with ``get_temperatures(material)``, which gives pairs of a time in s
        and the temperature of every point in K at that time, in the order of time. A
        time given twice marks a jump in temperature, such as a laser that is turned
        off in a source that has no cooling afterwards. The two times must be exactly
        equal: across a step of any length, however short, a fall below the liquidus
        is a solidification. NaN marks a point that is not there yet, such as one
        above the layer being built. The temperatures may be CuPy arrays, as from a
        source that works on a GPU: they are copied to the CPU, where the conditions
        are found.
    liquidus_temperature : float
        Temperature in K below which the material starts to solidify.

    Notes
    -----
    The returned Material has these new fields.

    - ``liquidus_time``: Scalar, points by events. Time in s at which the point cooled
      through the liquidus in each of its solidification events.
    - ``cooling_rate``: Scalar, points by events. Cooling rate in K/s at that time.
    - ``thermal_gradient``: Vector. Temperature gradient in K/m at the last
      solidification of the point. It points from cold to hot, so a solidification
      front moves against it.
    - ``front_speed``: Scalar. Speed in m/s of the liquidus isotherm at the last
      solidification, which is the cooling rate divided by the size of the gradient.
    - ``melt_count``: Scalar. Number of times the point was liquid.

    Values are NaN where a point never solidified, and for an event in which the
    point fell below the liquidus in a jump of the source, because the conditions of
    that solidification are not known. A point that is still liquid at the end has
    one event fewer than its melt count.

    Between two temperatures, the temperature of a point is taken to change linearly
    in time, and its gradient too. A point that melts and freezes again between two
    temperatures is missed, so the time step should be shorter than the time a melt
    pool takes to pass a point. Gradients are central differences on the grid, and
    one-sided next to a point that is not there, so the pool should be several points
    wide. Along a direction in which the Material has one point, or in which a point
    has no neighbor that is there, the gradient is taken as zero.

    Examples
    --------
    A single track with the liquidus temperature of In718, 1609 K. The thermal
    properties are the defaults of the source, not alloy data. The melt pool is about
    0.6 mm long, so the track goes on for 0.8 mm past the material: points that are
    still liquid when the laser turns off have NaN.

    >>> from materialite import Material
    >>> from materialite.models import LaserPath
    >>> from materialite.models.solidification_conditions import (
    ...     RosenthalTemperature,
    ...     SolidificationConditions,
    ... )
    >>> material = Material(dimensions=[80, 40, 20], spacing=[5e-6, 5e-6, 5e-6])
    >>> path = LaserPath.single_line_scan(
    ...     start=[0, 1e-4, 95e-6], end=[1.2e-3, 1e-4, 95e-6], velocity=0.5, power=100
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
        num_points = material.num_points
        liquidus = self.liquidus_temperature
        liquidus_time = np.full((num_points, 1), np.nan)
        cooling_rate = np.full((num_points, 1), np.nan)
        thermal_gradient = np.full((num_points, 3), np.nan)
        front_speed = np.full(num_points, np.nan)
        num_frozen = np.zeros(num_points, dtype=np.int64)
        melt_count = np.zeros(num_points, dtype=np.int64)
        liquid = np.zeros(num_points, dtype=bool)
        old_time, old = None, None

        if type(self.source) is RosenthalTemperature:
            # The same conditions, without the points that never melt
            temperatures = self.source.get_temperatures(material, liquidus)
        else:
            temperatures = self.source.get_temperatures(material)
        for new_time, new in temperatures:
            # A source on a GPU gives CuPy arrays, which NumPy will not take as they are
            new = new.get() if hasattr(new, "get") else new
            new = np.asarray(new, dtype=float)
            if new.shape != (num_points,):
                raise ValueError(
                    "The source must give one temperature for each point of the Material."
                )
            if old_time is not None and new_time < old_time:
                raise ValueError("The times of the source must not decrease.")
            is_liquid = new >= liquidus
            melt_count[~liquid & is_liquid] += 1
            freezing = np.nonzero(liquid & ~is_liquid)[0]
            liquid = is_liquid

            if len(freezing):
                event = num_frozen[freezing]
                if event.max() >= liquidus_time.shape[1]:
                    more = np.full((num_points, 1), np.nan)
                    liquidus_time = np.hstack([liquidus_time, more])
                    cooling_rate = np.hstack([cooling_rate, more])
                num_frozen[freezing] += 1
                thermal_gradient[freezing] = np.nan
                front_speed[freezing] = np.nan
                # In a jump, or where the point is no longer there, nothing is known
                known = np.isfinite(new[freezing]) & (new_time > old_time)
                freezing, event = freezing[known], event[known]

            if len(freezing):
                duration = new_time - old_time
                # Only at the points that freeze, which are few among all points
                old_gradient = _get_gradient(material, old, freezing)
                new_gradient = _get_gradient(material, new, freezing)
                drop = old[freezing] - new[freezing]
                # Part of the step that passed before the point reached the liquidus
                part = (old[freezing] - liquidus) / drop
                rate = drop / duration
                gradient = old_gradient + part[:, np.newaxis] * (
                    new_gradient - old_gradient
                )
                liquidus_time[freezing, event] = old_time + part * duration
                cooling_rate[freezing, event] = rate
                thermal_gradient[freezing] = gradient
                with np.errstate(divide="ignore", invalid="ignore"):
                    front_speed[freezing] = rate / np.linalg.norm(gradient, axis=1)

            old_time, old = new_time, new

        if old_time is None:
            raise ValueError("The source gave no temperatures.")
        return material.create_fields(
            {
                "liquidus_time": Scalar(liquidus_time, "pe"),
                "cooling_rate": Scalar(cooling_rate, "pe"),
                "thermal_gradient": Vector(thermal_gradient, "p"),
                "front_speed": front_speed,
                "melt_count": melt_count,
            }
        )


def _get_gradient(material, temperature, points):
    """Gradient of the temperature at the given points, by number."""
    dimensions = np.asarray(material.dimensions).astype(int)
    grid = temperature.reshape(dimensions)
    ids = np.unravel_index(points, dimensions)
    gradient = np.zeros((len(points), 3))
    for axis in range(3):

        def get_values(step):
            # NaN past the ends, as for a point that is not there
            along = ids[axis] + step
            inside = (along >= 0) & (along < dimensions[axis])
            beside = list(ids)
            beside[axis] = np.where(inside, along, 0)
            return np.where(inside, grid[tuple(beside)], np.nan)

        values = [get_values(step) for step in (-2, -1, 0, 1, 2)]
        gradient[:, axis] = _get_slope(*values, material.spacing[axis])
    return gradient


def _get_slope(before2, before, here, after, after2, spacing):
    """
    Slope from a value, the two before it and the two after it. Central where both
    neighbors are there, and one-sided where one is missing: at the ends, and next to
    NaN.
    """
    has_after, has_after2 = np.isfinite(after), np.isfinite(after2)
    has_before, has_before2 = np.isfinite(before), np.isfinite(before2)
    with np.errstate(invalid="ignore"):
        choices = [
            (has_after & has_before, (after - before) / 2),
            (has_after & has_after2, (-3 * here + 4 * after - after2) / 2),
            (has_before & has_before2, (3 * here - 4 * before + before2) / 2),
            (has_after, after - here),
            (has_before, here - before),
        ]
    conditions, slopes = zip(*choices)
    # A direction with one point, or a point alone, has no slope
    return np.select(conditions, slopes, default=0.0) / spacing

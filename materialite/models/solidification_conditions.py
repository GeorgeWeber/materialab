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

from concurrent.futures import ThreadPoolExecutor

import numpy as np
from materialite.models.convolution_steps import threads_for
from materialite.models.device import RunsOnDevice, check_device, get_array_module
from materialite.models.metal_and_beam import takes_metal_and_beam
from materialite.models.model import Model
from materialite.models.shared_elements import share_elements
from materialite.tensor import Scalar, Vector
from numba import get_num_threads, njit, prange

# Points that are worked out at a time, few enough for their arrays to stay in cache
_BLOCK = 2**14
# The same, for a thread that has fewer arrays
_BLOCK_PER_THREAD = 2**16
# With fewer points than this, the look for those that melt or freeze takes less time than
# it takes to start threads for it
_FEWEST_FOR_THREADS = 200_000


class RosenthalTemperature(RunsOnDevice):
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
        The older name for the device: True stands for ``device="gpu"``, whatever
        ``device`` says.
    device : {"cpu", "gpu"}, default "cpu"
        Where the temperatures are worked out. "gpu" needs CuPy. They are given as NumPy
        arrays either way.
    metal : Metal, optional
        In place of the ``conductivity`` and ``diffusivity``. Latent heat is left out.
    beam : Beam, optional
        In place of the ``absorptivity``. The source is a point, so the radius and depth of
        the beam are left out, and a ``shape`` or ``column_share`` is an error.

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

    @takes_metal_and_beam(
        metal={"conductivity": "conductivity", "diffusivity": "diffusivity"},
        beam={"absorptivity": "absorptivity"},
    )
    def __init__(
        self,
        laser_path,
        time_step,
        conductivity=10.0,
        diffusivity=5.0e-6,
        absorptivity=0.5,
        initial_temperature=300.0,
        use_gpu=False,
        device="cpu",
    ):
        self.laser_path = laser_path
        self.time_step = time_step
        self.conductivity = conductivity
        self.diffusivity = diffusivity
        self.absorptivity = absorptivity
        self.initial_temperature = initial_temperature
        self.device = check_device(device, use_gpu)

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
        # It starts no thread before it gets work
        with ThreadPoolExecutor(get_num_threads()) as pool:
            yield from self._follow_laser(material, liquidus_temperature, pool)

    def _follow_laser(self, material, liquidus_temperature, pool):
        path = self.laser_path
        xp = get_array_module(self.device)
        points = np.ascontiguousarray(material.extract(["x", "y", "z"]).astype(float).T)
        device_points = xp.asarray(points)
        tolerance = 1.0e-6 * np.min(material.spacing)
        for scan in range(path.n_scans):
            end = path.end_times[scan]
            is_last = scan == path.n_scans - 1
            height = path.start_positions[scan][2]
            off = np.where(
                points[2] <= height + tolerance, self.initial_temperature, np.nan
            )
            near = None
            if liquidus_temperature is not None:
                margin = 2 * np.max(material.spacing)
                near = self._get_near(points, scan, liquidus_temperature, margin)
            scan_points = device_points if near is None else xp.asarray(points[:, near])
            for time in self._get_times(scan):
                temperature = self._get_temperature(
                    scan_points, scan, time, tolerance, pool
                )
                temperature = temperature.get() if self.use_gpu else temperature
                if near is not None:
                    of_near, temperature = temperature, off.copy()
                    temperature[near] = of_near
                yield time, temperature
            if is_last or path.start_times[scan + 1] > end:
                yield end, off

    def _get_times(self, scan):
        """The times of the temperatures of a scan. The last is that of its end."""
        start, end = self.laser_path.start_times[scan], self.laser_path.end_times[scan]
        num_steps = int(np.ceil((end - start) / self.time_step - 1.0e-9))
        return np.append(start + np.arange(num_steps) * self.time_step, end)

    def _rises_once(self, temperature):
        """
        Whether each scan can bring a point above a temperature once at most.

        It does if it moves, at one height, over material that is colder than that.
        """
        path = self.laser_path
        ways = path.end_positions - path.start_positions
        return self.initial_temperature < temperature and bool(
            np.all(np.any(ways != 0, axis=1) & (ways[:, 2] == 0))
        )

    def _get_temperature_at(self, points, scan, times, tolerance):
        """The temperature of each point at a time of its own, as NumPy arrays."""
        xp = get_array_module(self.device)
        temperature = self._get_temperature(xp.asarray(points), scan, times, tolerance)
        return temperature.get() if self.use_gpu else temperature

    def _find_liquid_steps(self, points, scan, times, liquidus, tolerance):
        """
        When points are liquid in a scan, from the temperature at a few times only.

        Before a point is hottest it only gets hotter, and after that only colder. So
        whether it melts shows at the two times around that moment, and the last time
        at which it is liquid is found by halving the times after it.

        Returns whether each point is liquid at the first of the times, and the last of
        the times at which it is, or -1 for a point that does not melt.
        """
        path = self.laser_path

        def is_liquid(rows, steps):
            temperature = self._get_temperature_at(
                points[:, rows], scan, times[steps], tolerance
            )
            return temperature >= liquidus

        way = path.end_positions[scan] - path.start_positions[scan]
        length = np.linalg.norm(way)
        speed = length / (path.end_times[scan] - path.start_times[scan])
        offset = points - path.start_positions[scan][:, np.newaxis]
        along = (way / length) @ offset
        aside2 = np.maximum(np.sum(offset**2, axis=0) - along**2, 0.0)
        # With x the way ahead of the laser, r the distance from its line and R that
        # from the laser, the rise is exp(-k u) / R, with u = x + R and k = speed / 2 a.
        # As R = (u + r^2 / u) / 2, it is largest where k u^3 + u^2 + k r^2 u = r^2.
        # Newton's method comes down to that u from any larger one, such as r and 1 / k
        k = speed / (2 * self.diffusivity)
        u = np.minimum(np.sqrt(aside2), 1 / k)
        for _ in range(60):
            excess = ((k * u + 1) * u + k * aside2) * u - aside2
            slope = (3 * k * u + 2) * u + k * aside2
            change = np.divide(excess, slope, out=np.zeros_like(u), where=slope > 0)
            u -= change
            if np.all(np.abs(change) <= 1.0e-12 * u):
                break
        ahead = (u - np.divide(aside2, u, out=np.zeros_like(u), where=u > 0)) / 2
        hottest = (along - ahead) / speed / self.time_step

        last_step = len(times) - 1
        before = np.clip(np.floor(hottest), 0, max(last_step - 1, 0)).astype(int)
        after = np.minimum(before + 1, last_step)
        every = np.arange(len(along))
        last = np.where(is_liquid(every, before), before, -1)
        still = is_liquid(every, after)
        last[still] = after[still]

        # Those that are liquid after they were hottest, but not at the end
        rows = np.flatnonzero(still)
        at_end = is_liquid(rows, np.full(len(rows), last_step))
        last[rows[at_end]] = last_step
        rows = rows[~at_end]
        low, high = last[rows], np.full(len(rows), last_step)
        while np.any(high - low > 1):
            middle = (low + high) // 2
            liquid = is_liquid(rows, middle)
            low, high = np.where(liquid, middle, low), np.where(liquid, high, middle)
        last[rows] = low

        at_start = np.zeros(len(along), dtype=bool)
        rows = np.flatnonzero(last >= 0)
        at_start[rows] = is_liquid(rows, np.zeros(len(rows), dtype=int))
        return at_start, last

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

    def _get_temperature(self, points, scan, time, tolerance, pool=None):
        """
        Temperature of each point at one time, or at a time for each point.

        On the CPU, those at one time come from the threads of the ``pool``, if given.
        """
        if self.use_gpu or np.ndim(time):
            return self._work_out_temperature(points, scan, time, tolerance)
        path = self.laser_path
        start, end = path.start_positions[scan], path.end_positions[scan]
        duration = path.end_times[scan] - path.start_times[scan]
        part = (time - path.start_times[scan]) / duration
        position = start + part * (end - start)
        way = (end - start) / np.linalg.norm(end - start)
        rate = np.linalg.norm(end - start) / duration
        temperature = np.empty(points.shape[1])

        def work_out(first):
            block = slice(first, first + _BLOCK_PER_THREAD)
            here, out = points[:, block], temperature[block]
            distance = np.empty(len(out))
            _get_distances(here, position, way, distance, out)
            out *= -rate
            out /= 2 * self.diffusivity
            # That of Numba rounds differently
            np.exp(out, out=out)
            _finish_temperature(
                distance,
                2 * np.pi * self.conductivity,
                self.absorptivity * path.powers[scan],
                float(self.initial_temperature),
                here[2],
                position[2],
                tolerance,
                out,
            )

        blocks = range(0, len(temperature), _BLOCK_PER_THREAD)
        if pool is None or len(blocks) == 1:
            for first in blocks:
                work_out(first)
        else:
            list(pool.map(work_out, blocks))
        return temperature

    def _work_out_temperature(self, points, scan, time, tolerance):
        xp = get_array_module(self.device)
        path = self.laser_path
        start, end = path.start_positions[scan], path.end_positions[scan]
        duration = path.end_times[scan] - path.start_times[scan]
        part = (time - path.start_times[scan]) / duration
        speed = np.linalg.norm(end - start) / duration
        position = [start[axis] + part * (end - start)[axis] for axis in range(3)]
        # Arrays move to the GPU with the points, and numbers stay numbers
        position = [xp.asarray(p) if np.ndim(p) else float(p) for p in position]
        x, y, z = (points[axis] - position[axis] for axis in range(3))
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


# The formula of ``RosenthalTemperature._work_out_temperature``, step for step, so that the
# numbers are the same to the last bit. Other threads go on while one of these works


@njit(cache=True, nogil=True, error_model="numpy")
def _get_distances(points, position, way, distance, out):
    """The distance of each point from the laser, and that plus its way ahead of it."""
    x, y, z = points[0], points[1], points[2]
    for i in range(len(out)):
        dx, dy, dz = x[i] - position[0], y[i] - position[1], z[i] - position[2]
        distance[i] = max(np.sqrt(dx * dx + dy * dy + dz * dz), 1.0e-12)
        out[i] = dx * way[0] + dy * way[1] + dz * way[2] + distance[i]


@njit(cache=True, nogil=True, error_model="numpy")
def _finish_temperature(distance, factor, power, initial, z, height, tolerance, out):
    """From the exponential to the temperature, which is NaN above the laser."""
    for i in range(len(out)):
        temperature = out[i] * (power / (distance[i] * factor)) + initial
        out[i] = np.nan if z[i] - height > tolerance else temperature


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

    With ``RosenthalTemperature`` the temperatures are not worked out for every point at
    every time. A point heats up once in a scan and then cools, so the step in which it
    freezes is searched for, which gives the same conditions sooner. A path with a scan
    that stands still or changes its height, or material that starts above the liquidus,
    is followed time by time, as other sources are. Only where the liquidus lies exactly
    at the highest temperature of a point can the two differ, and only if that peak is
    so flat that rounding decides which time is hottest: seen at 1e-4 m/s with steps of
    1 ns, and not at 1e-3 m/s.

    With 200,000 points or more, a source that is followed time by time is followed on the
    threads of Numba. To run two at once in one Python process, Numba then needs its
    threading layer "tbb" or "omp": with "workqueue" it ends Python.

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
        if type(self.source) is RosenthalTemperature and self.source._rises_once(
            self.liquidus_temperature
        ):
            fields = self._follow_scans(material)
        else:
            fields = self._follow_times(material)
        return material.create_fields(fields)

    def _follow_scans(self, material):
        """
        The same as following the times one by one, for the source that is a formula.

        Its temperature can be asked for at any time, so each point is only looked at
        around the time at which it freezes.
        """
        source, liquidus = self.source, self.liquidus_temperature
        path = source.laser_path
        record = _Record(material.num_points)
        points = np.ascontiguousarray(material.extract(["x", "y", "z"]).astype(float).T)
        tolerance = 1.0e-6 * np.min(material.spacing)
        liquid = np.zeros(material.num_points, dtype=bool)
        for scan in range(path.n_scans):
            times = source._get_times(scan)

            def follow(numbers):
                at_start, last = source._find_liquid_steps(
                    points[:, numbers], scan, times, liquidus, tolerance
                )
                freezes = (last >= 0) & (last < len(times) - 1)
                freezing, before = numbers[freezes], last[freezes]
                old_time, new_time = times[before], times[before + 1]

                def get_old(numbers):
                    return source._get_temperature_at(
                        points[:, numbers], scan, old_time, tolerance
                    )

                def get_new(numbers):
                    return source._get_temperature_at(
                        points[:, numbers], scan, new_time, tolerance
                    )

                return (
                    numbers[at_start],
                    numbers[last >= 0],
                    numbers[last == len(times) - 1],
                    freezing,
                    _get_conditions(
                        material, liquidus, freezing, old_time, new_time, get_old, get_new
                    ),
                )

            near = source._get_near(points, scan, liquidus, 0.0)
            near = np.arange(material.num_points) if near is None else near
            blocks = [near[i : i + _BLOCK] for i in range(0, len(near), _BLOCK)]
            found = [follow(block) for block in blocks]

            # A point that is liquid at the end of one scan stays so if the next starts
            # at that time and finds it liquid. Else it froze in a jump
            stays = np.zeros(material.num_points, dtype=bool)
            if scan > 0 and path.start_times[scan] == path.end_times[scan - 1]:
                for at_start, *_ in found:
                    stays[at_start] = liquid[at_start]
            record.freeze(np.flatnonzero(liquid & ~stays))
            liquid[:] = False
            for _, melts, at_end, freezing, conditions in found:
                record.melt(melts[~stays[melts]])
                record.write(freezing, record.freeze(freezing), *conditions)
                liquid[at_end] = True
        record.freeze(np.flatnonzero(liquid))
        return record.get_fields()

    def _follow_times(self, material):
        recorder = ConditionsRecorder(material, self.liquidus_temperature)
        if type(self.source) is RosenthalTemperature:
            # The same conditions, without the points that never melt
            temperatures = self.source.get_temperatures(
                material, self.liquidus_temperature
            )
        else:
            temperatures = self.source.get_temperatures(material)
        for time, temperature in temperatures:
            recorder.follow(time, temperature)
        return recorder.get_fields()


class ConditionsRecorder:
    """
    Find the conditions of ``SolidificationConditions`` from one temperature at a time.

    For a model that goes through the temperatures of a source itself. Call ``follow``
    with each of them, and ``get_fields`` after the last one. Points outside of
    ``is_metal``, an array of bool, get no conditions.
    """

    FIELDS = (
        "liquidus_time", "cooling_rate", "thermal_gradient", "front_speed", "melt_count"
    )  # fmt: skip

    def __init__(self, material, liquidus_temperature, is_metal=None):
        self.material = material
        self.liquidus_temperature = liquidus_temperature
        self.is_metal = is_metal
        num_points = material.num_points
        can_melt = np.asarray(True if is_metal is None else is_metal, dtype=bool)
        self._can_melt = np.broadcast_to(can_melt, num_points).copy()
        self._record = _Record(num_points)
        self._liquid = np.zeros(num_points, dtype=bool)
        self._time = None
        # The last two temperatures take turns in these arrays
        self._temperature, self._spare = np.empty(num_points), np.empty(num_points)
        # Room for the numbers of the points that melt or freeze in a step
        self._changed = np.empty(num_points, dtype=np.intp)

    def follow(self, time, temperature):
        """Go on to a time and the temperature of every point then."""
        old_time, old, record = self._time, self._temperature, self._record
        # A source on a GPU gives CuPy arrays, which NumPy will not take as they are
        new = temperature.get() if hasattr(temperature, "get") else temperature
        new = np.ascontiguousarray(new, dtype=float)
        if new.shape != self._liquid.shape:
            raise ValueError(
                "The source must give one temperature for each point of the Material."
            )
        if old_time is not None and time < old_time:
            raise ValueError("The times of the source must not decrease.")
        # A copy, because a source may write its next temperatures over these
        new, given = self._spare, new
        num_changed = _copy_and_find_changes(
            given,
            new,
            np.asarray(self.liquidus_temperature, dtype=float).item(),
            self._can_melt,
            self._liquid,
            self._changed,
        )
        changed = self._changed[:num_changed]
        melts = self._liquid[changed]
        record.melt(changed[melts])
        freezing = changed[~melts]

        if len(freezing):
            event = record.freeze(freezing)
            # In a jump, or where the point is no longer there, nothing is known
            known = np.isfinite(new[freezing]) & (time > old_time)
            freezing, event = freezing[known], event[known]
        if len(freezing):
            conditions = _get_conditions(
                self.material,
                self.liquidus_temperature,
                freezing,
                old_time,
                time,
                old.__getitem__,
                new.__getitem__,
            )
            record.write(freezing, event, *conditions)
        self._time, self._temperature, self._spare = time, new, old

    def leave_out(self, points):
        """Forget how these points froze, but not how often they melted."""
        self._record.num_frozen[points] = 0
        self._record.front_speed[points] = np.nan

    def get_fields(self):
        if self._time is None:
            raise ValueError("The source gave no temperatures.")
        return self._record.get_fields()


def _copy_and_find_changes(given, copy, liquidus, can_melt, liquid, changed):
    """
    Copy the temperatures, and find the points that melt or freeze with them.

    Brings ``liquid`` up to date, writes the numbers of these points in ``changed``, and
    returns how many they are.
    """
    arrays = given, copy, liquidus, can_melt, liquid, changed
    if len(given) < _FEWEST_FOR_THREADS:
        return _copy_and_find_on_one_thread(*arrays)
    with threads_for(len(given)):
        return _copy_and_find_on_threads(*arrays)


@njit(cache=True, parallel=True)
def _copy_and_find_on_threads(given, copy, liquidus, can_melt, liquid, changed):
    counts = np.zeros((len(given) + _BLOCK - 1) // _BLOCK, np.intp)
    for block in prange(len(counts)):
        # Each block writes what it finds at its own place, where there is room for all of it
        start = block * _BLOCK
        part = slice(start, start + _BLOCK)
        here = changed[part]
        num_here = _copy_and_find_on_one_thread(
            given[part], copy[part], liquidus, can_melt[part], liquid[part], here
        )
        for i in range(num_here):
            here[i] += start
        counts[block] = num_here
    # Move them together, in the order of the points
    num_changed = 0
    for block in range(len(counts)):
        for i in range(block * _BLOCK, block * _BLOCK + counts[block]):
            changed[num_changed] = changed[i]
            num_changed += 1
    return num_changed


@njit(cache=True)
def _copy_and_find_on_one_thread(given, copy, liquidus, can_melt, liquid, changed):
    num_changed = 0
    # In blocks, because in most of them nothing changes
    for start in range(0, len(given), 4096):
        block = slice(start, min(start + 4096, len(given)))
        values, can, was = given[block], can_melt[block], liquid[block]
        copy[block] = values
        num_here = 0
        for i in range(len(values)):
            num_here += ((values[i] >= liquidus) & can[i]) != was[i]
        for i in range(len(values) if num_here else 0):
            if ((values[i] >= liquidus) & can[i]) != was[i]:
                was[i] = not was[i]
                changed[num_changed] = start + i
                num_changed += 1
    return num_changed


class _Record:
    """What is known so far of the times that each point melted and froze."""

    def __init__(self, num_points):
        self.liquidus_time = np.full((num_points, 1), np.nan)
        self.cooling_rate = np.full((num_points, 1), np.nan)
        self.thermal_gradient = np.full((num_points, 3), np.nan)
        self.front_speed = np.full(num_points, np.nan)
        self.num_frozen = np.zeros(num_points, dtype=np.int64)
        self.melt_count = np.zeros(num_points, dtype=np.int64)

    def melt(self, points):
        self.melt_count[points] += 1

    def freeze(self, points):
        """
        Count a freezing of each point, and return which one it is of that point.

        Its conditions are not known until they are written.
        """
        event = self.num_frozen[points]
        if len(points) and event.max() >= self.liquidus_time.shape[1]:
            more = np.full((len(self.num_frozen), 1), np.nan)
            self.liquidus_time = np.hstack([self.liquidus_time, more])
            self.cooling_rate = np.hstack([self.cooling_rate, more])
        self.num_frozen[points] += 1
        self.thermal_gradient[points] = np.nan
        self.front_speed[points] = np.nan
        return event

    def write(self, points, event, time, rate, gradient, speed):
        self.liquidus_time[points, event] = time
        self.cooling_rate[points, event] = rate
        self.thermal_gradient[points] = gradient
        self.front_speed[points] = speed

    def get_fields(self):
        # The first row is for all points that never froze, which have NaN everywhere
        froze = np.flatnonzero(self.num_frozen)
        rows = np.zeros(len(self.num_frozen), dtype=np.intp)
        rows[froze] = np.arange(1, len(froze) + 1)

        def share(kind, values, dims):
            nothing = np.full((1, values.shape[1]), np.nan)
            return share_elements(kind(np.vstack([nothing, values[froze]]), dims), rows)

        return {
            "liquidus_time": share(Scalar, self.liquidus_time, "pe"),
            "cooling_rate": share(Scalar, self.cooling_rate, "pe"),
            "thermal_gradient": share(Vector, self.thermal_gradient, "p"),
            "front_speed": self.front_speed,
            "melt_count": self.melt_count,
        }


def _get_conditions(material, liquidus, points, old_time, new_time, get_old, get_new):
    """
    Time, cooling rate, gradient and front speed of points that freeze in a step.

    ``get_old`` and ``get_new`` give the temperatures at the start and the end of
    the step for the numbers of as many points.
    """
    duration = new_time - old_time
    # Only at the points that freeze, which are few among all points
    old_gradient = _get_gradient(material, get_old, points)
    new_gradient = _get_gradient(material, get_new, points)
    old, new = get_old(points), get_new(points)
    drop = old - new
    # Part of the step that passed before the point reached the liquidus
    part = (old - liquidus) / drop
    rate = drop / duration
    gradient = old_gradient + part[:, np.newaxis] * (new_gradient - old_gradient)
    with np.errstate(divide="ignore", invalid="ignore"):
        speed = rate / np.linalg.norm(gradient, axis=1)
    return old_time + part * duration, rate, gradient, speed


def _get_gradient(material, temperature, points):
    """
    Gradient of the temperature at the given points, by number.

    ``temperature`` is that of every point, or a function that gives the temperatures
    for the numbers of as many points.
    """
    get_temperature = temperature if callable(temperature) else temperature.__getitem__
    dimensions = np.asarray(material.dimensions).astype(int)
    ids = np.unravel_index(points, dimensions)
    gradient = np.zeros((len(points), 3))
    for axis in range(3):

        def get_values(step):
            # NaN past the ends, as for a point that is not there
            along = ids[axis] + step
            inside = (along >= 0) & (along < dimensions[axis])
            beside = list(ids)
            beside[axis] = np.where(inside, along, 0)
            numbers = np.ravel_multi_index(beside, dimensions)
            return np.where(inside, get_temperature(numbers), np.nan)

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

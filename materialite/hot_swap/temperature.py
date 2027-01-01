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
import functools

import numpy as np
from materialite.models.device import check_device
from materialite.models.metal_and_beam import (
    Beam,
    Metal,
    read_part,
    warn_of_heat_per_mass,
)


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
        the rate at which the grains of In718 grow by 3.5 %.

    Notes
    -----
    With ``PottsCoarsening`` the time to simulate a hold grows with its length: an hour
    takes 60 times as long as a minute. Cold metal is faster, as its grains grow slower.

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
        if not np.all(np.isfinite(temperatures)):
            raise ValueError("The temperatures must be numbers.")
        if not np.all(temperatures > 0):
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

    ``ConvolutionTemperature.from_path`` makes one from a ``LaserPath``, a ``Metal`` and a
    ``Beam``, as the other sources take them.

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

    On a CPU it runs on the threads of Numba. To run two at once in one Python process,
    Numba needs its threading layer "tbb" or "omp": with "workqueue" it ends Python.
    """

    # The path of ``from_path``, which becomes a laser when the Material is known
    _path = None

    def __init__(self, model, laser):
        self.model = model
        self.laser = laser
        # The convolution models warn of their own heat of fusion when they are made
        is_convolution = type(model).__module__.startswith("materialite.models.convolution")
        warn_of_heat_per_mass(
            getattr(model, "volumetric_specific_heat", None),
            None if is_convolution else getattr(model, "heat_of_fusion", None),
        )

    @classmethod
    def from_path(
        cls,
        laser_path,
        time_step,
        metal,
        beam,
        initial_temperature=300.0,
        cooling_time=0.0,
        margin=None,
        z_range=None,
        device="cpu",
    ):
        """
        A source from the same inputs as ``FiniteDifferenceTemperature``.

        Parameters
        ----------
        laser_path : LaserPath
            Position and power of the laser. The points up to its height are there, as in
            the other sources, and the surface is half a point above the highest of them.
            A laser above the Material heats its top. The metal is made wide enough for all
            of the path, so one that goes on far beside the Material is slow.
        time_step : float
            Longest time between two temperatures, in s. With the laser on it is shorter
            where the laser would move by more than half a point, or the heat would spread
            too far under the beam.
        metal : Metal
            Its latent heat is used, so it needs a ``heat_of_fusion``. Give it 0 for a
            metal without.
        beam : Beam
            With a ``radius``, not a ``shape``.
        initial_temperature : float, default 300.0
            In K.
        cooling_time : float, default 0
            Time in s for which the metal cools after the end of the path.
        margin : float, optional
            How far the metal goes on beside the path, at least, in m. Its sides stay at
            the initial temperature. By default, four times the radius of the beam.
        z_range : int, optional
            Number of points below the laser in which the heat spreads. Fewer are faster.
            By default all of the Material. No heat leaves through the bottom, so the
            Material has to be deeper than the heat goes.
        device : {"cpu", "gpu"}, default "cpu"
            "gpu" needs CuPy.

        Examples
        --------
        >>> from materialite.hot_swap import ConvolutionTemperature
        >>> from materialite.models import Beam, LaserPath, Metal
        >>> path = LaserPath.single_line_scan(
        ...     start=[3e-5, 5e-5, 55e-6], end=[1.2e-4, 5e-5, 55e-6], velocity=0.5, power=25
        ... )
        >>> metal = Metal(25.0, 5.2e6, 1609.0, solidus_temperature=1533.0, heat_of_fusion=0)
        >>> beam = Beam(absorptivity=0.4, radius=25e-6)
        >>> source = ConvolutionTemperature.from_path(path, 5e-6, metal, beam)
        """
        thermal = read_part(
            cls,
            metal,
            Metal,
            {
                "diffusivity": "thermal_diffusivity",
                "liquidus_temperature": "melt_temperature",
                "volumetric_specific_heat": "volumetric_specific_heat",
                "heat_of_fusion": "heat_of_fusion",
            },
        )
        heat_of_fusion = thermal.pop("heat_of_fusion")
        light = read_part(
            cls,
            beam,
            Beam,
            {
                "absorptivity": "power_absorptivity",
                "radius": "radius",
                "depth": "depth",
                "column_share": "column_share",
            },
        )
        if "radius" not in light:
            raise ValueError("The beam needs a radius.")
        if light.get("depth") == 0:
            raise ValueError("The beam needs a depth above zero.")
        if heat_of_fusion > 0 and metal.solidus_temperature is None:
            raise ValueError("A heat_of_fusion needs a solidus_temperature.")
        for name, value in {
            "cooling_time": cooling_time,
            "margin": 0.0 if margin is None else margin,
        }.items():
            if not 0 <= value < np.inf:
                raise ValueError(f"{name} must be a number of zero or above.")
        if z_range is not None and not z_range >= 1:
            raise ValueError("z_range must be 1 or more.")
        if not 0 < time_step < np.inf:
            raise ValueError("time_step must be a number above zero.")
        heights = laser_path.start_positions[:, 2]
        if np.any(heights != laser_path.end_positions[:, 2]):
            raise ValueError("The laser must stay at one height during a scan.")
        if np.any(np.diff(heights) < 0):
            raise ValueError("The laser must not move down from one scan to the next.")
        if check_device(device) == "gpu":
            from materialite.models import convolution_gpu_model as module

            make_model = module.ConvolutionGPUModel
        else:
            from materialite.models import convolution_model as module

            make_model = module.ConvolutionModel
        latent = {}
        if heat_of_fusion > 0:
            latent["enthalpy_props"] = {
                "heat_of_fusion": heat_of_fusion,
                "melt_range": metal.liquidus_temperature - metal.solidus_temperature,
                # Nothing boils, so any temperature above the melting will do
                "vapor_temperature": 2 * metal.liquidus_temperature,
                "heat_of_vapor": 0.0,
                "vapor_range": 1.0,
            }
        radius = light["radius"]
        radii = {
            "beam_x_radius": radius,
            "beam_y_radius": radius,
            "beam_z_radius": light.get("depth", radius),
        }
        model = make_model(
            initial_temperature=initial_temperature,
            thermophysical_props=thermal
            | {"power_absorptivity": light["power_absorptivity"]},
            column_share=light["column_share"],
            progress_bar=False,
            **latent,
        )
        source = cls(model, None)
        margin = 4 * radius if margin is None else margin
        source._path = laser_path, time_step, cooling_time, margin, z_range
        source._make_laser = functools.partial(module.LaserBeam, **radii)
        return source

    @property
    def liquidus_temperature(self):
        return self.model.melt_temperature

    def _prepare(self, material):
        """The model and the laser for this Material, and the time at which they start."""
        model = copy.copy(self.model)
        if self._path is None:
            return model, self.laser._with_time_steps(material), 0.0
        path, time_step, cooling_time, margin, z_range = self._path
        beam = self._make_laser.keywords
        finest = min(beam["beam_x_radius"], beam["beam_z_radius"])
        spacing = float(material.spacing[0])
        model.z_range = int(material.dimensions[2] if z_range is None else z_range)
        model.adjust_xy_radii_multiple = 0
        model.adjust_xy_extra_voxels = int(np.ceil(margin / spacing))
        # Longer ones make the metal under the beam read too hot
        longest = min(time_step, finest**2 / (18.1 * model.thermal_diffusivity))
        # The model counts the points below the surface, which is between two points
        height = (path.start_positions[:, 2] - material.origin[2]) / spacing
        height = np.floor(height + 1e-6)
        if height.min() < 0:
            raise ValueError(
                "A scan of the laser is below the Material. Take a deeper Material, or "
                "leave the scan out of the path, and then the metal above misses its heat."
            )
        height = np.minimum(height, material.dimensions[2] - 1) + 0.5 + 1e-6
        height = material.origin[2] + height * spacing
        layers = np.unique(height, return_inverse=True)[1].reshape(-1)

        begin = path.start_times[0]
        points = [[*path.start_positions[0][:2], height[0], 0.0, path.powers[0], 0, 0]]

        def go_on(scan, start, end, longest, power, places):
            number = max(int(np.ceil((end - start) / longest - 1e-9)), 1)
            for part in np.arange(1, number + 1) / number:
                x, y = places[0] + part * (places[1] - places[0])
                time = start + part * (end - start) - begin
                points.append([x, y, height[scan], time, power, scan, layers[scan]])

        for scan in range(path.n_scans):
            start, end = path.start_times[scan], path.end_times[scan]
            places = path.start_positions[scan][:2], path.end_positions[scan][:2]
            distance = np.linalg.norm(places[1] - places[0])
            step = longest
            if distance > 0:
                step = min(step, 0.5 * spacing * (end - start) / distance)
            go_on(scan, start, end, step, path.powers[scan], places)
            is_last = scan == path.n_scans - 1
            stop = end + cooling_time if is_last else path.start_times[scan + 1]
            if stop > end:
                go_on(scan, end, stop, time_step, 0.0, (places[1], places[1]))
        # The model leaves out the last two
        points += [[*points[-1][:3], points[-1][3] + n, 0.0, *points[-1][5:]] for n in (1, 2)]
        laser = self._make_laser(material)
        laser.import_beam_path(*np.array(points, dtype=float).T)
        return model, laser, begin

    def get_temperatures(self, material):
        """Give each time and the temperature of every point at that time, in turn."""
        model, laser, begin = self._prepare(material)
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
            yield float(laser.get_time() + begin), temperature.reshape(-1)
            model._update_time(laser)

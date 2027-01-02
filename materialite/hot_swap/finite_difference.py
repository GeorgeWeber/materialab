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

"""Heat conduction by finite differences, as a temperature source of Hot Swap."""

import warnings

import numba as nb
import numpy as np
from materialite.models.beam_shape import check_column_of_shape, get_beam_radius
from materialite.models.convolution_steps import threads_for
from materialite.models.device import check_device, get_array_module, get_cupy
from materialite.models.keyhole import check_column_share, get_column_depths
from materialite.models.metal_and_beam import (
    BEAM_ARGUMENTS,
    takes_metal_and_beam,
    warn_of_heat_per_mass,
)
from scipy.special import ndtr

# Outside of the Material each gap between two points is this much longer than the last
_STRETCH = 1.3


class FiniteDifferenceTemperature:
    """
    Temperature around a moving laser, from the heat equation by finite differences.

    The laser puts its heat into a body that is wider and deeper than the Material, and
    the heat spreads from there. Unlike in ``RosenthalTemperature``, the metal cools
    after a scan, tracks warm each other, the beam has a size, and melting can take up
    latent heat, which freezing gives back.

    Parameters
    ----------
    laser_path : LaserPath
        Position and power of the laser. Its height is that of the surface.
    time_step : float
        Longest time between two temperatures that are given, in s. The heat equation
        is solved with shorter steps if it needs them.
    beam_radius : float, optional
        In m. The heat goes in as exp(-2 * (distance / beam_radius)**2), as in the
        convolution models. Needed without a ``beam_shape``.
    beam_depth : float, optional
        As the radius, but for the depth below the surface. By default the same as the
        radius, as in the convolution models. With 0 the heat goes in at the surface,
        which gives about twice the peak temperature.
    conductivity : float, default 10.0
        Thermal conductivity in W/(m K). The default is a round number, not the
        property of an alloy, as are the next two.
    volumetric_specific_heat : float, default 2.0e6
        In J/(m^3 K).
    absorptivity : float, default 0.5
        Fraction of the laser power that heats the metal.
    initial_temperature : float, default 300.0
        In K.
    heat_of_fusion : float, default 0
        Latent heat in J/m^3. It is taken up evenly between the solidus and the
        liquidus temperature.
    solidus_temperature, liquidus_temperature : float, optional
        In K. Needed with a ``heat_of_fusion``. The liquidus temperature is also needed
        with a ``column_share``.
    cooling_time : float, default 0
        Time in s for which the metal cools after the end of the path.
    margin : float, optional
        How far the body goes on outside of the Material, at its four sides and below,
        in m. By default as far as the laser goes and the heat spreads. With 0, the
        Material is all there is. Heat of the laser that would go in below the body is
        lost.
    device : {"cpu", "gpu"}, default "cpu"
        "gpu" needs CuPy.
    column_share : float, default 0
        Share of the heat that goes down a column under the laser, as a keyhole takes it
        there. See the notes.
    beam_shape : BeamShape, optional
        A beam that is not a round Gaussian, such as a flat top, a ring or a measured one,
        in place of the ``beam_radius``. See ``materialite.models.BeamShape``. Its
        ``radius`` is then the default of the ``beam_depth``.
    metal : Metal, optional
        In place of the ``conductivity``, ``volumetric_specific_heat``, ``heat_of_fusion``,
        ``solidus_temperature`` and ``liquidus_temperature``. It needs a
        ``heat_of_fusion``: give it 0 for a simulation without latent heat.
    beam : Beam, optional
        In place of the ``absorptivity``, ``beam_radius``, ``beam_depth``, ``column_share``
        and ``beam_shape``.

    Notes
    -----
    No heat leaves the body, by radiation, by evaporation or into a gas, so the metal
    under a small beam gets hotter than in truth. The properties are the same at all
    temperatures. The heat of fusion follows the temperature of a point and not its
    grain: liquid that is undercooled has given back a part of it already.

    A point of the Material has the temperature at its own position, and the surface is
    at the height of the laser, as in ``RosenthalTemperature``, or at the top of the
    Material if the laser is higher. Points above the surface are not there yet (NaN).
    When the laser moves up, the layers up to its new height appear at the initial
    temperature. A scan below all points of the Material is an error.

    The gaps between points are those of the Material inside of it. Outside of it, each
    is 1.3 times as long as the one before, so a wide margin costs little. Heat of a
    beam that falls beside a narrow body is lost.

    On a CPU it runs on the threads of Numba. To run two at once in one Python process,
    Numba needs its threading layer "tbb" or "omp": with "workqueue" it ends Python.

    **Keyholes.** A strong, narrow or slow laser boils a hole into the metal, and its heat
    arrives far below the surface. ``column_share`` is the share of the absorbed heat that
    goes in that way: as wide as the rest, but in a column that takes the place of
    ``beam_depth``. How deep the column of each scan goes comes from its power and speed,
    the beam radius and the liquidus temperature by the law of Gan et al. for keyholes
    (see ``materialite.models.keyhole``). They measured it on Ti-6Al-4V, aluminum 6061 and
    stainless steel 316. Take it as an effective depth and not as that of the keyhole:
    the heat fades with depth, and on the tracks on In718 below the depth of the law is
    1.5 to 2.4 times that of the whole melt pool.

    Where the law gives no more than ``beam_depth``, which by default is up to a keyhole
    number of 3.9, the heat goes in exactly as without a column. Warnings say when there
    is no full keyhole (below a number of 6), when the number is higher than any that was
    measured (38), and when a ``margin`` is too small for the column. With the default of
    0 there is no column, and a warning says when there should be one.

    Nothing boils here, so without a column the metal right under the laser gets hotter
    than its boiling point well before there is a full keyhole. On In718, with an
    absorptivity of 0.4 and the depth as the radius, the peak is about 1000 K times the
    keyhole number: near 3000 K at 3 and 5200 to 5900 K at 5.7. There is no warning from
    1.4 to 6, where Gan et al. speak of a transition. ``get_keyhole_number`` in
    ``materialite.models.keyhole`` gives the number of a track.

    The share and the absorptivity have to be found from measured melt pools. For the
    seven single tracks on bare In718 of NIST's AM Bench 2022 (AMB2022-03: 245 to 325 W,
    0.8 to 1.2 m/s, beam radii of 25 to 41 um), an absorptivity of 0.7 and a share of 0.6
    fit best, with 25 W/(m K), 5.2e6 J/(m^3 K), a liquidus of 1609 K and no latent heat.
    Fits to six of the tracks gave 0.68 to 0.73 and 0.56 to 0.61, and missed the depth of
    the seventh by 10 % at the mean and its width by 9 %. Without a column and with an
    absorptivity of 0.4 the depth is 55 % too small.

    ===============================  =============  =============  ===============
    Share 0.6, absorptivity 0.7      Depth          Width          Cooling rate
    ===============================  =============  =============  ===============
    In718, the tracks of the fit     -22 to +18 %   -10 to +18 %   1.6 to 2.3 times
    The same with latent heat        -29 to +5 %    -15 to +11 %   4.0 to 5.8 times
    In625, beam radius 50 um         -27 to +18 %   -7 to +7 %     1.5 to 1.6 times
    In625, beam radius 85 um         +86 to +110 %  +6 to +17 %
    ===============================  =============  =============  ===============

    The cooling rate is that of the surface in the 100 K below the solidus, as a multiple
    of the measured one. So the surface still cools too fast. Without a column it is 2.3
    to 3.6 times on the tracks on In718.

    The tracks on In625 (Lane et al., 2020) had no part in the fit. Those with the wide
    beam made no full keyhole (their numbers are 3.1 to 4.1), and a surface without one
    takes up less heat: 0.7 is too much there. With 0.4 their depths are off by -32 to
    +41 %, and there is no column. By the paper of Gan et al. (equation 6) the absorptivity
    rises with the power and stays below 0.7. In their measurements it is 0.12 to 0.67, so
    one value of 0.7 for all tracks lies just above those: it is a fit and not a property.
    Use the two numbers for keyholes only, and fit them again for another alloy, for
    powder or with latent heat: all of these tracks are on bare plates. The narrowest beam
    on In718 is the worst case, 22 % too shallow and 18 % too wide, and the widest is 18 %
    too deep.

    Against the exact solution for a moving beam without latent heat, the peak was off
    by this much. The melt had the right size to within 1.4 % in all of these cases.

    ======================  ======  ======  ======  ======
    Beam radius in points   2       3       4       6
    ======================  ======  ======  ======  ======
    Depth as the radius     +1.4 %  +1.0 %  +0.5 %  +0.2 %
    Depth 0                 -13 %   -5.0 %  -3.4 %  -1.8 %
    ======================  ======  ======  ======  ======

    The beam moves by at most half its radius in one step of the solver, which keeps the
    peak to within about 1 % where a fast beam meets a slow conductor.

    **Other beam shapes.** With a ``beam_shape`` each point gets the heat that falls on
    its own area, so none is lost between points. The law for keyholes was measured with
    round Gaussian beams. For another shape it takes the ``radius`` of the shape, and there
    is a warning if a ``column_share`` relies on it.

    Against the exact solutions for moving beams, 80 um wide and 40 um deep at 1 m/s: the
    error of the peak, and the largest error at any point as a part of the peak. Each is the
    worst of four places of the laser: on a point, and half a point beside it along x, along
    y and along both.

    ================================  ============  ============  ============
    Radius in points                  3             5             8
    ================================  ============  ============  ============
    Round Gaussian                    1.9, 2.2 %    0.7, 0.9 %    0.2, 0.3 %
    Flat top                          2.0, 2.3 %    0.8, 1.0 %    0.4, 0.5 %
    Ring, inner radius 0.6 of outer   3.9, 4.9 %    1.4, 2.2 %    0.7, 0.9 %
    Ring, inner radius 0.8 of outer   7.8, 7.8 %    2.2, 5.9 %    0.4, 1.6 %
    Ring, inner radius 0.9 of outer   7.2, 14.6 %   4.5, 6.4 %    0.9, 4.2 %
    Ring, inner radius 0.98 of outer  13.8, 21.5 %  5.2, 13.8 %   2.5, 9.1 %
    Ellipse 2:1, wide side across     3.6, 4.3 %    1.1, 1.5 %    0.4, 0.6 %
    Ellipse 3:1, turned by 30 deg     4.6, 4.6 %    1.5, 1.8 %    0.5, 0.7 %
    Ellipse 6:1, turned by 30 deg     5.1, 5.1 %    2.6, 2.7 %    0.7, 1.1 %
    ================================  ============  ============  ============

    The radius is the outer one of a ring and the wide one of an ellipse. What counts is how
    many points there are across the finest part of the beam. There is a warning when the
    spacing is more than 2.5 times the ``finest`` of the shape, as in all cases here with an
    error above 5.1 %.

    Examples
    --------
    One track. The solidus and liquidus temperatures are round numbers, as are the
    other properties.

    >>> from materialite import Material
    >>> from materialite.hot_swap import FiniteDifferenceTemperature
    >>> from materialite.models import LaserPath
    >>> material = Material(dimensions=[30, 20, 12], spacing=[5e-6, 5e-6, 5e-6])
    >>> path = LaserPath.single_line_scan(
    ...     start=[3e-5, 5e-5, 55e-6], end=[1.2e-4, 5e-5, 55e-6], velocity=0.5, power=25
    ... )
    >>> source = FiniteDifferenceTemperature(
    ...     path,
    ...     time_step=5e-6,
    ...     beam_radius=25e-6,
    ...     heat_of_fusion=1.5e9,
    ...     solidus_temperature=1500.0,
    ...     liquidus_temperature=1600.0,
    ...     cooling_time=1e-3,
    ... )
    >>> for time, temperature in source.get_temperatures(material):
    ...     hottest = temperature.max()
    >>> bool(hottest < 1500.0)
    True
    """

    @takes_metal_and_beam(
        metal={
            name: name
            for name in (
                "conductivity",
                "volumetric_specific_heat",
                "heat_of_fusion",
                "solidus_temperature",
                "liquidus_temperature",
            )
        },
        beam=BEAM_ARGUMENTS,
    )
    def __init__(
        self,
        laser_path,
        time_step,
        beam_radius=None,
        beam_depth=None,
        conductivity=10.0,
        volumetric_specific_heat=2.0e6,
        absorptivity=0.5,
        initial_temperature=300.0,
        heat_of_fusion=0.0,
        solidus_temperature=None,
        liquidus_temperature=None,
        cooling_time=0.0,
        margin=None,
        device="cpu",
        column_share=0.0,
        beam_shape=None,
    ):
        beam_radius = get_beam_radius(beam_radius, beam_shape)
        for name, value in {
            "time_step": time_step,
            "beam_radius": beam_radius,
            "conductivity": conductivity,
            "volumetric_specific_heat": volumetric_specific_heat,
        }.items():
            if not 0 < value < np.inf:
                raise ValueError(f"{name} must be a number above zero.")
        beam_depth = beam_radius if beam_depth is None else beam_depth
        for name, value in {
            "beam_depth": beam_depth,
            "heat_of_fusion": heat_of_fusion,
            "cooling_time": cooling_time,
            "margin": 0.0 if margin is None else margin,
        }.items():
            if not 0 <= value < np.inf:
                raise ValueError(f"{name} must be a number of zero or above.")
        if heat_of_fusion > 0 and (
            solidus_temperature is None
            or liquidus_temperature is None
            or not -np.inf < solidus_temperature < liquidus_temperature < np.inf
        ):
            raise ValueError(
                "A heat of fusion needs a solidus temperature and a liquidus "
                "temperature above it, and both must be finite."
            )
        check_column_share(column_share)
        if column_share > 0 and (
            liquidus_temperature is None
            or not initial_temperature < liquidus_temperature < np.inf
        ):
            raise ValueError(
                "A column_share needs a liquidus temperature above the initial one."
            )
        check_column_of_shape(column_share, beam_shape, stacklevel=3)
        warn_of_heat_per_mass(volumetric_specific_heat, heat_of_fusion, stacklevel=3)
        if np.any(np.diff(laser_path.start_positions[:, 2]) < 0):
            raise ValueError("The laser must not move down from one scan to the next.")
        if np.any(laser_path.start_positions[:, 2] != laser_path.end_positions[:, 2]):
            raise ValueError("The laser must stay at one height during a scan.")
        self.laser_path = laser_path
        self.time_step = time_step
        self.beam_radius = beam_radius
        self.beam_depth = beam_depth
        self.conductivity = conductivity
        self.volumetric_specific_heat = volumetric_specific_heat
        self.absorptivity = absorptivity
        self.initial_temperature = initial_temperature
        self.heat_of_fusion = heat_of_fusion
        self.solidus_temperature = solidus_temperature
        self.liquidus_temperature = liquidus_temperature
        self.cooling_time = cooling_time
        self.margin = margin
        self.device = check_device(device)
        self.column_share = column_share
        self.beam_shape = beam_shape

    def get_temperatures(self, material):
        """Give each time and the temperature of every point at that time, in turn."""
        path = self.laser_path
        body = self._make_body(material)
        self._check_columns(body)
        time = path.start_times[0]
        is_first = True
        for scan in range(path.n_scans):
            start, end = path.start_times[scan], path.end_times[scan]
            if start > time:
                yield from self._go_on(body, time, start)
            body.add_layers_up_to(path.start_positions[scan][2])
            if is_first:
                yield start, body.get_temperature()
                is_first = False
            yield from self._go_on(body, start, end, scan, body.columns[scan])
            time = end
        if self.cooling_time > 0:
            yield from self._go_on(body, time, time + self.cooling_time)

    def _go_on(self, body, start, end, scan=None, column=None):
        """From one time to the next, with the laser on one scan or off."""
        number = max(int(np.ceil((end - start) / self.time_step - 1.0e-9)), 1)
        times = np.linspace(start, end, number + 1)
        path = self.laser_path
        longest = body.longest_step
        if scan is not None:
            way = path.end_positions[scan] - path.start_positions[scan]
            length = np.linalg.norm(way)
            if length > 0:
                shape = self.beam_shape
                move = 0.5 * self.beam_radius if shape is None else shape.detail
                longest = min(longest, move * (end - start) / length)
        for before, after in zip(times[:-1], times[1:]):
            parts = np.linspace(
                before,
                after,
                int(np.ceil((after - before) / longest - 1.0e-9)) + 1,
            )
            for low, high in zip(parts[:-1], parts[1:]):
                if scan is None:
                    body.take_step(high - low)
                    continue
                share = (0.5 * (low + high) - start) / (end - start)
                position = path.start_positions[scan] + share * way
                body.take_step(high - low, position, path.powers[scan], column)
            yield float(after), body.get_temperature()

    def _get_column_depths(self):
        """How deep the column of each scan goes, in m."""
        path = self.laser_path
        if self.liquidus_temperature is None:
            return np.full(path.n_scans, self.beam_depth)
        lengths = np.linalg.norm(path.end_positions - path.start_positions, axis=1)
        return get_column_depths(
            np.asarray(path.powers) * self.absorptivity,
            lengths / (np.asarray(path.end_times) - np.asarray(path.start_times)),
            self.column_share,
            self.beam_depth,
            self.beam_radius,
            self.conductivity,
            self.volumetric_specific_heat,
            self.liquidus_temperature - self.initial_temperature,
            is_round=self.beam_shape is None,
            stacklevel=4,
        )

    def _check_columns(self, body):
        """Warn if the columns go on below the body, where their heat is lost."""
        path = self.laser_path
        energies = np.asarray(path.powers) * (path.end_times - path.start_times)
        deep = (body.columns > self.beam_depth) & (energies > 0)
        if self.column_share == 0 or not np.any(deep):
            return
        reach = body.get_depth(path.start_positions[deep, 2])
        lost = 2 * ndtr(-2 * reach / body.columns[deep])
        lost = self.column_share * np.sum(energies[deep] * lost) / np.sum(energies)
        if lost > 0.01:
            warnings.warn(
                f"{lost:.0%} of the heat of the laser goes in below the body and is lost, "
                "because the column of heat is deeper than the body. Use a larger margin, "
                f"or leave margin out: the column goes {body.columns.max() * 1e6:.0f} um deep.",
                stacklevel=3,
            )

    def _check_spacing(self, spacing):
        """Warn if the points are too far apart to show the beam."""
        finest = self.beam_shape.finest
        if spacing > 2.5 * finest:
            warnings.warn(
                "The points are too far apart for the finest parts of this beam_shape, such "
                "as the walls of a ring. The temperature near the laser can be off by over "
                "5 % of the peak, and by about 20 % for a very thin ring. Use a spacing of "
                f"{2.5 * finest * 1e6:.2g} um or less.",
                stacklevel=4,
            )

    def _make_body(self, material):
        path = self.laser_path
        columns = self._get_column_depths()
        positions = [
            np.unique(np.asarray(material.extract(axis), dtype=float)) for axis in "xyz"
        ]
        margins = np.zeros((3, 2))
        if self.beam_shape is not None:
            self._check_spacing(np.asarray(material.spacing, dtype=float)[:2].max())
        if self.margin is not None:
            margins[:] = self.margin
        else:
            duration = path.end_times[-1] - path.start_times[0] + self.cooling_time
            diffusivity = self.conductivity / self.volumetric_specific_heat
            # Heat that comes back from this far is exp(-9) of what went there
            size = self.beam_radius
            if self.beam_shape is not None:
                size = max(size, self.beam_shape.extent)
            spread = 3 * np.sqrt(diffusivity * duration) + size
            ends = np.concatenate([path.start_positions, path.end_positions])
            for axis, x in enumerate(positions):
                margins[axis, 0] = max(x[0] - ends[:, axis].min(), 0) + spread
                margins[axis, 1] = max(ends[:, axis].max() - x[-1], 0) + spread
            if self.column_share > 0:
                # Only exp(-8) of the heat at the surface is left at twice the depth
                margins[2, 0] += 2 * columns.max()
        margins[2, 1] = 0.0
        return _Body(self, positions, material.spacing, margins, columns)


class _Body:
    """The metal of the Material and around it, and the heat in it."""

    def __init__(self, source, positions, spacing, margins, columns):
        self.source = source
        #: Depth in m of the column of heat of each scan
        self.columns = columns
        self.xp = xp = get_array_module(source.device)
        nodes, inside = zip(*map(_extend, positions, spacing, margins))
        self._nodes = nodes
        self._spacing = np.asarray(spacing, dtype=float)
        self._inside = inside
        self._num_points = tuple(len(x) for x in positions)
        shape = tuple(len(x) for x in nodes)
        self.initial_heat = float(self._get_heat(source.initial_temperature))
        self.heat = xp.full(shape, self.initial_heat)
        # On the GPU the temperature of each point, on the CPU room for the work of a step
        self._temperature = xp.zeros(shape)
        self._set_height(0)

    def _set_height(self, num_layers):
        """The body ends at this many layers from below."""
        self.num_layers = num_layers
        nodes = [*self._nodes[:2], self._nodes[2][:num_layers]]
        self._edges = [
            np.concatenate([x[:1], 0.5 * (x[1:] + x[:-1]), x[-1:]]) for x in nodes
        ]
        # One point alone stands for metal as thick as the spacing, or for half of that
        # if it is the lowest of several layers and the next is still to come
        for axis, x in enumerate(nodes):
            if len(x) == 1:
                width = self._spacing[axis] / (2 if len(self._nodes[axis]) > 1 else 1)
                low = x[0] - width * (1.0 if axis == 2 else 0.5)
                self._edges[axis] = np.array([low, low + width])
        self.widths = [np.diff(edges) for edges in self._edges]
        self._gaps = [np.diff(x) for x in nodes]
        fastest = 0.0
        for gaps, widths in zip(self._gaps, self.widths):
            if len(gaps):
                rate = np.append(1 / gaps, 0) + np.append(0, 1 / gaps)
                fastest += (rate / widths).max()
        source = self.source
        diffusivity = source.conductivity / source.volumetric_specific_heat
        self.longest_step = 1 / (diffusivity * fastest) if fastest else np.inf
        self._conductances = [
            self._along(axis, source.conductivity / gaps)
            for axis, gaps in enumerate(self._gaps)
        ]
        self._per_width = [
            self._along(axis, 1 / w) for axis, w in enumerate(self.widths)
        ]

    def get_depth(self, heights):
        """How much metal there is below the laser at some heights, in m."""
        nodes = self._nodes[2]
        if len(nodes) == 1:
            return np.full(len(heights), self._spacing[2])
        return np.clip(heights, nodes[0], nodes[-1]) - nodes[0]

    def _along(self, axis, values):
        shape = [1, 1, 1]
        shape[axis] = -1
        return self.xp.asarray(values).reshape(shape)

    def _get_heat(self, temperature):
        """Heat content in J/m^3, from 0 K, for the initial temperature."""
        source = self.source
        heat = source.volumetric_specific_heat * temperature
        if source.heat_of_fusion > 0:
            low, high = source.solidus_temperature, source.liquidus_temperature
            part = np.clip((temperature - low) / (high - low), 0, 1)
            heat = heat + source.heat_of_fusion * part
        return heat

    def add_layers_up_to(self, height):
        """New metal at the initial temperature, up to the height of the laser."""
        tolerance = (
            1.0e-6 * np.ptp(self._nodes[2][-2:]) if len(self._nodes[2]) > 1 else 0
        )
        number = int(np.sum(self._nodes[2] <= height + tolerance))
        if number <= self._inside[2].start:
            raise ValueError(
                "A scan of the laser is below the Material. Take a deeper Material, or "
                "leave the scan out of the path, and then the metal above misses its heat."
            )
        if number <= self.num_layers:
            return
        old_number, old_widths = self.num_layers, (
            self.widths[2] if self.num_layers else 0
        )
        self._set_height(number)
        if old_number > 0:
            # The point that was at the surface now stands for metal on both sides
            top = old_number - 1
            share = old_widths[top] / self.widths[2][top]
            heat = self.heat[:, :, top]
            heat[:] = share * heat + (1 - share) * self.initial_heat

    def get_total_heat(self):
        """Heat in J that the body has more than at the initial temperature."""
        x, y, z = (self.xp.asarray(w) for w in self.widths)
        more = self.heat[:, :, : self.num_layers] - self.initial_heat
        return float(self.xp.einsum("xyz,x,y,z->", more, x, y, z))

    def get_temperature(self):
        """Temperature of the points of the Material, NaN where there is none yet."""
        x, y, z = self._inside
        if self.xp is np:
            new = np.empty(self._num_points)
            args = self.num_layers, *self._get_latent_heat()
            with threads_for(new.size):
                _get_temperature_of(self.heat, new, x.start, y.start, z.start, *args)
            return new.reshape(-1)
        temperature = self._update_temperature()[x, y, z.start :]
        new = self.xp.full(self._num_points, np.nan)
        new[:, :, : temperature.shape[2]] = temperature
        return new.reshape(-1)

    def _get_latent_heat(self):
        """What the loops need to get a temperature from a heat content."""
        source = self.source
        low, high = 0.0, np.inf
        if source.heat_of_fusion > 0:
            low = self._get_heat(source.solidus_temperature)
            high = self._get_heat(source.liquidus_temperature)
        return (
            float(low),
            float(source.heat_of_fusion / (high - low)),
            float(source.heat_of_fusion),
            float(source.volumetric_specific_heat),
        )

    def _update_temperature(self):
        """The temperature of the whole body, on the GPU."""
        args = self.num_layers, *self._get_latent_heat()
        _run_on_gpu("_get_temperature_of", self.heat, self._temperature, *args)
        return self._temperature[:, :, : self.num_layers]

    def take_step(self, duration, position=None, power=0.0, column=None):
        """Let heat flow for a time, and add that of a laser at a position, a share of
        it in a column of some depth."""
        across = [duration * each.ravel() for each in self._conductances]
        per_width = [each.ravel() for each in self._per_width]
        args = self.heat, self._temperature
        if self.xp is np:
            # The results do not depend on the number of threads
            with threads_for(self.heat.size):
                latent = nb.get_num_threads(), *self._get_latent_heat()
                _let_heat_flow(*args, *latent, *across, *per_width)
        else:
            self._update_temperature()
            _run_on_gpu("_let_heat_flow", *args, *across, *per_width)
        if position is not None and power != 0:
            source = self.source
            energy = duration * power * source.absorptivity
            share = source.column_share
            # A column that is no deeper than the rest is the same as no column
            if share > 0 and column > source.beam_depth:
                self._add_beam(share * energy, position, column)
                energy *= 1 - share
            self._add_beam(energy, position, source.beam_depth)

    def _add_beam(self, energy, position, depth):
        """Each point gets the heat that falls into the volume around it."""
        source = self.source
        radii = [source.beam_radius, source.beam_radius, depth]
        shape = source.beam_shape
        places, shares = [], []
        for axis in range(3) if shape is None else [2]:
            edges = self._edges[axis]
            if axis == 2:
                center, above = edges[-1], 2.0
            else:
                center, above = position[axis], 1.0
            if radii[axis] > 0:
                inside = np.diff(ndtr(2 * (edges - center) / radii[axis])) * above
            else:
                inside = np.zeros(len(edges) - 1)
                inside[-1] = 1.0
            near = np.flatnonzero(inside > 1.0e-9)
            if len(near) == 0:
                return  # The laser is outside of the body
            place = slice(near[0], near[-1] + 1)
            places.append(place)
            shares.append(self._along(axis, inside[place] / self.widths[axis][place]))
        if shape is not None:
            self._add_shape(shape, energy, position, places[0], shares[0])
            return
        x, y, z = shares
        self.heat[tuple(places)] += (energy * x) * y * z

    def _add_shape(self, shape, energy, position, layers, z):
        """The heat of a beam with a shape, with what each layer gets of it."""
        places, edges = [], []
        for axis in range(2):
            away = self._edges[axis] - position[axis]
            low = max(np.searchsorted(away, -shape.extent, side="right") - 1, 0)
            high = np.searchsorted(away, shape.extent)
            if len(away[low : high + 1]) < 2:
                return  # The laser is outside of the body
            places.append(slice(low, min(high, len(away) - 1)))
            edges.append(away[low : high + 1])
        shares = energy * shape.get_shares(*edges)
        shares /= np.diff(edges[0])[:, None] * np.diff(edges[1])
        self.heat[(*places, layers)] += self.xp.asarray(shares)[:, :, None] * z


@nb.njit(cache=True, parallel=True)
def _get_temperature_of(
    heat,
    temperature,
    start_x,
    start_y,
    start_z,
    num_layers,
    solidus_heat,
    share,
    heat_of_fusion,
    heat_capacity,
):
    """Fill in the temperature of the points of the Material, NaN above the body.

    The Material starts at these three numbers in the body, which ends at num_layers.
    """
    latent = solidus_heat, share, heat_of_fusion, heat_capacity
    num_x, num_y, num_z = temperature.shape
    num_there = max(num_layers - start_z, 0)
    for i in nb.prange(num_x):
        for j in range(num_y):
            total = heat[start_x + i, start_y + j, start_z:num_layers]
            result = temperature[i, j]
            _fill_in_line(total, result[:num_there], *latent)
            result[num_there:] = np.nan


@nb.njit(cache=True)
def _fill_in_line(
    heat, temperature, solidus_heat, share, heat_of_fusion, heat_capacity
):
    """Fill in the temperature for each heat content, with latent heat.

    A point has taken up the part ``share`` of its heat above that at the solidus, up to
    the whole heat of fusion.
    """
    for k in range(len(temperature)):
        latent = (heat[k] - solidus_heat) * share
        latent = min(max(latent, 0.0), heat_of_fusion)
        temperature[k] = (heat[k] - latent) / heat_capacity


@nb.njit(cache=True)
def _fill_in_slice(
    heat, temperature, num_layers, solidus_heat, share, heat_of_fusion, heat_capacity
):
    latent = solidus_heat, share, heat_of_fusion, heat_capacity
    for j in range(len(heat)):
        _fill_in_line(heat[j, :num_layers], temperature[j, :num_layers], *latent)


@nb.njit(cache=True)
def _find_room(i, start, end):
    """Where the temperature of slice i is kept, in a part of the body from start to end.

    The first and the last slice of a part have a place of their own, as the parts beside
    it read them. Those in between take turns in three places, which is as many as are
    needed at once.
    """
    if i <= start or i >= end - 1:
        return i
    return start + 1 + (i - start - 1) % 3


@nb.njit(cache=True, parallel=True)
def _let_heat_flow(
    heat,
    room,
    num_parts,
    solidus_heat,
    share,
    heat_of_fusion,
    heat_capacity,
    over_x,
    over_y,
    over_z,
    per_width_x,
    per_width_y,
    per_width_z,
):
    """Change the heat of each point by what flows to and from its six neighbors.

    over_x, over_y and over_z are what flows over each gap for 1 K between its two
    points, in J/m^2. There are as many layers as there are widths along z. The terms
    are added in the order x, y, z, as on the GPU, so rounding is the same.

    The body is cut along x into parts, one for each thread. A thread gets the temperature
    of a slice just before it is needed, so that it is still in the cache, and goes
    through the memory once. ``room`` has the shape of heat, and what was in it is lost.
    """
    num_x, num_y, num_z = len(per_width_x), len(per_width_y), len(per_width_z)
    latent = solidus_heat, share, heat_of_fusion, heat_capacity
    num_parts = min(num_parts, num_x)
    # What the parts need of each other, before any heat changes
    for part in nb.prange(num_parts):
        start, end = part * num_x // num_parts, (part + 1) * num_x // num_parts
        _fill_in_slice(heat[start], room[start], num_z, *latent)
        if end - 1 > start:
            _fill_in_slice(heat[end - 1], room[end - 1], num_z, *latent)
    for part in nb.prange(num_parts):
        start, end = part * num_x // num_parts, (part + 1) * num_x // num_parts
        for i in range(start, end):
            # Past the ends of the body these are not used
            before = room[max(_find_room(i - 1, start, end), 0)]
            middle = room[_find_room(i, start, end)]
            after = room[min(_find_room(i + 1, start, end), num_x - 1)]
            if i + 1 < end - 1:
                _fill_in_slice(heat[i + 1], after, num_z, *latent)
            for j in range(num_y):
                # One line of points along z. Each loop over it is simple enough for the
                # compiler to do several points at once
                here = middle[j, :num_z]
                total = heat[i, j, :num_z]
                if i < num_x - 1:
                    there, over, per_width = after[j], over_x[i], per_width_x[i]
                    for k in range(num_z):
                        total[k] += (there[k] - here[k]) * over * per_width
                if i > 0:
                    there, over, per_width = before[j], over_x[i - 1], per_width_x[i]
                    for k in range(num_z):
                        total[k] -= (here[k] - there[k]) * over * per_width
                if j < num_y - 1:
                    there, over, per_width = middle[j + 1], over_y[j], per_width_y[j]
                    for k in range(num_z):
                        total[k] += (there[k] - here[k]) * over * per_width
                if j > 0:
                    there, over = middle[j - 1], over_y[j - 1]
                    per_width = per_width_y[j]
                    for k in range(num_z):
                        total[k] -= (here[k] - there[k]) * over * per_width
                for k in range(num_z - 1):
                    total[k] += (here[k + 1] - here[k]) * over_z[k] * per_width_z[k]
                for k in range(1, num_z):
                    flow = (here[k] - here[k - 1]) * over_z[k - 1]
                    total[k] -= flow * per_width_z[k]


# The same for a GPU, one thread for each point and one loop after the other. They do the
# same operations in the same order, without fused multiply-add, so the numbers are the same
_GPU_CODE = r"""
#define POINT(num_z) \
    const long long at = (long long)blockIdx.x * blockDim.x + threadIdx.x; \
    const int k = at % (num_z); \
    const int j = at / (num_z) % num_y; \
    const long long i = at / (num_z) / num_y; \
    if (i >= num_x) return; \
    const long long here = (i * num_y + j) * pitch + k;

extern "C" __global__ void _get_temperature_of(
    const double* heat, double* temperature, int num_x, int num_y, int pitch,
    int num_layers, double solidus_heat, double share, double heat_of_fusion,
    double heat_capacity)
{
    POINT(num_layers)
    double latent = (heat[here] - solidus_heat) * share;
    // In this order a NaN stays one
    latent = latent < 0.0 ? 0.0 : latent;
    latent = latent > heat_of_fusion ? heat_of_fusion : latent;
    temperature[here] = (heat[here] - latent) / heat_capacity;
}

extern "C" __global__ void _let_heat_flow(
    double* heat, const double* temperature, int num_x, int num_y, int pitch, int num_z,
    const double* over_x, const double* over_y, const double* over_z,
    const double* per_width_x, const double* per_width_y, const double* per_width_z)
{
    POINT(num_z)
    const double* t = temperature + here;
    const long long x = (long long)num_y * pitch, y = pitch;
    double total = heat[here];
    if (i < num_x - 1) total += (t[x] - t[0]) * over_x[i] * per_width_x[i];
    if (i > 0) total -= (t[0] - t[-x]) * over_x[i - 1] * per_width_x[i];
    if (j < num_y - 1) total += (t[y] - t[0]) * over_y[j] * per_width_y[j];
    if (j > 0) total -= (t[0] - t[-y]) * over_y[j - 1] * per_width_y[j];
    if (k < num_z - 1) total += (t[1] - t[0]) * over_z[k] * per_width_z[k];
    if (k > 0) total -= (t[0] - t[-1]) * over_z[k - 1] * per_width_z[k];
    heat[here] = total;
}
"""
_GPU_BLOCK = 256
_compiled = {}


def _run_on_gpu(name, heat, temperature, *args):
    """Run one of the two loops on the GPU that the heat is on."""
    cp = get_cupy()
    if name not in _compiled:
        module = cp.RawModule(code=_GPU_CODE, options=("--fmad=false",))
        _compiled[name] = module.get_function(name)
    num_x, num_y, pitch = heat.shape
    if name == "_let_heat_flow":
        num_z = len(args[-1])
    else:
        num_z, *args = args
    num_blocks = -(-num_x * num_y * num_z // _GPU_BLOCK)
    sizes = (np.int32(n) for n in (num_x, num_y, pitch, num_z))
    _compiled[name]((num_blocks,), (_GPU_BLOCK,), (heat, temperature, *sizes, *args))


def _extend(positions, spacing, margins):
    """Points along one direction with those outside of the Material, and its own."""
    sides = []
    for margin in margins:
        gaps, reach = [], 0.0
        while reach < margin * (1 - 1.0e-9):
            gaps.append(_STRETCH ** (len(gaps) + 1) * float(spacing))
            reach += gaps[-1]
        sides.append(np.cumsum(gaps))
    low, high = sides
    nodes = np.concatenate([positions[0] - low[::-1], positions, positions[-1] + high])
    return nodes, slice(len(low), len(low) + len(positions))

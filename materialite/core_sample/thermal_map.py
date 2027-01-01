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

"""The conditions of solidification at every point of a part."""

import warnings
from collections import deque
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from numba import get_num_threads, njit, prange
from scipy.ndimage import binary_dilation

from materialite.core_sample.heat import HeatGrid, Patch
from materialite.core_sample.scan import cut_line, get_solid
from materialite.models.beam_shape import check_column_of_shape, get_beam_radius
from materialite.models.keyhole import check_column_share, get_column_depths
from materialite.models.metal_and_beam import (
    BEAM_ARGUMENTS,
    takes_metal_and_beam,
    warn_of_heat_per_mass,
)
from materialite.models.model import Model
from materialite.tensor import Vector

# What is known of a point so far, one column for each
(
    _RISE,
    _LIQUID,
    _MELTS,
    _PREHEAT,
    _TIME,
    _RATE,
    _GX,
    _GY,
    _GZ,
    _REHEATS,
    _HOT,
    _LOWEST,
) = range(12)


class ThermalMap(Model):
    """
    Give each point of a part the conditions under which it solidified, from its shape
    and the path of the laser over all of its layers.

    Heat conduction with constant properties, in the shape of the part: heat does not
    leave through its sides or its underside, where there is powder, so thin walls and
    overhangs get hotter than the inside of a block. The part stands on a base plate
    that takes the heat away. What one layer leaves behind is there when the next one
    is scanned.

    Parameters
    ----------
    laser_path : LaserPath
        The scans of all layers, in m and s, from the bottom up, such as from
        ``scan_layers``. A scan belongs to the layer of points at its height, or less
        than one spacing below. Its heat goes in at the top of that layer.
    liquidus_temperature : float
        In K.
    conductivity : float
        Thermal conductivity in W/(m K).
    heat_capacity : float
        Per volume, in J/(m^3 K): the specific heat times the density.
    absorptivity : float
        Fraction of the laser power that heats the material.
    beam_radius : float, optional
        Distance from the axis of the beam in m at which its intensity is 1/e^2 of that
        in the middle. Needed without a ``beam_shape``.
    beam_depth : float, optional
        The same for the heat below the surface: how deep it goes in. By default, the
        beam radius.
    initial_temperature : float, default 300.0
        Temperature in K of the base plate and of new powder.
    reheat_temperature : float, default 1000.0
        In K. Times above it are counted after the last solidification.
    layers_above : int, default 5
        A point is watched while its own layer is scanned and this many layers after it.
    plate_margin : float, default 5e-3
        How far the base plate goes on around the part, in m.
    plate_thickness : float, default 10e-3
        In m. The plate keeps the initial temperature at its bottom.
    end_time : float, optional
        Time in s after the last scan in which the points are still watched. By default,
        the longest pause between two layers, or 1 s for a single layer.
    column_share : float, default 0
        Share of the heat that goes down a column under the laser, as a keyhole takes it
        there. See the notes.
    beam_shape : BeamShape, optional
        A beam that is not a round Gaussian, such as a flat top, a ring or a measured one,
        in place of the ``beam_radius``. See ``materialite.models.BeamShape``. Its
        ``radius`` is then the default of the ``beam_depth``.
    metal : Metal, optional
        In place of the ``liquidus_temperature``, ``conductivity`` and ``heat_capacity``.
        Latent heat is left out.
    beam : Beam, optional
        In place of the ``absorptivity``, ``beam_radius``, ``beam_depth``, ``column_share``
        and ``beam_shape``.

    Notes
    -----
    The Material is the part: its field "solid" is above 0 where there is metal, and
    without the field there is metal everywhere. Each point is a box of metal, one
    layer high, and its conditions are those in the middle of it.

    The returned Material has these new fields. All but the melt count are NaN where a
    point never solidified, and outside of the metal.

    - ``thermal_gradient``: Vector. Gradient in K/m at the last solidification, from
      cold to hot.
    - ``front_speed``: speed in m/s of the liquidus isotherm then.
    - ``last_cooling_rate``: in K/s then. It is the product of the two.
    - ``solidification_time``: in s, by the clock of the laser path.
    - ``melt_count``: number of times the point was liquid.
    - ``preheat``: lowest temperature in K between the start of the pass that melted the
      point for the last time and that melting. Scans that go on from one to the next
      without a stop are one pass.
    - ``reheat_count``: number of times that the point got hotter than the reheat
      temperature again after it had solidified for the last time.
    - ``time_hot``: time in s above the reheat temperature after that.

    ``thermal_gradient``, ``front_speed`` and ``melt_count`` are those of
    ``SolidificationConditions``, which calculates every temperature of a whole block
    instead. ``FrontMorphology`` takes either.

    A map runs on the threads of Numba, and on as many others beside them. So up to twice
    the number set with ``numba.set_num_threads`` can be busy, and up to three times with
    the boxes of ``simulate_heat``. To run two maps at once in one Python process, Numba
    needs its threading layer "tbb" or "omp": with "workqueue" it ends Python.

    What is left out makes the numbers wrong in known ways. There is no latent heat, no
    melt flow and no evaporation: the melt gets far too hot, the front is too fast where
    it is fastest, and a deep keyhole pool is not described at all unless
    ``column_share`` or ``beam_depth`` stands in for it. Powder does not conduct, and
    nothing radiates. Metal of a layer is there as soon as its first scan starts.
    Conductivity and heat capacity are the same at every temperature. Values from near
    the liquidus suit the melt pool, but heat that builds up over the layers leaves
    through colder metal, which in many alloys conducts half as well: then the real part
    gets hotter from layer to layer than the map says. Only the melt pools of single
    tracks have been compared with measurements, not a part. Use the map to compare places
    in a part, more than for the value at one of them.

    **Keyholes.** ``column_share`` is the share of the absorbed heat that goes down a
    column, whose effective depth comes from the power and speed of each scan, the beam
    radius and the liquidus temperature by a law for keyholes. A share of 0.6 with an
    absorptivity of 0.7 fits single tracks on bare plates of In718. These two numbers are
    for keyholes only: where the laser makes none (a keyhole number below 6) the metal
    absorbs less, and they make the melt pool about twice too deep. They have to be fitted
    again for another alloy or for powder, and the law itself was measured on Ti-6Al-4V,
    aluminum 6061 and stainless steel 316, on bare plates. See the notes of
    ``FiniteDifferenceTemperature`` in ``materialite.hot_swap`` for all the errors. Heat
    of the column goes no further down than the first gap in the metal, and the rest of it
    into the metal above. If the melt pool is deeper than ``layers_above`` layers, raise
    that number, or the lowest points that it melts are missed. Without a column there is
    a warning when there should be one. On those tracks the melt pools of the map are as
    deep and as wide as the ones there, to within its points of 10 by 10 um.

    New heat is followed on fine grids around the laser, with the shape of the metal
    there. When it has become as wide as two points of the part, it goes onto their grid.
    Walls, steps and overhangs follow from the points that are metal, and nothing in the
    method is fitted.

    How well it solves the heat equation: the error in temperature at the moment at which
    the map says that a point freezes, and in the gradient then, as a vector. For both,
    the range of the medians of the layers, and what nine of ten points stay under in the
    worst layer. In between is the median for the points that hang over powder alone.

    =======================================  ==============  ===========  ===========
    Case                                     Temperature     Over powder  Gradient
    =======================================  ==============  ===========  ===========
    Block, wall 0.3 mm thick, inner corner   5 to 6, 10 K                 1 to 2, 2 %
    Shelf over powder, layers of 40 um       4 to 17, 42 K   20 to 41 K   1 to 5, 16 %
    Sloped underside, layers of 40 um        4 to 17, 31 K   10 to 19 K   1 to 5, 25 %
    The same, Ti-6Al-4V                      9 to 23, 59 K   30 to 35 K   2 to 6, 23 %
    The same, AlSi10Mg                       13 to 21, 29 K  30 K         4 to 8, 20 %
    Shelf over powder, layers of 20 um       3 to 47, 57 K   53 K         1 to 5, 10 %
    Shelf, beam radius 60 um, layers 30 um   2 to 24, 57 K   55 K         2 to 5, 18 %
    =======================================  ==============  ===========  ===========

    These are against finite differences with 12.5 um between points, for spacings of 50 um
    in the plane, and lines scanned up to the edges. The slopes go out by one to four
    points in each layer, or by one in every other. The finite differences are a separate
    program that is not part of Materialite. In a block they are about 4 K too low
    themselves, which is most of the difference there. Against the exact solution, in a wall
    that ends with its plate, the map is within 1 K, and the gradient and cooling rate are
    within 1 %.

    Over powder the errors are those of the map, which is too hot there. They come from the
    heat that is left from earlier tracks and layers, on the grid of the part, whose points
    are as large as the steps of an overhang. So they get smaller with the spacing: with
    points three times closer, the medians on a slope of two points per layer and on the
    shelf with thin layers are 3 to 6 K. Points of a layer can be divided along z too: all
    of them come with the scan at their top, and a warning says so.

    Whether a point melts once more can hang on a few K. The melt count is that of the
    finite differences in 99 % of the points of blocks and walls and in 93 % or more of
    those of parts with overhangs, but in only 64 % for AlSi10Mg, where points melt about
    eight times. Mostly it is off by one, rarely by two or three. Preheat is 1 to 17 K off
    at the median. But where another pass is taken for the last one that melts a point, it
    is far off: by over 50 K at up to 6 % of the points (15 % for AlSi10Mg), and by 1240 K
    at most. In parts with overhangs up to 8 % of the points have a preheat within 100 K
    of the liquidus (half of them for AlSi10Mg).

    **Other beam shapes.** A ``beam_shape`` goes onto the same fine grids as the round
    beam. These get finer for a ring, across the narrow side of an ellipse or for a sharp
    picture, and slower with it: a track took about 3 times as long with a flat top as with
    the round beam, and 30 to 40 times as long with a ring, which depends on the machine.
    There is a warning from about 10 times on.

    Against the exact solutions for one track with beams of 80 um radius, 60 um deep, on a
    block with points of 50 by 50 by 40 um, the temperature at which points freeze is
    within 1 K and the gradient within 0.5 % for a flat top, a ring with an inner radius of
    0.6 of the outer one, and ellipses. Thinner rings are worse at single points, and how
    much depends on where the track is between the points. With inner radii of 0.8 and 0.9,
    2 of about 50 points melted that should have stayed below the liquidus, by up to about
    30 K. Next to the end of a track with 0.8 a point was off by 16 K, and with 0.9 the
    gradient was off by up to a third.

    The law for keyholes was measured with round Gaussian beams. For another shape it takes
    the ``radius`` of the shape, and there is a warning if a ``column_share`` relies on it.

    Not tested: heat that goes in much less deep than wide, such as a beam radius of 80 um
    with a depth of 20 um, and different spacings along x and y.

    Where the laser reaches over the edge of the metal, what happens to the heat beside
    it is a choice: the map gives it back to the metal as a mirror would. Where the middle
    of the beam is more than one point away from the metal of its layer, the heat is left
    out, with a warning.

    Examples
    --------
    A wall on a block of In718, six layers high. The constants stand in for curves: they
    are the values of the sheet of In718 near 1400 K (see ``load_sheet``).

    >>> from materialite import Box, Material
    >>> from materialite.core_sample import ThermalMap, scan_layers
    >>> spacing = [50e-6, 50e-6, 40e-6]
    >>> part = Material([40, 20, 6], origin=[25e-6, 25e-6, 20e-6], spacing=spacing)
    >>> part = part.create_uniform_field("solid", 1)
    >>> beside = Box([1e-3, None, None], [None, 3.5e-4, None])
    >>> part = part.insert_feature(beside, {"solid": 0})
    >>> path = scan_layers(part, power=250.0, speed=1.0, hatch_spacing=1e-4)
    >>> model = ThermalMap(
    ...     path,
    ...     liquidus_temperature=1609.0,
    ...     conductivity=25.0,
    ...     heat_capacity=8190.0 * 635.0,
    ...     absorptivity=0.4,
    ...     beam_radius=80e-6,
    ... )
    >>> part = part.run(model)
    >>> speed = part.extract("front_speed")
    """

    @takes_metal_and_beam(
        metal={
            "liquidus_temperature": "liquidus_temperature",
            "conductivity": "conductivity",
            "volumetric_specific_heat": "heat_capacity",
        },
        beam=BEAM_ARGUMENTS,
    )
    def __init__(
        self,
        laser_path,
        liquidus_temperature,
        conductivity,
        heat_capacity,
        absorptivity,
        beam_radius=None,
        beam_depth=None,
        initial_temperature=300.0,
        reheat_temperature=1000.0,
        layers_above=5,
        plate_margin=5e-3,
        plate_thickness=10e-3,
        end_time=None,
        column_share=0.0,
        beam_shape=None,
    ):
        beam_radius = get_beam_radius(beam_radius, beam_shape)
        beam_depth = beam_radius if beam_depth is None else beam_depth
        numbers = conductivity, heat_capacity, absorptivity, beam_radius, beam_depth
        if not all(0 < number < np.inf for number in numbers):
            raise ValueError(
                "The conductivity, heat capacity, absorptivity, beam radius and beam depth must be above zero, and finite."
            )
        if not -np.inf < initial_temperature < liquidus_temperature < np.inf:
            raise ValueError("The initial temperature must be below the liquidus.")
        if absorptivity > 1:
            raise ValueError(
                "The absorptivity is a fraction, so it must not be above 1."
            )
        if not np.isfinite(reheat_temperature):
            raise ValueError("The reheat temperature must be a number.")
        if not 0 < plate_thickness < np.inf:
            raise ValueError("The base plate must have a thickness.")
        if not (0 <= plate_margin < np.inf and 0 <= layers_above < np.inf):
            raise ValueError(
                "The plate margin and layers above must be finite and not negative."
            )
        if end_time is not None and not 0 <= end_time < np.inf:
            raise ValueError("The end time must not be negative.")
        check_column_share(column_share)
        check_column_of_shape(column_share, beam_shape, stacklevel=3)
        warn_of_heat_per_mass(heat_capacity, stacklevel=3)
        self.laser_path = laser_path
        self.liquidus_temperature = liquidus_temperature
        self.conductivity = conductivity
        self.heat_capacity = heat_capacity
        self.absorptivity = absorptivity
        self.beam_radius = beam_radius
        self.beam_depth = beam_depth
        self.initial_temperature = initial_temperature
        self.reheat_temperature = reheat_temperature
        self.layers_above = layers_above
        self.plate_margin = plate_margin
        self.plate_thickness = plate_thickness
        self.end_time = end_time
        self.column_share = column_share
        self.beam_shape = beam_shape

    # Width of the heat, in points of the part, with which it goes onto their grid
    _WIDTH = 2.0
    # The widest spacing of the fine grids, in widths of the new heat
    _FINE = 0.5
    # How far they go on around the path, in widths of the oldest heat in them. Keep it at
    # 3 or more: the heat stops at the edge, and closer by that shows in the temperature.
    _REACH = 3.0
    # Limits of the time step on them: how far the laser moves, in widths of its heat,
    # and the diffusivity times the step over the smallest of these widths squared
    _MOVE, _SPREAD = 0.25, 0.1
    # Time steps on the grid of the part for each stretch of the path, 3 or more
    _STEPS = 4
    # Stretches of the path for which their heat stays on a fine grid
    _STAY = 3
    # How much longer the time steps are on a fine grid that the laser has left
    _SLOWER = 4
    # What also follows the temperature, in the boxes of ``simulate_heat``
    _watchers = ()

    def run(self, material):
        solid = get_solid(material)
        spacing = np.asarray(material.spacing, dtype=float)
        layers, scans = self._get_layers(material, solid)
        diffusivity = self.conductivity / self.heat_capacity
        depths = self._get_column_depths(scans)
        shape = self.beam_shape
        source = np.array([self.beam_radius / 2, self.beam_depth / 2])
        widest, extent = source.max(), 0.0
        if shape is not None:
            source[0] = shape.detail
            widest, extent = max(shape.width, source[1]), shape.extent
        width = max(self._WIDTH * spacing.max(), 1.2 * source.max())
        # The last heat of a stretch has this width, or more, when all of it goes onto the
        # grid of the part
        wait = (width**2 - source.min() ** 2) / (2 * diffusivity)
        stretch = wait / (self._STAY - 1)
        oldest = np.sqrt(widest**2 + 2 * diffusivity * self._STAY * stretch)
        down = self._REACH * oldest
        reach = max(down, extent)
        column = None
        # Without a keyhole deeper than the rest everything is as without a column
        if self.column_share > 0 and depths.max() > self.beam_depth:
            scans = np.column_stack([scans, depths / 2])
            deepest = np.hypot(oldest, depths.max() / 2)
            down = self._REACH * deepest
            column = self.column_share, down
        # From the last scan of each layer to the first of the next
        pauses = [scans[first, 0] - scans[first - 1, 1] for _, first, _ in layers[1:]]
        self._check_pauses(pauses, self._STAY * stretch)
        speed = np.linalg.norm(scans[:, 4:6], axis=1).max()
        details = source[[0, 0]] if shape is None else shape.details
        parts, step = self._divide(source, spacing, speed, details)
        if shape is not None:
            self._check_time(parts, step, spacing, speed)
        # A multiple of both numbers of longer steps, and three of the longest at least
        count = max(self._STEPS * int(np.ceil(stretch / step / self._STEPS)), 12)
        strength = self.absorptivity / self.heat_capacity
        fine = tuple(source), strength, reach, parts, column, shape

        grid = HeatGrid(
            solid, spacing, diffusivity, self.plate_margin, self.plate_thickness,
            max(reach, down) + 2 * spacing.max(),
        )  # fmt: skip
        ids = np.argwhere(solid)
        ids = ids[np.argsort(ids[:, 2], kind="stable")]
        own = ids[:, 2]
        known = np.zeros((len(ids), _LOWEST + 1))
        known[:, _TIME] = np.nan
        limits = (
            self.liquidus_temperature - self.initial_temperature,
            self.reheat_temperature - self.initial_temperature,
        )

        end = self.end_time
        if end is None:
            end = max(pauses, default=1.0)
        end = max(end, 2 * wait)
        threads = get_num_threads()
        # The boxes have threads of their own, as the patches ahead would be in their way
        with ThreadPoolExecutor(threads) as pool, ThreadPoolExecutor(threads) as others:
            for number, (layer, first, last) in enumerate(layers):
                is_last = number == len(layers) - 1
                stop = scans[last - 1, 1] + end if is_last else scans[last, 0]
                grid.add_layers(layer + 1)
                begin = np.searchsorted(own, layer - self.layers_above)
                watched = slice(begin, np.searchsorted(own, layer, side="right"))
                self._scan_layer(
                    grid, scans[first:last], stop, ids[watched] + grid.offset,
                    known[watched], (stretch, count), fine, limits, pool, others,
                )  # fmt: skip
        return self._make_material(material, ids, known)

    def _divide(self, source, spacing, speed, details):
        """Into how many points of a fine grid a point of the part is divided along each
        axis, and the time step there. The details are how fine the beam is along x and
        y."""
        finest = np.array([*details, source[1]])
        parts = np.ceil(spacing / (self._FINE * finest) - 1e-9).astype(int)
        # Along the wide side of a beam the melt pool is still finer than the beam. So there
        # are as many parts as for the narrow side, up to three
        most = np.ceil(spacing[:2] / (self._FINE * min(details)) - 1e-9).astype(int)
        parts[:2] = np.maximum(parts[:2], np.minimum(most, 3))
        parts += 1 - parts % 2
        diffusivity = self.conductivity / self.heat_capacity
        step = self._SPREAD * source.min() ** 2 / diffusivity
        return parts, min(step, self._MOVE * source[0] / max(speed, 1e-300))

    def _check_time(self, parts, step, spacing, speed):
        """Warn if a beam has such fine parts that it takes much longer."""
        source = np.array([self.beam_radius / 2, self.beam_depth / 2])
        round_parts, round_step = self._divide(source, spacing, speed, source[[0, 0]])
        longer = np.prod(parts) / np.prod(round_parts) * round_step / step
        if longer > 10:
            warnings.warn(
                "This beam_shape has fine parts, which need fine grids and short time "
                f"steps. The map takes very roughly {longer:.0f} times as long as with a "
                "round Gaussian beam of the same size.",
                stacklevel=4,
            )

    def _get_column_depths(self, scans):
        """How deep the column of each scan goes, in m."""
        return get_column_depths(
            scans[:, 6] * self.absorptivity,
            np.linalg.norm(scans[:, 4:6], axis=1),
            self.column_share,
            self.beam_depth,
            self.beam_radius,
            self.conductivity,
            self.heat_capacity,
            self.liquidus_temperature - self.initial_temperature,
            is_round=self.beam_shape is None,
            stacklevel=3,
        )

    def _scan_layer(
        self, grid, scans, stop, ids, known, times, fine, limits, pool, others
    ):
        """Follow the heat from the first scan of a layer to that of the next."""
        stretch, count = times
        known[:, _RISE] = known[:, _LOWEST] = grid.rise[tuple(ids.T)]
        starts = _find_passes(scans)
        plan = self._plan(scans, stop, stretch)
        watchers = [
            w for w in self._watchers if w.start_layer(grid, fine[3], starts, others)
        ]

        def follow(number):
            """All of the time of the patch that starts with a stretch."""
            patch = Patch(grid, plan[number][2], *fine)
            inside, row = _find_inside(patch, ids)
            places = None
            if watchers:
                places = np.concatenate([w.find_places(patch) for w in watchers])
            values = []
            for time, length, _ in plan[number : number + self._STAY]:
                # Without the laser the temperature changes more slowly
                steps = count if patch.stop > time else count // self._SLOWER
                values.append(patch.follow(time, length, steps, ids[inside], places))
            patch.finish()
            return patch, row, values

        # What is on a patch does not depend on anything else, so the patches of the next
        # stretches go side by side, each on one thread, while the heat on the grid of the
        # part flows. Not all at once, for the memory. ``follow`` must never call a function
        # that Numba runs in parallel: the grid of the part does that at the same time, and
        # with the threading layer "workqueue" two at once end Python.
        ahead = max(24, 2 * get_num_threads())
        nexts = deque(n for n, (_, _, given) in enumerate(plan) if given is not None)
        # The number of the stretch with which each patch starts, and what it gives
        patches = {}
        for number, (time, length, _) in enumerate(plan):
            while nexts and nexts[0] < number + ahead:
                start = nexts.popleft()
                patches[start] = pool.submit(follow, start)
            old = np.empty((self._STEPS + 1, len(ids), 4))
            old[0] = grid.sample(ids)
            for watcher in watchers:
                watcher.add_old(grid)
            for n in range(self._STEPS):
                grid.spread(length / self._STEPS)
                old[n + 1] = grid.sample(ids)
                for watcher in watchers:
                    watcher.add_old(grid)
            # The places of patches that are not there stay empty
            new = [np.empty((count + 1, 0, 4))] * self._STAY
            rows = [np.full(len(ids), -1)] * self._STAY
            here = {n: each.result() for n, each in patches.items() if n <= number}
            for m, (n, (_, row, values)) in enumerate(here.items()):
                rows[m], new[m] = row, values[number - n]
            old_starts, new_starts = [
                _find_starts(starts, time, length, steps)
                for steps in (self._STEPS, count)
            ]
            _watch(
                known, old, tuple(new), tuple(rows), time, length, old_starts,
                new_starts, *limits, 8 * get_num_threads(),
            )  # fmt: skip
            for watcher in watchers:
                parts = [
                    (each[0], each[0].seen[number - n]) for n, each in here.items()
                ]
                watcher.follow(time, length, count, parts)
            if number - self._STAY + 1 in patches:
                patches.pop(number - self._STAY + 1).result()[0].give_to(grid)
        for watcher in watchers:
            watcher.end_layer()

    def _plan(self, scans, stop, stretch):
        """The stretches of time of a layer: start, length and the scans in it, or None if
        the laser is off."""
        time, off = scans[0, 0], scans[-1, 1]
        plan = []
        # For how many stretches there is still heat on a fine grid
        left = 0
        while time < stop * (1 - 1e-12):
            length, given = stretch, None
            on = (scans[:, 1] > time) & (scans[:, 0] < time + length)
            on &= scans[:, 6] > 0
            if on.any():
                given = _cut_time(scans[on], time, time + length)
                left = self._STAY
            elif left == 0 and time > off:
                # Slow down as the heat does once all of it is on the grid
                length = min(max(stretch, 0.1 * (time - off)), stop - time)
                if stop - time - length < 0.5 * stretch:
                    length = stop - time
            plan.append((time, length, given))
            time += length
            left = max(left - 1, 0)
        return plan

    def _get_layers(self, material, solid):
        """The scans, from the lowest corner of the part, and which belong to a layer."""
        path = self.laser_path
        spacing = np.asarray(material.spacing, dtype=float)
        corner = np.asarray(material.origin, dtype=float) - spacing / 2
        starts = np.asarray(path.start_positions, dtype=float) - corner
        ends = np.asarray(path.end_positions, dtype=float) - corner
        duration = np.asarray(path.end_times - path.start_times, dtype=float)
        if np.any(np.abs(starts[:, 2] - ends[:, 2]) > 1e-3 * spacing[2]):
            raise ValueError("Each scan must stay at one height.")
        # A scan at the height of the points, or up to the top of their boxes
        layer = np.floor(starts[:, 2] / spacing[2] - 0.5 + 1e-3).astype(int)
        if layer.min() < 0 or layer.max() >= solid.shape[2]:
            raise ValueError("A scan is above or below all layers of the part.")
        if np.any(np.diff(layer) < 0):
            raise ValueError("The layers must be scanned from the bottom up.")
        missed = np.setdiff1d(np.flatnonzero(solid.any(axis=(0, 1))), layer)
        if len(missed):
            warnings.warn(
                f"{len(missed)} of {solid.shape[2]} layers have metal but no scan. "
                "They are put down with the next scanned layer.",
                stacklevel=3,
            )
        velocity = (ends - starts)[:, :2] / duration[:, None]
        scans = np.column_stack(
            [path.start_times, path.end_times, starts[:, :2], velocity, path.powers]
        ).astype(float)
        scans, layer = self._drop_misses(scans, layer, solid, spacing)
        numbers, first = np.unique(layer, return_index=True)
        last = [*first[1:], len(layer)]
        return list(zip(numbers.tolist(), first.tolist(), last)), scans

    def _drop_misses(self, scans, layer, solid, spacing):
        """Take the power from the stretches in which the laser is beside the metal."""
        pieces, owners = [], []
        for number in np.unique(layer):
            # A point more on each side: the edge of the points is only about that of
            # the part
            metal = binary_dilation(np.pad(solid[:, :, number], 1), np.ones((3, 3)))
            for scan in scans[layer == number]:
                cuts = _cut_scan(scan, metal, spacing[:2])
                pieces += cuts
                owners += [number] * len(cuts)
        pieces = np.array(pieces)
        heat = np.sum((scans[:, 1] - scans[:, 0]) * scans[:, 6])
        kept = np.sum((pieces[:, 1] - pieces[:, 0]) * pieces[:, 6])
        if kept < heat * (1 - 1e-9):
            warnings.warn(
                f"{1 - kept / heat:.1%} of the heat of the laser is given off beside the "
                "part, more than one point away from it. It is left out.",
                stacklevel=4,
            )
        return pieces, np.array(owners)

    def _check_pauses(self, pauses, shortest):
        for pause in pauses:
            if pause < shortest:
                raise ValueError(
                    f"There are {pause:.2g} s between two layers, and the map needs at "
                    f"least {shortest:.2g} s. Spreading powder takes several seconds; "
                    "a smaller spacing also makes the shortest pause shorter."
                )

    def _make_material(self, material, ids, known):
        places = np.ravel_multi_index(tuple(ids.T), np.asarray(material.dimensions).astype(int))  # fmt: skip
        froze = np.isfinite(known[:, _TIME])
        if np.any(known[:, _LIQUID] > 0):
            warnings.warn(
                f"{int(known[:, _LIQUID].sum())} points were still liquid when the map "
                "stopped to watch them. Their conditions are unknown (NaN). Give a "
                "longer end_time, or look at whether the part overheats.",
                stacklevel=3,
            )
            froze &= known[:, _LIQUID] == 0
        gradient = known[:, _GX : _GZ + 1]
        columns = {
            "front_speed": known[:, _RATE]
            / np.maximum(np.linalg.norm(gradient, axis=1), 1e-300),
            "last_cooling_rate": known[:, _RATE],
            "solidification_time": known[:, _TIME],
            "preheat": known[:, _PREHEAT] + self.initial_temperature,
            "reheat_count": known[:, _REHEATS],
            "time_hot": known[:, _HOT],
        }
        fields = {}
        whole = np.full((material.num_points, 3), np.nan)
        whole[places[froze]] = gradient[froze]
        fields["thermal_gradient"] = Vector(whole, "p")
        for label, values in columns.items():
            whole = np.full(material.num_points, np.nan)
            whole[places[froze]] = values[froze]
            fields[label] = whole
        fields["melt_count"] = np.zeros(material.num_points, dtype=np.int64)
        fields["melt_count"][places] = known[:, _MELTS]
        return material.create_fields(fields)


def _cut_scan(scan, metal, spacing):
    """A scan in pieces, those beside the metal with no power. metal has one point more
    on each side than the part."""
    start, velocity, duration = scan[2:4] + spacing, scan[4:6], scan[1] - scan[0]
    speed = np.linalg.norm(velocity)
    length = speed * duration
    if length > 0:
        stretches = cut_line(metal, spacing, start, velocity / speed, length)
        stretches = np.clip(stretches, 0, length) if stretches else np.zeros((0, 2))
        times = scan[0] + stretches[stretches[:, 1] > stretches[:, 0]] / speed
    else:
        i, j = np.floor(start / spacing).astype(int)
        hit = 0 <= i < metal.shape[0] and 0 <= j < metal.shape[1] and metal[i, j]
        times = scan[None, :2] if hit else np.zeros((0, 2))
    if len(times) == 1 and np.ptp(times) > duration * (1 - 1e-9):
        return [scan]
    borders = np.concatenate([[scan[0]], times.ravel(), [scan[1]]])
    pieces = []
    for n, (begin, end) in enumerate(zip(borders[:-1], borders[1:])):
        if end - begin > 1e-9 * duration:
            place = scan[2:4] + velocity * (begin - scan[0])
            power = scan[6] if n % 2 else 0.0
            pieces.append(np.array([begin, end, *place, *velocity, power]))
    return pieces


def _find_passes(scans):
    """When each pass of the laser starts. Scans that go on from one to the next without
    a stop or a jump are one pass."""
    duration = (scans[:, 1] - scans[:, 0])[:, None]
    ends = scans[:, 2:4] + scans[:, 4:6] * duration
    jump = np.linalg.norm(scans[1:, 2:4] - ends[:-1], axis=1)
    is_new = (scans[1:, 0] - scans[:-1, 1] > 1e-9) | (jump > 1e-9)
    return scans[np.append(True, is_new), 0]


def _cut_time(scans, start, stop):
    """The parts of scans between two times."""
    scans = scans.copy()
    late = np.maximum(start - scans[:, 0], 0)
    scans[:, 2:4] += scans[:, 4:6] * late[:, None]
    scans[:, 0] += late
    scans[:, 1] = np.minimum(scans[:, 1], stop)
    return scans


def _find_inside(patch, ids):
    """Which points are in the window of a patch, and for each point its place among
    those, or -1."""
    ends = patch.corner + np.array(patch.rise.shape) // patch.parts
    inside = np.flatnonzero(np.all((ids >= patch.corner) & (ids < ends), axis=1))
    row = np.full(len(ids), -1)
    row[inside] = np.arange(len(inside))
    return inside, row


def _find_starts(starts, time, length, number):
    """For each of a number of steps, whether a pass starts in it."""
    steps = np.floor((starts - time) / length * number + 1e-6).astype(int)
    is_start = np.zeros(number, dtype=bool)
    is_start[steps[(steps >= 0) & (steps < number)]] = True
    return is_start


@njit(cache=True, parallel=True)
def _watch(
    known, old, new, rows, begin, length, old_starts, new_starts, liquidus, reheat,
    blocks,
):  # fmt: skip
    """
    Follow each point through one stretch of time, and write down when it melts, freezes
    and passes the reheat temperature.

    old has the rise and gradient from the grid of the part, at even times (first axis)
    for all points. new and rows have the same from each patch, at other even times and
    only for the points in it. Those points are followed at the times of new_starts, with
    curves of third order between the times that are known.
    """
    number = len(new_starts)
    old_curve = _get_curve(len(old) - 1, number)
    curves = [_get_curve(len(part) - 1, number) for part in new]
    # Points in blocks: threads that ask for the same arrays at each point would wait for
    # each other
    for block in prange(blocks):
        first, last = block * len(known) // blocks, (block + 1) * len(known) // blocks
        source = old, new, rows, old_curve, curves
        _watch_block(
            known, source, begin, length, old_starts, new_starts, liquidus, reheat,
            first, last,
        )  # fmt: skip


@njit(cache=True)
def _watch_block(
    known, source, begin, length, old_starts, new_starts, liquidus, reheat, first, last
):  # fmt: skip
    old, new, rows, old_curve, curves = source
    size = last - first
    is_near = np.zeros(size, dtype=np.bool_)
    for row in rows:
        is_near |= row[first:last] >= 0
    # The rise of each point at the times at which it is followed
    rises = np.zeros((size, max(len(old_starts), len(new_starts)) + 1))
    for m in range(len(old)):
        for n in range(size):
            if not is_near[n]:
                rises[n, m] = old[m, first + n, 0]
    places = np.where(is_near, np.arange(first, last), -1)
    _add_curves(rises, old, places, old_curve)
    for part, row, curve in zip(new, rows, curves):
        _add_curves(rises, part, row[first:last], curve)
    for n in range(size):
        starts = new_starts if is_near[n] else old_starts
        _follow(
            known[first + n], rises[n, : len(starts) + 1], source, first + n,
            is_near[n], begin, length, starts, liquidus, reheat,
        )  # fmt: skip


@njit(cache=True)
def _add_curves(rises, known, places, curve):
    """Add the rises that are known for some of the points, those with a place."""
    nearest, weights = curve
    here = np.flatnonzero(places >= 0)
    for m in range(len(nearest)):
        first = nearest[m]
        a, b, c, d = weights[m]
        for n in here:
            p = places[n]
            if len(known) == len(nearest):
                rises[n, m] += known[m, p, 0]
            else:
                rises[n, m] += (
                    a * known[first, p, 0]
                    + b * known[first + 1, p, 0]
                    + c * known[first + 2, p, 0]
                    + d * known[first + 3, p, 0]
                )


@njit(cache=True)
def _get_slopes(values, source, n, is_near, first, axis):
    """A part of the gradient of a point, at times one after the other."""
    old, new, rows, old_curve, curves = source
    if not is_near:
        values[:] = old[first : first + len(values), n, 1 + axis]
        return
    values[:] = 0
    _add_curve(values, old, n, 1 + axis, old_curve, first)
    for part, row, curve in zip(new, rows, curves):
        if row[n] >= 0:
            _add_curve(values, part, row[n], 1 + axis, curve, first)


@njit(cache=True)
def _get_curve(steps, number):
    """How to get values at more times, with curves of third order: for each time the
    first of the four nearest values, and what each of them counts."""
    first = np.empty(number + 1, dtype=np.int64)
    weights = np.empty((number + 1, 4))
    for m in range(number + 1):
        place = m * steps / number
        first[m] = min(max(int(place) - 1, 0), steps - 3)
        weights[m] = _get_weights(place - first[m])
    return first, weights


@njit(cache=True)
def _add_curve(values, known, n, column, curve, first):
    nearest, weights = curve
    if len(known) == len(nearest):
        for m in range(len(values)):
            values[m] += known[first + m, n, column]
        return
    for m in range(len(values)):
        value = 0.0
        for k in range(4):
            value += (
                weights[first + m, k] * known[nearest[first + m] + k, n, column]
            )  # fmt: skip
        values[m] += value


@njit(cache=True)
def _get_weights(x):
    """What each of four values counts at a place x steps after the first one."""
    a, b, c, d = x, x - 1, x - 2, x - 3
    return -b * c * d / 6, a * c * d / 2, -a * b * d / 2, a * b * c / 6


@njit(cache=True)
def _follow(
    state, rises, source, n, is_near, begin, length, starts, liquidus, reheat
):  # fmt: skip
    """One point through a stretch of time, from its rise at even times. The gradient
    comes from the source where it is needed (see ``_get_slopes``)."""
    steps = len(rises) - 1
    step = length / steps
    # Heat that has just moved from a patch to the grid may change the first value a
    # little. That can end a melt but not start one.
    before = state[_RISE]
    for m in range(steps + 1):
        rise = rises[m]
        since, hot_from = step if m > 0 else 0.0, before
        if m > 0:
            if starts[m - 1]:
                state[_LOWEST] = before
            state[_LOWEST] = min(state[_LOWEST], rise)
        if m > 0 and state[_LIQUID] == 0 and rise >= liquidus:
            state[_LIQUID] = 1
            state[_MELTS] += 1
            state[_PREHEAT] = min(state[_LOWEST], before)
        elif state[_LIQUID] == 1 and rise < liquidus:
            first = min(max(m - 2, 0), steps - 3)
            four = rises[first : first + 4]
            x = _find_crossing(four, m - first, liquidus)
            state[_LIQUID] = 0
            state[_TIME] = begin + (first + x) * step
            near = 0.01
            ahead, here, behind = [_get_weights(x + d) for d in (-near, 0.0, near)]
            state[_RATE] = 0.0
            state[_GX : _GZ + 1] = 0.0
            for k in range(4):
                state[_RATE] += (ahead[k] - behind[k]) * four[k] / (2 * near * step)
            slopes = np.empty(4)
            for axis in range(3):
                _get_slopes(slopes, source, n, is_near, first, axis)
                for k in range(4):
                    state[_GX + axis] += here[k] * slopes[k]
            state[_REHEATS], state[_HOT] = 0, 0.0
            since, hot_from = (m - first - x) * step, liquidus
        elif state[_LIQUID] == 0 and state[_MELTS] > 0:
            if before < reheat and rise >= reheat:
                state[_REHEATS] += 1
        if state[_LIQUID] == 0 and state[_MELTS] > 0:
            # The temperature is taken as linear within the short step
            high, low = max(hot_from, rise), min(hot_from, rise)
            if low >= reheat:
                state[_HOT] += since
            elif high > reheat:
                state[_HOT] += since * (high - reheat) / (high - low)
        before = rise
    state[_RISE] = before


@njit(cache=True)
def _find_crossing(values, last, level):
    """Where the curve through four values falls through a level in the step that ends
    with number last, in steps after the first."""
    if last == 0:
        # It fell as the stretch began
        return 0.0
    low, high = last - 1.0, float(last)
    for _ in range(40):
        middle = (low + high) / 2
        value = 0.0
        for weight, each in zip(_get_weights(middle), values):
            value += weight * each
        if value >= level:
            low = middle
        else:
            high = middle
    return (low + high) / 2

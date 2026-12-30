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

import numpy as np
from numba import njit, prange
from scipy.ndimage import binary_dilation, distance_transform_edt

from materialite.core_sample.heat import FREE, HeatGrid, find_walls, scaled_rise
from materialite.core_sample.scan import cut_line, get_solid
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
) = range(11)
# A distance or height that is out of sight
_FAR = 1e30
# The numbers of a box that describe its walls
_WALLS = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 15, 16, 17, 18]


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
    beam_radius : float
        Distance from the axis of the beam in m at which its intensity is 1/e^2 of that
        in the middle.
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

    Notes
    -----
    The Material is the part: its field "solid" is above 0 where there is metal, and
    without the field there is metal everywhere. Each point is a box of metal, one
    layer high, and its conditions are those in the middle of it. The spacing in the
    plane is also that of the grid for the old heat: 50 to 100 um does for most parts.

    The returned Material has these new fields. All but the melt count are NaN where a
    point never solidified, and outside of the metal.

    - ``thermal_gradient``: Vector. Gradient in K/m at the last solidification, from
      cold to hot.
    - ``front_speed``: speed in m/s of the liquidus isotherm then.
    - ``last_cooling_rate``: in K/s then. It is the product of the two.
    - ``solidification_time``: in s, by the clock of the laser path.
    - ``melt_count``: number of times the point was liquid.
    - ``preheat``: temperature in K that the heat of all earlier passes alone gives at
      the last melting. Scans that go on from one to the next without a stop are one pass.
    - ``reheat_count``: number of times that the point got hotter than the reheat
      temperature again after it had solidified for the last time.
    - ``time_hot``: time in s above the reheat temperature after that.

    ``thermal_gradient``, ``front_speed`` and ``melt_count`` are those of
    ``SolidificationConditions``, which calculates every temperature of a whole block
    instead. ``FrontMorphology`` takes either.

    What is left out makes the numbers wrong in known ways. There is no latent heat, no
    melt flow and no evaporation: the melt gets far too hot, the front is too fast where
    it is fastest, and a deep keyhole pool is not described at all unless
    ``beam_depth`` stands in for it. Powder does not conduct, and nothing radiates.
    Metal of a layer is there as soon as its first scan starts. Conductivity and heat
    capacity are the same at every temperature. Values from near the liquidus suit the
    melt pool, but heat that builds up over the layers leaves through colder metal,
    which in many alloys conducts half as well: then the real part gets hotter from
    layer to layer than the map says. The map has not been compared with a measurement.
    Use it to compare places in a part, more than for the value at one of them.

    How well it solves the heat equation: the error in temperature at the moment at which
    the map says that a point freezes, with the lines scanned up to the edges.

    =================================================  ==========  ===================
    Case                                               Median (K)  Nine of ten (K)
    =================================================  ==========  ===================
    Wall 0.3 or 0.7 mm thick, on a plate that ends     under 3     under 3
    with it, against the exact solution
    Block                                              3 to 5      10
    Wall 0.3 mm thick on a wider plate                 3 to 7      20
    Inner corner                                       8 to 19     54
    First two layers over powder                       4 to 18     47
    =================================================  ==========  ===================

    All but the first are against finite differences on a grid four times finer, with
    layers 30 or 40 um high and points 50 um apart. In a block these are off by a few K
    themselves. The gradient is 1 to 8 % too low at the median, and the speed as much too
    high, most over powder and in the first layer on the plate. There, one point in ten is
    off by 15 to 40 % in the gradient and by more in the speed. The worst case found is
    the first layer of a wall with a small beam (60 um) and layers of 30 um: 28 K at the
    median, and 110 K at one point in ten. A run warns of how many points are in the
    first two layers over powder.

    Where the laser reaches over the edge of the metal, what happens to the heat beside
    it is a choice: the map gives it back to the metal as a mirror would. Where the middle
    of the beam is more than one point away from the metal of its layer, the heat is left
    out, with a warning.

    Heat goes over to the grid of the part when it has spread by about two points. Where
    walls end, or metal hangs over powder, the younger heat follows formulas that were
    fitted to finite differences.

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

    def __init__(
        self,
        laser_path,
        liquidus_temperature,
        conductivity,
        heat_capacity,
        absorptivity,
        beam_radius,
        beam_depth=None,
        initial_temperature=300.0,
        reheat_temperature=1000.0,
        layers_above=5,
        plate_margin=5e-3,
        plate_thickness=10e-3,
        end_time=None,
    ):
        beam_depth = beam_radius if beam_depth is None else beam_depth
        numbers = conductivity, heat_capacity, absorptivity, beam_radius, beam_depth
        if not min(numbers) > 0:
            raise ValueError(
                "The conductivity, heat capacity, absorptivity, beam radius and beam depth must be above zero."
            )
        if not initial_temperature < liquidus_temperature:
            raise ValueError("The initial temperature must be below the liquidus.")
        if plate_thickness <= 0:
            raise ValueError("The base plate must have a thickness.")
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

    # Width of the Gaussian, in points of the grid, with which heat goes onto it
    _WIDTH = 2.0

    def run(self, material):
        solid = get_solid(material)
        spacing = np.asarray(material.spacing, dtype=float)
        layers, scans = self._get_layers(material, solid)
        diffusivity = self.conductivity / self.heat_capacity
        # Variance of the source along each axis, and of heat that goes onto the grid
        source = (self.beam_radius / 2) ** 2, (self.beam_depth / 2) ** 2
        width = max(self._WIDTH * spacing.max(), 1.2 * np.sqrt(max(source)))
        wait = (width**2 - min(source)) / (2 * diffusivity)
        laser = (*source, diffusivity, self.absorptivity / self.heat_capacity)
        # Heat goes to the grid when it is between 1 and 1.5 waits old
        reach = 6 * np.sqrt(max(source) + 2 * diffusivity * 1.5 * wait)
        self._check_pauses(layers, scans, 1.5 * wait)
        self._warn_of_overhangs(solid)

        grid = HeatGrid(
            solid, spacing, diffusivity, self.plate_margin, self.plate_thickness, reach
        )
        boxes = _get_boxes(solid, spacing, grid, reach)
        ids = np.argwhere(solid)
        ids = ids[np.argsort(ids[:, 2], kind="stable")]
        own = ids[:, 2]
        places = np.column_stack([grid.centers[a][grid.offset[a] + ids[:, a]] for a in range(3)])  # fmt: skip
        known = np.zeros((len(ids), 11))
        known[:, _TIME] = np.nan
        limits = (
            self.liquidus_temperature - self.initial_temperature,
            self.reheat_temperature - self.initial_temperature,
        )

        pauses = [scans[b, 0] - scans[a - 1, 1] for _, a, b in _pairs(layers)]
        end = self.end_time
        if end is None:
            end = max(pauses, default=1.0)
        end = max(end, 2 * wait)
        for number, (layer, first, last) in enumerate(layers):
            is_last = number == len(layers) - 1
            stop = scans[last - 1, 1] + end if is_last else scans[last, 0]
            grid.add_layers(layer + 1)
            top = (layer + 1) * spacing[2]
            begin = np.searchsorted(own, layer - self.layers_above)
            watched = slice(begin, np.searchsorted(own, layer, side="right"))
            self._scan_layer(
                grid,
                boxes,
                scans[first:last],
                stop,
                top,
                (places[watched], ids[watched] + grid.offset, known[watched]),
                laser,
                (wait, reach),
                limits,
            )
        return self._make_material(material, ids, known)

    def _scan_layer(self, grid, boxes, scans, stop, top, points, laser, times, limits):
        """Follow the heat from the first scan of a layer to that of the next."""
        wait, reach = times
        duration = wait / 2
        places, ids, known = points
        time, off = scans[0, 0], scans[-1, 1]
        known[:, _RISE] = grid.rise[tuple(ids.T)]
        # The old heat at the points and next to them, three times in each step
        old = np.zeros((3, *grid.shape))
        near = tuple(
            slice(max(low - 3, 0), high + 4)
            for low, high in zip(ids.min(axis=0), ids.max(axis=0))
        )
        # The heat goes onto the grid in stretches of the path. How it lies there is known
        # before, and so is how far off its sum is: near an odd corner the mirrors keep a
        # little too much or too little.
        number = int(np.ceil((off - time) / duration + 1e-9))
        factors, ready, done = np.ones((2, number)), {}, 0
        start = time
        passes = _find_passes(scans)
        while time < stop * (1 - 1e-12):
            # Slow down as the heat does once all of it is on the grid
            quiet = time - off - 1.5 * wait
            step = duration if quiet < 0 else max(duration, 0.3 * (time - off))
            step = min(step, stop - time)
            if stop - time - step < 0.5 * duration:
                step = stop - time
            oldest = time - wait
            while done < number and start + done * duration < time + step:
                ready[done], factors[:, done] = self._prepare(
                    grid, boxes, scans, start + done * duration, duration, wait, top,
                    laser, reach,
                )  # fmt: skip
                done += 1
            old[0][near] = grid.rise[near]
            for half in (1, 2):
                grid.spread(step / 2)
                old[half][near] = grid.rise[near]
            _watch(
                places, ids, known, boxes, grid.solid, grid.spacing, old, scans,
                time, step, oldest, top, laser, limits, grid.top,
                (start, duration, factors[0], factors[1]), passes,
            )  # fmt: skip
            time += step
            for n in [
                n
                for n in ready
                if start + (n + 1) * duration <= time - wait + 1e-9 * duration
            ]:
                if ready[n] is not None:
                    part, added = ready[n]
                    grid.rise[part] += added
                del ready[n]

    def _prepare(self, grid, boxes, scans, start, duration, wait, top, laser, reach):
        """
        What the heat given off in a stretch of the path adds to the grid one wait after
        the end of the stretch, and the factors in it that make the sum right: for most
        points, and for those in a step beside higher metal.
        """
        stop = start + duration
        begin = np.maximum(scans[:, 0], start)
        end = np.minimum(scans[:, 1], stop)
        given = np.flatnonzero(end > begin)
        amount = np.sum((end - begin)[given] * scans[given, 6]) * laser[3]
        if amount <= 0:
            return None, (1.0, 1.0)
        window = []
        for axis in range(2):
            ways = [
                scans[given, 2 + axis]
                + scans[given, 4 + axis] * (t[given] - scans[given, 0])
                for t in (begin, end)
            ]
            low, high = np.min(ways) - reach, np.max(ways) + reach
            centers = grid.centers[axis]
            window += np.searchsorted(centers, [low, high]).tolist()
        lowest = np.searchsorted(grid.centers[2], top - reach)
        added = _get_rises(
            *grid.centers, boxes, grid.solid, np.array([*window, lowest, grid.top]),
            scans, given[0], given[-1], start, stop, stop + wait, top, laser,
        )  # fmt: skip
        a, b, c, d = window
        part = np.s_[a:b, c:d, lowest : grid.top]
        # What lies in a step beside the wall is known least, so that is changed first
        heat = added * grid.volumes[part]
        on_step = boxes[part][..., 19] < top
        aside = np.sum(heat[on_step])
        inside = np.sum(heat) - aside
        aside_factor = np.clip((amount - inside) / max(aside, 1e-300), 0.5, 1.5)
        rest = inside + aside_factor * aside
        factor = amount / rest if rest > 0 else 1.0
        aside_factor *= factor
        added *= np.where(on_step, aside_factor, factor)
        return (part, added), (factor, aside_factor)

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

    def _check_pauses(self, layers, scans, shortest):
        for _, end, start in _pairs(layers):
            pause = scans[start, 0] - scans[end - 1, 1]
            if pause < shortest:
                raise ValueError(
                    f"There are {pause:.2g} s between two layers, and the map needs at "
                    f"least {shortest:.2g} s. Spreading powder takes several seconds; "
                    "a smaller spacing also makes the shortest pause shorter."
                )

    def _warn_of_overhangs(self, solid):
        metal = np.pad(solid, ((0, 0), (0, 0), (2, 0)), constant_values=True)
        hangs = solid & ~(metal[:, :, 1:-1] & metal[:, :, :-2])
        if hangs.any():
            warnings.warn(
                f"{hangs.sum()} of {solid.sum()} points are in the first two layers over "
                "powder, where the map is less certain (see the notes of ThermalMap).",
                stacklevel=3,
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
    """For each scan, the first of those that go on from one to the next without a stop
    or a jump: together they are one pass of the laser."""
    duration = (scans[:, 1] - scans[:, 0])[:, None]
    ends = scans[:, 2:4] + scans[:, 4:6] * duration
    jump = np.linalg.norm(scans[1:, 2:4] - ends[:-1], axis=1)
    is_new = (scans[1:, 0] - scans[:-1, 1] > 1e-9) | (jump > 1e-9)
    numbers = np.arange(len(scans))
    return np.maximum.accumulate(np.where(np.append(True, is_new), numbers, 0))


def _pairs(layers):
    """For each layer but the first: its number, and where its scans begin (twice, as
    the end of those before it and as the start of its own)."""
    return [(layer, first, first) for layer, first, _ in layers[1:]]


def _get_boxes(solid, spacing, grid, reach):
    """
    The metal around each point of the grid, as in ``FREE`` but with heights along z in
    place of depths, which change with every layer. In place of the depth of the point,
    10 is the height at which a gap above it begins, and 19 the same with the powder on
    a step counted as a gap.
    """
    boxes = np.empty((*grid.shape, len(FREE)))
    boxes[:] = FREE
    boxes[..., 6:10] = -_FAR
    boxes[..., 10] = _FAR
    boxes[..., 11] = -_FAR
    boxes[..., 15:20] = _FAR
    a, b, c = grid.offset
    nx, ny, nz = solid.shape
    part = boxes[a : a + nx, b : b + ny]
    plate_ends = a == 0 or b == 0
    if plate_ends:
        # A base plate without a margin ends at the sides of the part
        whole = np.ones(grid.shape[:2], dtype=bool)
        empty = np.full(whole.shape, -_FAR)
        walls = find_walls(whole, empty, -empty, spacing[:2], reach)
        boxes[:, :, :c, _WALLS] = walls[:, :, None, _WALLS]
    around = -_FAR if plate_ends else 0.0

    # From the top down: where the next gap above each point begins, and for a point
    # that is a gap, where it ends. The powder on a step beside higher metal is no gap
    # until there is metal over it.
    metal = grid.solid[:, :, c - 1 :]
    over = np.full(metal.shape[:2], _FAR)
    end = np.full(metal.shape[:2], _FAR)
    roofs = np.full(solid.shape, _FAR)
    roof = np.full(metal.shape[:2], _FAR)
    inner = np.s_[a : a + nx, b : b + ny]
    for layer in range(nz - 1, -1, -1):
        below, here = metal[:, :, layer], metal[:, :, layer + 1]
        is_step = _find_steps(below, here, spacing[:2], reach)
        over = np.where(here, over, np.where(is_step, roof, layer * spacing[2]))
        end = np.where(here, end, layer * spacing[2])
        roofs[:, :, layer] = roof[inner]
        roof = np.where(here, layer * spacing[2], roof)
        boxes[:, :, c + layer, 10], boxes[:, :, c + layer, 19] = over, end
    boxes[:, :, :c, 10], boxes[:, :, :c, 19] = over[:, :, None], end[:, :, None]

    # From the bottom up: the top of the metal so far, and of the last gap
    foot = np.zeros((nx, ny))
    under = np.full((nx, ny), -_FAR)
    for layer in range(nz):
        here = solid[:, :, layer]
        walls = find_walls(
            np.pad(here, 1),
            np.pad(foot, 1, constant_values=around),
            np.pad(roofs[:, :, layer], 1, constant_values=_FAR),
            spacing[:2],
            reach,
        )
        part[:, :, c + layer, _WALLS] = walls[1:-1, 1:-1, _WALLS]
        part[:, :, c + layer, 11:15] = _find_powder(here, under, spacing[:2], reach)
        foot = np.where(here, (layer + 1) * spacing[2], foot)
        under = np.where(here, under, (layer + 1) * spacing[2])

    # From the top down: metal without a wall in sight that carries narrower metal
    # has the walls of that
    for layer in range(nz - 2, -2, -1):
        upper = boxes[:, :, c + layer + 1][:, :, _WALLS]
        lower = np.s_[:, :, :c] if layer < 0 else np.s_[:, :, c + layer : c + layer + 1]
        bare = (boxes[lower][..., 2] >= _FAR) & (upper[..., 2] < _FAR)[:, :, None]
        bare &= grid.solid[lower]
        for number, column in enumerate(_WALLS):
            boxes[lower][..., column] = np.where(
                bare, upper[:, :, None, number], boxes[lower][..., column]
            )
    return boxes


def _find_steps(below, here, spacing, reach):
    """
    Where a layer of metal ends in a step on which the metal of the next layer, here,
    stands: heat from there comes in under the foot of its wall.
    """
    surface = below & ~here
    if not (surface.any() and here.any()):
        return np.zeros_like(surface)
    distance, nearest = distance_transform_edt(
        ~here, sampling=spacing, return_indices=True
    )
    # The first point of the step, next to the wall
    away = np.indices(here.shape) - nearest
    foot = nearest + np.rint(away / np.maximum(np.max(np.abs(away), axis=0), 1)).astype(
        int
    )
    return surface & (distance < reach) & below[tuple(nearest)] & surface[tuple(foot)]


def _find_powder(solid, under, spacing, reach):
    """
    Numbers 11 to 14 of a box, for one layer: where the powder under its metal is
    nearest, and where that powder ends. under is the height of the last gap below each
    point.
    """
    numbers = np.empty((*solid.shape, 4))
    numbers[:] = -_FAR, _FAR, 1.0, 0.0
    hangs = solid & (under > -_FAR)
    rests = solid & ~hangs
    ids = np.indices(solid.shape)
    numbers[hangs, 0] = under[hangs]
    for points, others, sign in ((hangs, rests, 1), (rests, hangs, -1)):
        if not (points.any() and others.any()):
            continue
        distance, nearest = distance_transform_edt(
            ~others, sampling=spacing, return_indices=True
        )
        near = points & (distance < reach)
        toward = (nearest - ids) * np.reshape(spacing, (2, 1, 1)) / distance.clip(1e-30)
        half = np.max(np.abs(toward) * np.reshape(spacing, (2, 1, 1)), axis=0) / 2
        numbers[near, 1] = sign * (distance - half)[near]
        numbers[near, 2:] = sign * toward[:, near].T
        if sign == -1:
            numbers[near, 0] = under[tuple(nearest)][near]
    return numbers


@njit(cache=True)
def _get_recent(place, box, scans, first, last, start, stop, time, top, laser, scales):
    """``recent_rise`` with the top at the layer that is scanned."""
    if box[10] < top:
        # Under a gap the laser cannot be seen. What reaches the point flows around
        # the gap, and comes with the old heat.
        return 0.0, 0.0, 0.0, 0.0
    origin, stretch, factors, step_factors = scales
    scales = (origin, stretch, step_factors if box[19] < top else factors)
    here = box.copy()
    here[10] = top - place[2]
    for n in range(6, 10):
        here[n] = top - box[n] if box[n] > -_FAR else _FAR
        here[n + 9] = max(top - box[n + 9], 0.0)
    here[11] = place[2] - box[11] if box[11] > -_FAR else _FAR
    return scaled_rise(
        place, here, scans, first, last, start, stop, time, laser, scales
    )


@njit(cache=True, parallel=True)
def _get_rises(
    x, y, z, boxes, solid, window, scans, first, last, start, stop, time, top, laser
):
    """Rise in a window of the grid from the heat given off between two times."""
    a, b, c, d, e, f = window
    rises = np.zeros((b - a, d - c, f - e))
    plain = (0.0, 1.0, np.ones(0), np.ones(0))
    for i in prange(a, b):
        place = np.empty(3)
        for j in range(c, d):
            for k in range(e, f):
                if solid[i, j, k]:
                    place[0], place[1], place[2] = x[i], y[j], z[k]
                    rises[i - a, j - c, k - e] = _get_recent(
                        place, boxes[i, j, k], scans, first, last,
                        start, stop, time, top, laser, plain,
                    )[0]  # fmt: skip
    return rises


@njit(cache=True)
def _blend(part):
    """Weights of the start, middle and end of a time step: a parabola."""
    return (
        (1 - part) * (1 - 2 * part),
        4 * part * (1 - part),
        part * (2 * part - 1),
    )


@njit(cache=True)
def _get_old_gradient(old, solid, widths, i, j, k, part, top):
    """Gradient of the old heat, of fourth order. A face without metal behind it passes
    no heat: the points go on behind it as in a mirror."""
    gradient = np.zeros(3)
    for axis in range(3):
        slope = 0.0
        for side in (-1, 1):
            # The next two points on this side, or their twins in the mirror
            first = _move(solid, i, j, k, axis, side, top)
            second = _move(solid, i, j, k, axis, -side, top)
            if first != (i, j, k):
                second = _move(solid, *first, axis, side, top)
            for weight, rise in zip(_blend(part), old):
                slope += side * weight * (8 * rise[first] - rise[second])
        gradient[axis] = slope / (12 * widths[axis])
    return gradient


@njit(cache=True)
def _move(solid, i, j, k, axis, side, top):
    """The next point along an axis, or the same one if there is no metal."""
    a, b, c = i, j, k
    if axis == 0:
        a += side
    elif axis == 1:
        b += side
    else:
        c += side
    if min(a, b, c) < 0 or a >= solid.shape[0] or b >= solid.shape[1] or c >= top:
        return i, j, k
    return (a, b, c) if solid[a, b, c] else (i, j, k)


@njit(cache=True)
def _get_step(place, scans, first, last, time, top, narrowest, diffusivity):
    """
    A time step in which the temperature of the point changes little: short against
    the time that the laser takes to come from where it is, or was, or will be. For a
    laser that stands still, heat has to come instead.
    """
    shortest = 1e30
    for i in range(first, last + 1):
        speed = np.sqrt(scans[i, 4] ** 2 + scans[i, 5] ** 2)
        moved = min(max(time, scans[i, 0]), scans[i, 1]) - scans[i, 0]
        x = scans[i, 2] + scans[i, 4] * moved - place[0]
        y = scans[i, 3] + scans[i, 5] * moved - place[1]
        away = np.sqrt(narrowest + x * x + y * y + (top - place[2]) ** 2)
        pause = max(scans[i, 0] - time, time - scans[i, 1], 0.0)
        if speed > 0:
            shortest = min(shortest, 0.25 * (away / speed + pause))
        else:
            shortest = min(shortest, 0.25 * (away**2 / (2 * diffusivity) + pause))
    return shortest


@njit(cache=True, parallel=True)
def _watch(
    places, ids, known, boxes, solid, widths, old, scans, begin, step, oldest, top,
    laser, limits, highest, scales, passes,
):  # fmt: skip
    """
    Follow the temperature of each point through one step of the grid, and write down
    when it melts, freezes and passes the reheat temperature.
    """
    liquidus, reheat = limits
    first = np.searchsorted(scans[:, 1], oldest, side="right")
    last = np.searchsorted(scans[:, 0], begin + step) - 1
    narrowest = min(laser[0], laser[1])
    for n in prange(len(places)):
        place, state = places[n], known[n]
        i, j, k = ids[n]
        box = boxes[i, j, k]
        before, middle, after = old[0, i, j, k], old[1, i, j, k], old[2, i, j, k]

        view = (place, box, scans, first, last, oldest, top, laser, scales)
        heat = (view, begin, step, before, middle, after)
        time, stop = begin, begin + step
        rise = state[_RISE]
        while time < stop:
            length = step / 2
            if last >= first:
                length = min(
                    length,
                    _get_step(
                        place, scans, first, last, time, top, narrowest, laser[2]
                    ),
                )
            later = time + length
            if later > stop - 0.01 * length:
                later = stop
                length = later - time
            new = _get_rise(heat, later)
            since, hot_from = later - time, rise
            if rise < liquidus and new >= liquidus:
                state[_MELTS] += 1
                state[_LIQUID] = 1
                # The heat of all passes before the one that melts it
                melted = time + length * (liquidus - rise) / (new - rise)
                own = np.searchsorted(scans[:, 0], melted, side="right") - 1
                view = (
                    place, box, scans, first, passes[own] - 1, oldest, top, laser, scales,
                )  # fmt: skip
                state[_PREHEAT] = _get_rise(
                    (view, begin, step, before, middle, after), melted
                )
            elif rise >= liquidus and new < liquidus:
                froze = _find_crossing(heat, time, later, rise, new, liquidus)
                part = (froze - begin) / step
                near = 0.02 * length
                rate = _get_rise(heat, froze - near) - _get_rise(heat, froze + near)
                recent = _get_recent(
                    place,
                    box,
                    scans,
                    first,
                    last,
                    oldest,
                    froze,
                    froze,
                    top,
                    laser,
                    scales,
                )
                gradient = _get_old_gradient(old, solid, widths, i, j, k, part, highest)
                state[_LIQUID] = 0
                state[_TIME] = froze
                state[_RATE] = rate / (2 * near)
                for axis in range(3):
                    state[_GX + axis] = gradient[axis] + recent[1 + axis]
                state[_REHEATS], state[_HOT] = 0, 0.0
                since, hot_from = later - froze, liquidus
            elif state[_LIQUID] == 0 and state[_MELTS] > 0:
                if rise < reheat and new >= reheat:
                    state[_REHEATS] += 1
            if state[_LIQUID] == 0 and state[_MELTS] > 0:
                # The temperature is taken as linear within the short step
                high, low = max(hot_from, new), min(hot_from, new)
                if low >= reheat:
                    state[_HOT] += since
                elif high > reheat:
                    state[_HOT] += since * (high - reheat) / (high - low)
            time, rise = later, new
        state[_RISE] = rise


@njit(cache=True)
def _get_rise(heat, time):
    view, begin, step, before, middle, after = heat
    place, box, scans, first, last, oldest, top, laser, scales = view
    a, b, c = _blend((time - begin) / step)
    recent = _get_recent(
        place, box, scans, first, last, oldest, time, time, top, laser, scales
    )
    return a * before + b * middle + c * after + recent[0]


@njit(cache=True)
def _find_crossing(heat, low, high, above, below, level):
    """Time at which a temperature falls through a level, by false position with the
    Illinois rule."""
    above, below = above - level, below - level
    middle, side = low, 0
    for _ in range(20):
        middle = low + (high - low) * above / (above - below)
        value = _get_rise(heat, middle) - level
        if abs(value) < 0.01:
            break
        if value > 0:
            low, above = middle, value
            if side == 1:
                below /= 2
            side = 1
        else:
            high, below = middle, value
            if side == -1:
                above /= 2
            side = -1
    return middle

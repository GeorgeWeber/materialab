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
Small boxes of a part in which the grains are simulated.

A part has too many points for a simulation of its grains. A box of a few tenths of a
millimeter has not, and with the temperatures of ``ThermalMap`` it freezes as that place
of the part does. ``pick_spots`` finds spots that cover the conditions in a part,
``simulate_heat`` follows the heat again and writes down when each point of a box melts
and freezes, layer by layer and pass by pass, and ``GrainBox.grow`` grows the grains.
"""

import copy
import warnings

import numpy as np
from numba import njit, prange
from scipy.ndimage import convolve, distance_transform_edt
from scipy.spatial import cKDTree

from materialite.core_sample.thermal_map import _get_curve
from materialite.material import Material
from materialite.tensor import Orientation, Vector

#: What ``get_conditions`` gives for the surroundings of each point
CONDITIONS = "log_gradient", "log_speed", "tilt", "preheat"
# Points of the box that are looked at beside the hot ones, on the grid of the heat
_MARGIN = 3


def get_conditions(part, width=200e-6, layers=4):
    """
    The conditions of freezing around each point of a part, as a box would have them.

    Parameters
    ----------
    part : Material
        A part with the fields of ``ThermalMap``.
    width : float, default 200e-6
        Width in m of the surroundings, along x and y.
    layers : int, default 4
        Height of the surroundings in layers of points: the layer of the point, those
        below it up to half of the rest, and those above.

    Returns
    -------
    dict of ndarray
        For each point the mean over the metal around it whose conditions are known, or
        NaN in powder and where nothing is known: ``log_gradient`` and ``log_speed``, the
        logarithms to base 10 of the thermal gradient in K/m and the front speed in m/s;
        ``tilt``, the angle in degrees between the gradient and the z axis; and
        ``preheat`` in K.
    """
    dimensions = np.asarray(part.dimensions).astype(int)
    gradient = part.extract("thermal_gradient").components
    size = np.linalg.norm(gradient, axis=1)
    speed = np.asarray(part.extract("front_speed"), dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        fields = {
            "log_gradient": np.log10(size),
            "log_speed": np.log10(speed),
            "tilt": np.degrees(np.arccos(np.clip(gradient[:, 2] / size, -1, 1))),
            "preheat": np.asarray(part.extract("preheat"), dtype=float),
        }
    known = np.all([np.isfinite(values) for values in fields.values()], axis=0)
    counts = [1 + 2 * int(round((width / d - 1) / 2)) for d in part.spacing[:2]]
    # Convolution turns the window around, so layers above are first in it
    below = (layers - 1) // 2
    window = np.zeros((max(counts[0], 1), max(counts[1], 1), 2 * layers + 1))
    window[:, :, layers - (layers - 1 - below) : layers + below + 1] = 1

    def add_up(values):
        values = values.reshape(dimensions).astype(float)
        return convolve(values, window, mode="constant").ravel()

    count = np.rint(add_up(known))
    return {
        label: np.where(
            known & (count > 0),
            add_up(np.where(known, values, 0)) / np.maximum(count, 1),
            np.nan,
        )
        for label, values in fields.items()
    }


def pick_spots(part, number, layers=(4, 4, 3), taken=()):
    """
    Spots of a part that cover the conditions of freezing in it.

    The first is the one with the most ordinary conditions. Each of the others is as
    different as can be from those before it, among the spots that are not in the outer
    2 % of the part in any condition. So the spots cover the range, and rare conditions
    are not left out as in a random choice.

    Parameters
    ----------
    part : Material
        A part with the fields of ``ThermalMap``.
    number : int
        How many spots.
    layers : tuple of int, default (4, 4, 3)
        Layers of the boxes: see ``simulate_heat``. The spots leave room for them.
    taken : array_like, shape (m, 3), optional
        Spots that there are boxes for already.

    Returns
    -------
    ndarray, shape (number, 3)
        Positions of points of the part in m. A box can be simulated anywhere, so add
        your own if you like.
    """
    values = get_conditions(part, layers=layers[1])
    values = np.column_stack([values[label] for label in CONDITIONS])
    positions = np.asarray(part.extract(["x", "y", "z"]), dtype=float)
    has_room = _have_room(part, positions, layers)
    known = np.isfinite(values).all(axis=1)
    if np.sum(known & has_room) < number:
        raise ValueError(
            f"Only {np.sum(known & has_room)} points of the part have known conditions "
            "and room for the layers of a box."
        )
    spread = np.std(values[known & has_room], axis=0)
    values = values / np.where(spread > 0, spread, 1)
    low, high = np.percentile(values[known & has_room], [2, 98], axis=0)
    is_inner = known & has_room & np.all((values >= low) & (values <= high), axis=1)
    if is_inner.sum() < number:
        is_inner = known & has_room
    spots = np.flatnonzero(is_inner)
    distance = np.full(len(spots), np.inf)
    for place in np.reshape(taken, (-1, 3)):
        old = values[_find_point(part, place)]
        if np.all(np.isfinite(old)):
            distance = np.minimum(distance, np.sum((values[spots] - old) ** 2, axis=1))
    chosen = []
    if np.all(np.isinf(distance)):
        middle = np.median(values[known & has_room], axis=0)
        distance = -np.sum((values[spots] - middle) ** 2, axis=1)
        chosen.append(np.argmax(distance))
        distance = np.sum((values[spots] - values[spots[chosen[0]]]) ** 2, axis=1)
    while len(chosen) < number:
        chosen.append(np.argmax(distance))
        new = np.sum((values[spots] - values[spots[chosen[-1]]]) ** 2, axis=1)
        distance = np.minimum(distance, new)
    return positions[spots[chosen]]


def simulate_heat(
    part, thermal_map, spots, width=280e-6, layers=(4, 4, 3), spacing=3.4e-6
):
    """
    Boxes at spots of a part, with the times at which their points freeze.

    The heat of the whole part is followed once more, for all boxes at once, so this
    takes about as long as the thermal map and some seconds more for each box. The
    temperatures in a box are those of the map, with the walls, the powder and all the
    scans before.

    Parameters
    ----------
    part : Material
        The part, as for the map.
    thermal_map : ThermalMap
        The model that made the map.
    spots : array_like, shape (n, 3)
        The place of each box in m, such as from ``pick_spots``.
    width : float, default 280e-6
        Width of the boxes in m, along x and y. No grain grows into a box from its sides.
        That makes grains wider within about 20 um of them, and changes the texture
        within about 50 um, so ``GrainBox.measure`` leaves out the outer 40 um.
    layers : tuple of int, default (4, 4, 3)
        Layers of points of the part from the bottom of a box: those in which the grains
        lose the memory of the grains that they started from, those that are measured,
        and those that melt the measured ones again. The spot is in a measured layer, with
        as many of them below it as above, or one less.
    spacing : float, default 3.4e-6
        Distance in m between the points of the boxes. It is made a little smaller, so that
        a layer is a whole number of points high.

    Returns
    -------
    list of GrainBox
    """
    spots = np.reshape(np.asarray(spots, dtype=float), (-1, 3))
    if len(layers) != 3 or min(layers) < 0 or layers[1] < 1:
        raise ValueError(
            "layers must have three whole numbers: layers to settle, at least one to "
            "measure, and layers above them."
        )
    if not 0 < spacing <= width / 10:
        raise ValueError("The spacing must be at most a tenth of the width of a box.")
    if not _have_room(part, spots, layers).all():
        raise ValueError(
            f"A box needs {layers[0] + (layers[1] - 1) // 2} layers below the layer of "
            f"its spot and {layers[1] // 2 + layers[2]} above."
        )
    watchers = [_Watcher(part, spot, width, layers, spacing) for spot in spots]
    # The model is not changed
    model = copy.copy(thermal_map)
    model._watchers = watchers
    liquidus = model.liquidus_temperature - model.initial_temperature
    for watcher in watchers:
        watcher.liquidus = np.float32(liquidus)
    values = get_conditions(model.run(part), layers=layers[1])
    for watcher in watchers:
        watcher.box.measured_layers = layers[1]
        point = _find_point(part, watcher.box.spot)
        watcher.box.conditions = {label: float(v[point]) for label, v in values.items()}
    return [watcher.box for watcher in watchers]


class GrainBox:
    """
    A box of a part with the times at which its points freeze, from ``simulate_heat``.

    Attributes
    ----------
    spot : ndarray
        The place in the part that it stands for, in m.
    spacing : float
        Distance between its points in m.
    origin : ndarray
        Position of its first point in m.
    metal : ndarray of bool, shape (nx, ny, nz)
        Which points are inside the part.
    conditions : dict of float
        What ``get_conditions`` gives for the spot, with as many layers as are measured.
    measured_layers : int
        How many layers those are.
    measured : tuple of float
        Lowest and highest z of the layers that are measured, in m.
    passes : list of tuple
        For each pass of the laser that melted something in the box: the layer of the
        part, the points that froze after it, when they did in s from the start of the
        layer, their cooling rates in K/s, and the points that were still liquid when the
        next pass started.
    """

    def __init__(self, spot, spacing, origin, metal, measured, start):
        self.spot, self.spacing, self.origin = spot, spacing, origin
        self.metal, self.measured = metal, measured
        # Height of the bottom of the lowest layer: below it is what was there before
        self._start = start
        self.passes = []
        self.conditions, self.measured_layers = {}, 4

    @property
    def axes(self):
        """The coordinates of the points along x, y and z."""
        return [o + np.arange(n) * self.spacing for o, n in zip(self.origin, self.metal.shape)]  # fmt: skip

    def grow(self, model, seed=0, start_width=15e-6):
        """
        Grow grains in the box, one pass of the laser after the other.

        Each pass grows from the grains that the one before has left, so a layer grows
        from the one below. The metal below the first layer starts with random grains.

        Parameters
        ----------
        model : SolidificationModel
            The growth law and the nucleation. Its ``seed`` is not used, because each
            pass gets one of its own.
        seed : int, default 0
            Seed of the starting grains and of nucleation. With another one, the box
            gives another sample of the same grains.
        start_width : float, default 15e-6
            Width in m of the starting grains, as the cube root of their mean volume. The
            closer it is to that of the grains in the part, the sooner they settle.

        Returns
        -------
        Material
            The box with the grains in the fields of the model (``grain`` and
            ``orientation`` unless it has other names) and ``solid``, and from the last
            solidification of each point: ``thermal_gradient``, ``front_speed``, and
            ``layer``, the number of the layer of the part whose scan melted it, or -1.
        """
        shape, size = self.metal.shape, self.spacing
        random = np.random.default_rng(seed)
        axes = self.axes
        solid = self.metal & (axes[2] < self._start)[None, None, :]
        grains, rotations = _start_grains(axes, solid, start_width, random)
        layer = np.full(shape, -1)
        rate = np.full(shape, np.nan)
        gradient = np.full((*shape, 3), np.nan)
        messages = {}
        for number, points, times, rates, liquid in self.passes:
            places = np.unravel_index(points, shape)
            # The melt with two points around it
            window = tuple(
                slice(max(ids.min() - 2, 0), min(ids.max() + 3, n))
                for ids, n in zip(places, shape)
            )
            time, cooling = np.full((2, *shape), np.nan)
            time.ravel()[points] = times
            cooling.ravel()[points] = rates
            is_liquid = np.zeros(shape, dtype=bool)
            is_liquid.ravel()[liquid] = True
            time, cooling = time[window], cooling[window]
            melted = np.isfinite(time)
            # No grain grows from what is still liquid, or from powder
            is_there = solid[window] & ~is_liquid[window]
            used, local = np.unique(grains[window], return_inverse=True)
            piece = Material(
                dimensions=list(melted.shape),
                spacing=[size] * 3,
                origin=[o + part.start * size for o, part in zip(self.origin, window)],
            )
            piece = piece.create_fields(
                {
                    model.grain_label: local.ravel(),
                    "liquidus_time": (time - np.nanmin(time)).ravel(),
                    "cooling_rate": cooling.ravel(),
                    "solid": (is_there | melted).ravel().astype(int),
                }
            ).create_regional_fields(
                model.grain_label,
                {
                    model.grain_label: np.arange(len(used)),
                    model.orientation_label: Orientation(rotations[used], "p"),
                },
            )
            this = copy.copy(model)
            this.seed = int(random.integers(2**31))
            with warnings.catch_warnings(record=True) as caught:
                warnings.simplefilter("always")
                piece = this.run(piece)
            for warning in caught:
                kind = str(warning.message).split(" ", 1)[-1][:40]
                messages.setdefault(kind, []).append(str(warning.message))
            local = np.asarray(piece.extract(model.grain_label)).reshape(melted.shape)
            table = piece.extract_regional_field(model.grain_label)
            new = table[model.orientation_label].to_numpy()[len(used) :]
            numbers = np.append(used, len(rotations) + np.arange(len(new)))
            if len(new):
                new = np.array([orientation.rotation_matrix for orientation in new])
                rotations = np.concatenate([rotations, new])
            grains[window] = numbers[local]
            solid[window] |= melted
            layer[window][melted] = number
            rate[window][melted] = cooling[melted]
            slopes = np.stack(np.gradient(time, size), axis=-1)
            gradient[window][melted] = (slopes * cooling[..., None])[melted]
        for texts in messages.values():
            warnings.warn(
                f"In {len(texts)} of {len(self.passes)} passes: {texts[0]}",
                stacklevel=2,
            )
        return self._make_material(model, grains, rotations, solid, layer, rate, gradient)  # fmt: skip

    def _make_material(self, model, grains, rotations, solid, layer, rate, gradient):
        used, numbers = np.unique(grains, return_inverse=True)
        with np.errstate(invalid="ignore", divide="ignore"):
            speed = rate / np.linalg.norm(gradient, axis=-1)
        material = Material(
            dimensions=list(self.metal.shape),
            spacing=[self.spacing] * 3,
            origin=list(self.origin),
        )
        return material.create_fields(
            {
                model.grain_label: numbers.ravel(),
                "solid": solid.ravel().astype(int),
                "layer": layer.ravel(),
                "front_speed": speed.ravel(),
                "thermal_gradient": Vector(gradient.reshape(-1, 3), "p"),
            }
        ).create_regional_fields(
            model.grain_label,
            {
                model.grain_label: np.arange(len(used)),
                model.orientation_label: Orientation(rotations[used], "p"),
            },
        )

    def measure(self, grown, edge=40e-6, grain_label="grain", orientation_label="orientation"):  # fmt: skip
        """
        Size, shape and texture of the grains in the measured layers.

        Parameters
        ----------
        grown : Material
            What ``grow`` gave.
        edge : float, default 40e-6
            How much is left out along the sides of the box, in m.
        grain_label, orientation_label : str
            The fields with the grains and their orientations.

        Returns
        -------
        dict
            - ``width``: mean distance in m between grain boundaries along lines in the
              layers, along x and y together.
            - ``length``: the same along z.
            - ``elongation``: length over width.
            - ``texture``: 1 if every grain has a <100> direction along z, 0 without
              texture. It is ``(m - 0.6) / 0.4`` with m the mean over the volume of the
              sum of the fourth powers of the cosines between z and the three <100>
              directions. Below 0, <100> avoids z.
            - ``near_z``: share of the volume with a <100> direction within 15 degrees of
              z, over that without texture (0.102). It says the same as the texture, but
              scatters more from box to box.
            - ``trend``: how much wider the grains are in the upper half of the measured
              layers than in the lower half, as a fraction. Far from 0, they have not
              settled, or the box is too small.
            - ``num_grains``: how many grains there are in the measured part.
        """
        shape = self.metal.shape
        n = int(round(edge / self.spacing))
        if min(shape[:2]) <= 2 * n:
            raise ValueError("The box is too narrow to leave out so much at its sides.")
        z = self.axes[2]
        solid = np.asarray(grown.extract("solid")).reshape(shape) > 0
        inside = np.zeros(shape, dtype=bool)
        inside[n : shape[0] - n, n : shape[1] - n] = True
        inside &= solid & (z > self.measured[0]) & (z < self.measured[1])
        if not inside.any():
            raise ValueError("There is no metal in the middle of the box.")
        grains = np.asarray(grown.extract(grain_label)).reshape(shape)
        # Boundaries for each m of a line. Those at the sides of the metal do not count
        lines = np.zeros((3, 2))
        upper = z > np.mean(self.measured)
        halves = [np.broadcast_to(part, shape) for part in (~upper, upper)]
        for axis in range(3):
            a, b = [
                tuple(part if k == axis else slice(None) for k in range(3))
                for part in (slice(-1), slice(1, None))
            ]
            both = inside[a] & inside[b]
            crossed = both & (grains[a] != grains[b])
            lines[axis] = [np.sum(crossed), np.sum(both)]
            if axis == 0:
                counts = np.zeros((2, 2))
            if axis < 2:
                counts += [
                    [np.sum(crossed & half[a]), np.sum(both & half[a])]
                    for half in halves
                ]
        across = lines[0] + lines[1]
        with np.errstate(divide="ignore", invalid="ignore"):
            width = self.spacing * across[1] / across[0]
            length = self.spacing * lines[2, 1] / lines[2, 0]
            lower_width, upper_width = counts[:, 1] / counts[:, 0]
            trend = upper_width / lower_width - 1
        table = grown.extract_regional_field(grain_label)
        rotations = Orientation.from_list(table[orientation_label].tolist())
        cosines = np.abs(rotations.rotation_matrix[:, 2, :])
        volumes = np.bincount(grains[inside], minlength=len(cosines))
        share = volumes / volumes.sum()
        near = np.max(cosines, axis=1) >= np.cos(np.radians(15))
        chance = 3 * (1 - np.cos(np.radians(15)))
        return {
            "width": float(width),
            "length": float(length),
            "elongation": float(length / width),
            "texture": float((share @ np.sum(cosines**4, axis=1) - 0.6) / 0.4),
            "near_z": float(share @ near / chance),
            "trend": float(trend),
            "num_grains": int(np.sum(volumes > 0)),
        }


def _start_grains(axes, solid, width, random):
    """Random grains in the metal that is there at the start, and their orientations. All
    other points have grain 0 until they melt."""
    low = np.array([axis[0] for axis in axes]) - 3 * width
    high = np.array([axis[-1] for axis in axes]) + 3 * width
    if solid.any():
        high[2] = axes[2][solid.any(axis=(0, 1))][-1] + 3 * width
    number = max(int(random.poisson(np.prod(high - low) / width**3)), 1)
    seeds = low + random.random((number, 3)) * (high - low)
    grains = np.zeros(solid.shape, dtype=np.int64)
    places = np.nonzero(solid)
    points = np.column_stack([axis[ids] for axis, ids in zip(axes, places)])
    grains[places] = cKDTree(seeds).query(points)[1]
    # Random quaternions, for the same orientations on every version of SciPy
    q = random.normal(size=(number, 4))
    a, b, c, d = (q / np.linalg.norm(q, axis=1, keepdims=True)).T
    rows = [
        [a * a + b * b - c * c - d * d, 2 * (b * c - a * d), 2 * (b * d + a * c)],
        [2 * (b * c + a * d), a * a - b * b + c * c - d * d, 2 * (c * d - a * b)],
        [2 * (b * d - a * c), 2 * (c * d + a * b), a * a - b * b - c * c + d * d],
    ]
    return grains, np.moveaxis(np.array(rows), -1, 0)


def _find_point(part, place):
    ids = (np.asarray(place) - part.origin) / part.spacing
    ids = np.clip(np.rint(ids).astype(int), 0, np.asarray(part.dimensions) - 1)
    return np.ravel_multi_index(tuple(ids), np.asarray(part.dimensions).astype(int))


def _get_lowest_layer(part, height, layers):
    """The lowest layer of a box with a spot at a height."""
    layer = np.rint((height - part.origin[2]) / part.spacing[2]).astype(int)
    return layer - (layers[1] - 1) // 2 - layers[0]


def _have_room(part, places, layers):
    first = _get_lowest_layer(part, places[:, 2], layers)
    return (first >= 0) & (first + sum(layers) <= part.dimensions[2])


class _Watcher:
    """
    Follows the temperature in one box while ``ThermalMap`` runs.

    The heat is on the fine grids of the map around the laser, and older heat on the grid
    of the part. Both go onto the points of the fine grids inside the box, whose
    temperatures are those of the map, and from there with curves of third order onto the
    points of the box. All temperatures here are rises above the initial temperature.
    """

    def __init__(self, part, spot, width, layers, spacing):
        size, corner = np.asarray(part.spacing, float), np.asarray(part.origin, float)
        corner = corner - size / 2
        # A layer is a whole number of points high
        spacing = size[2] / np.ceil(size[2] / spacing - 1e-6)
        first = int(_get_lowest_layer(part, spot[2], layers))
        self.first, self.last = first, first + sum(layers) - 1
        bottom = corner[2] + first * size[2]
        across = int(round(width / spacing))
        # Deep enough for the first pools, which melt what was there before
        self._depth = 1 + int(np.ceil(max(4 * size[2], 160e-6) / spacing))
        down = self._depth
        shape = across, across, down + int(round(sum(layers) * size[2] / spacing))
        origin = np.array([*(spot[:2] - (across - 1) / 2 * spacing), bottom])
        origin[2] += (0.5 - down) * spacing
        self._corner = corner
        measured = bottom + np.array([layers[0], layers[0] + layers[1]]) * size[2]
        self.box = GrainBox(
            np.array(spot), spacing, origin, np.zeros(shape, bool), tuple(measured), bottom
        )  # fmt: skip
        self._is_ready = False

    def start_layer(self, grid, parts, starts):
        """Get ready for a layer. Returns whether it is one of the box."""
        self._layer = grid.top - grid.offset[2] - 1
        if not self.first <= self._layer <= self.last:
            return False
        if not self._is_ready:
            self._prepare(grid, parts)
        self._starts, self._pass = starts, 0
        # What is not metal takes the temperature of the nearest metal, as no heat passes
        is_there = self._ids[2] < grid.top
        self._is_metal = self._fine_metal & is_there
        self._fill = _find_nearest(self._is_metal, grid.spacing / parts)
        metal = grid.solid[self._window].copy()
        metal[:, :, max(grid.top - self._window[2].start, 0) :] = False
        self._old_fill = _find_nearest(metal, grid.spacing)
        height = grid.top - grid.offset[2]
        top = self._corner[2] + height * grid.spacing[2]
        self._can_melt = self.box.metal & (self.box.axes[2] < top)
        self._rise = np.zeros(self.box.metal.shape, dtype=np.float32)
        self._time = np.full(self.box.metal.shape, np.nan)
        self._rate = np.zeros(self.box.metal.shape, dtype=np.float32)
        self._hot, self._old = None, []
        return True

    def _prepare(self, grid, parts):
        size, axes = grid.spacing, self.box.axes
        small = size / parts
        places = [axis - corner for axis, corner in zip(axes, self._corner)]
        # Points of the fine grids, counted from the corner of the part
        low = [int(np.floor(p[0] / d - 0.5)) - 2 for p, d in zip(places, small)]
        high = [int(np.ceil(p[-1] / d - 0.5)) + 3 for p, d in zip(places, small)]
        fine = [np.arange(a, b) for a, b in zip(low, high)]
        self._curves = [
            _get_curves(p / d - 0.5 - a, b - a)
            for p, d, a, b in zip(places, small, low, high)
        ]
        # The points of the part and the plate that they are in
        limits = grid.solid.shape
        ids = [np.floor_divide(f, n) + o for f, n, o in zip(fine, parts, grid.offset)]
        inside = [(i >= 0) & (i < n) for i, n in zip(ids, limits)]
        self._ids = ids = [np.clip(i, 0, n - 1) for i, n in zip(ids, limits)]
        self._fine_metal = grid.solid[np.ix_(*ids)] & _combine(inside)
        self._window = tuple(
            slice(max(i[0] - 2, 0), min(i[-1] + 3, n)) for i, n in zip(ids, limits)
        )
        self._old_curves = [
            _get_curves((f + 0.5) / n - 0.5 + o - part.start, part.stop - part.start)
            for f, n, o, part in zip(fine, parts, grid.offset, self._window)
        ]
        self._places = np.stack(np.meshgrid(*fine, indexing="ij"), axis=-1)
        self._places = self._places.reshape(-1, 3) + grid.offset * parts
        ids = [np.floor(p / d).astype(int) + o for p, d, o in zip(places, size, grid.offset)]  # fmt: skip
        inside = [(i >= 0) & (i < n) for i, n in zip(ids, limits)]
        ids = [np.clip(i, 0, n - 1) for i, n in zip(ids, limits)]
        self.box.metal = grid.solid[np.ix_(*ids)] & _combine(inside)
        self._is_ready = True

    def find_places(self, patch):
        """The points of the box on the grid of a patch. For all others there is none."""
        places = self._places - patch.corner * patch.parts
        here = np.all((places >= 0) & (places < patch.solid.shape), axis=1)
        here &= self._is_metal.ravel()
        # Threads ask at the same time, so each patch keeps its own
        here = np.flatnonzero(here)
        watched = patch.__dict__.setdefault("watched", {})
        begin = sum(len(places) for _, places in watched.values())
        watched[id(self)] = begin, here
        return places[here]

    def add_old(self, grid):
        """Take the heat that is on the grid of the part."""
        rise = np.zeros([part.stop - part.start for part in self._window])
        old = grid.rise[self._window]
        rise[:, :, : old.shape[2]] = old
        shape = self._is_metal.shape
        whole = tuple(np.array([[0, n] for n in shape]).ravel())
        new = np.empty(shape)
        _interpolate(rise, self._old_fill, *self._old_curves, whole, new)
        self._old.append(new.ravel())

    def follow(self, time, length, number, patches):
        """Follow the points through a stretch of time. patches: each with what it gave,
        in which the points of the boxes come one box after the other."""
        old, self._old = np.array(self._old), []
        heat = []
        for patch, values in patches:
            begin, here = patch.watched[id(self)]
            if len(here):
                heat.append((here, values[:, begin : begin + len(here)]))
        hottest = old.max() + sum(values.max() for _, values in heat)
        if self._hot is None and hottest < self.liquidus:
            return
        curve = _get_curve(len(old) - 1, number)
        curves = [_get_curve(len(values) - 1, number) for _, values in heat]
        whole = np.arange(old.shape[1])
        step = length / number
        for m in range(1, number + 1):
            now = time + m * step
            rise = np.zeros(old.shape[1])
            _look_up(old, *curve, m, whole, rise)
            for (here, values), each in zip(heat, curves):
                _look_up(values, *each, m, here, rise)
            while (
                self._pass + 1 < len(self._starts)
                and now > self._starts[self._pass + 1] + 1e-9
            ):
                self._end_pass()
            self._step(rise.reshape(self._is_metal.shape), now - step, step)

    def _step(self, rise, start, step):
        """See which points cooled to the liquidus in a time step."""
        window = None
        low, high = _find_hot(rise, self._is_metal, float(self.liquidus))
        if low[0] <= high[0]:
            window = np.array(
                [
                    np.searchsorted(curve[0], [a - _MARGIN - 1, b + _MARGIN])
                    for a, b, curve in zip(low, high, self._curves)
                ]
            )
        if window is None and self._hot is None:
            return
        # Also where it was hot before
        both = [each for each in (window, self._hot) if each is not None]
        both = np.array(both)
        whole = np.column_stack([both[:, :, 0].min(axis=0), both[:, :, 1].max(axis=0)])
        self._hot = window
        new = np.empty([b - a for a, b in whole], dtype=np.float32)
        _interpolate(rise, self._fill, *self._curves, tuple(whole.ravel()), new)
        part = tuple(slice(a, b) for a, b in whole)
        _find_falls(
            self._rise[part], new, self._can_melt[part], self.liquidus, start, step,
            self._time[part], self._rate[part],
        )  # fmt: skip

    def _end_pass(self):
        """Write down what froze since the last pass started."""
        froze = np.isfinite(self._time)
        if froze.any():
            is_liquid = (self._rise >= self.liquidus) & self._can_melt
            points = np.flatnonzero(froze & ~is_liquid)
            if len(points):
                times = self._time.ravel()[points] - self._starts[0]
                self.box.passes.append(
                    (
                        self._layer,
                        points.astype(np.int32),
                        times,
                        self._rate.ravel()[points],
                        np.flatnonzero(is_liquid).astype(np.int32),
                    )
                )
            self._time[:] = np.nan
        self._pass += 1

    def end_layer(self):
        self._end_pass()
        if self._layer == self.last:
            # Only the box is kept
            box = self.box
            self.__dict__ = {"box": box, "first": self.first, "last": self.last}


def _combine(inside):
    x, y, z = inside
    return x[:, None, None] & y[None, :, None] & z[None, None, :]


def _find_nearest(metal, spacing):
    """For each point the number of the nearest that is metal."""
    if not metal.any():
        return np.arange(metal.size).reshape(metal.shape)
    ids = distance_transform_edt(
        ~metal, sampling=spacing, return_distances=False, return_indices=True
    )
    return np.ravel_multi_index(tuple(ids), metal.shape)


def _get_curves(places, number):
    """How to get values at places between points, with curves of third order: the first
    of four points, and what each of them counts."""
    first = np.clip(np.floor(places).astype(int) - 1, 0, number - 4)
    x = places - first
    weights = np.ones((len(places), 4))
    for i in range(4):
        for j in range(4):
            if i != j:
                weights[:, i] *= (x - j) / (i - j)
    return first, weights


@njit(cache=True)
def _look_up(values, first, weights, m, places, total):
    """Add the values at one of the times between those that are known, each at its place.
    No place comes twice."""
    if len(values) == len(first):
        for i in range(len(places)):
            total[places[i]] += values[m, i]
        return
    a, b, c, d = (
        values[first[m]],
        values[first[m] + 1],
        values[first[m] + 2],
        values[first[m] + 3],
    )
    w0, w1, w2, w3 = weights[m]
    for i in range(len(places)):
        total[places[i]] += w0 * a[i] + w1 * b[i] + w2 * c[i] + w3 * d[i]


@njit(cache=True)
def _find_hot(rise, is_metal, liquidus):
    """The lowest and the highest place along x, y and z of metal that is liquid. Without
    any, the lowest is above the highest."""
    low, high = np.array(rise.shape), np.full(3, -1)
    for i in range(rise.shape[0]):
        for j in range(rise.shape[1]):
            for k in range(rise.shape[2]):
                if rise[i, j, k] >= liquidus and is_metal[i, j, k]:
                    for axis, place in enumerate((i, j, k)):
                        low[axis] = min(low[axis], place)
                        high[axis] = max(high[axis], place)
    return low, high


@njit(cache=True, parallel=True)
def _interpolate(values, fill, curve_x, curve_y, curve_z, window, out):
    """Values on a finer grid, for the part of it in a window, along z, y and x in turn.
    fill has for each point the number of the one whose value counts there."""
    (first_x, weights_x), (first_y, weights_y) = curve_x, curve_y
    first_z, weights_z = curve_z
    x0, x1, y0, y1, z0, z1 = window
    known = values.ravel()
    begin, end = first_x[x0:x1].min(), first_x[x0:x1].max() + 4
    left, right = first_y[y0:y1].min(), first_y[y0:y1].max() + 4
    planes = np.empty((end - begin, y1 - y0, z1 - z0), dtype=out.dtype)
    for i in prange(end - begin):
        lines = np.empty((right - left, z1 - z0), dtype=out.dtype)
        for j in range(right - left):
            for k in range(z1 - z0):
                total = 0.0
                for n in range(4):
                    point = fill[begin + i, left + j, first_z[z0 + k] + n]
                    total += weights_z[z0 + k, n] * known[point]
                lines[j, k] = total
        for j in range(y1 - y0):
            a = first_y[y0 + j] - left
            w = weights_y[y0 + j]
            for k in range(z1 - z0):
                planes[i, j, k] = (
                    w[0] * lines[a, k]
                    + w[1] * lines[a + 1, k]
                    + w[2] * lines[a + 2, k]
                    + w[3] * lines[a + 3, k]
                )
    for i in prange(x1 - x0):
        a = first_x[x0 + i] - begin
        w = weights_x[x0 + i]
        for j in range(y1 - y0):
            for k in range(z1 - z0):
                out[i, j, k] = (
                    w[0] * planes[a, j, k]
                    + w[1] * planes[a + 1, j, k]
                    + w[2] * planes[a + 2, j, k]
                    + w[3] * planes[a + 3, j, k]
                )


@njit(cache=True, parallel=True)
def _find_falls(old, new, can_melt, liquidus, start, step, times, rates):
    """Write down when points cooled to the liquidus, and how fast. old gets the new
    temperatures."""
    for i in prange(old.shape[0]):
        for j in range(old.shape[1]):
            for k in range(old.shape[2]):
                before, after = old[i, j, k], new[i, j, k]
                old[i, j, k] = after
                if can_melt[i, j, k] and before >= liquidus and after < liquidus:
                    fall = before - after
                    times[i, j, k] = start + step * (before - liquidus) / fall
                    rates[i, j, k] = fall / step

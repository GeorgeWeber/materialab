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
The heat of a moving laser in a part, on a fine grid where it is new and on a coarse one
where it is old.

New heat is narrow and needs points much closer than those of the part, but only around
the place where the laser has just been. So each stretch of the path gets a small grid of
its own, a ``Patch``, with the shape of the metal around it. When its heat has become as
wide as a few points of the part, it goes onto the grid of the part and of the base
plate, the ``HeatGrid``, which carries it for the rest of the build. With constant
properties the temperature is the sum of them all.

On both grids no heat passes from metal to a point that is not metal, so walls, steps,
overhangs and holes need no treatment of their own. All temperatures in this module are
rises above the initial temperature.
"""

import numpy as np
from numba import njit, prange
from scipy.ndimage import distance_transform_edt


class Patch:
    """
    The heat of a stretch of the laser path, on a fine grid around it.

    Heat goes in as a Gaussian around the axis of the laser, and as half a Gaussian below
    the top. Each place gives it to the metal below, down to the first gap. Heat beside
    the metal of the layer goes to the mirror image of its place in the edge.

    Parameters
    ----------
    grid : HeatGrid
        The grid of the part, with the layer that is scanned at its top.
    scans : ndarray
        The pieces of the path that give off this heat, one row for each: start and end
        time, x, y, velocity along x and y, and power.
    widths : tuple of float
        Standard deviation of the heat in the plane and in depth, in m.
    strength : float
        Absorptivity over the heat capacity per volume.
    reach : float
        How far the patch goes on around the path and below the top, in m.
    parts : ndarray of int
        Into how many points a point of the part is divided along each axis. Odd, so that
        one of them has the same middle.
    """

    def __init__(self, grid, scans, widths, strength, reach, parts):
        self.scans, self.widths, self.strength = scans, widths, strength
        self.stop = scans[-1, 1]
        self.diffusivity = grid.diffusivity
        spacing = grid.spacing
        top = grid.centers[2][grid.top - 1] + spacing[2] / 2
        ends = scans[:, 2:4] + scans[:, 4:6] * (scans[:, 1] - scans[:, 0])[:, None]
        places = np.concatenate([scans[:, 2:4], ends])
        low = [*(places.min(axis=0) - reach), top - reach]
        high = [*(places.max(axis=0) + reach), top]
        self.window = tuple(
            slice(*np.searchsorted(centers, [a, b]))
            for centers, a, b in zip(grid.centers, low, high)
        )
        # Leave out what is only powder
        metal = grid.solid[self.window]
        for axis in range(2):
            inside = np.flatnonzero(metal.any(axis=(1 - axis, 2)))
            first = self.window[axis].start
            trimmed = slice(first + inside[0], first + inside[-1] + 1)
            self.window = (*self.window[:axis], trimmed, *self.window[axis + 1 :])
        self.parts = np.asarray(parts)
        self.corner = np.array([part.start for part in self.window])
        solid = grid.solid[self.window]
        for axis in range(3):
            solid = np.repeat(solid, parts[axis], axis=axis)
        self.solid = np.ascontiguousarray(solid)
        self.spacing = spacing / parts
        self.centers = [
            centers[first] - d / 2 + (np.arange(n) + 0.5) * e
            for centers, first, d, n, e in zip(
                grid.centers, self.corner, spacing, solid.shape, self.spacing
            )
        ]
        # Half of the digits are enough for heat that is only here for a short time
        self.rise = np.zeros(solid.shape, dtype=np.float32)
        # The bottom of the base plate, if the patch gets that far
        self.is_held = self.corner[2] == 0
        self._factors = {}

        # What each point gets of the heat that goes into its column
        metal = np.logical_and.accumulate(self.solid[:, :, ::-1], axis=2)[:, :, ::-1]
        depth = (top - self.centers[2]) / widths[1]
        share = metal * np.where(depth < 6, np.exp(-0.5 * depth**2), 0)
        total = share.sum(axis=2, keepdims=True)
        self._share = share / np.where(total > 0, total, 1) / np.prod(self.spacing)
        self._share = self._share.astype(np.float32)
        self._lowest = np.flatnonzero(share.any(axis=(0, 1)))[0]
        # Beside the patch there may be no metal either. The laser can be there, but no
        # more than about a point of the part away.
        self._size = np.ceil(4.5 * widths[0] / self.spacing[:2]).astype(int)
        self._margin = self._size + 2 * self.parts[:2]
        margins = [(n, n) for n in self._margin]
        self._mirror = _find_mirror_images(np.pad(self.solid[:, :, -1], margins))
        self._mirror -= self._margin[:, None, None]

    def spread(self, start, duration):
        """Let the heat flow for a short time from a start, with the laser on its way."""
        part, added = self._get_added(start, start + duration)
        # Half of the new heat before the flow and half after it
        self.rise[part] += added
        if duration not in self._factors:
            widths = [np.full(n, d) for n, d in zip(self.rise.shape, self.spacing)]
            self._factors[duration] = _factorize_all(
                self.solid,
                widths,
                self.diffusivity * duration,
                self.is_held,
                np.float32,
            )
        _flow_all(self.rise, self._factors[duration])
        self.rise[part] += added

    def _get_added(self, start, stop):
        """Half of the rise from the laser between two times, and where it is."""
        scans = self.scans
        begin, end = np.maximum(scans[:, 0], start), np.minimum(scans[:, 1], stop)
        columns = np.zeros(self.solid.shape[:2], dtype=np.float32)
        for n in np.flatnonzero(end > begin):
            # Moved by less than half a width, the laser is as good as in the middle
            length = np.linalg.norm(scans[n, 4:6]) * (end[n] - begin[n])
            count = int(np.ceil(length / (0.5 * self.widths[0]) + 1e-9))
            count = max(count, 1)
            heat = scans[n, 6] * (end[n] - begin[n]) * self.strength / count
            for part in (np.arange(count) + 0.5) / count:
                time = begin[n] + part * (end[n] - begin[n])
                place = scans[n, 2:4] + scans[n, 4:6] * (time - scans[n, 0])
                self._add_spot(columns, place, heat / 2)
        x, y = [np.flatnonzero(columns.any(axis=axis)) for axis in (1, 0)]
        if not len(x):
            return np.s_[:0], 0.0
        part = np.s_[x[0] : x[-1] + 1, y[0] : y[-1] + 1, self._lowest :]
        return part, columns[part[:2]][:, :, None] * self._share[part]

    def _add_spot(self, columns, place, heat):
        parts, weights = [], []
        for axis in range(2):
            d, margin = self.spacing[axis], self._margin[axis]
            first = self.centers[axis][0] - margin * d
            middle = int(np.rint((place[axis] - first) / d))
            size = self._size[axis]
            part = slice(max(middle - size, 0), middle + size + 1)
            number = self._mirror.shape[1 + axis]
            centers = first + np.arange(number)[part] * d
            weight = np.exp(-0.5 * ((centers - place[axis]) / self.widths[0]) ** 2)
            parts.append(part)
            weights.append(weight / weight.sum())
        x, y = self._mirror[(slice(None), *parts)]
        np.add.at(columns, (x, y), heat * np.outer(*weights))

    def sample(self, ids):
        """Rise and its gradient in the middle of points of the part that are in the
        window: four numbers for each."""
        ids = (ids - self.corner) * self.parts + self.parts // 2
        return _sample(self.rise, self.solid, self.spacing, ids)

    def give_to(self, grid):
        """
        Put the heat onto the grid of the part. Its numbers are those in the middle of
        points, and the mean of a point is above or below that where the temperature
        curves. The correction moves heat between points and leaves its sum as it is.
        """
        shape = [n for size, p in zip(self.rise.shape, self.parts) for n in (size // p, p)]  # fmt: skip
        mean = self.rise.reshape(shape).mean(axis=(1, 3, 5), dtype=float)
        solid, rise = grid.solid[self.window], mean.copy()
        for axis in range(3):
            step = np.diff(mean, axis=axis) * (1 - 1 / self.parts[axis] ** 2) / 24
            lower = tuple(slice(-1 if a == axis else None) for a in range(3))
            upper = tuple(slice(1 if a == axis else 0, None) for a in range(3))
            step *= solid[lower] & solid[upper]
            rise[lower] -= step
            rise[upper] += step
        grid.rise[self.window] += rise


class HeatGrid:
    """
    The old heat, on the points of the part and of the base plate under it.

    Heat flows along x, y and z in turn, along each by a scheme that is stable for any
    time step and of fourth order in the spacing where that is even (Crandall's). No
    heat passes from metal to a point that is not metal. The base plate keeps the
    initial temperature at its bottom, and is insulated at its sides.

    Parameters
    ----------
    solid : ndarray of bool
        Where the part is, with the axes x, y and z.
    spacing : ndarray
        In m.
    diffusivity : float
        In m^2/s.
    plate_margin, plate_thickness : float
        How far the base plate goes on around the part, and down below it, in m.
    even : float
        Distance in m from the part in which the points of the base plate have the
        spacing of the part. Beyond it they get wider.
    """

    def __init__(
        self, solid, spacing, diffusivity, plate_margin, plate_thickness, even
    ):
        self.spacing = np.asarray(spacing, dtype=float)
        self.diffusivity = diffusivity
        margins = [
            _stretch(spacing[0], plate_margin, even),
            _stretch(spacing[1], plate_margin, even),
            _stretch(spacing[2], plate_thickness, even),
        ]
        x, y, z = margins
        self.offset = np.array([len(x), len(y), len(z)])
        nx, ny, nz = solid.shape
        self.widths = [
            np.concatenate([x[::-1], np.full(nx, spacing[0]), x]),
            np.concatenate([y[::-1], np.full(ny, spacing[1]), y]),
            np.concatenate([z[::-1], np.full(nz, spacing[2])]),
        ]
        self.shape = tuple(len(w) for w in self.widths)
        self.solid = np.zeros(self.shape, dtype=bool)
        self.solid[:, :, : len(z)] = True
        a, b, c = self.offset
        self.solid[a : a + nx, b : b + ny, c:] = solid
        self.rise = np.zeros(self.shape)
        self.volumes = np.einsum("i,j,k->ijk", *self.widths)
        #: Centers of the points, from the lowest corner of the part
        self.centers = [np.cumsum(w) - w / 2 for w in self.widths]
        for centers, widths, number in zip(self.centers, self.widths, self.offset):
            centers -= np.sum(widths[:number])
        self.top = c
        self._factors = {}

    def add_layers(self, number):
        """Have metal in the lowest ``number`` layers of the part."""
        self.top = self.offset[2] + number
        self._factors = {}

    @property
    def heat(self):
        """Heat in the metal over its heat capacity per volume, in K m^3."""
        present = self.solid[:, :, : self.top]
        return np.sum((self.rise * self.volumes)[:, :, : self.top][present])

    def sample(self, ids):
        """Rise and its gradient at points of the part: four numbers for each."""
        solid = self.solid[:, :, : self.top]
        return _sample(self.rise, solid, self.spacing, ids)

    def spread(self, duration):
        """Let the heat flow for a time."""
        solid = self.solid[:, :, : self.top]
        rise = self.rise[:, :, : self.top]
        if duration not in self._factors:
            if len(self._factors) > 2:
                self._factors = {}
            self._factors[duration] = _factorize_all(
                solid, self.widths, self.diffusivity * duration, True
            )
        _flow_all(rise, self._factors[duration])


def _stretch(spacing, length, even):
    """Widths of points that cover a length, even at first and then each 1.3 wider."""
    if length <= 0:
        return np.zeros(0)
    widths = [spacing] * int(np.ceil(min(even, length) / spacing - 1e-9))
    while sum(widths) < length * (1 - 1e-9):
        widths.append(min(1.3 * widths[-1], length - sum(widths)))
    # The last one may be a sliver
    if len(widths) > 1 and widths[-1] < widths[-2] / 2:
        widths[-2:] = [widths[-2] + widths[-1]]
    return np.array(widths)


def _find_mirror_images(metal):
    """For each place of a layer, itself if it is metal, or else its mirror image in the
    nearest edge, or the nearest metal where the image is not metal."""
    ids = np.indices(metal.shape)
    if not metal.any():
        raise ValueError("There is no metal near the laser.")
    nearest = distance_transform_edt(
        ~metal, return_distances=False, return_indices=True
    )
    images = 2 * nearest - ids - np.sign(nearest - ids)
    limits = np.array(metal.shape)[:, None, None]
    fits = np.all((images >= 0) & (images < limits), axis=0)
    images = np.where(fits, images, nearest)
    return np.where(metal[tuple(images)], images, nearest)


def _factorize_all(solid, widths, amount, is_held, kind=float):
    """The factors of a time step, half of it along x and y before z and half after, so
    that the order of the axes evens out within the step."""
    return [
        _factorize(
            solid, axis, widths[axis], part * amount, is_held and axis == 2, kind
        )
        for axis, part in enumerate((0.5, 0.5, 1.0))
    ]


def _flow_all(rise, factors):
    for axis in (0, 1, 2, 1, 0):
        _flow(rise, axis, *factors[axis])


def _factorize(solid, axis, widths, amount, is_held, kind):
    """
    Everything about one time step along an axis that does not depend on the
    temperatures. For the face below each point: the flow for a difference of 1 K, and
    how much the change of one of its points counts for the other. For the bottom: the
    flow for 1 K. For each point, with the axis first: whether heat passes the face below
    it, and the two numbers of the elimination in ``_flow``.
    """
    n = solid.shape[axis]
    widths = widths[:n]
    # The bottom of the base plate is held at a rise of zero
    base = amount * 2 / widths[0] if is_held else 0.0
    flow, beside = np.zeros((2, n + 1))
    flow[1:-1] = amount * 2 / (widths[1:] + widths[:-1])
    beside[1:-1] = np.minimum(widths[1:], widths[:-1]) / 12 - flow[1:-1] / 2
    metal = np.ascontiguousarray(np.transpose(solid, _ORDERS[axis]))
    is_open = np.zeros((n + 1, *metal.shape[1:]), dtype=kind)
    is_open[1:-1] = metal[1:] & metal[:-1]
    upper, pivot = _eliminate(metal, is_open, widths, beside, base)
    return (
        flow.astype(kind),
        beside.astype(kind),
        kind(base),
        is_open,
        upper.astype(kind),
        pivot.astype(kind),
    )


# The axes of the grid with that of the flow first
_ORDERS = [(0, 1, 2), (1, 0, 2), (2, 0, 1)]


@njit(cache=True, parallel=True)
def _eliminate(metal, is_open, widths, beside, base):
    n, rows, columns = metal.shape
    upper = np.zeros(metal.shape)
    pivot = np.zeros(metal.shape)
    for j in prange(rows):
        for k in range(columns):
            before = 0.0  # what the point below hands on
            for i in range(n):
                if not metal[i, j, k]:
                    before = 0.0
                    continue
                low = beside[i] * is_open[i, j, k]
                high = beside[i + 1] * is_open[i + 1, j, k]
                middle = widths[i] - low - high - low * before
                if i == 0:
                    middle += base / 2
                pivot[i, j, k] = 1 / middle
                before = high / middle
                upper[i, j, k] = before
    return upper, pivot


@njit(cache=True, parallel=True)
def _flow(rise, axis, flow, beside, base, is_open, upper, pivot):
    """One time step along an axis: the change of each point solves a chain of
    equations from one end of the metal to the other."""
    n, rows, columns = pivot.shape
    # Chains side by side in memory go through the processor together
    size = max(512 // columns, 1)
    for block in prange((rows + size - 1) // size):
        first, last = block * size, min((block + 1) * size, rows)
        here = np.empty((n, (last - first) * columns), dtype=rise.dtype)
        _copy(here, rise, axis, first, last, True)
        a, b = first * columns, last * columns
        shape = n, rows * columns
        _flow_block(
            here, flow, beside, base, is_open.reshape((n + 1, shape[1])),
            upper.reshape(shape), pivot.reshape(shape), a, b,
        )  # fmt: skip
        _copy(here, rise, axis, first, last, False)


@njit(cache=True)
def _copy(here, rise, axis, first, last, is_there):
    """Copy rows of the grid to a block with the axis of the flow first, or back."""
    n = len(here)
    columns = here.shape[1] // (last - first)
    for j in range(first, last):
        a = (j - first) * columns
        if axis == 2:
            for k in range(columns):
                for i in range(n):
                    if is_there:
                        here[i, a + k] = rise[j, k, i]
                    else:
                        rise[j, k, i] = here[i, a + k]
        else:
            for i in range(n):
                row = rise[i, j] if axis == 0 else rise[j, i]
                for k in range(columns):
                    if is_there:
                        here[i, a + k] = row[k]
                    else:
                        row[k] = here[i, a + k]


@njit(cache=True)
def _flow_block(here, flow, beside, base, is_open, upper, pivot, a, b):
    n, columns = here.shape
    # Numbers far below this are lost against it. Without that they get so small far from
    # the heat that the processor takes many times longer for them.
    tiny = here.dtype.type(1e-15)
    change = np.zeros((n + 1, columns), dtype=here.dtype)
    inward = np.zeros(columns, dtype=here.dtype)
    outward = np.zeros(columns, dtype=here.dtype)
    if base > 0:
        inward[:] = -base * here[0]
    for i in range(n):
        above = here[min(i + 1, n - 1)]
        _get_flow(outward, here[i], above, is_open[i + 1][a:b], flow[i + 1])
        _go_up(
            change[i + 1], change[i], inward, outward, is_open[i][a:b], beside[i],
            pivot[i][a:b], tiny,
        )  # fmt: skip
        inward, outward = outward, inward
    for i in range(n - 2, -1, -1):
        _go_down(change[i + 1], change[i + 2], upper[i][a:b], tiny)
    for i in range(n):
        here[i] += change[i + 1]


@njit(cache=True)
def _get_flow(passed, below, above, is_open, flow):
    for k in range(len(passed)):
        passed[k] = flow * is_open[k] * (below[k] - above[k])


@njit(cache=True)
def _go_up(new, before, inward, outward, is_open, coupling, pivot, tiny):
    for k in range(len(new)):
        change = inward[k] - outward[k] - coupling * is_open[k] * before[k]
        new[k] = (change * pivot[k] + tiny) - tiny


@njit(cache=True)
def _go_down(new, after, factor, tiny):
    for k in range(len(new)):
        new[k] = (new[k] - factor[k] * after[k] + tiny) - tiny


@njit(cache=True, parallel=True)
def _sample(rise, solid, spacing, ids):
    """Rise and its gradient at points, by differences of fourth order. Beyond the metal
    the temperature goes on as in a mirror."""
    values = np.empty((len(ids), 4))
    for n in prange(len(ids)):
        i, j, k = ids[n]
        values[n, 0] = rise[i, j, k]
        for axis in range(3):
            slope = 0.0
            for side in (-1, 1):
                first = _move(solid, i, j, k, axis, side)
                if first == (i, j, k):
                    second = _move(solid, i, j, k, axis, -side)
                else:
                    second = _move(solid, *first, axis, side)
                slope += side * (8 * rise[first] - rise[second])
            values[n, 1 + axis] = slope / (12 * spacing[axis])
    return values


@njit(cache=True)
def _move(solid, i, j, k, axis, side):
    """The next point along an axis, or the same one if there is no metal."""
    a, b, c = i, j, k
    if axis == 0:
        a += side
    elif axis == 1:
        b += side
    else:
        c += side
    if min(a, b, c) < 0:
        return i, j, k
    if a >= solid.shape[0] or b >= solid.shape[1] or c >= solid.shape[2]:
        return i, j, k
    return (a, b, c) if solid[a, b, c] else (i, j, k)

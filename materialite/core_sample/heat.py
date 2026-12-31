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
from numba import get_num_threads, njit, prange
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
        time, x, y, velocity along x and y, and power. With a column, also the standard
        deviation of the heat of the column in depth, in m.
    widths : tuple of float
        Standard deviation of the heat in the plane and in depth, in m.
    strength : float
        Absorptivity over the heat capacity per volume.
    reach : float
        How far the patch goes on around the path and below the top, in m.
    parts : ndarray of int
        Into how many points a point of the part is divided along each axis. Odd, so that
        one of them has the same middle.
    column : tuple of float, optional
        Share of the heat that goes down a column under the laser, and how far the patch
        goes on below the top for it, in m.
    shape : BeamShape, optional
        A beam that is not a round Gaussian. The width in the plane is then that of its
        finest parts.
    """

    def __init__(
        self, grid, scans, widths, strength, reach, parts, column=None, shape=None
    ):
        self.scans, self.widths, self.strength = scans, widths, strength
        self.shape = shape
        self.stop = scans[-1, 1]
        self.diffusivity = grid.diffusivity
        spacing = grid.spacing
        top = grid.centers[2][grid.top - 1] + spacing[2] / 2
        ends = scans[:, 2:4] + scans[:, 4:6] * (scans[:, 1] - scans[:, 0])[:, None]
        places = np.concatenate([scans[:, 2:4], ends])
        down = reach if column is None else max(reach, column[1])
        low = [*(places.min(axis=0) - reach), top - down]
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
        self._faces = _find_faces(self.solid, np.float32, 1)
        self._factors = {}
        #: The rises at other points, one array for each time that ``follow`` was called
        self.seen = []

        # What each point gets of the heat that goes into its column
        metal = np.logical_and.accumulate(self.solid[:, :, ::-1], axis=2)[:, :, ::-1]
        below = top - self.centers[2]
        shares = [_share_out(metal, below / widths[1])]
        #: For each piece of the path, which of the shares it has
        self._kinds = np.zeros(len(scans), dtype=np.int64)
        if column is not None:
            depths, self._kinds = np.unique(scans[:, 7], return_inverse=True)
            near = shares.pop()
            for depth in depths:
                share = near
                # A column that is no deeper than the rest is the same as no column
                if depth > widths[1]:
                    deep = _share_out(metal, below / depth)
                    share = (1 - column[0]) * near + column[0] * deep
                shares.append(share)
        self._share = (np.array(shares) / np.prod(self.spacing)).astype(np.float32)
        self._lowest = np.flatnonzero(np.any(shares, axis=(0, 1, 2)))[0]
        # Beside the patch there may be no metal either. The laser can be there, but no
        # more than about a point of the part away.
        size = 4.5 * widths[0] if shape is None else shape.extent
        self._size = np.ceil(size / self.spacing[:2]).astype(int)
        if shape is not None:
            self._size += 1  # For the correction in _get_weights
        self._margin = self._size + 2 * self.parts[:2]
        margins = [(n, n) for n in self._margin]
        self._mirror = _find_mirror_images(np.pad(self.solid[:, :, -1], margins))
        self._mirror -= self._margin[:, None, None]

    def spread(self, start, duration):
        """Let the heat flow for a short time from a start, with the laser on its way."""
        self.follow(start, duration, 1, np.zeros((0, 3), dtype=np.int64))

    def follow(self, start, duration, number, ids, others=None):
        """
        Let the heat flow for a time in a number of equal steps, with the laser on its
        way.

        Returns what ``sample`` gives for the points before the first step and after each
        one: the times are the first axis. The rises at other points, given by their
        places in the patch, are added to ``seen``. It runs on one thread, and lets others
        run.
        """
        step = duration / number
        if step not in self._factors:
            widths = [np.full(n, d) for n, d in zip(self.rise.shape, self.spacing)]
            self._factors[step] = _factorize_all(
                self._faces, widths, self.diffusivity * step, self.is_held, 1
            )
        spots = self._get_spots(start + np.arange(number) * duration / number, step)
        values = np.empty((number + 1, len(ids), 4))
        if others is None:
            others = np.zeros((0, 3), dtype=np.int64)
        self.seen.append(np.empty((number + 1, len(others)), dtype=self.rise.dtype))
        _follow_patch(
            values, self.rise, self.solid, self.spacing, self._find_middles(ids),
            self._factors[step], spots, self._mirror, self._share, self._lowest,
            others, self.seen[-1],
        )  # fmt: skip
        return values

    def finish(self):
        """Let go of what is only needed as long as heat flows."""
        self._factors, self._faces = {}, None

    def _get_spots(self, starts, step):
        """
        The heat of the laser in each step, as spots that stand still. The number of the
        first spot of each step, and for each spot which share of the heat each depth has
        of it, its heat, its lowest corner in the layer with margins, and its weights at
        the points from there on.
        """
        scans = self.scans
        begin = np.maximum(scans[:, 0], starts[:, None])
        end = np.minimum(scans[:, 1], (starts + step)[:, None])
        steps, rows = np.nonzero(end > begin)
        begin, duration = begin[steps, rows], (end - begin)[steps, rows]
        # Moved by less than half a width, the laser is as good as in the middle
        length = np.linalg.norm(scans[rows, 4:6], axis=1) * duration
        count = np.ceil(length / (0.5 * self.widths[0]) + 1e-9).astype(int)
        count = np.maximum(count, 1)
        heat = scans[rows, 6] * duration * self.strength / count
        first = np.searchsorted(np.repeat(steps, count), np.arange(len(starts) + 1))
        # From here on one row for each spot
        number = np.arange(count.sum()) - np.repeat(np.cumsum(count) - count, count)
        begin, duration, rows, heat, count = [
            np.repeat(values, count) for values in (begin, duration, rows, heat, count)
        ]
        time = begin + (number + 0.5) / count * duration
        places = scans[rows, 2:4] + scans[rows, 4:6] * (time - scans[rows, 0])[:, None]
        corners, away = [], []
        for axis in range(2):
            d, place = self.spacing[axis], places[:, axis]
            low = self.centers[axis][0] - self._margin[axis] * d
            size = self._size[axis]
            corner = np.rint((place - low) / d).astype(int) - size
            centers = low + (corner[:, None] + np.arange(2 * size + 1)) * d
            corners.append(corner)
            away.append(centers - place[:, None])
        # Half of the new heat goes in before the flow and half after it
        return first, self._kinds[rows], heat / 2, *corners, self._get_weights(*away)

    def _get_weights(self, x, y):
        """The share of the heat of each spot that points at some distances get."""
        if self.shape is None:
            weights = []
            for away in (x, y):
                weight = np.exp(-0.5 * (away / self.widths[0]) ** 2)
                weights.append(weight / weight.sum(axis=1, keepdims=True))
            return weights[0][:, :, None] * weights[1][:, None, :]
        edges = [
            np.column_stack([away - d / 2, away[:, -1] + d / 2])
            for away, d in zip((x, y), self.spacing)
        ]
        means = self.shape.get_shares(*edges)
        # The numbers on the grid are those in the middle of points, as in give_to
        weights = means.copy()
        for axis in (1, 2):
            step = np.diff(means, axis=axis) / 24
            lower = tuple(slice(-1 if a == axis else None) for a in range(3))
            upper = tuple(slice(1 if a == axis else 0, None) for a in range(3))
            weights[lower] -= step
            weights[upper] += step
        return weights

    def _find_middles(self, ids):
        """The points here in the middle of points of the part."""
        return (ids - self.corner) * self.parts + self.parts // 2

    def sample(self, ids):
        """Rise and its gradient in the middle of points of the part that are in the
        window: four numbers for each."""
        return _sample(self.rise, self.solid, self.spacing, self._find_middles(ids))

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
        #: Rise of the temperature, up to the highest layer that is there
        self.rise = np.zeros((*self.shape[:2], c))
        self.volumes = np.einsum("i,j,k->ijk", *self.widths)
        #: Centers of the points, from the lowest corner of the part
        self.centers = [np.cumsum(w) - w / 2 for w in self.widths]
        for centers, widths, number in zip(self.centers, self.widths, self.offset):
            centers -= np.sum(widths[:number])
        self.add_layers(0)

    def add_layers(self, number):
        """Have metal in the lowest ``number`` layers of the part."""
        rise, self.top = self.rise, self.offset[2] + number
        self.rise = np.zeros((*self.shape[:2], self.top))
        self.rise[:, :, : rise.shape[2]] = rise
        self._present = np.ascontiguousarray(self.solid[:, :, : self.top])
        # The number of threads may change from one time step to the next
        self._threads = get_num_threads()
        self._faces = _find_faces(self._present, float, self._threads)
        self._factors, self._work = {}, np.empty((0, 0))

    @property
    def heat(self):
        """Heat in the metal over its heat capacity per volume, in K m^3."""
        return np.sum((self.rise * self.volumes[:, :, : self.top])[self._present])

    def sample(self, ids):
        """Rise and its gradient at points of the part: four numbers for each."""
        return _sample(self.rise, self._present, self.spacing, ids)

    def spread(self, duration):
        """Let the heat flow for a time."""
        if duration not in self._factors:
            # Into the memory of the oldest: new memory takes longer than the factors
            old = None
            if len(self._factors) > 1:
                old = self._factors.pop(next(iter(self._factors)))
            self._factors[duration] = _factorize_all(
                self._faces, self.widths, self.diffusivity * duration, True,
                get_num_threads(), old,
            )  # fmt: skip
        *numbers, size = _divide(self.rise.shape, self._threads)
        if self._work.shape != (max(numbers), size):
            self._work = np.empty((max(numbers), size))
        _flow(self.rise, *self._factors[duration], *numbers, self._work)


def _share_out(metal, depth):
    """The part of the heat of its column that each point gets, by its depth in standard
    deviations."""
    share = metal * np.where(depth < 6, np.exp(-0.5 * depth**2), 0)
    total = share.sum(axis=2, keepdims=True)
    return share / np.where(total > 0, total, 1)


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


def _find_faces(solid, kind, threads):
    """For each axis, with that axis first: where there is metal, whether heat passes the
    face below each point (1 or 0), and the blocks from ``_find_same_blocks``."""
    nx, ny, nz = solid.shape
    number_x, number_y, _ = _divide(solid.shape, threads)
    rows = np.arange(number_x + 1) * ny // number_x
    planes = np.arange(number_y + 1) * nx // number_y
    faces = []
    for order, starts in zip(_ORDERS, (rows * nz, planes * nz, planes * ny)):
        metal = np.ascontiguousarray(np.transpose(solid, order))
        is_open = np.zeros((len(metal) + 1, *metal.shape[1:]), dtype=kind)
        is_open[1:-1] = metal[1:] & metal[:-1]
        faces.append((metal, is_open, _find_same_blocks(metal, starts)))
    return faces


def _find_same_blocks(metal, starts):
    """
    For each block of chains, where the first block with the same metal starts.

    Both have the same factors, and ``_flow`` reads those of the first. Most of a grid is
    alike, so the factors that are read are few enough to stay close to the processor.
    Without that, threads that work side by side wait for the memory.
    """
    metal = metal.reshape(len(metal), -1)
    first = {}
    return np.array(
        [
            first.setdefault(metal[:, a:b].tobytes(), a)
            for a, b in zip(starts, starts[1:])
        ]
    )


# The axes of the grid with that of the flow first
_ORDERS = [(0, 1, 2), (1, 0, 2), (2, 0, 1)]


def _factorize_all(faces, widths, amount, is_held, threads, old=None):
    """The factors of a time step, half of it along x and y before z and half after, so
    that the order of the axes evens out within the step. They take the place of old ones,
    if there are any."""
    return tuple(
        _factorize(
            *faces[axis],
            widths[axis],
            part * amount,
            is_held and axis == 2,
            threads,
            old and old[axis][4:6],
        )  # fmt: skip
        for axis, part in enumerate((0.5, 0.5, 1.0))
    )


def _factorize(metal, is_open, same, widths, amount, is_held, threads, old):
    """
    Everything about one time step along an axis that does not depend on the
    temperatures. For the face below each point: the flow for a difference of 1 K, and
    how much the change of one of its points counts for the other. For the bottom: the
    flow for 1 K. For each point, with the axis first: whether heat passes the face below
    it, and the two numbers of the elimination in ``_flow``. And ``same`` as it is.
    """
    n, kind = len(metal), is_open.dtype.type
    widths = widths[:n]
    # The bottom of the base plate is held at a rise of zero
    base = amount * 2 / widths[0] if is_held else 0.0
    flow, beside = np.zeros((2, n + 1))
    flow[1:-1] = amount * 2 / (widths[1:] + widths[:-1])
    beside[1:-1] = np.minimum(widths[1:], widths[:-1]) / 12 - flow[1:-1] / 2
    upper, pivot = old or np.empty((2, *metal.shape), dtype=kind)
    rest = metal, is_open, widths, beside, base, upper, pivot
    if threads > 1:
        _eliminate_side_by_side(*rest, threads)
    else:
        _eliminate(*rest, 0, metal.shape[1])
    flow, beside, base = flow.astype(kind), beside.astype(kind), kind(base)
    return flow, beside, base, is_open, upper, pivot, same


@njit(cache=True, parallel=True)
def _eliminate_side_by_side(
    metal, is_open, widths, beside, base, upper, pivot, threads
):  # fmt: skip
    rows = metal.shape[1]
    for n in prange(threads):
        first, last = n * rows // threads, (n + 1) * rows // threads
        _eliminate(metal, is_open, widths, beside, base, upper, pivot, first, last)


@njit(cache=True, nogil=True)
def _eliminate(metal, is_open, widths, beside, base, upper, pivot, first, last):
    """For some of the rows."""
    n, _, columns = metal.shape
    before = np.zeros((last - first, columns))  # what the point below hands on
    for i in range(n):
        held = base / 2 if i == 0 else 0.0
        for j in range(first, last):
            _eliminate_row(
                metal[i, j], is_open[i, j], is_open[i + 1, j], widths[i], beside[i],
                beside[i + 1], held, before[j - first], upper[i, j], pivot[i, j],
            )  # fmt: skip


@njit(cache=True)
def _eliminate_row(
    metal, is_open, is_open_above, width, beside, beside_above, held, before, upper,
    pivot,
):  # fmt: skip
    for k in range(len(metal)):
        low = beside * is_open[k]
        high = beside_above * is_open_above[k]
        middle = width - low - high - low * before[k] + held
        # Zero where there is no metal
        inverse = metal[k] / middle
        pivot[k] = inverse
        before[k] = metal[k] * (high / middle)
        upper[k] = before[k]


@njit(cache=True, parallel=True)
def _flow(rise, x, y, z, number_x, number_y, work):
    """One time step: along x, y, z, y and x. Along each axis the change of each point
    solves a chain of equations from one end of the metal to the other. x, y and z
    are the factors for each. The numbers of blocks are those of ``_divide``, and work is
    memory with a row for each block."""
    for n in prange(number_x):
        _flow_along_x(rise, x, n, number_x, work[n])
    for n in prange(number_y):
        _flow_in_planes(rise, y, z, n, number_y, work[n])
    for n in prange(number_x):
        _flow_along_x(rise, x, n, number_x, work[n])


@njit(cache=True, nogil=True)
def _flow_on_one_thread(rise, x, y, z, work):
    number_x, number_y, _ = _divide(rise.shape, 1)
    for n in range(number_x):
        _flow_along_x(rise, x, n, number_x, work)
    for n in range(number_y):
        _flow_in_planes(rise, y, z, n, number_y, work)
    for n in range(number_x):
        _flow_along_x(rise, x, n, number_x, work)


@njit(cache=True, nogil=True)
def _divide(shape, threads):
    """
    Into how many blocks to divide the rows along y for the flow along x, and those along
    x for the flow in planes. Chains side by side in memory go through the processor
    together, about 400 of them in a block. There are as many blocks for each thread.

    The last number is how much memory a block needs to work in. It is asked for once and
    not in each step, because threads that ask for memory wait for each other.
    """
    nx, ny, nz = shape
    numbers = []
    for rows in (ny, nx):
        number = max(rows * nz // 384, 1)
        numbers.append(min((number + threads - 1) // threads * threads, rows))
    rows, planes = ny // numbers[0] + 1, nx // numbers[1] + 1
    along_x = (nx + 3) * rows * nz
    in_planes = 2 * planes * ny * nz + (max(ny, nz) + 3) * planes * max(ny, nz)
    return numbers[0], numbers[1], max(along_x, in_planes)


@njit(cache=True, nogil=True)
def _flow_along_x(rise, factors, block, number, work):
    rows, columns = rise.shape[1:]
    a = block * rows // number * columns
    b = (block + 1) * rows // number * columns
    # The chains are side by side as they are
    here, same = rise.reshape((len(rise), rows * columns)), factors[6][block]
    _flow_block(here, a, factors, same, same + b - a, work)


@njit(cache=True, nogil=True)
def _flow_in_planes(rise, factors_y, factors_z, block, number, work):
    """Along y, z and y in some of the planes across x."""
    nx, ny, nz = rise.shape
    first, last = block * nx // number, (block + 1) * nx // number
    planes = last - first
    size = planes * ny * nz
    along_y = work[:size].reshape((ny, planes * nz))
    along_z = work[size : 2 * size].reshape((nz, planes * ny))
    work = work[2 * size :]
    same_y, same_z = factors_y[6][block], factors_z[6][block]
    for i in range(planes):
        for j in range(ny):
            for k in range(nz):
                along_y[j, i * nz + k] = rise[first + i, j, k]
    _flow_block(along_y, 0, factors_y, same_y, same_y + planes * nz, work)
    _turn(along_z, along_y, planes)
    _flow_block(along_z, 0, factors_z, same_z, same_z + planes * ny, work)
    _turn(along_y, along_z, planes)
    _flow_block(along_y, 0, factors_y, same_y, same_y + planes * nz, work)
    for i in range(planes):
        for j in range(ny):
            for k in range(nz):
                rise[first + i, j, k] = along_y[j, i * nz + k]


@njit(cache=True)
def _turn(new, old, planes):
    """Swap the two axes in each plane."""
    rows, columns = len(new), len(old)
    for i in range(planes):
        for j in range(rows):
            for k in range(columns):
                new[j, i * columns + k] = old[k, i * rows + j]


@njit(cache=True, nogil=True)
def _flow_block(here, start, factors, a, b, work):
    """Solve the chains that begin at a column of ``here``, with the factors of the chains
    a to b of the grid."""
    flow, beside, base = factors[:3]
    n, columns = len(here), b - a
    number = factors[4][0].size
    is_open = factors[3].reshape((n + 1, number))
    upper, pivot = factors[4].reshape((n, number)), factors[5].reshape((n, number))
    stop = start + columns
    # Numbers far below this are lost against it. Without that they get so small far from
    # the heat that the processor takes many times longer for them.
    tiny = here.dtype.type(1e-15)
    change = work[: (n + 1) * columns].reshape((n + 1, columns))
    inward = work[(n + 1) * columns : (n + 2) * columns]
    outward = work[(n + 2) * columns : (n + 3) * columns]
    change[0] = 0
    inward[:] = 0
    if base > 0:
        inward[:] = -base * here[0, start:stop]
    # Each row is taken out only once, because that takes as long as some of the work
    below, is_open_below, before = here[0, start:stop], is_open[0, a:b], change[0]
    for i in range(n):
        above, is_open_above = here[min(i + 1, n - 1), start:stop], is_open[i + 1, a:b]
        new = change[i + 1]
        _get_flow(outward, below, above, is_open_above, flow[i + 1])
        _go_up(
            new, before, inward, outward, is_open_below, beside[i], pivot[i, a:b], tiny
        )  # fmt: skip
        inward, outward = outward, inward
        below, is_open_below, before = above, is_open_above, new
    _add(below, before)
    after = before
    for i in range(n - 2, -1, -1):
        new = change[i + 1]
        _go_down(here[i, start:stop], new, after, upper[i, a:b], tiny)
        after = new


@njit(cache=True)
def _add(here, change):
    for k in range(len(here)):
        here[k] += change[k]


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
def _go_down(here, new, after, factor, tiny):
    for k in range(len(new)):
        change = (new[k] - factor[k] * after[k] + tiny) - tiny
        new[k] = change
        here[k] += change


@njit(cache=True, nogil=True)
def _follow_patch(
    values, rise, solid, spacing, ids, factors, spots, mirror, share, lowest, others,
    seen,
):  # fmt: skip
    """The steps of ``Patch.follow``."""
    # One for each of the ways to share out the heat over the depth
    columns = np.empty(share.shape[:3], dtype=rise.dtype)
    work = np.empty(_divide(rise.shape, 1)[2], dtype=rise.dtype)
    _sample_on_one_thread(values[0], rise, solid, spacing, ids)
    for n in range(len(others)):
        seen[0, n] = rise[others[n, 0], others[n, 1], others[n, 2]]
    for step in range(len(values) - 1):
        first, last = spots[0][step], spots[0][step + 1]
        if last > first:
            columns[:] = 0
            for spot in range(first, last):
                _add_spot(columns[spots[1][spot]], mirror, spot, *spots[2:])
            for kind in range(len(share)):
                _add_heat(rise, columns[kind], share[kind], lowest)
        _flow_on_one_thread(rise, *factors, work)
        if last > first:
            for kind in range(len(share)):
                _add_heat(rise, columns[kind], share[kind], lowest)
        _sample_on_one_thread(values[step + 1], rise, solid, spacing, ids)
        for n in range(len(others)):
            seen[step + 1, n] = rise[others[n, 0], others[n, 1], others[n, 2]]


@njit(cache=True)
def _add_spot(columns, mirror, spot, heat, x, y, weights):
    """Give the heat of a spot to the columns of metal. What is beside the metal goes to
    its mirror image."""
    for i in range(weights.shape[1]):
        for j in range(weights.shape[2]):
            a = mirror[0, x[spot] + i, y[spot] + j]
            b = mirror[1, x[spot] + i, y[spot] + j]
            columns[a, b] += heat[spot] * weights[spot, i, j]


@njit(cache=True)
def _add_heat(rise, columns, share, lowest):
    for i in range(rise.shape[0]):
        for j in range(rise.shape[1]):
            if columns[i, j] != 0:
                for k in range(lowest, rise.shape[2]):
                    rise[i, j, k] += columns[i, j] * share[i, j, k]


@njit(cache=True, parallel=True)
def _sample(rise, solid, spacing, ids):
    """Rise and its gradient at points: four numbers for each."""
    values = np.empty((len(ids), 4))
    for n in prange(len(ids)):
        _sample_point(values[n], rise, solid, spacing, ids[n, 0], ids[n, 1], ids[n, 2])
    return values


@njit(cache=True)
def _sample_on_one_thread(values, rise, solid, spacing, ids):
    for n in range(len(ids)):
        _sample_point(values[n], rise, solid, spacing, ids[n, 0], ids[n, 1], ids[n, 2])


@njit(cache=True)
def _sample_point(values, rise, solid, spacing, i, j, k):
    """Rise and its gradient at a point, by differences of fourth order. Beyond the metal
    the temperature goes on as in a mirror."""
    values[0] = rise[i, j, k]
    for axis in range(3):
        slope = 0.0
        for side in (-1, 1):
            first = _move(solid, i, j, k, axis, side)
            if first == (i, j, k):
                second = _move(solid, i, j, k, axis, -side)
            else:
                second = _move(solid, *first, axis, side)
            slope += side * (8 * rise[first] - rise[second])
        values[1 + axis] = slope / (12 * spacing[axis])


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

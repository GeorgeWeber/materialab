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
The heat of a moving laser in a part, exact where it is new and on a grid where it is old.

Each bit of heat spreads as a Gaussian that gets wider with age. While it is narrow, no
grid of a sensible size can carry it, but the metal around it looks like a thick plate,
or one with a flat wall nearby, for which the solution is known: the walls act as
mirrors. When it has become as wide as a few points of the grid, it can no longer be
known without the shape of the whole part, but the grid can carry it. So heat goes onto
the grid once it is old enough, and spreads there between the insulated faces of the
part and down into the base plate, for the rest of the build.

The properties are constant, so the temperature is the sum of both parts. All
temperatures in this module are rises above the initial temperature.
"""

from math import erf

import numpy as np
from numba import njit, prange
from scipy.ndimage import distance_transform_edt

# Points and weights of the Gauss-Legendre rule with four points, on 0 to 1
_NODES, _WEIGHTS = np.polynomial.legendre.leggauss(4)
_NODES, _WEIGHTS = (_NODES + 1) / 2, _WEIGHTS / 2
# A Gaussian is dropped where it is below exp(-_CUT)
_CUT = 18.0
_INFINITE = 1e30

#: The box of a point in a thick plate, right at the top. What the numbers of a box are:
#: 0, 1: direction (cosine, sine) of the nearest wall
#: 2 to 5: distances to the walls ahead, behind, left and right of that direction
#: 6 to 9: how deep below the top the foot of each wall is, where metal goes on
#: 10: depth of the point below the top
#: 11: distance down from the point to powder, under the point or beside that place
#: 12 to 14: distance along a direction from the point to where that powder ends. Before
#:     that distance there is powder, and beyond it metal.
#: 15 to 18: how deep below the top each wall begins, if metal hangs over it
#: 19: how deep below the top the metal of the point itself ends (not used here)
FREE = np.array(
    [1.0, 0.0] + [_INFINITE] * 8 + [0.0] + [_INFINITE] * 2 + [1.0] + [0.0] * 6
)


@njit(cache=True)
def _reflect(here, above, below, share_above, share_below, variance):
    """
    A Gaussian at the place ``here`` and its images in up to two walls, one at the
    distance ``above`` and one at ``below`` in the other direction, seen from 0. Gives
    the sum without the factor 1 / sqrt(2 pi variance), and its slope at 0. The shares
    say how much of the heat meets each wall.
    """
    total, slope = 0.0, 0.0
    has_above, has_below = above < _INFINITE, below < _INFINITE
    image = 2 * above - here if has_above else -2 * below - here
    share_image = share_above if has_above else share_below
    # Between two walls the pair repeats, on and on
    period = 2 * (above + below)
    number, share, last_share = 0, 1.0, 1.0
    while True:
        old = total
        for kind in range(4 if number else 2 if has_above or has_below else 1):
            place, weight = here, share
            if kind == 1:
                place, weight = image, share * share_image
            elif kind == 3:
                place, weight = image, last_share * share_below
            if number:
                place += number * period if kind < 2 else -number * period
            exponent = place * place / (2 * variance)
            if exponent < _CUT:
                value = weight * np.exp(-exponent)
                total += value
                slope += place / variance * value
        number += 1
        last_share, share = share, share * share_above * share_below
        if not (has_above and has_below) or (number > 1 and total == old):
            return total, slope


@njit(cache=True)
def _get_share(source, point, start, end, variance, limit):
    """
    Share of the heat that crosses a plane short of a limit.

    source and point are the distances of the two from the plane, start and end their
    places along it, and variance the spread of the heat. On its way from the one to
    the other the heat crosses the plane at about the place that divides the way as the
    distances do, with less spread the closer one of them is.
    """
    source, point = max(source, 0.0), max(point, 0.0)
    if source + point <= 0:
        return 1.0 if end < limit else 0.0
    part = source / (source + point)
    middle = start + part * (end - start)
    spread = np.sqrt(2 * part * (1 - part) * variance)
    if spread < 1e-3 * abs(limit - middle):
        return 1.0 if middle < limit else 0.0
    return 0.5 + 0.5 * erf((limit - middle) / spread)


@njit(cache=True)
def _get_reach(source, point, depth, spread, limit):
    """
    Share of the heat from the top that meets a wall above a depth, the limit.

    source and point are the distances of the two from the wall, and depth is that of
    the point. spread is the variance that heat gets on its way. The heat meets the wall
    more than once and goes deeper in between, so nearly all of that counts, and not
    only the part until it crosses the wall once. The factor 0.92 agrees best with finite
    differences on a fine grid.
    """
    middle = depth * source / max(source + point, 1e-300)
    spread = max(0.92 * np.sqrt(spread), 1e-12)
    return 0.5 * (erf((limit - middle) / spread) + erf((limit + middle) / spread))


@njit(cache=True)
def _get_stay(source, point, thickness, variance, spread):
    """
    Heat at a point that hangs over powder, relative to an endless sheet as thick as the
    metal there.

    The sheet ends at a line, beyond which the metal goes on far down. source is how far
    beyond that line the heat is given off (below zero: in the sheet), and point is the
    distance of the point from the line. Beyond the line heat spreads downward, and only
    what is not deeper than the sheet when it crosses the line comes in. The share of
    the time that it has for that is a fit to finite differences on a fine grid. spread is
    the variance that heat gets on its way, and variance that with the size of the source.
    """
    size = np.sqrt(spread)
    time = (0.6 * max(source, 0.0) + 0.25 * size) / (
        abs(source) + point + 0.75 * size + 1e-12
    )
    # Of the heat from the sheet, only that counts which meets the line on its way
    returned = np.exp(2 * min(source, 0.0) * point / variance)
    lost = 1 - erf(thickness / max(1.2 * np.sqrt(2 * time) * size, 1e-12))
    return 1 - returned * lost


@njit(cache=True)
def recent_rise(place, box, scans, first, last, start, stop, time, laser):
    """``scaled_rise`` with all the heat as it is."""
    plain = (0.0, 1.0, np.ones(0))
    return scaled_rise(place, box, scans, first, last, start, stop, time, laser, plain)


@njit(cache=True)
def scaled_rise(place, box, scans, first, last, start, stop, time, laser, scales):
    """
    Rise at a point, and its gradient, from the heat given off between ``start`` and
    ``stop``, seen at ``time``.

    place is x, y and z. box describes the metal around the point, see ``FREE``. scans
    has one row for each scan: start and end time, x, y, velocity along x and y, and
    power. laser is the variance of the source in the plane and in depth, the
    diffusivity, and the absorptivity over the heat capacity per volume.

    scales corrects the heat, which the walls of a box keep only about: the time at which
    the first stretch of the path begins, how long each stretch is, and a factor for each.
    The factor grows in with the age of the heat, until that is two stretches old.
    """
    in_plane, in_depth, diffusivity, strength = laser
    origin, stretch, factors = scales
    cosine, sine = box[0], box[1]
    walls, feet, roofs = box[2:6], box[6:10], box[15:19]
    depth, under, edge, edge_x, edge_y = box[10], box[11], box[12], box[13], box[14]
    shares = np.ones(4)
    rise = 0.0
    gradient_u, gradient_v, gradient_z = 0.0, 0.0, 0.0
    stop = min(stop, time)
    for i in range(last, first - 1, -1):
        begin, end = max(scans[i, 0], start), min(scans[i, 1], stop)
        if scans[i, 1] <= start:
            break
        if begin >= end:
            continue
        speed = np.sqrt(scans[i, 4] ** 2 + scans[i, 5] ** 2)
        age, oldest = time - end, time - begin
        while age < oldest * (1 - 1e-12):
            # Short against the time in which the Gaussian spreads or the laser
            # crosses it
            width = min(in_plane, in_depth) + 2 * diffusivity * age
            length = width / diffusivity
            if speed > 0:
                length = min(length, 2 * np.sqrt(width) / speed)
            length = min(length, oldest - age)
            if oldest - age - length < 0.3 * length:
                length = oldest - age
            # The closest that the laser comes within this stretch
            moved = time - age - length / 2 - scans[i, 0]
            ahead = scans[i, 2] + scans[i, 4] * moved - place[0]
            side = scans[i, 3] + scans[i, 5] * moved - place[1]
            gap = max(np.sqrt(ahead**2 + side**2) - speed * length / 2, 0.0)
            spread = 2 * diffusivity * (age + length)
            if gap**2 / (in_plane + spread) + depth**2 / (in_depth + spread) < 2 * _CUT:
                for node, weight in zip(_NODES, _WEIGHTS):
                    moved = time - age - node * length - scans[i, 0]
                    ahead = scans[i, 2] + scans[i, 4] * moved - place[0]
                    side = scans[i, 3] + scans[i, 5] * moved - place[1]
                    spread = 2 * diffusivity * (age + node * length)
                    a = in_plane + spread
                    b = in_depth + spread
                    # Along the two directions of the box, seen from the point
                    source_u = ahead * cosine + side * sine
                    source_v = side * cosine - ahead * sine
                    passed = 1.0
                    for n in range(4):
                        source = source_u if n < 2 else source_v
                        source = walls[n] + (source if n % 2 else -source)
                        shares[n] = 1.0
                        if walls[n] >= _INFINITE:
                            continue
                        if feet[n] < _INFINITE:
                            shares[n] = _get_reach(
                                abs(source), walls[n], depth, spread, feet[n]
                            )
                        if roofs[n] > 0:
                            shares[n] -= _get_reach(
                                abs(source), walls[n], depth, spread, roofs[n]
                            )
                            shares[n] = max(shares[n], 0.0)
                            if source < 0:
                                # Heat in metal that hangs over the wall has no way
                                # down but this one. Else it comes only under the wall.
                                if roofs[n] <= 0:
                                    passed *= 1 - shares[n]
                                shares[n] = 0.0
                    share = 1.0
                    if under < _INFINITE and edge < _INFINITE:
                        source = ahead * edge_x + side * edge_y
                        if edge > 0:
                            passed *= _get_stay(
                                source - edge, edge, depth + under, a, spread
                            )
                        else:
                            share = _get_share(
                                depth + under, under, source, 0.0, a, edge
                            )
                    z, slope_z = _reflect(depth, depth, under, 1.0, share, b)
                    u, slope_u = _reflect(
                        source_u, walls[0], walls[1], shares[0], shares[1], a
                    )
                    v, slope_v = _reflect(
                        source_v, walls[2], walls[3], shares[2], shares[3], a
                    )
                    amount = passed * weight * length * scans[i, 6] * strength
                    amount /= (2 * np.pi) ** 1.5 * a * np.sqrt(b)
                    if len(factors):
                        older = age + node * length
                        number = int((time - older - origin) / stretch)
                        factor = factors[min(max(number, 0), len(factors) - 1)]
                        amount *= 1 + (factor - 1) * min(older / (2 * stretch), 1.0)
                    rise += amount * u * v * z
                    gradient_u += amount * slope_u * v * z
                    gradient_v += amount * u * slope_v * z
                    gradient_z += amount * u * v * slope_z
            age += length
    return (
        rise,
        gradient_u * cosine - gradient_v * sine,
        gradient_u * sine + gradient_v * cosine,
        gradient_z,
    )


def find_walls(solid, foot, roof, spacing, reach):
    """
    The metal around each point of a layer, as a rectangle: an array of boxes (see
    ``FREE``) with the numbers of the walls in place, but with heights instead of
    depths. For the points of the layer without metal, foot is the height at which there
    is metal below them, and roof that at which there is metal above. Walls farther away
    than ``reach`` count as infinitely far.
    """
    solid = np.pad(solid, 1)
    foot = np.pad(foot, 1, mode="edge")
    roof = np.pad(roof, 1, constant_values=_INFINITE)
    distance, nearest = distance_transform_edt(
        solid, sampling=spacing, return_indices=True
    )
    toward = (nearest - np.indices(solid.shape)) * np.reshape(spacing, (2, 1, 1))
    direction = toward / np.maximum(distance, 1e-300)
    # The face lies between the last point of the metal and the first beside it
    half = np.max(np.abs(direction) * np.reshape(spacing, (2, 1, 1)), axis=0) / 2
    boxes = np.empty((*solid.shape, len(FREE)))
    boxes[:] = FREE
    _measure_walls(
        solid, foot, roof, direction, distance - half, nearest,
        np.asarray(spacing, dtype=float), reach, boxes,
    )  # fmt: skip
    return boxes[1:-1, 1:-1]


@njit(cache=True, parallel=True)
def _measure_walls(
    solid, foot, roof, direction, distance, nearest, spacing, reach, boxes
):
    step = 0.1 * spacing.min()
    for i in prange(solid.shape[0]):
        for j in range(solid.shape[1]):
            if not solid[i, j] or distance[i, j] > reach:
                continue
            box = boxes[i, j]
            cosine, sine = direction[0, i, j], direction[1, i, j]
            box[0], box[1] = cosine, sine
            for n, (x, y) in enumerate(
                ((cosine, sine), (-cosine, -sine), (-sine, cosine), (sine, -cosine))
            ):
                a, b = nearest[0, i, j], nearest[1, i, j]
                length = distance[i, j]
                if n > 0:
                    x, y = x / spacing[0], y / spacing[1]
                    length = _find_face(solid, i, j, x, y, step, reach)
                    a = int(np.floor(i + 0.5 + length * x))
                    b = int(np.floor(j + 0.5 + length * y))
                if length < _INFINITE:
                    box[2 + n] = length
                    box[6 + n], box[15 + n] = foot[a, b], roof[a, b]


@njit(cache=True)
def _find_face(solid, i, j, x, y, step, reach):
    """Distance from a point to where a ray leaves the metal."""

    def is_metal(length):
        return solid[
            int(np.floor(i + 0.5 + length * x)), int(np.floor(j + 0.5 + length * y))
        ]

    for number in range(1, int(reach / step) + 1):
        if not is_metal(number * step):
            inside, outside = (number - 1) * step, number * step
            for _ in range(12):
                middle = (inside + outside) / 2
                if is_metal(middle):
                    inside = middle
                else:
                    outside = middle
            return outside
    return _INFINITE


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

    def spread(self, duration):
        """Let the heat flow for a time."""
        solid = self.solid[:, :, : self.top]
        rise = self.rise[:, :, : self.top]
        # Half a step along x and y before and after, so that the order of the axes
        # evens out within each step
        factors = self._get_factors(duration)
        for axis in (0, 1, 2, 1, 0):
            _flow(rise, solid, axis, *factors[axis])

    def _get_factors(self, duration):
        if duration not in self._factors:
            solid = self.solid[:, :, : self.top]
            if len(self._factors) > 2:
                self._factors = {}
            self._factors[duration] = [
                _factorize(solid, axis, self.widths[axis], self.diffusivity * length)
                for axis, length in enumerate([duration / 2, duration / 2, duration])
            ]
        return self._factors[duration]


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


def _factorize(solid, axis, widths, amount):
    """
    Everything about one time step along an axis that does not depend on the
    temperatures. For the face above each point: the flow for a difference of 1 K, and
    how much the change of one of its points counts for the other. For the bottom: the
    flow for 1 K. For each point: the two numbers of the elimination in ``_flow``.
    """
    n = solid.shape[axis]
    widths = widths[:n]
    # Along z the bottom is held at a rise of zero
    base = amount * 2 / widths[0] if axis == 2 else 0.0
    flow = amount * 2 / (widths[1:] + widths[:-1])
    beside = np.minimum(widths[1:], widths[:-1]) / 12 - flow / 2
    moved = np.ascontiguousarray(np.moveaxis(solid, axis, 0))
    return flow, beside, base, *_eliminate(moved, widths, beside, base)


@njit(cache=True, parallel=True)
def _eliminate(moved, widths, beside, base):
    n = moved.shape[0]
    upper = np.zeros(moved.shape)
    pivot = np.ones(moved.shape)
    for j in prange(moved.shape[1]):
        for k in range(moved.shape[2]):
            before = 0.0  # what the point below hands on
            for i in range(n):
                if not moved[i, j, k]:
                    before = 0.0
                    continue
                low = i > 0 and moved[i - 1, j, k]
                high = i < n - 1 and moved[i + 1, j, k]
                middle = widths[i]
                if low:
                    middle -= beside[i - 1]
                if high:
                    middle -= beside[i]
                if i == 0:
                    middle += base / 2
                if low:
                    middle -= beside[i - 1] * before
                pivot[i, j, k] = 1 / middle
                before = beside[i] / middle if high else 0.0
                upper[i, j, k] = before
    return upper, pivot


@njit(cache=True, parallel=True)
def _flow(rise, solid, axis, flow, beside, base, upper, pivot):
    """One time step along an axis: the change of each point solves a chain of
    equations from one end of the metal to the other."""
    if axis == 0:
        n, rows, columns = rise.shape
    elif axis == 1:
        rows, n, columns = rise.shape
    else:
        rows, columns, n = rise.shape
    for j in prange(rows):
        if axis == 0:
            here, metal = rise[:, j, :], solid[:, j, :]
        elif axis == 1:
            here, metal = rise[j, :, :], solid[j, :, :]
        else:
            here, metal = rise[j, :, :].T, solid[j, :, :].T
        change = np.zeros((n, columns))
        for i in range(n):
            for k in range(columns):
                if not metal[i, k]:
                    continue
                inflow = -base * here[i, k] if i == 0 else 0.0
                if i > 0 and metal[i - 1, k]:
                    inflow += flow[i - 1] * (here[i - 1, k] - here[i, k])
                    inflow -= beside[i - 1] * change[i - 1, k]
                if i < n - 1 and metal[i + 1, k]:
                    inflow += flow[i] * (here[i + 1, k] - here[i, k])
                change[i, k] = inflow * pivot[i, j, k]
        for i in range(n - 2, -1, -1):
            for k in range(columns):
                change[i, k] -= upper[i, j, k] * change[i + 1, k]
        for i in range(n):
            for k in range(columns):
                here[i, k] += change[i, k]

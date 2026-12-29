# Copyright 2026 Brodan Richter
#
# The Materialite platform is licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

"""
Grain growth during solidification, as a cellular automaton.

Each point at the solidification front carries the growth envelope of its grain: an
octahedron whose six corners point along the <100> directions of the crystal, the
fast growth directions of a cubic metal. The envelope grows at the speed of a
dendrite tip, and a liquid neighbor joins the grain when the envelope reaches its
centre. This is the decentered octahedron method of Gandin and Rappaz [1]_. A grain
grows along its crystal directions and not along the grid.

References
----------
.. [1] Ch.-A. Gandin and M. Rappaz, "A 3D cellular automaton algorithm for the
   prediction of dendritic grain growth", Acta Materialia 45, 2187-2195, 1997.
"""

import warnings

import numpy as np
from materialite.models.memory import forget
from materialite.models.model import Model
from materialite.tensor import Orientation

_SOLID, _LIQUID, _FRONT = 0, 1, 2
# The tilt for which the model warns that the grid is too coarse for competition
_TILT = np.deg2rad(20.0)
_OFFSETS = np.array(
    [
        (i, j, k)
        for i in (-1, 0, 1)
        for j in (-1, 0, 1)
        for k in (-1, 0, 1)
        if (i, j, k) != (0, 0, 0)
    ]
)
# Nearest neighbors first, so a point at the edge of the melt takes after its nearest
_OFFSETS = _OFFSETS[np.argsort(np.sum(_OFFSETS**2, axis=1), kind="stable")]


class SolidificationModel(Model):
    """
    Grow grains into the melted part of a Material as it solidifies.

    The material that never melted keeps its grains. Where melted material touches
    it, its grains grow back into the melt with their own orientation (epitaxial
    growth). A grain whose <100> direction is far from the direction in which the
    liquid cools must grow at a larger undercooling to keep up, falls behind, and is
    overgrown by better aligned neighbors.

    The thermal conditions come from ``SolidificationConditions``. After a point has
    cooled to the liquidus, its undercooling is its cooling rate times the time
    since. An envelope grows at the undercooling of its leading corner, found from
    the slope of the liquidus time between points. The temperature is not changed by
    the growth.

    Parameters
    ----------
    tip_speed : callable
        Growth speed in m/s of a dendrite tip for an array of undercoolings in K. It
        must not decrease with undercooling.
    step_fraction : float, default 0.2
        The largest part of a grid spacing that an envelope may grow in one time
        step.
    grain_label : str, default "grain"
        Field with the grain number of each point.
    orientation_label : str, default "orientation"
        Field with the crystal orientation of each point.

    Notes
    -----
    The Material needs the fields ``liquidus_time`` and ``cooling_rate`` of
    ``SolidificationConditions``. A point is melted if it has a liquidus time. Only
    its last solidification with known conditions is modeled: a point that only ever
    froze in a jump of the temperature source, such as the end of a scan, counts as
    not melted and keeps its grain.

    The returned Material has new grains and orientations in the melted points, and
    two new fields: ``capture_time``, the time in s at which each melted point became
    solid, and ``capture_undercooling``, its undercooling in K at that time. Both are
    NaN where the material did not melt. A high capture undercooling marks a place
    where the front fell behind the liquidus.

    A grain whose <100> direction is tilted by an angle psi from the direction of
    cooling trails an aligned grain by the distance

        (undercooling at V / cos(psi) - undercooling at V) / G,

    with V the speed of the front, G the thermal gradient, and the undercooling that
    at which the tip grows at the given speed. Two grains compete only if the grid
    spacing is not above about twice this distance. Then the aligned grain widens
    where the two grow apart, by about half the angle between them, and the boundary
    follows the aligned grain where they grow toward each other. On a coarser grid
    they grow side by side and the selection of well aligned grains is
    under-predicted. In laser melting the distance is below a micrometre: 0.27
    micrometres for 20 degrees at 2e6 K/m and 0.05 m/s with the tip speed
    1.09e-10 * undercooling ** 5.23, so use a spacing of about 0.5 micrometres there.
    The model warns when the spacing is above twice the distance for 20 degrees.

    A point has 26 neighbors: those that share a face, an edge or a corner. A point
    reached by two envelopes in the same time step joins the one it is deeper in.
    Between two grains of the same orientation that is a tie which the nearer
    neighbor wins, so their boundary does not follow the crystal. The Material is
    not periodic: nothing grows across its sides.

    If the Material has the field ``melt_count`` of ``SolidificationConditions``, the
    model warns of points that were melted without known conditions of freezing.
    They are not grown, and the grains around them grow from them as from solid.

    A melted point that no grain can reach, such as melt with no solid around it,
    keeps its grain and orientation, and a warning says how many there are. These
    are the melted points whose ``capture_time`` is NaN.

    If the orientations of the Material are those of its grains, as after
    ``assign_random_orientations(region_label="grain")``, only the grain numbers of
    the melted points change, and each point has the orientation of its new grain.
    The table of the grains keeps the rows of grains that have no points left.
    Orientations that belong to other regions than the grains, such as phases, are
    refused.

    ``capture_time`` and ``capture_undercooling`` are those of this run only. A
    second run, such as for the next layer, sets them to NaN outside of its own
    melt, so keep the fields of the first run under another name if they are needed.

    Examples
    --------
    One laser track over grains with random orientations, with the liquidus
    temperature of In718, 1609 K. The thermal properties are the defaults of the
    source and the tip speed is that of the convolution models: neither is alloy
    data. The track goes on past the material, so that all of it freezes.

    >>> from materialite import Material
    >>> from materialite.models import (
    ...     LaserPath,
    ...     RosenthalTemperature,
    ...     SolidificationConditions,
    ...     SolidificationModel,
    ... )
    >>> material = Material(dimensions=[40, 40, 20], spacing=[5e-6, 5e-6, 5e-6])
    >>> material = material.create_voronoi(num_regions=60, label="grain")
    >>> material = material.assign_random_orientations(region_label="grain")
    >>> path = LaserPath.single_line_scan(
    ...     start=[0, 1e-4, 95e-6], end=[1.0e-3, 1e-4, 95e-6], velocity=0.5, power=100
    ... )
    >>> source = RosenthalTemperature(path, time_step=2e-6)
    >>> conditions = SolidificationConditions(source, liquidus_temperature=1609.0)
    >>> material = conditions(material)
    >>> def tip_speed(undercooling):
    ...     return 1.09e-10 * undercooling**5.23
    >>> material = SolidificationModel(tip_speed)(material)
    >>> grains = material.extract("grain")
    """

    def __init__(
        self,
        tip_speed,
        step_fraction=0.2,
        grain_label="grain",
        orientation_label="orientation",
    ):
        self.tip_speed = tip_speed
        self.step_fraction = step_fraction
        self.grain_label = grain_label
        self.orientation_label = orientation_label

    def run(self, material):
        labels = [self.grain_label, self.orientation_label]
        self.verify_material(material, labels + ["liquidus_time", "cooling_rate"])
        liquidus_time = _last_event(material.extract("liquidus_time"))
        cooling_rate = _last_event(material.extract("cooling_rate"))
        melted = np.isfinite(liquidus_time) & np.isfinite(cooling_rate)
        has_orientations_of_grains = self._has_orientations_of_grains(material)
        self._warn_of_unknown_conditions(material)
        self._warn_of_coarse_grid(material, melted, liquidus_time, cooling_rate)
        grains = np.array(material.extract(self.grain_label))
        rotations = material.extract(self.orientation_label).rotation_matrix

        crystal, capture_time, capture_undercooling = grow_grains(
            dimensions=material.dimensions,
            spacing=material.spacing,
            melted=melted,
            liquidus_time=liquidus_time,
            cooling_rate=cooling_rate,
            rotations=rotations,
            tip_speed=self.tip_speed,
            step_fraction=self.step_fraction,
        )
        still_liquid = crystal < 0
        if np.any(still_liquid):
            warnings.warn(
                f"{np.sum(still_liquid)} melted points were not reached by any grain "
                "and keep their grains."
            )
        # A point takes after the point whose crystal it has, or after itself
        source = np.where(still_liquid, np.arange(len(crystal)), crystal)
        fields = {
            self.grain_label: grains[source],
            "capture_time": capture_time,
            "capture_undercooling": capture_undercooling,
        }
        if not has_orientations_of_grains:
            fields[self.orientation_label] = Orientation(rotations[source], "p")
        return forget(material, melted).create_fields(fields)

    def _has_orientations_of_grains(self, material):
        owners = [
            region
            for region, table in material._regional_fields.items()
            if self.orientation_label in table.columns
        ]
        if owners and owners != [self.grain_label]:
            raise ValueError(
                f"The field '{self.orientation_label}' belongs to the regions "
                f"'{owners[0]}' and not to the grains '{self.grain_label}'. Grains "
                "that grow into the melt carry their orientation with them, so give "
                "the orientations by point or by grain."
            )
        return bool(owners)


    def _warn_of_unknown_conditions(self, material):
        if "melt_count" not in material.get_fields():
            return
        events = material.extract("liquidus_time")
        events = np.asarray(getattr(events, "components", events), dtype=float)
        num_known = np.isfinite(events.reshape(len(events), -1)).sum(axis=1)
        # A point with an earlier known event is regrown from that event
        melt_count = np.asarray(material.extract("melt_count"))
        num_unknown = np.sum((melt_count > 0) & (num_known == 0))
        if num_unknown:
            warnings.warn(
                f"{num_unknown} points were melted without known conditions of "
                "freezing, such as those still liquid at the end of a scan. They keep "
                "their grains, and other grains grow from them as from solid."
            )

    def _warn_of_coarse_grid(self, material, melted, liquidus_time, cooling_rate):
        if not np.any(melted):
            return
        grid = _Grid(material.dimensions, np.asarray(material.spacing, dtype=float))
        slope = _get_liquidus_slope(grid, np.where(melted, liquidus_time, np.nan))
        slowness = np.linalg.norm(slope[melted], axis=1)
        moving = slowness > 0
        if not np.any(moving):
            return
        front_speed = np.median(1 / slowness[moving])
        gradient = np.median(cooling_rate[melted][moving] * slowness[moving])
        tilted = _get_undercooling(self.tip_speed, front_speed / np.cos(_TILT))
        aligned = _get_undercooling(self.tip_speed, front_speed)
        distance = (tilted - aligned) / gradient
        spacing = np.min(material.spacing)
        if 2 * distance < spacing:
            warnings.warn(
                f"A grain tilted by {np.rad2deg(_TILT):.0f} degrees trails an aligned "
                f"one by {distance:.3g} m at the median front speed and thermal "
                f"gradient of this melt, less than half the grid spacing of "
                f"{spacing:.3g} m. Grains this close in direction grow side by side, "
                "and the selection of aligned grains is under-predicted."
            )


def _get_undercooling(tip_speed, speed):
    """The undercooling at which a tip grows at a speed, by bisection."""
    low, high = 0.0, 1.0
    while tip_speed(np.array([high]))[0] < speed:
        low, high = high, 2 * high
        if high > 1.0e6:
            return np.inf
    for _ in range(60):
        middle = 0.5 * (low + high)
        if tip_speed(np.array([middle]))[0] < speed:
            low = middle
        else:
            high = middle
    return 0.5 * (low + high)


def grow_grains(
    dimensions,
    spacing,
    melted,
    liquidus_time,
    cooling_rate,
    rotations,
    tip_speed,
    step_fraction=0.2,
    seeds=(),
):
    """
    Grow crystals into the melted points of a regular grid.

    Parameters
    ----------
    dimensions, spacing : array_like
        Number of points and distance between them along x, y and z.
    melted : ndarray of bool
        Points that were liquid and will solidify.
    liquidus_time, cooling_rate : ndarray
        For each melted point, the time in s at which it cools to the liquidus and
        its cooling rate in K/s from then on.
    rotations : ndarray, shape (num_points, 3, 3)
        Rotation matrix of the crystal at each point. Its columns are the crystal
        axes. Only those of points that are not melted, and of seeds, are used.
    tip_speed : callable
        Growth speed in m/s for an array of undercoolings in K.
    step_fraction : float
        The largest part of a grid spacing an envelope may grow in one time step.
    seeds : sequence of int
        Melted points that start a crystal of their own, with the rotation given for
        them, when they reach the liquidus.

    Returns
    -------
    crystal : ndarray of int
        For each point, the point whose crystal it has now: itself where the
        material did not melt, and -1 where it is still liquid.
    capture_time, capture_undercooling : ndarray
        Time and undercooling at which each melted point became solid.
    """
    dimensions = np.asarray(dimensions).astype(int)
    spacing = np.asarray(spacing, dtype=float)
    num_points = int(np.prod(dimensions))
    melted = np.asarray(melted, dtype=bool)
    seeds = np.asarray(seeds, dtype=int)
    liquidus_time = np.where(melted, liquidus_time, np.nan)
    cooling_rate = np.where(melted, cooling_rate, np.nan)
    if np.any(melted) and not np.all(cooling_rate[melted] > 0):
        raise ValueError("The cooling rate of every melted point must be above zero.")
    smallest = np.min(spacing)
    # No envelope needs to reach further than the furthest neighbor
    reach = np.linalg.norm(spacing)

    state = np.where(melted, _LIQUID, _SOLID).astype(np.int8)
    crystal = np.where(melted, -1, np.arange(num_points))
    centers = np.zeros((num_points, 3))
    sizes = np.zeros(num_points)
    capture_time = np.full(num_points, np.nan)
    capture_undercooling = np.full(num_points, np.nan)
    grid = _Grid(dimensions, spacing)

    def undercooling(points, time):
        return np.maximum(cooling_rate[points] * (time - liquidus_time[points]), 0.0)

    slopes = _get_liquidus_slope(grid, liquidus_time)

    def tip_undercooling(points, time):
        # An envelope grows at the speed of its corner that is furthest ahead, which
        # is in hotter liquid than the centre of its point. With the undercooling of
        # the point, the front runs ahead by a part of the grid spacing, which is more
        # than the distance by which a tilted grain trails an aligned one
        slope = slopes[points]
        along_axes = np.einsum("pji, pj -> pi", rotations[crystal[points]], slope)
        later = np.sum(slope * (centers[points] - grid.get_positions(points)), axis=1)
        later = later + sizes[points] * np.max(np.abs(along_axes), axis=1)
        at_corner = liquidus_time[points] + later
        return np.maximum(cooling_rate[points] * (time - at_corner), 0.0)

    # Melted points that start to grow when they reach the liquidus: those next to
    # material that did not melt, which take its crystal, and the seeds
    edge, edge_parents = _find_edge_of_melt(grid, state)
    # A seed at the edge of the melt is a seed, not a part of its neighbor
    keep = ~np.isin(edge, seeds)
    starters = np.concatenate([edge[keep], seeds])
    parents = np.concatenate([edge_parents[keep], seeds])
    order = np.argsort(liquidus_time[starters], kind="stable")
    starters, parents = starters[order], parents[order]
    num_started = 0

    front = np.empty(0, dtype=int)
    time = np.nanmin(liquidus_time) if np.any(melted) else 0.0
    step = np.inf
    # When the next liquid neighbor of the front cools to the liquidus
    next_liquidus = np.inf
    while True:
        # Start the points that have reached the liquidus
        end = np.searchsorted(liquidus_time[starters], time, side="right")
        new = starters[num_started:end]
        new_parents = parents[num_started:end]
        num_started = end
        still = state[new] == _LIQUID
        new, new_parents = new[still], new_parents[still]
        state[new] = _FRONT
        crystal[new] = new_parents
        centers[new] = grid.get_positions(new)
        sizes[new] = 0.0
        capture_time[new] = liquidus_time[new]
        capture_undercooling[new] = 0.0
        front = np.concatenate([front, new])

        if len(front) == 0:
            if num_started == len(starters):
                break
            time = liquidus_time[starters[num_started]]
            continue

        # An envelope that covers all neighbors of its point has no need to grow. It
        # waits for neighbors that are still above the liquidus, such as those that a
        # later track melted, and its undercooling would otherwise grow without end
        offsets = np.linalg.norm(centers[front] - grid.get_positions(front), axis=1)
        growing = front[sizes[front] < np.sqrt(3) * (reach + offsets)]
        waiting = starters[num_started:]
        waiting = waiting[state[waiting] == _LIQUID]

        def fastest(time):
            at_front = tip_undercooling(growing, time)
            return np.max(tip_speed(np.append(at_front, undercooling(waiting, time))))

        if len(growing) + len(waiting) == 0:
            # Nothing happens until the next neighbor cools to the liquidus
            time = max(next_liquidus, np.nextafter(time, np.inf))
            step = np.inf
        else:
            # The longest step in which no envelope grows too far
            step = 2 * step if np.isfinite(step) else _first_step(
                fastest, time, smallest * step_fraction
            )
            while fastest(time + step) * step > step_fraction * smallest:
                step = step / 2
            if num_started < len(starters):
                # Not far past the next point that starts to grow
                next_start = liquidus_time[starters[num_started]]
                step = min(step, max(next_start - time, 0.0) + 0.5 * step)
            if len(growing) == 0 and next_liquidus > time:
                step = min(step, next_liquidus - time)

            speed = 0.5 * (
                tip_speed(tip_undercooling(growing, time))
                + tip_speed(tip_undercooling(growing, time + step))
            )
            sizes[growing] += speed * step
            time = time + step

        # Liquid neighbors below the liquidus whose centre an envelope has reached
        captors, captured, depth, local = [], [], [], []
        has_liquid = np.zeros(len(front), dtype=bool)
        next_liquidus = np.inf
        front_rotations = rotations[crystal[front]]
        for offset in _OFFSETS:
            neighbors, exists = grid.get_neighbors(front, offset)
            liquid = exists & (state[neighbors] == _LIQUID)
            has_liquid |= liquid
            index = np.nonzero(liquid)[0]
            cooled = liquidus_time[neighbors[index]] <= time
            if not np.all(cooled):
                later = liquidus_time[neighbors[index[~cooled]]]
                next_liquidus = min(next_liquidus, later.min())
            index = index[cooled]
            if len(index) == 0:
                continue
            separation = grid.get_positions(neighbors[index]) - centers[front[index]]
            # In the axes of the crystal
            in_crystal = np.einsum("pji, pj -> pi", front_rotations[index], separation)
            inside = sizes[front[index]] - np.sum(np.abs(in_crystal), axis=1)
            reached = inside > 0
            captors.append(front[index[reached]])
            captured.append(neighbors[index[reached]])
            depth.append(inside[reached])
            local.append(in_crystal[reached])
        # A point with no liquid left around it has done its growing
        state[front[~has_liquid]] = _SOLID
        front = front[has_liquid]
        if sum(len(points) for points in captured) == 0:
            continue
        captors, captured = np.concatenate(captors), np.concatenate(captured)
        depth, local = np.concatenate(depth), np.concatenate(local)
        # A point reached by several envelopes joins the one that reached it first:
        # the one it is deepest in
        order = np.lexsort((captors, -depth, captured))
        first = np.ones(len(order), dtype=bool)
        first[1:] = captured[order][1:] != captured[order][:-1]
        chosen = order[first]
        captors, captured, local = captors[chosen], captured[chosen], local[chosen]

        new_sizes, new_centers = _get_new_envelopes(local, sizes[captors], reach)
        centers[captured] = centers[captors] + np.einsum(
            "pij, pj -> pi", rotations[crystal[captors]], new_centers
        )
        sizes[captured] = new_sizes
        crystal[captured] = crystal[captors]
        state[captured] = _FRONT
        capture_time[captured] = time
        capture_undercooling[captured] = undercooling(captured, time)
        front = np.concatenate([front, captured])

    state[state == _FRONT] = _SOLID
    return crystal, capture_time, capture_undercooling


def _get_new_envelopes(local, sizes, reach):
    """
    The envelope of a point that was just captured.

    ``local`` is the centre of the captured point seen from the centre of the envelope
    that captured it, in crystal axes, and ``sizes`` the half diagonal of that
    envelope. The new envelope shares the corner of the old one that is nearest to the
    captured point, so the grain keeps its outline there, and is no larger than needed
    to reach the neighbors of the point. Returns its half diagonal and its centre,
    seen from the old centre in crystal axes.
    """
    signs = np.where(local < 0, -1.0, 1.0)
    # Fold into the octant with the face x + y + z = size, and drop onto that face
    folded = np.abs(local)
    on_face = folded + ((sizes - folded.sum(axis=1)) / 3)[:, np.newaxis]
    nearest = np.argmax(on_face, axis=1)
    rows = np.arange(len(local))
    edge = np.sqrt(2) * sizes
    new_edge = np.zeros(len(local))
    for shift in (1, 2):
        other = (nearest + shift) % 3
        # Where the point on the face falls along the edge from the nearest corner
        part = (on_face[rows, other] - on_face[rows, nearest] + sizes) / (2 * sizes)
        to_nearest, to_other = part * edge, (1 - part) * edge
        half = 0.5 * (np.minimum(to_nearest, reach) + np.minimum(to_other, reach))
        new_edge = np.maximum(new_edge, 2 * half)
    new_sizes = new_edge / np.sqrt(2)
    new_centers = np.zeros_like(local)
    new_centers[rows, nearest] = signs[rows, nearest] * (sizes - new_sizes)
    return new_sizes, new_centers


def _get_liquidus_slope(grid, liquidus_time):
    """Gradient of the liquidus time in s/m, from the neighbors that have one."""
    shape = tuple(grid.dimensions)
    values = liquidus_time.reshape(shape)
    slope = np.zeros((*shape, 3))
    for axis in range(3):
        along = np.moveaxis(values, axis, 0)
        ahead = np.full_like(along, np.nan)
        behind = np.full_like(along, np.nan)
        ahead[:-1] = along[1:] - along[:-1]
        behind[1:] = along[1:] - along[:-1]
        both = np.isfinite(ahead) & np.isfinite(behind)
        one = np.where(np.isfinite(ahead), ahead, behind)
        one = np.where(np.isfinite(one), one, 0.0)
        difference = np.where(both, 0.5 * (ahead + behind), one)
        slope[..., axis] = np.moveaxis(difference, 0, axis) / grid.spacing[axis]
    return slope.reshape(-1, 3)


def _first_step(fastest, time, distance):
    # Long enough for the fastest envelope to grow the distance, to within a factor 2
    step = 1.0e-12
    while fastest(time + step) * step < distance:
        step = 2 * step
        if step > 1.0e6:
            raise ValueError("The tip speed is zero at every undercooling reached.")
    return step


def _find_edge_of_melt(grid, state):
    """Liquid points with a solid neighbor, and the nearest such neighbor of each."""
    liquid = np.nonzero(state == _LIQUID)[0]
    parents = np.full(len(liquid), -1)
    for offset in _OFFSETS:
        neighbors, exists = grid.get_neighbors(liquid, offset)
        found = exists & (state[neighbors] == _SOLID) & (parents < 0)
        parents[found] = neighbors[found]
    at_edge = parents >= 0
    return liquid[at_edge], parents[at_edge]


def _last_event(values):
    """The last value of each point that is not NaN, from a points by events field."""
    values = np.asarray(getattr(values, "components", values), dtype=float)
    if values.ndim == 1:
        return values
    last = np.full(len(values), np.nan)
    for column in values.T:
        last = np.where(np.isfinite(column), column, last)
    return last


class _Grid:
    def __init__(self, dimensions, spacing):
        self.dimensions = dimensions
        self.spacing = spacing
        num_points = int(np.prod(dimensions))
        ids = np.unravel_index(np.arange(num_points), dimensions)
        self._ids = np.column_stack(ids).astype(np.int32)
        self._strides = np.array([dimensions[1] * dimensions[2], dimensions[2], 1])

    def get_ids(self, points):
        return self._ids[points]

    def get_positions(self, points):
        return self._ids[points] * self.spacing

    def get_neighbors(self, points, offset):
        """Neighbors at one offset, or one for each point, and whether they exist."""
        ids = self._ids[points] + offset
        exists = np.all((ids >= 0) & (ids < self.dimensions), axis=1)
        return np.where(exists, points + offset @ self._strides, 0), exists

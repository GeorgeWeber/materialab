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
What each point of a Material is made of: powder, a pore, or metal.

``MaterialState`` has the numbers of the field ``material_state``, and ``KeyholePores``
says where a laser leaves pores in the metal. Give them to ``HotSwap``.
"""

import copy
import warnings
from enum import IntEnum

import numpy as np
from materialite.models.device import to_host
from materialite.models.keyhole import get_keyhole_number

# The highest keyhole number in the measurements of Forien et al.
_HIGHEST = 23.0


class MaterialState(IntEnum):
    """
    The numbers in the field ``material_state``, which ``HotSwap`` writes.

    The three lowest are points without metal, where the field ``solid`` is 0.

    Attributes
    ----------
    POWDER_LAYER : 0
        Powder as it was spread, with no melted metal above it. It can still melt, or fall
        off the part.
    UNMELTED_POWDER : 1
        Powder that no track melted, below metal that has melted: lack of fusion.
    KEYHOLE_PORE : 2
        A pore that a keyhole left behind.
    BASE : 3
        Metal that was there at the start and has not melted.
    MELTED : 4
        Metal that has melted, from powder or from the base.

    Examples
    --------
    >>> import numpy as np
    >>> from materialite.hot_swap import MaterialState
    >>> states = np.array([3, 4, 1, 4, 0])
    >>> int(np.sum(states == MaterialState.UNMELTED_POWDER))
    1
    >>> (states >= MaterialState.BASE).tolist()
    [True, True, False, True, False]
    """

    POWDER_LAYER = 0
    UNMELTED_POWDER = 1
    KEYHOLE_PORE = 2
    BASE = 3
    MELTED = 4


class KeyholePores:
    """
    Pores that a keyhole leaves in the metal, at random places along the laser path.

    A keyhole is the hole that a strong, narrow or slow laser boils into the metal. If it
    is deep it collapses now and then, and leaves a bubble near the bottom of the melt pool.
    How many bubbles a scan leaves follows from its keyhole number (see
    ``materialite.models.keyhole``)::

        pores per length = rate * (keyhole number - onset), and none below the onset

    Parameters
    ----------
    laser_path : LaserPath
        The one of the temperature source, with the same times.
    metal : Metal
        Its conductivity, volumetric specific heat and liquidus temperature are used.
    beam_radius : float
        In m, where the intensity is 1/e^2 of that in the middle.
    absorptivity : float, default 0.34
        For the keyhole number only. It belongs to the ``onset`` and the ``rate``, so it is
        not that of the heat source: change all three together.
    initial_temperature : float, default 300.0
        In K.
    onset : float, default 13.4
        Keyhole number above which there are pores.
    rate : float, default 1600.0
        Pores per m of the path, for each 1 that the keyhole number is above the onset.
    mean_diameter : float, default 53e-6
        In m. The diameters have a normal distribution. Those below a fifth of the mean are
        made as large as that.
    diameter_spread : float, default 17e-6
        Standard deviation of the diameters in m.

    Notes
    -----
    **Where the numbers come from.** All defaults are for stainless steel 316L: Forien et
    al. counted the pores in 446 single tracks of 5 mm by X-rays (50 to 375 W, 0.1 to 0.4
    m/s, a beam 95 um wide, 50 um of powder). They found almost none up to a normalized
    enthalpy of about 11, and then about 10 more per track for each 1 above it. Those two
    numbers are read off their Figure 8c. Times 1673 K / (1673 K - 300 K) their normalized
    enthalpy is the keyhole number, with their constant absorptivity of 0.34. The
    diameters are theirs too: 10 to 125 um, with a mean of 53 um.

    **They do not carry over to other metals.** Tracks on Ti-6Al-4V at 140 W and 0.35 m/s had
    about 6 pores per mm (Figure 14 of Shrestha and Chou, 2019). With a beam 100 um wide the
    keyhole number there is 4 to 11, for the range of properties in use, and this rule gives
    no pores at all. Fit the onset, the rate and the diameters to tracks of your alloy, and
    take the defaults as an example. No pores were counted for keyhole numbers above 23,
    and there is a warning above that.

    **Where a pore goes.** Its place along the path is random, on the middle of the track.
    The melt pool is that of the simulation. When its bottom starts to rise under the
    pore, the pore stays there as a ball, as low as it fits between metal that is liquid or
    has just frozen, with at least one point of metal above it. If it fits nowhere it is
    left out, and a warning says how many were: the simulated melt pool is then too shallow
    or too narrow for a keyhole, or the temperatures are too far apart in time or end too
    early. A ``column_share`` in the source makes pools of keyholes deeper.

    A later pool fills the points of a pore that it melts. That holds from when all of the
    pore has been below the liquidus once: a pool that gets deeper again before that flows
    around the pore.

    A ball gets as many points as it has volume, so a pore of less than half a point is left
    out. Bubbles do not move, rise or join. In truth there are more of them where the laser
    turns or stops, and here there are not. A laser that stands still leaves none.

    J.-B. Forien, N. P. Calta, P. J. DePond, G. M. Guss, T. T. Roehling and M. J. Matthews,
    Detecting keyhole porosity and monitoring process signatures in additive manufacturing:
    an in situ pyrometry and ex situ X-ray radiography correlation, Additive Manufacturing
    35, 101336 (2020). Read as LLNL-JRNL-782115.

    S. Shrestha and Y. K. Chou, A numerical study on the keyhole formation during laser powder
    bed fusion process, Journal of Manufacturing Science and Engineering 141, 101002 (2019).

    Examples
    --------
    >>> from materialite.hot_swap import KeyholePores
    >>> from materialite.models import LaserPath, Metal
    >>> path = LaserPath.single_line_scan(
    ...     start=[0, 1e-4, 2e-4], end=[5e-3, 1e-4, 2e-4], velocity=0.15, power=375
    ... )
    >>> steel = Metal(29.7, 7305.0 * 744.6, 1673.0)
    >>> pores = KeyholePores(path, steel, beam_radius=47.5e-6)
    >>> round(float(pores.get_expected_number()[0]))
    40
    """

    def __init__(
        self,
        laser_path,
        metal,
        beam_radius,
        absorptivity=0.34,
        initial_temperature=300.0,
        onset=13.4,
        rate=1600.0,
        mean_diameter=53e-6,
        diameter_spread=17e-6,
    ):
        for name, value in {
            "beam_radius": beam_radius,
            "absorptivity": absorptivity,
            "mean_diameter": mean_diameter,
        }.items():
            if not 0 < value < np.inf:
                raise ValueError(f"{name} must be a number above zero.")
        for name, value in {
            "onset": onset,
            "rate": rate,
            "diameter_spread": diameter_spread,
        }.items():
            if not 0 <= value < np.inf:
                raise ValueError(f"{name} must be a number of zero or above.")
        if not initial_temperature < metal.liquidus_temperature:
            raise ValueError("The initial_temperature must be below the liquidus.")
        self.laser_path = laser_path
        self.metal = metal
        self.beam_radius = beam_radius
        self.absorptivity = absorptivity
        self.initial_temperature = initial_temperature
        self.onset = onset
        self.rate = rate
        self.mean_diameter = mean_diameter
        self.diameter_spread = diameter_spread

    @property
    def liquidus_temperature(self):
        return self.metal.liquidus_temperature

    def get_keyhole_numbers(self):
        """The keyhole number of each scan, 0 where the laser is off or stands still."""
        path = self.laser_path
        lengths, times = self._get_lengths(), path.end_times - path.start_times
        speeds = np.divide(lengths, times, out=np.zeros(len(times)), where=times > 0)
        moves = speeds > 0
        numbers = np.zeros(len(times))
        numbers[moves] = get_keyhole_number(
            self.absorptivity * np.asarray(path.powers, dtype=float)[moves],
            speeds[moves],
            self.beam_radius,
            self.metal.conductivity,
            self.metal.volumetric_specific_heat,
            self.metal.liquidus_temperature - self.initial_temperature,
        )
        return numbers

    def get_expected_number(self):
        """How many pores each scan leaves at the mean, all of its length included."""
        above = np.maximum(self.get_keyhole_numbers() - self.onset, 0.0)
        return self.rate * above * self._get_lengths()

    def _get_lengths(self):
        path = self.laser_path
        return np.linalg.norm(path.end_positions - path.start_positions, axis=1)

    def draw(self, rng):
        """
        Time in s, x and y in m, and diameter in m of the pores of one run, by time.
        """
        highest = self.get_keyhole_numbers().max(initial=0.0)
        if highest > _HIGHEST:
            warnings.warn(
                f"The keyhole number is up to {highest:.0f}, and pores were counted only "
                f"up to {_HIGHEST:.0f}. The number of keyhole pores is a guess there.",
                stacklevel=4,
            )
        path = self.laser_path
        scans = np.repeat(np.arange(path.n_scans), rng.poisson(self.get_expected_number()))
        share = rng.random(len(scans))
        diameters = rng.normal(self.mean_diameter, self.diameter_spread, len(scans))
        diameters = np.maximum(diameters, self.mean_diameter / 5)
        start, end = path.start_times[scans], path.end_times[scans]
        times = start + share * (end - start)
        start, end = path.start_positions[scans], path.end_positions[scans]
        places = start + share[:, None] * (end - start)
        order = np.argsort(times, kind="stable")
        return times[order], places[order, 0], places[order, 1], diameters[order]


class Bubbles:
    """
    The keyhole pores of one run of ``HotSwap``, from the laser to the frozen metal.

    A bubble waits for its time, then for the melt pool below it to be at its deepest, and
    then becomes a pore. A new pore is among liquid that would melt it at once if it were
    powder, so it is held until all of it is below the liquidus.
    """

    def __init__(self, pores, state, rim, absent):
        # Random numbers of their own. The seed comes from a copy of the generator of the run,
        # which stays as it is for the grains.
        rng = np.random.default_rng(copy.deepcopy(state.rng).integers(2**32, size=4))
        self._times, x, y, diameters = pores.draw(rng)
        # In points, from the first point of the Material
        self._x = (x - state.origin[0]) / state.spacing
        self._y = (y - state.origin[1]) / state.spacing
        self._diameters = diameters / state.spacing
        nx, ny, _ = state.dimensions
        column_x, column_y = np.rint(self._x), np.rint(self._y)
        inside = (column_x >= 0) & (column_x < nx) & (column_y >= 0) & (column_y < ny)
        self._columns = np.where(inside, column_x * ny + column_y, 0).astype(np.intp)
        # Those that have not come yet, and those that wait for the pool, with its lowest
        # liquid point so far
        self._coming = np.flatnonzero(inside)
        self._waiting = np.zeros(0, dtype=np.intp)
        self._lowest = np.full(len(x), state.dimensions[2])
        self._rim, self._absent = rim, absent
        self._held = []
        self.num_lost = 0
        self.num_placed = 0

    def release(self, state, temperature):
        """
        The points of pores that are now cold all over, and can melt from now on as powder.

        Those of the others get no temperature.
        """
        xp, still, released = state.xp, [], []
        for points in self._held:
            is_hot = bool((temperature[points] >= state.liquidus_temperature).any())
            (still if is_hot else released).append(points)
        self._held = still
        for points in still:
            temperature[points] = np.nan
        return xp.concatenate(released) if released else xp.zeros(0, dtype=int)

    def place(self, state, time, temperature, melted):
        """The points of the bubbles that become pores at this time."""
        has_come = self._times[self._coming] <= time
        new, self._coming = self._coming[has_come], self._coming[~has_come]
        candidates = np.concatenate([self._waiting, new])
        nothing = state.xp.zeros(0, dtype=int)
        if not len(candidates):
            return nothing
        nz = state.dimensions[2]
        columns = self._get_points(state, self._columns[candidates])
        columns = to_host(temperature[state.xp.asarray(columns)]).reshape(-1, nz)
        is_hot = columns >= state.liquidus_temperature
        any_hot = is_hot.any(axis=1)
        lowest = np.where(any_hot, is_hot.argmax(axis=1), nz)
        waiting, found = [], [nothing]
        for bubble, low, column in zip(candidates, lowest, columns):
            deepest = self._lowest[bubble]
            if low < nz and low <= deepest:
                self._lowest[bubble] = low
                waiting.append(bubble)
                continue
            points = None
            if deepest < nz:
                top = np.flatnonzero(np.isfinite(column)).max(initial=-1)
                points = self._fit(state, bubble, deepest, top, melted)
            if points is None:
                self.num_lost += 1
                continue
            self.num_placed += 1
            # Not those of another pore, which has them already
            points = points[state.grain[points] != self._absent]
            points = points[~state.xp.isin(points, state.xp.concatenate(found))]
            if len(points):
                self._held.append(points)
                found.append(points)
        self._waiting = np.array(waiting, dtype=np.intp)
        return state.xp.concatenate(found)

    def _get_points(self, state, columns):
        """Where all points of columns are in the arrays with the rim."""
        nx, ny, nz = state.dimensions
        x, y = np.divmod(columns, ny)
        return self._flatten(state, x[:, None], y[:, None], np.arange(nz)[None, :])

    def _flatten(self, state, x, y, z):
        sx, sy, sz = state.strides
        return (x + self._rim) * sx + (y + self._rim) * sy + (z + self._rim) * sz

    def _fit(self, state, bubble, lowest, top, melted):
        """The points of the ball at the lowest height at which it fits, or None."""
        diameter = self._diameters[bubble]
        number = int(np.rint(np.pi / 6 * diameter**3))
        if number == 0:
            return None
        nx, ny, nz = state.dimensions
        x, y = self._x[bubble], self._y[bubble]
        reach = int(np.ceil(diameter / 2)) + 1
        near = np.arange(-reach, reach + 1)
        near = np.stack(np.meshgrid(near, near, near, indexing="ij"), axis=-1).reshape(-1, 3)
        for height in np.arange(lowest - 0.5 + diameter / 2, top - diameter / 2, 1.0):
            center = np.array([x, y, height])
            points = np.rint(center).astype(int) + near
            distance = np.linalg.norm(points - center, axis=1)
            points = points[np.argsort(distance, kind="stable")[:number]]
            px, py, pz = points.T
            if pz.min() < 0 or pz.max() >= top:
                continue
            # A ball at a side of the Material is cut off there
            is_inside = (px >= 0) & (px < nx) & (py >= 0) & (py < ny)
            px, py, pz = px[is_inside], py[is_inside], pz[is_inside]
            points = state.xp.asarray(self._flatten(state, px, py, pz))
            # Metal from an earlier track has a time at which it froze
            frozen_at = state.capture_time[points]
            is_new = ~(frozen_at < self._times[bubble])
            if bool((melted[points] & is_new).all()):
                return points
        return None

    def warn(self):
        # Those that still wait have come, but the temperatures ended before the pool rose
        num_lost = self.num_lost + len(self._waiting)
        if num_lost:
            warnings.warn(
                f"{num_lost} of {num_lost + self.num_placed} keyhole pores were left out, "
                "because the melt pool had no place for them, the temperatures ended before "
                "it froze, or they are smaller than half a point. If it is the pool, the "
                "source may need a column_share, or temperatures that follow each other "
                "faster.",
                stacklevel=4,
            )


def get_material_state(material, solid, melted, is_pore):
    """
    The field ``material_state`` after a run.

    Parameters
    ----------
    material : Material
        As it was before the run. If it has the field already, metal that had melted and
        pores stay what they were, unless they changed now. Metal with a ``capture_time``
        has melted too, in a run that did not record the field.
    solid : array
        The field ``solid`` after the run.
    melted : array of bool
        The points that melted in the run.
    is_pore : array of bool
        The points that a keyhole left empty in the run.
    """
    is_metal = np.asarray(solid) > 0
    had_melted = was_pore = np.zeros(len(is_metal), dtype=bool)
    old = read_material_state(material)
    if old is not None:
        had_melted, was_pore = old == MaterialState.MELTED, old == MaterialState.KEYHOLE_PORE
    if "capture_time" in material.get_fields():
        had_melted = had_melted | np.isfinite(material.extract("capture_time"))
    state = np.full(len(is_metal), int(MaterialState.BASE))
    state[is_metal & (melted | had_melted)] = MaterialState.MELTED
    # Powder is covered if there is melted metal anywhere above it
    columns = (state == MaterialState.MELTED) & is_metal
    columns = columns.reshape([int(n) for n in material.dimensions])
    covered = np.logical_or.accumulate(columns[:, :, ::-1], axis=2)[:, :, ::-1].reshape(-1)
    state[~is_metal] = MaterialState.POWDER_LAYER
    state[~is_metal & covered] = MaterialState.UNMELTED_POWDER
    state[~is_metal & (is_pore | was_pore)] = MaterialState.KEYHOLE_PORE
    return state


def has_material_state(material):
    """Whether a Material has a field ``material_state`` that Hot Swap can have written."""
    if "material_state" not in material.fields.columns:
        return False
    return _are_states(material.extract("material_state"))


def _are_states(values):
    return bool(np.all(np.isin(values, [int(state) for state in MaterialState])))


def read_material_state(material):
    """The field ``material_state`` of a Material, or None if it has none."""
    if "material_state" not in material.get_fields():
        return None
    old = np.asarray(material.extract("material_state"))
    if not _are_states(old):
        raise ValueError(
            'The field "material_state" has values that are none of those of '
            f"hot_swap.MaterialState, which go from 0 to {max(MaterialState):d}."
        )
    return old

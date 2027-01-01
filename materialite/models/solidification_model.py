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
.. [2] M. Rappaz and Ch.-A. Gandin, "Probabilistic modelling of microstructure
   formation in solidification processes", Acta Metallurgica et Materialia 41,
   345-360, 1993.
"""

import bisect
import dataclasses
import warnings
from functools import cached_property
from numbers import Real
from typing import NamedTuple

import numpy as np
import pandas as pd
from materialite.luck import reroll
from materialite.material import Material
from materialite.models.device import RunsOnDevice, check_device, get_cupy
from materialite.models.memory import forget
from materialite.models.model import Model
from materialite.models.shared_elements import share_elements
from materialite.tensor import Orientation
from numba import get_num_threads, njit, prange, set_num_threads

# Part of the grid spacing within which two distances count as equal
_TIE = 1.0e-6
# Difference in temperature from one point to the next, in K, below which the
# liquid has no thermal gradient
_NO_GRADIENT = 1.0e-6
# An absent point has no metal: powder, a layer that is not there yet, or a gap
_SOLID, _LIQUID, _FRONT, _ABSENT = 0, 1, 2, 3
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
# An envelope reaches no more points than its neighbors and one for each of three tips
_MOST_REACHED = len(_OFFSETS) + 3
# The place in the list of the opposite of each offset
_OPPOSITE = np.array(
    [np.nonzero(np.all(_OFFSETS == -offset, axis=1))[0][0] for offset in _OFFSETS]
)
# The place of the only bit of a number of 32 bits, found by its product with this
# number, whose top five bits are different for each place (a de Bruijn sequence)
_DE_BRUIJN = np.uint32(0x077CB531)
_PLACE_OF_BIT = np.zeros(32, dtype=np.int64)
_PLACE_OF_BIT[[(int(_DE_BRUIJN) << bit) % 2**32 >> 27 for bit in range(32)]] = range(32)
# What is kept for an envelope: how much later the liquidus passes its center than its
# point, the largest slope of the liquidus time along an axis of its crystal, the size at
# which it covers all neighbors of its point, and the size and the time up to which it
# reaches nothing that it did not reach before. Until then the loops need not look for it.
# A quiet size of -1 makes them look again, and one of -2 says that nothing is kept yet
_LATER, _STEEPEST, _FULL_SIZE, _QUIET_SIZE, _QUIET_TIME = range(5)
_NUM_KEPT = 5
# Points of the front that one thread takes at a time
_BLOCK = 256
# Points of the front for each thread. With fewer, a thread costs more than it saves.
# The notes of SolidificationModel give the number
_POINTS_PER_THREAD = 512
# Part of a growth speed within which rounding may let a law decrease
_LAW_ROUNDING = 1.0e-6
# Speed in m/s that a jump of the growth law must pass for a warning. In a steep gradient the laws
# of ``growth_law`` start with a jump too, but to 0.02 m/s at most, which costs no time
_FAST = 1.0


def _compile(**options):
    """Compile with Numba, and keep the result on disk if there is a place for it."""

    def wrap(function):
        try:
            return njit(cache=True, **options)(function)
        except RuntimeError:
            # No folder that Numba may write to
            return njit(**options)(function)

    return wrap


class SolidificationModel(RunsOnDevice, Model):
    """
    Grow grains into the melted part of a Material as it solidifies.

    The material that never melted keeps its grains. Where melted material touches
    it, its grains grow back into the melt with their own orientation (epitaxial
    growth). A grain whose <100> direction is far from the direction in which the
    liquid cools must grow at a larger undercooling to keep up, falls behind, and is
    overgrown by better aligned neighbors. How well the model shows this depends on
    the grid spacing: see below.

    The thermal conditions come from ``SolidificationConditions``. After a point has
    cooled to the liquidus, its undercooling is its cooling rate times the time
    since. An envelope grows at the undercooling of its leading corner, found from
    the slope of the liquidus time between points. A liquid point becomes solid when
    the leading corner of a neighbor enters it, and carries that corner on, or when
    the side of a neighbor's envelope covers its center. The temperature is not
    changed by the growth.

    With a ``site_density``, new grains nucleate in the melt ahead of the front. A
    melted point has a nucleation site with the chance that a volume of its size
    holds one or more. Each site has an undercooling at which it becomes active,
    drawn from a normal distribution. If the point is still liquid when it reaches
    that undercooling, a grain with a random orientation starts to grow there. So
    grains nucleate where the front is at a larger undercooling than the sites
    need, as at a fast front or in a low thermal gradient, and none do where the
    front gets to the sites first.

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
    site_density : float, default 0
        Number of sites per m^3 of melt at which a new grain can nucleate. With the
        default, no grains nucleate.
    nucleation_undercooling : float, optional
        Mean undercooling in K at which the sites become active. Needed with a
        ``site_density`` above 0.
    nucleation_spread : float, default 0
        Standard deviation in K of the undercoolings at which the sites become
        active, which are normally distributed.
    seed : int, optional
        Seed of the random numbers of nucleation, for a Material without ``luck``.
    sharing_distance : float, default 0
        Distance in m by which the tips of a grain may trail those of its neighbor
        and still count as level with them. With the default, the grain that leads
        takes every point that both can reach. This is a parameter to calibrate, and
        there is no recommended value: see the notes.
    device : {"cpu", "gpu"}, default "cpu"
        "gpu" runs the time steps on a CUDA GPU, which needs CuPy. The grains, capture
        times and undercoolings are the same as on the CPU, point for point. It
        pays for fine grids and long fronts only: with fronts below about 20,000
        points the CPU is the faster, and the model says so. On one laser track
        the whole model took 2.5 times as long as on the CPU with points 5 um
        apart, 1.1 to 1.4 times as long at 2 um, and 0.8 times as long at 1 um,
        where the front had 55,000 points. Shorter fronts do worse: three tracks
        at 2 um took 1.8 times as long, and a melt of 2 million points at 1 um
        about as long as on the CPU. The growth law is still evaluated on the
        CPU, and so is what the model does before its first time step. The
        device holds about 260 bytes for each point of the Material. A
        ``sharing_distance`` works on the GPU too.
    use_gpu : bool, default False
        The older name for the same: True stands for ``device="gpu"``, whatever
        ``device`` says.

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

    If the Material has the field ``solid``, a point where it is 0 and that did not
    melt has no crystal to grow from: powder, a layer that is not laid yet, or a
    pore. Its grain is a placeholder. No grain grows from it into the melt, and it
    is left as it is. Only 0 means no metal: a point with a share between 0 and 1,
    which a surface cuts, is solid here. A melted point is liquid whatever its
    ``solid`` was. Where a grain captured a point whose ``solid`` was 0, it is 1 in
    the returned Material, as in ``RosenthalSolidificationModel``, so that the next
    layer can grow from it. The field keeps its type, such as whole numbers, where
    that model returns floating point numbers. A melted point that no grain reached
    keeps its value, and its grain: if it was solid, a later run of the model grows
    from it as from any solid point. Without the field, every point is solid, and
    none is added. ``solid`` given by region, in a table, is read as well, but the
    model cannot write to it: if powder of such a Material melts, give ``solid`` by
    point.

    A grain whose <100> direction is tilted by an angle psi from the direction of
    cooling trails an aligned grain by the distance

        (undercooling at V / cos(psi) - undercooling at V) / G,

    with V the speed of the front, G the thermal gradient, and the undercooling the
    one at which the tip grows at the given speed. In laser melting the distance is
    below a micrometre: 0.27 micrometres for 20 degrees at 2e6 K/m and 0.05 m/s with the
    tip speed 1.09e-10 * undercooling ** 5.23.

    With a grid spacing above this distance, the model decides a boundary by which
    grain leads, and not by how far. Where two grains grow toward each other, the
    boundary follows the <100> direction of the one that leads, to within about a
    degree. Where they grow apart, the one that leads fills the opening: with
    cooling along the grid, the boundary lies near the line halfway between their
    <100> directions or beyond it. The grain that trails does not widen, whatever
    the direction of cooling is to the grid. The limits of this:

    - Where grains grow apart, the boundary depends on the angle between the
      direction of cooling and the grid, the more the coarser the grid. At a spacing
      of 9 times the distance, the leader of grains tilted by 0 and 20 degrees
      widens by 10.7 degrees with cooling along the grid and by 7.1 at 20 degrees
      to it. At 13 times the distance, grains tilted by -15 and 40 degrees give
      19.8 and 3.5 degrees, and by 0 and 30 degrees 20.8 and 12.4.
    - A grain tilted by 45 degrees has two <100> directions that lead alike, one of
      them toward its neighbor, and is not overgrown: next to an aligned grain the
      boundary leans by 0.0 degrees, where a fine grid gives 19.0, and next to a
      grain tilted by 15 degrees by 15.0 in place of 27.2. Between two grains of
      the same orientation at 45 degrees the boundary can follow either direction.
    - A boundary can differ by a degree or two from that of the mirror image, since
      a corner that lies between two points is given to one, and by as much between
      step fractions of 0.05 and 0.4.

    With a spacing below the distance, the grain that leads also grows sideways over
    the front of the one that trails, and the boundary of grains that grow toward
    each other leans toward the trailing grain. The lean settles as the spacing
    shrinks: for tilts of 0 and 20 degrees it is 0.0, 0.2, 2.1 and 3.0 degrees at 1,
    0.5, 0.25 and 0.125 times the distance, and for 0 and 30 degrees 0.0, 0.3, 5.5
    and 6.7. That fits a limit of tan(lean) = 1 / cos(psi) - 1, or 3.7 and 8.8
    degrees: the leader grows sideways at the undercooling of the trailing front.
    These are for a trailing grain that is wider than the height of the melt times
    the tangent of its tilt. In a narrower one the lean is larger: for tilts of 0
    and 20 degrees at 0.25 times the distance, 5.5 degrees in a grain a sixth as
    wide as the melt is high, in place of 2.4 in one a third as wide. The model warns
    when the spacing is above twice the distance for 20 degrees, where boundaries
    are those of the first case.

    With a ``sharing_distance``, a grain that trails by no more than that length
    counts as level with the one that leads, and a point that both reach goes to the
    one whose envelope covers it most. So better aligned grains take over more slowly.
    What to know when using it:

    - It is a parameter to calibrate, such as with measured grain maps of the alloy
      and the process, and no value is recommended. One possible physical reading,
      not an established one, is the spacing of the dendrite cells, since a grain
      boundary moves by whole cells.
    - It is one length for the whole melt. It does not follow the speed of the front
      or the thermal gradient, though the distance by which a grain trails does.
    - It acts where grains grow apart, on who fills the opening. For tilts of 0 and
      30 degrees at 2e6 K/m and 0.05 m/s, where the second trails by 0.63
      micrometres, the leader widens by 16.0, 16.2 and 15.4 degrees at spacings of
      2, 1 and 0.5 micrometres without it, and by 9.4, 9.8 and 9.4 with 1.1 times
      the 0.63. That is in a sheet of two points, 100 micrometres wide and 150 high,
      with each grain under half of the width. The boundary of grains that grow
      toward each other moved by less than a degree in the cases tried, with
      spacings down to a quarter of the distance by which one trails.
    - Well above the distance by which grains trail, the boundary depends on the
      grid again: with 1.5 times the 0.63 micrometres, the same three spacings give
      0.0, 5.1 and 8.9 degrees. So calibrate it at the spacing that is to be used.
    - Without a thermal gradient no grain is ahead, and it changes nothing.

    Where two tracks overlap, the liquidus time jumps, and points next to the jump
    can still be captured late: their capture undercooling has a tail, up to
    several hundred K in a test of two tracks.

    ``capture_undercooling`` is the undercooling at the center of a point when it
    became solid. In a steady front it is that of the tips: of V / cos(psi) for a
    grain tilted by psi, to within 3% away from the edge of the grain that its tips
    move away from, where new tips form up to half a spacing late.

    A point has 26 neighbors: those that share a face, an edge or a corner. A point
    reached by two envelopes in the same time step joins the one it is deeper in.
    Between two grains of the same orientation that is a tie which the nearer
    neighbor wins, so their boundary does not follow the crystal. The Material is
    not periodic: nothing grows across its sides.

    Envelopes often reach a point at depths that are equal but for rounding: those
    of one grain do so all the time. Envelopes within a millionth of the spacing of
    the deepest count as equally deep, and a number made from the two points then
    decides, which favors no direction of the grid. Times within that in which the
    liquidus passes a millionth of the spacing count as one time. So the grains do
    not hang on the last digits of the conditions: with conditions changed by 1
    part in 10^12 or in 10^10, as by another machine or a GPU, every point got
    the same grain in the cases tried with one track or one front. That is
    measured, not proved: a point whose envelopes differ by just that millionth
    can still go either way. The number
    is made from the places of the two points on the grid, counted from the origin
    of the Material, so a block cut out of a Material with the melt and a layer of
    points around it gives the grains of the whole, if its origin says where it
    was. Liquid whose temperature differs by less than a millionth of a kelvin
    from one point to the next counts as having no thermal gradient.

    The limits that are known. The margins are a millionth of the spacing and of
    the time in which the liquidus crosses a point, and the noise of another
    machine is relative to the time itself, so it counts for more the later the
    times are. Changes of up to 1 part in 10^13 moved no point in any case tried.
    From about 1 part in 10^12, runs with several tracks can change: with three
    tracks at 0.5 m/s on a 5 um grid, changes of 1 part in 10^12 moved up to 5 %
    of the melted points with the tracks 0.03 s apart, and changes of 1 part in
    10^10 moved up to 6 % with them 0.2 ms apart, and none in other cases of the
    same kind. Times counted from long before the melt lose the digits that tell
    neighbors apart: all times later by 1000 s moved 2 % of the points of one such
    case, and none later by 10 s. With nucleation, a block has other sites than
    the whole Material. An origin that is not a whole number of spacings is
    rounded to the nearest, a half upward.

    If the Material has the field ``melt_count`` of ``SolidificationConditions``, the
    model warns of points that were melted without known conditions of freezing,
    such as those still liquid when a track ends inside the Material. They are not
    grown, and the grains around them grow from them as from solid. If their
    ``solid`` was 0, as for melted powder, they stay without metal and nothing
    grows from them: let the tracks run on past the Material to avoid that.

    A melted point that no grain can reach, such as melt with no solid around it,
    keeps its grain and orientation, and a warning says how many there are. These
    are the melted points whose ``capture_time`` is NaN.

    If the orientations of the Material are those of its grains, as after
    ``assign_random_orientations(region_label="grain")``, only the grain numbers of
    the melted points change, and each point has the orientation of its new grain.
    The table of the grains keeps the rows of grains that have no points left.
    Orientations that belong to other regions than the grains, such as phases, are
    refused.

    Nucleation follows Rappaz and Gandin [2]_ with one family of sites in the bulk
    of the melt. What to know when using it:

    - A point holds one site at most, so the number of new grains does not depend
      on the grid spacing only while the site density times the volume of a point
      is well below 1. At 1e15 sites per m^3, a spacing of 2.5 micrometres gives
      98% of the sites and one of 10 micrometres 63%.
    - The share of the melt that new grains take does depend on the spacing where
      the front is only a few points behind the sites, as in a steep gradient: a
      new grain takes its own point and often its neighbors before the front is
      there. At 1e7 K/m, with sites at 20 K and a front at 45 K, the share was 0.38,
      0.04 and 0.01 at spacings of 5, 2.5 and 1.25 micrometres. Read a small share
      on a coarse grid as a floor set by the grid.
    - An undercooling drawn below 0 counts as 0, so with a spread near the mean a
      part of the grains starts at the liquidus: 7 of 40 with 5 +- 5 K.
    - New grains get the grain numbers after the largest one of the points and of
      the table of grains, in the order of their points, so grain labels must be
      whole numbers. Their first point has the undercooling of the site as its
      ``capture_undercooling``. In a table of the grains they get rows, with their
      orientation if the table has orientations, and nothing in its other columns.
      A column of whole numbers becomes one of floating point numbers by that.
    - The random numbers follow from the ``luck`` of the points if the Material has
      it, and the luck is then renewed, so that a remelt gets other sites. Without
      ``luck`` they follow from ``seed`` alone: the same seed gives the same sites
      and orientations in every run, also where a later layer or track melts the
      same points again. Give each such run a seed of its own.
    - The orientations are drawn in the axes of the Material, so a turned Material
      gets other new grains of the same distribution.
    - The latent heat of the new grains does not change the temperature.

    The loops over the front run on the threads of Numba, but on no more than one for
    every 512 points of the front, and the grains do not depend on how many there are.
    The first run on a computer compiles them, which takes about 10 s. Where Numba has
    no folder that it may write to, every new process compiles them again. To run two
    models at once in one Python process, Numba needs its threading layer "tbb" or
    "omp": with "workqueue" it ends Python.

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
        site_density=0.0,
        nucleation_undercooling=None,
        nucleation_spread=0.0,
        seed=None,
        sharing_distance=0.0,
        use_gpu=False,
        device="cpu",
    ):
        # Written so that NaN is refused too
        if not (0 <= site_density < np.inf and 0 <= nucleation_spread < np.inf):
            raise ValueError(
                "site_density and nucleation_spread must be numbers of 0 or more."
            )
        if site_density > 0 and nucleation_undercooling is None:
            raise ValueError(
                "Grains nucleate at an undercooling: give nucleation_undercooling."
            )
        if nucleation_undercooling is not None and not (
            0 <= nucleation_undercooling < np.inf
        ):
            raise ValueError("nucleation_undercooling must be a number of 0 or more.")
        _check_sharing_distance(sharing_distance)
        self.tip_speed = tip_speed
        self.step_fraction = step_fraction
        self.grain_label = grain_label
        self.orientation_label = orientation_label
        self.site_density = site_density
        self.nucleation_undercooling = nucleation_undercooling
        self.nucleation_spread = nucleation_spread
        self.seed = seed
        self.sharing_distance = sharing_distance
        self.device = check_device(device, use_gpu)
        if self.use_gpu:
            # Say now what is missing, and not after the conditions are worked out
            get_cupy()

    def run(self, material):
        check_device(self.device)
        read = _ReadOnce(material)
        labels = [self.grain_label, self.orientation_label]
        self.verify_material(read, labels + ["liquidus_time", "cooling_rate"])
        liquidus_time = _last_event(read.extract("liquidus_time"))
        cooling_rate = _last_event(read.extract("cooling_rate"))
        melted = np.isfinite(liquidus_time) & np.isfinite(cooling_rate)
        has_orientations_of_grains = self._has_orientations_of_grains(material)
        self._warn_of_unknown_conditions(read)
        self._warn_of_coarse_grid(material, melted, liquidus_time, cooling_rate)
        self._warn_of_long_sharing_distance(material)
        grains = np.array(read.extract(self.grain_label))
        rotations = self._get_rotations(read, grains, has_orientations_of_grains)
        has_solid = "solid" in read.get_fields()
        absent = self.get_solid(read) == 0 if has_solid else None
        luck = self._get_luck(read)
        sites, site_undercoolings, site_rotations = self._get_sites(
            luck, melted, np.prod(material.spacing)
        )
        old_rotations, rotations = rotations, np.array(rotations)
        rotations[sites] = site_rotations

        crystal, capture_time, capture_undercooling = grow_grains(
            dimensions=material.dimensions,
            spacing=material.spacing,
            melted=melted,
            liquidus_time=liquidus_time,
            cooling_rate=cooling_rate,
            rotations=rotations,
            tip_speed=self.tip_speed,
            step_fraction=self.step_fraction,
            seeds=sites,
            seed_undercoolings=site_undercoolings,
            absent=absent,
            origin=_get_origin(material),
            sharing_distance=self.sharing_distance,
            use_gpu=self.use_gpu,
        )
        top = _get_top(self.tip_speed)
        if top is not None:
            num_above = np.sum(capture_undercooling[melted] > top[0])
            if num_above > 0:
                _warn_every_run(
                    f"{num_above} of {np.sum(melted)} melted points became solid at "
                    f"an undercooling above {top[0]:.3g} K, where the growth law "
                    "ends. The front there was faster than the law covers."
                )
        still_liquid = crystal < 0
        if np.any(still_liquid):
            warnings.warn(
                f"{np.sum(still_liquid)} melted points were not reached by any grain "
                "and keep their grains."
            )
        # A point takes after the point whose crystal it has, or after itself
        source = np.where(still_liquid, np.arange(len(crystal)), crystal)
        # A site at which a grain nucleated has its own crystal. The new grains are
        # numbered on from the largest grain number, in the order of their points
        nucleated = sites[crystal[sites] == sites]
        new_grains = self._get_new_grain_numbers(material, grains, len(nucleated))
        old_grains, grains = grains, grains.copy()
        grains[nucleated] = new_grains
        fields = {
            self.grain_label: grains[source],
            "capture_time": capture_time,
            "capture_undercooling": capture_undercooling,
        }
        if has_solid:
            # What a grain captured is metal now, whatever it was before it melted
            solid = np.array(read.extract("solid"))
            now_metal = melted & ~still_liquid & (solid == 0)
            if np.any(now_metal):
                if "solid" not in material.fields.columns:
                    raise ValueError(
                        'Powder melted and became solid, but the field "solid" is '
                        "given by region, in a table, where the model cannot set it "
                        "for single points. Give it by point."
                    )
                solid[now_metal] = 1
                fields["solid"] = solid
        if "luck" in read.get_fields() and self.site_density > 0:
            # The next step must not get the same random numbers
            fields["luck"] = reroll(luck, 0)
        if self.grain_label in material._regional_fields and len(nucleated) > 0:
            # The table of the grains needs a row for each new grain
            rows = {self.grain_label: new_grains}
            if has_orientations_of_grains:
                new_orientations = Orientation(rotations[nucleated], "p")
                rows[self.orientation_label] = new_orientations
            material = material.update_regional_field(self.grain_label, rows)
        if not has_orientations_of_grains:
            fields[self.orientation_label] = _share_orientations(
                old_grains, old_rotations, nucleated, rotations[nucleated], source
            )
        if {"memory", "damage"} & set(read.get_fields()):
            material = forget(material, melted, melted=True)
        return material.create_fields(fields)

    def _get_new_grain_numbers(self, material, grains, num_new):
        """Numbers for new grains, after the largest of the points and of the table."""
        if num_new == 0:
            return np.empty(0, dtype=grains.dtype)
        known = [grains]
        if self.grain_label in material._regional_fields:
            # A grain with no points left still has its row in the table of grains
            table = material._regional_fields[self.grain_label]
            known.append(table[self.grain_label].to_numpy())
        if not all(np.issubdtype(numbers.dtype, np.integer) for numbers in known):
            raise ValueError(
                f"New grains are numbered on from the largest '{self.grain_label}', "
                "which needs whole numbers as grain labels."
            )
        largest = max(int(np.max(numbers)) for numbers in known)
        return largest + 1 + np.arange(num_new)

    def _get_luck(self, material):
        """One random number for each point, from which those of nucleation follow."""
        if "luck" in material.get_fields():
            luck = np.asarray(material.extract("luck"), dtype=float)
            return luck if self.seed is None else reroll(luck, self.seed)
        return np.random.default_rng(self.seed).random(material.num_points)

    def _get_sites(self, luck, melted, volume):
        """
        The melted points with a nucleation site, the undercooling at which each
        becomes active and the rotation matrix of the grain that would form there.
        """
        if self.site_density == 0:
            return np.empty(0, dtype=int), np.empty(0), np.empty((0, 3, 3))
        # A point has a site, or more, with the chance of a Poisson distribution
        chance = -np.expm1(-self.site_density * volume)
        sites = np.nonzero(melted & (reroll(luck, 1) < chance))[0]
        luck = luck[sites]
        # A normally distributed number from two uniform ones (Box and Muller)
        radius = np.sqrt(-2.0 * np.log1p(-reroll(luck, 2)))
        normal = radius * np.cos(2 * np.pi * reroll(luck, 3))
        undercoolings = self.nucleation_undercooling + self.nucleation_spread * normal
        z1, cos_x2, z3 = [reroll(luck, roll) for roll in (4, 5, 6)]
        angles = [2 * np.pi * z1, np.arccos(2 * cos_x2 - 1), 2 * np.pi * z3]
        orientations = Orientation.from_euler_angles(np.column_stack(angles))
        rotations = orientations.rotation_matrix.reshape(-1, 3, 3)
        return sites, np.maximum(undercoolings, 0.0), rotations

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

    def _get_rotations(self, material, grains, has_orientations_of_grains):
        """The rotation matrix of each point."""
        if has_orientations_of_grains:
            # Each row of the table once is faster than an orientation for each point. Rows
            # of grains without points may have no orientation
            table = material._regional_fields[self.grain_label]
            rows = pd.Index(table[self.grain_label]).get_indexer(grains)
            if np.all(rows >= 0):
                used, rows = np.unique(rows, return_inverse=True)
                orientations = Orientation.from_list(
                    table[self.orientation_label].iloc[used].to_list()
                )
                return orientations.rotation_matrix.reshape(-1, 3, 3)[rows]
        return material.extract(self.orientation_label).rotation_matrix

    def _warn_of_unknown_conditions(self, material):
        if "melt_count" not in material.get_fields():
            return
        events = material.extract("liquidus_time")
        events = np.asarray(getattr(events, "components", events), dtype=float)
        num_known = np.isfinite(events.reshape(len(events), -1)).sum(axis=1)
        # A point with an earlier known event is regrown from that event
        melt_count = np.asarray(material.extract("melt_count"))
        unknown = (melt_count > 0) & (num_known == 0)
        num_unknown = np.sum(unknown)
        if num_unknown:
            message = (
                f"{num_unknown} points were melted without known conditions of "
                "freezing, such as those still liquid at the end of a scan. They keep "
                "their grains, and other grains grow from them as from solid."
            )
            if "solid" in material.get_fields():
                num_absent = np.sum(unknown & (self.get_solid(material) == 0))
                if num_absent:
                    message += (
                        f" {num_absent} of them have no metal (solid is 0), such as "
                        "melted powder: they stay so, and nothing grows from them. "
                        "Let the tracks run on past the Material to avoid that."
                    )
            warnings.warn(message)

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
        if not np.isfinite(tilted):
            which = (
                "a grain aligned with the direction of cooling"
                if not np.isfinite(aligned)
                else f"a grain tilted by {np.rad2deg(_TILT):.0f} degrees"
            )
            _warn_every_run(
                f"The median front speed of this melt is {front_speed:.3g} m/s, and "
                f"the growth law has no undercooling at which {which} keeps up with "
                "it. Such grains fall behind the liquidus, and whether the grid is "
                "fine enough for grains to compete could not be checked."
            )
            return
        distance = (tilted - aligned) / gradient
        spacing = np.min(material.spacing)
        if 2 * distance < spacing:
            warnings.warn(
                f"A grain tilted by {np.rad2deg(_TILT):.0f} degrees trails an aligned "
                f"one by {distance:.3g} m at the median front speed and thermal "
                f"gradient of this melt, less than half the grid spacing of "
                f"{spacing:.3g} m. Boundaries are decided by which grain leads and "
                "not by how far: see the notes of SolidificationModel."
            )

    def _warn_of_long_sharing_distance(self, material):
        longest = np.max(np.multiply(material.dimensions, material.spacing))
        if self.sharing_distance > longest:
            _warn_every_run(
                f"The sharing_distance of {self.sharing_distance:.3g} m is longer than "
                f"the longest side of the Material, {longest:.3g} m, so all grains "
                "count as level. It is a length in m: 1 micrometre is 1.0e-6."
            )


def _share_orientations(grains, rotations, nucleated, new_rotations, source):
    """
    The orientation of each point, which is that of its source, in one object per grain.

    ``grains`` and ``rotations`` are those of the points before, and ``new_rotations``
    those of the new grains at the points ``nucleated``.
    """
    _, first, rows = np.unique(grains, return_index=True, return_inverse=True)
    rows = rows.reshape(-1)
    of_grains = rotations[first]
    if not np.array_equal(of_grains[rows], rotations):
        # Points of one grain differ, so each has its own
        rotations = np.array(rotations)
        rotations[nucleated] = new_rotations
        return Orientation(rotations[source], "p")
    rows[nucleated] = len(first) + np.arange(len(nucleated))
    orientations = Orientation(np.concatenate([of_grains, new_rotations]), "p")
    return share_elements(orientations, rows[source])


class _ReadOnce:
    """
    A Material to read from, whose table of all fields is put together only once.

    ``Material.get_fields`` and ``extract`` join the tables of the regions to that of the
    points in each call, which takes longer than the growth itself in a small melt.
    """

    def __init__(self, material):
        self._material = material
        self._table = None

    def __getattr__(self, name):
        return getattr(self._material, name)

    def get_fields(self):
        if self._table is None:
            self._table = self._material.get_fields()
        return self._table

    def extract(self, labels):
        if isinstance(labels, str):
            column = self.get_fields()[labels]
            if column.dtype in (np.float64, np.int64):
                return column.to_numpy(copy=True)
        return Material.extract(self, labels)


def _check_sharing_distance(distance):
    # Written so that NaN is refused too
    if not (isinstance(distance, Real) and 0 <= distance < np.inf):
        raise ValueError(
            "sharing_distance must be a length in m of 0 or more, or 0 for none, not "
            f"{distance!r}."
        )


def _warn_every_run(message):
    """
    Warn, also if the same warning was given before.

    Python shows a warning from one place once by default, so that a second run
    with the same fault would say nothing.
    """
    warnings.warn_explicit(message, UserWarning, __file__, 0, registry={})


def _for_trial_steps(tip_speed):
    """
    The growth law for the search of the time step, which may overshoot its end.

    A law that says what it does above its end with a field ``above`` holds its
    last speed there, in place of a warning or an error. Other laws are as given.
    """
    if dataclasses.is_dataclass(tip_speed) and not isinstance(tip_speed, type):
        if "above" in {field.name for field in dataclasses.fields(tip_speed)}:
            return dataclasses.replace(tip_speed, above="hold")
    return tip_speed


def _get_top(tip_speed):
    """Undercooling and speed at which a growth law ends, or None if it has no end."""
    try:
        undercooling, speed = tip_speed.top
        return float(undercooling), float(speed)
    except (AttributeError, TypeError, ValueError):
        return None


def _get_undercooling(tip_speed, speed):
    """
    The undercooling at which a tip grows at a speed.

    From the growth law itself if it has ``undercooling``, else by bisection, which
    stays below the end of a law that has ``top``. Infinite if the law has no such
    undercooling.
    """
    top = _get_top(tip_speed)
    if top is not None and speed > top[1]:
        return np.inf
    if callable(getattr(tip_speed, "undercooling", None)):
        found = float(np.asarray(tip_speed.undercooling(speed)))
        return found if np.isfinite(found) else np.inf
    limit = 1.0e6 if top is None else top[0]
    low, high = 0.0, min(1.0, limit)
    while tip_speed(np.array([high]))[0] < speed:
        if high >= limit:
            return np.inf
        low, high = high, min(2 * high, limit)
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
    seed_undercoolings=None,
    absent=None,
    origin=(0, 0, 0),
    sharing_distance=0.0,
    use_gpu=False,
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
        Growth speed in m/s for an array of undercoolings in K. It must not decrease
        with undercooling, since the longest time step is found from the speed at the
        largest one. A ``ValueError`` says so if it is seen to.
    step_fraction : float
        The largest part of a grid spacing an envelope may grow in one time step.
    seeds : sequence of int
        Melted points that start a crystal of their own, with the rotation given for
        them, if they are still liquid by then.
    seed_undercoolings : sequence of float, optional
        Undercooling in K at which each seed starts. The default is 0: at the
        liquidus.
    absent : ndarray of bool, optional
        Whether each point has no metal, such as powder. No crystal grows from an
        absent point that did not melt. The default is that none is absent.
    origin : array_like of int, default (0, 0, 0)
        The place of the first point along each axis, counted in points, if the
        points are a block cut out of a larger grid. Envelopes that reach a point
        equally deep are told apart by a number made from the places of the two
        points, so with the origin a block gives the choices of the whole grid.
    sharing_distance : float, default 0
        Distance in m by which the tips of an envelope may trail those of another and
        still count as level with them.
    use_gpu : bool, default False
        Run the time steps on a GPU, which needs CuPy. What is returned is the same.

    Returns
    -------
    crystal : ndarray of int
        For each point, the point whose crystal it has now: itself where the
        material did not melt, and -1 where it is still liquid.
    capture_time, capture_undercooling : ndarray
        Time and undercooling at which each melted point became solid.
    """
    _check_sharing_distance(sharing_distance)
    dimensions = np.asarray(dimensions).astype(int)
    spacing = np.asarray(spacing, dtype=float)
    num_points = int(np.prod(dimensions))
    melted = np.asarray(melted, dtype=bool)
    rotations = np.ascontiguousarray(rotations, dtype=float)
    seeds = np.asarray(seeds, dtype=int)
    liquidus_time = np.where(melted, liquidus_time, np.nan)
    cooling_rate = np.where(melted, cooling_rate, np.nan)
    if np.any(melted) and not np.all(cooling_rate[melted] > 0):
        raise ValueError("The cooling rate of every melted point must be above zero.")
    smallest = np.min(spacing)
    # No envelope needs to reach further than the furthest neighbor
    reach = np.linalg.norm(spacing)

    state = np.where(melted, _LIQUID, _SOLID).astype(np.int8)
    if absent is not None:
        state[np.asarray(absent, dtype=bool) & ~melted] = _ABSENT
    crystal = np.where(melted, -1, np.arange(num_points))
    centers = np.zeros((num_points, 3))
    sizes = np.zeros(num_points)
    capture_time = np.full(num_points, np.nan)
    capture_undercooling = np.full(num_points, np.nan)
    grid = _Grid(dimensions, spacing)
    whole = np.asarray(origin)
    is_whole = whole.shape == (3,) and np.all(np.isfinite(whole))
    if not is_whole or not np.all(whole == np.rint(whole)):
        raise ValueError(
            f"The origin must be three whole numbers of points, not {origin}."
        )
    origin = whole.astype(np.int64)

    def undercooling(points, time):
        return np.maximum(cooling_rate[points] * (time - liquidus_time[points]), 0.0)

    slopes = _get_liquidus_slope(grid, liquidus_time)
    # Where all points cool at once, rounding leaves slopes that are not quite
    # zero, and their directions are noise: such liquid has no gradient
    slowness = np.linalg.norm(slopes, axis=1)
    with np.errstate(invalid="ignore"):
        flat = cooling_rate * slowness * smallest < _NO_GRADIENT
    slopes[flat] = 0.0
    slowness[flat] = 0.0
    # Times that differ by less than this count as one time: that in which the
    # liquidus passes a millionth of the spacing. Else of two points that cool
    # together, as on both sides of a track, the last digit says which one a time
    # step finds below the liquidus and which one waits for the next step
    moving = slowness[melted & (slowness > 0)]
    if len(moving):
        soon = _TIE * smallest * np.median(moving)
    elif np.any(melted):
        # Without a gradient, the time in which the liquid cools by as little as
        # counts as no difference from one point to the next
        soon = _NO_GRADIENT / np.median(cooling_rate[melted])
    else:
        soon = 0.0
    trial_speed = _for_trial_steps(tip_speed)
    law_so_far = _LawSoFar()
    # The deepest that a point is in the envelopes that reach it in a time step
    best = np.full(num_points, -np.inf)

    # Melted points that start to grow when they reach the liquidus: those next to
    # material that did not melt, which take its crystal, and the seeds
    edge, edge_parents = _find_edge_of_melt(grid, state)
    if seed_undercoolings is None:
        seed_undercoolings = np.zeros(len(seeds))
    seed_undercoolings = np.asarray(seed_undercoolings, dtype=float)
    if np.any(seed_undercoolings < 0) or len(seed_undercoolings) != len(seeds):
        raise ValueError("Each seed needs an undercooling of 0 or more to start at.")
    # A seed at the edge of the melt that starts at the liquidus is a seed, not a
    # part of its neighbor. One that starts later has grown from its neighbor by then
    keep = ~np.isin(edge, seeds[seed_undercoolings == 0])
    starters = np.concatenate([edge[keep], seeds])
    parents = np.concatenate([edge_parents[keep], seeds])
    start_undercoolings = np.concatenate([np.zeros(np.sum(keep)), seed_undercoolings])
    start_times = liquidus_time[starters] + start_undercoolings / cooling_rate[starters]
    order = np.argsort(start_times, kind="stable")
    starters, parents, start_times = starters[order], parents[order], start_times[order]
    start_undercoolings = start_undercoolings[order]
    # Points with crystals of the same number have the same crystal orientation
    kinds = np.zeros(num_points, dtype=np.int64)
    kinds[parents] = np.unique(
        rotations[parents].reshape(-1, 9), axis=0, return_inverse=True
    )[1].reshape(-1)
    num_started = 0
    # Those that are still liquid, with their cooling rates and liquidus times
    waiting = starters.copy()
    waiting_rates, waiting_times = cooling_rate[starters], liquidus_time[starters]

    if use_gpu:
        from materialite.models import solidification_gpu

        return solidification_gpu.grow_front(
            dimensions=dimensions,
            spacing=spacing,
            origin=origin,
            state=state,
            crystal=crystal,
            liquidus_time=liquidus_time,
            cooling_rate=cooling_rate,
            slopes=slopes,
            slowness=slowness,
            rotations=rotations,
            kinds=kinds,
            starters=starters,
            parents=parents,
            start_times=start_times,
            start_undercoolings=start_undercoolings,
            tip_speed=tip_speed,
            trial_speed=trial_speed,
            step_fraction=step_fraction,
            soon=soon,
            sharing_distance=float(sharing_distance),
        )

    # What the loops over the front need to know of the points
    points = _Points(
        ids=grid.ids,
        dimensions=grid.dimensions,
        jumps=grid.get_jumps(_OFFSETS),
        spacing=spacing,
        liquidus_time=liquidus_time,
        cooling_rate=cooling_rate,
        slopes=slopes,
        slowness=slowness,
        rotations=rotations,
        kinds=kinds,
        state=state,
        neighbors=np.zeros(num_points, dtype=np.uint32),
        covered=np.zeros(num_points, dtype=np.uint32),
        crystal=crystal,
        centers=centers,
        sizes=sizes,
        tip_time=np.zeros(num_points),
        # Not for the GPU, which looks at every envelope in each step
        kept=np.zeros((num_points, _NUM_KEPT)),
        sharing_distance=float(sharing_distance),
    )
    reached = _Reached.make(0)

    front = np.empty(0, dtype=np.int64)
    time = np.nanmin(liquidus_time) if np.any(melted) else 0.0
    step = stride = np.inf
    # When the next liquid neighbor of the front cools to the liquidus
    next_liquidus = np.inf
    while True:
        # Start the points that have reached the liquidus, or the undercooling at
        # which they start, if nothing has grown into them
        end = np.searchsorted(start_times, time + soon, side="right")
        new = starters[num_started:end]
        new_parents = parents[num_started:end]
        still = state[new] == _LIQUID
        new_times = start_times[num_started:end][still]
        new_undercoolings = start_undercoolings[num_started:end][still]
        num_started = end
        new, new_parents = new[still], new_parents[still]
        # A seed that is given twice starts once, at its earliest entry
        seeds_here = np.flatnonzero(new_parents == new)
        if len(seeds_here) > 1:
            first = np.unique(new[seeds_here], return_index=True)[1]
            if len(first) < len(seeds_here):
                once = np.ones(len(new), dtype=bool)
                once[seeds_here] = False
                once[seeds_here[first]] = True
                new, new_parents = new[once], new_parents[once]
                new_times, new_undercoolings = new_times[once], new_undercoolings[once]
        crystal[new] = new_parents
        _join_front(new, points)
        centers[new] = grid.get_positions(new)
        sizes[new] = 0.0
        capture_time[new] = new_times
        capture_undercooling[new] = new_undercoolings
        front = np.concatenate([front, new])

        if len(front) == 0:
            if num_started == len(starters):
                break
            time = start_times[num_started]
            continue

        # An envelope that covers all neighbors of its point has no need to grow. It
        # waits for neighbors that are still above the liquidus, such as those that a
        # later track melted, and its undercooling would otherwise grow without end.
        #
        # An envelope grows at the speed of its corner that is furthest ahead, which
        # is in hotter liquid than the centre of its point. With the undercooling of
        # the point, the front runs ahead by a part of the grid spacing, which is more
        # than the distance by which a tilted grain trails an aligned one. Where that
        # corner is does not change until the envelopes grow, so it is found once
        growing, growing_rates, corner_times = _share_out(
            _find_growing, front, reach, points
        )
        num_waiting = _keep_liquid(waiting, waiting_rates, waiting_times, state)
        waiting = waiting[:num_waiting]
        waiting_rates = waiting_rates[:num_waiting]
        waiting_times = waiting_times[:num_waiting]

        def tip_undercooling(time):
            return np.maximum(growing_rates * (time - corner_times), 0.0)

        def fastest(time):
            # The speed does not decrease with undercooling, so the largest is enough.
            # A trial step can overshoot, so this may ask past the end of a law
            largest = max(
                _get_largest_undercooling(growing_rates, corner_times, time),
                _get_largest_undercooling(waiting_rates, waiting_times, time),
            )
            speed = np.max(trial_speed(np.array([largest])))
            law_so_far.add(largest, speed)
            return speed

        if len(growing) + len(waiting) == 0:
            # Nothing happens until the next neighbor cools to the liquidus
            time = max(next_liquidus, np.nextafter(time, np.inf))
            step = stride = np.inf
        else:
            # The longest step in which no envelope grows too far
            step = (
                2 * stride
                if np.isfinite(stride)
                else _first_step(fastest, time, smallest * step_fraction)
            )
            step = _shorten_step(
                fastest, time, step, smallest * step_fraction, law_so_far
            )
            # The next step is found from this one, and not from one cut short
            # below: a short step is the difference of two times that are nearly
            # equal, so its last digits are noise, which the steps after it would
            # inherit and double each time they double
            stride = step
            if num_started < len(starters):
                # Not far past the next point that starts to grow
                next_start = start_times[num_started]
                step = min(step, max(next_start - time, 0.0) + 0.5 * step)
            if len(growing) == 0 and next_liquidus > time:
                step = min(step, next_liquidus - time)

            speed_before = tip_speed(tip_undercooling(time))
            undercoolings = tip_undercooling(time + step)
            speed_after = tip_speed(undercoolings)
            speed = 0.5 * (speed_before + speed_after)
            law_so_far.add_front(undercoolings, speed_after)
            # A point may be in the front twice, and grows once all the same
            sizes[growing] += speed * step
            time = time + step

        # Liquid neighbors below the liquidus that an envelope has reached
        if len(reached.captors) < _MOST_REACHED * len(front):
            reached = _Reached.make(int(1.2 * _MOST_REACHED * len(front)))
        num_reached, num_left, next_liquidus = _share_out(
            _find_reached, front, time, soon, points, reached
        )
        front = front[:num_left]
        if num_reached == 0:
            continue
        with np.errstate(over="ignore"):
            captured, undercoolings = _capture(
                num_reached, time, reach, _TIE * smallest, origin, best, points, reached
            )
        capture_time[captured] = time
        capture_undercooling[captured] = undercoolings
        front = np.concatenate([front, captured])

    return crystal, capture_time, capture_undercooling


class _LawSoFar:
    """
    What a growth law gave so far, to refuse one that decreases with undercooling.

    The undercoolings and their speeds are kept in order, so that a new pair only has to
    fit between its neighbors.
    """

    def __init__(self):
        self._undercoolings, self._speeds = [0.0], [0.0]
        self._has_warned = False

    def add(self, undercooling, speed):
        undercooling, speed = float(undercooling), float(speed)
        if np.isnan(speed):
            raise ValueError(f"The tip speed is not a number at {undercooling:.4g} K.")
        place = bisect.bisect_left(self._undercoolings, undercooling)
        if place < len(self._speeds) and self._undercoolings[place] == undercooling:
            return
        for other in range(place - 1, min(place + 1, len(self._speeds))):
            its = self._undercoolings[other], self._speeds[other]
            low, high = sorted([its, (undercooling, speed)])
            if low[0] < high[0] and high[1] < (1 - _LAW_ROUNDING) * low[1]:
                raise ValueError(
                    "The tip speed must not decrease with undercooling, but it is "
                    f"{low[1]:.4g} m/s at {low[0]:.4g} K and {high[1]:.4g} m/s at "
                    f"{high[0]:.4g} K. If the law has a peak, let it hold its highest "
                    "speed above that."
                )
            is_much_faster = low[1] > 0 and high[1] > max(10 * low[1], _FAST)
            if is_much_faster and high[0] < 1.001 * low[0]:
                self._warn_of_jump(low, high)
        self._undercoolings.insert(place, undercooling)
        self._speeds.insert(place, speed)

    def _warn_of_jump(self, low, high):
        # Where a law jumps, the front stays at the jump. Each time step then ends at one
        # side of it, and is as short as the speed above it asks for
        if self._has_warned or np.isinf(high[1]):
            return
        self._has_warned = True
        _warn_every_run(
            f"The tip speed jumps from {low[1]:.3g} m/s at {low[0]:.6g} K to "
            f"{high[1]:.3g} m/s at {high[0]:.6g} K. If the front gets there, the time "
            "steps become very short and the run takes long. Let the speed rise over "
            "some K instead."
        )

    def refuse(self, speed):
        """Refuse a speed for which no time step is short enough."""
        pairs = zip(self._undercoolings, self._speeds)
        undercooling = min(each for each, its_speed in pairs if its_speed >= speed)
        value = "infinite" if np.isinf(speed) else f"{speed:.4g} m/s"
        raise ValueError(
            f"The tip speed is {value} at {undercooling:.4g} K, which the front reaches, "
            "and no time step is short enough for that. If that speed is right, the "
            "liquidus times may be too late for steps so short: count them from the start "
            "of this melt."
        )

    def add_front(self, undercoolings, speeds):
        """The fastest envelope of the front, and the one with the most undercooling."""
        speeds = np.broadcast_to(speeds, np.shape(undercoolings))
        if len(speeds):
            for place in (np.argmax(speeds), np.argmax(undercoolings)):
                self.add(undercoolings[place], speeds[place])
                if np.isinf(speeds[place]):
                    raise ValueError(
                        f"The tip speed is infinite at {undercoolings[place]:.4g} K."
                    )


def _share_out(loop, front, *args):
    """
    Run a loop over the front on as many threads as pay for its number of points.

    Never on more than Numba is set to use.
    """
    most = get_num_threads()
    num = min(most, 1 + len(front) // _POINTS_PER_THREAD)
    # Products of whole numbers wrap around, of which Python warns if Numba is off
    with np.errstate(over="ignore"):
        if num == most:
            return loop(front, *args)
        set_num_threads(num)
        try:
            return loop(front, *args)
        finally:
            set_num_threads(most)


class _Points(NamedTuple):
    """Arrays with a row for each point of the grid, for the loops over the front."""

    ids: np.ndarray
    dimensions: np.ndarray
    jumps: np.ndarray
    spacing: np.ndarray
    liquidus_time: np.ndarray
    cooling_rate: np.ndarray
    slopes: np.ndarray
    slowness: np.ndarray
    rotations: np.ndarray
    kinds: np.ndarray
    state: np.ndarray
    # For each point of the front, a bit for each neighbor that is liquid. For each liquid
    # point, a bit for each neighbor in the front
    neighbors: np.ndarray
    # For each point of the front, a bit for each neighbor that its envelope covers and that
    # was below the liquidus when it did
    covered: np.ndarray
    crystal: np.ndarray
    centers: np.ndarray
    sizes: np.ndarray
    tip_time: np.ndarray
    # For each point of the front, the numbers of _LATER to _QUIET_TIME
    kept: np.ndarray
    # How far the tips of a grain may trail and still count as level, in m
    sharing_distance: float


class _Reached(NamedTuple):
    """
    Room for the liquid points that envelopes have reached, a row for each pair.

    ``corner`` is the corner that entered the point, on the axis 1, 2 or 3 of the
    crystal and negative in the direction against it, or 0 if the side of the envelope
    covers the point.
    """

    captors: np.ndarray
    captured: np.ndarray
    depth: np.ndarray
    cover: np.ndarray
    corner: np.ndarray

    @classmethod
    def make(cls, num):
        return cls(
            np.empty(num, dtype=np.int64),
            np.empty(num, dtype=np.int64),
            np.empty(num),
            np.empty(num),
            np.empty(num, dtype=np.int8),
        )


@_compile()
def _join_front(new, points):
    """Make liquid points part of the front, and keep count of who is next to whom."""
    ids, dimensions, jumps = points.ids, points.dimensions, points.jumps
    state, neighbors, kept = points.state, points.neighbors, points.kept
    for point in new:
        state[point] = _FRONT
        neighbors[point] = points.covered[point] = 0
        kept[point, _QUIET_SIZE] = -2.0
        for n in range(len(_OFFSETS)):
            if not _has_neighbor(point, n, ids, dimensions):
                continue
            neighbor = point + jumps[n]
            if state[neighbor] == _LIQUID:
                neighbors[point] |= np.uint32(1 << n)
                neighbors[neighbor] |= np.uint32(1 << _OPPOSITE[n])
            elif state[neighbor] == _FRONT:
                neighbors[neighbor] &= ~np.uint32(1 << _OPPOSITE[n])


@_compile()
def _take_lowest(left):
    """The place of the lowest bit, and the number without it."""
    bit = left & (~left + np.uint32(1))
    place = _PLACE_OF_BIT[np.uint32(bit * _DE_BRUIJN) >> np.uint32(27)]
    return place, np.uint32(left ^ bit)


@_compile()
def _keep_liquid(waiting, cooling_rates, liquidus_times, state):
    """Move the points that are still liquid to the front of the lists, and count them."""
    num = 0
    for i, point in enumerate(waiting):
        if state[point] == _LIQUID:
            waiting[num] = point
            cooling_rates[num], liquidus_times[num] = (
                cooling_rates[i],
                liquidus_times[i],
            )
            num += 1
    return num


@_compile()
def _get_largest_undercooling(cooling_rates, liquidus_times, time):
    largest = 0.0
    for i in range(len(cooling_rates)):
        largest = max(largest, cooling_rates[i] * (time - liquidus_times[i]))
    return largest


@_compile()
def _turn(x, y, z, rotations, crystal):
    """A vector along the axes of the Material, in those of a crystal."""
    return (
        rotations[crystal, 0, 0] * x
        + rotations[crystal, 1, 0] * y
        + rotations[crystal, 2, 0] * z,
        rotations[crystal, 0, 1] * x
        + rotations[crystal, 1, 1] * y
        + rotations[crystal, 2, 1] * z,
        rotations[crystal, 0, 2] * x
        + rotations[crystal, 1, 2] * y
        + rotations[crystal, 2, 2] * z,
    )


@_compile()
def _look_from(captor, point, points):
    """A point seen from the center of an envelope, in the axes of its crystal."""
    ids, spacing, centers = points.ids, points.spacing, points.centers
    return _turn(
        ids[point, 0] * spacing[0] - centers[captor, 0],
        ids[point, 1] * spacing[1] - centers[captor, 1],
        ids[point, 2] * spacing[2] - centers[captor, 2],
        points.rotations,
        points.crystal[captor],
    )


@_compile()
def _sort_axes(x, y, z):
    """The axes from the largest of three numbers to the smallest."""
    if x >= y:
        return (0, 1, 2) if y >= z else (0, 2, 1) if x >= z else (2, 0, 1)
    return (1, 0, 2) if x >= z else (1, 2, 0) if y >= z else (2, 1, 0)


@_compile(parallel=True)
def _find_growing(front, reach, points):
    """
    The envelopes that have neighbors to reach, with the cooling rate of each and the
    liquidus time at its corner that is furthest ahead.
    """
    growing = np.empty(len(front), np.int64)
    rates, corner_times = np.empty(len(front)), np.empty(len(front))
    num_blocks = -(-len(front) // _BLOCK)
    nums = np.zeros(num_blocks, np.int64)
    for block in prange(num_blocks):
        rows = slice(block * _BLOCK, (block + 1) * _BLOCK)
        nums[block] = _find_growing_in_block(
            front[rows], reach, points, growing[rows], rates[rows], corner_times[rows]
        )
    num = 0
    for block in range(num_blocks):
        for row in range(block * _BLOCK, block * _BLOCK + nums[block]):
            growing[num], rates[num] = growing[row], rates[row]
            corner_times[num] = corner_times[row]
            num += 1
    return growing[:num], rates[:num], corner_times[:num]


@_compile()
def _find_growing_in_block(front, reach, points, growing, rates, corner_times):
    """The same for a part of the front. Returns how many envelopes were written."""
    liquidus_time, sizes, kept = points.liquidus_time, points.sizes, points.kept
    num = 0
    for point in front:
        if kept[point, _QUIET_SIZE] < -1:
            _keep_what_stays(point, reach, points)
        size = sizes[point]
        if not size < kept[point, _FULL_SIZE]:
            continue
        growing[num], rates[num] = point, points.cooling_rate[point]
        corner_times[num] = liquidus_time[point] + (
            kept[point, _LATER] + size * kept[point, _STEEPEST]
        )
        num += 1
    return num


@_compile()
def _keep_what_stays(point, reach, points):
    """What does not change for an envelope until its point leaves the front."""
    ids, spacing, centers = points.ids, points.spacing, points.centers
    slopes, kept = points.slopes, points.kept
    x = centers[point, 0] - ids[point, 0] * spacing[0]
    y = centers[point, 1] - ids[point, 1] * spacing[1]
    z = centers[point, 2] - ids[point, 2] * spacing[2]
    slope = slopes[point, 0], slopes[point, 1], slopes[point, 2]
    along = _turn(*slope, points.rotations, points.crystal[point])
    kept[point, _LATER] = slope[0] * x + slope[1] * y + slope[2] * z
    kept[point, _STEEPEST] = max(abs(along[0]), abs(along[1]), abs(along[2]))
    kept[point, _FULL_SIZE] = np.sqrt(3) * (reach + np.sqrt(x * x + y * y + z * z))
    kept[point, _QUIET_SIZE] = -1.0


@_compile(parallel=True)
def _find_reached(front, time, soon, points, reached):
    """
    The liquid points below the liquidus that the envelopes of the front have reached.

    They are written to ``reached``, and the points of the front that have no liquid
    left around them become solid and leave it. Returns the number of rows written,
    the number of points left in the front, and the time at which the next liquid
    neighbor of the front cools to the liquidus.
    """
    num_blocks = -(-len(front) // _BLOCK)
    num_rows, num_left = np.zeros(num_blocks, np.int64), np.zeros(num_blocks, np.int64)
    next_liquidus = np.full(num_blocks, np.inf)
    # Who is held back hangs on the tips of all blocks
    for block in prange(num_blocks):
        _move_tips(front[block * _BLOCK : (block + 1) * _BLOCK], points)
    # Each block has room for the most rows that it can need
    for block in prange(num_blocks):
        num_rows[block], num_left[block], next_liquidus[block] = _find_reached_in_block(
            front[block * _BLOCK : (block + 1) * _BLOCK],
            time,
            soon,
            points,
            reached,
            block * _BLOCK * _MOST_REACHED,
        )
    num = num_front = 0
    for block in range(num_blocks):
        first = block * _BLOCK
        for row in range(first, first + num_left[block]):
            front[num_front] = front[row]
            num_front += 1
        for row in range(
            first * _MOST_REACHED, first * _MOST_REACHED + num_rows[block]
        ):
            _move(row, num, reached)
            num += 1
    return num, num_front, np.min(next_liquidus)


@_compile()
def _move_tips(front, points):
    """The liquidus time at the corner of each envelope that is furthest ahead."""
    liquidus_time, sizes, kept = points.liquidus_time, points.sizes, points.kept
    for point in front:
        points.tip_time[point] = liquidus_time[point] + (
            kept[point, _LATER] + sizes[point] * kept[point, _STEEPEST]
        )


@_compile()
def _find_reached_in_block(front, time, soon, points, reached, first_row):
    """The same for a part of the front, with the rows written from one place on."""
    ids, spacing, centers = points.ids, points.spacing, points.centers
    liquidus_time, slopes = points.liquidus_time, points.slopes
    rotations, crystal, sizes = points.rotations, points.crystal, points.sizes
    slowness, state, tip_time = points.slowness, points.state, points.tip_time
    neighbors, covered = points.neighbors, points.covered
    captors, captured, corner = reached.captors, reached.captured, reached.corner
    depth, cover = reached.depth, reached.cover
    dimensions, jumps, kept = points.dimensions, points.jumps, points.kept
    strides = dimensions[1] * dimensions[2], dimensions[2], 1
    next_liquidus = np.inf
    # Room for rounding, in m
    nearly = 1.0e-9 * np.max(spacing) * np.max(dimensions)
    num, num_left = first_row, 0
    for point in front:
        if neighbors[point] == 0:
            # A point with no liquid left around it has done its growing
            state[point] = _SOLID
            continue
        front[num_left] = point
        num_left += 1
        size, slow, tip = sizes[point], slowness[point], tip_time[point]
        if size <= kept[point, _QUIET_SIZE] and time + soon < kept[point, _QUIET_TIME]:
            next_liquidus = min(next_liquidus, kept[point, _QUIET_TIME])
            num = _write_covered(point, size, slow, tip, soon, num, points, reached)
            continue
        quiet_size, quiet_time, later = np.inf, np.inf, kept[point, _LATER]
        slope = slopes[point, 0], slopes[point, 1], slopes[point, 2]
        along = _turn(slope[0], slope[1], slope[2], rotations, crystal[point])

        # The front of a grain is as far ahead as its tips. A liquid point that the
        # tip of an envelope has entered joins the grain when the tip has passed the
        # isotherm of the point, though the envelope may not cover its centre yet.
        # Else a grain whose tips pass between the points would trail by a part of
        # the spacing, and be overgrown by a grain that trails it in truth. Of two
        # tips in one point, the one that is further ahead wins
        axes = _sort_axes(abs(along[0]), abs(along[1]), abs(along[2]))
        for axis in axes:
            # A crystal with two or three corners level, as at 45 degrees to the
            # direction of cooling, leads with each of them
            level = liquidus_time[point] + (later + size * abs(along[axis]))
            margin = max(1.0e-9 * slow * size, soon)
            if slow == 0 or level < tip - margin:
                # One that falls behind stays there, but rounding may still say otherwise
                if slow != 0 and level >= tip - 2 * margin - 1.0e-14 * abs(tip):
                    quiet_size = -1.0
                break
            # An envelope of no size has no corners yet
            sign = np.sign(along[axis]) if size > 0 else 0.0
            neighbor, moved, exists = point, False, True
            for i in range(3):
                to_tip = rotations[crystal[point], i, axis] * sign
                tip_place = rotations[crystal[point], i, axis] * (sign * size)
                place = centers[point, i] + tip_place
                # Toward the tip, if it is further than the next point
                step = int(np.rint(place / spacing[i])) - ids[point, i]
                step = min(max(step, -1), 1)
                # The size at which the tip gets halfway to the next point
                ahead = step if to_tip > 0 else -step
                if to_tip != 0 and ahead < 1:
                    half = np.sign(to_tip) * (ahead + 0.5)
                    side = (ids[point, i] + half) * spacing[i]
                    there = (side - centers[point, i]) / to_tip
                    quiet_size = min(quiet_size, there - nearly / abs(to_tip))
                moved |= step != 0
                exists &= 0 <= ids[point, i] + step < dimensions[i]
                neighbor += step * strides[i]
            if not (moved and exists) or state[neighbor] != _LIQUID:
                continue
            passed = level - liquidus_time[neighbor]
            if liquidus_time[neighbor] > time + soon:
                # It is one of the liquid neighbors, so the quiet ends with its liquidus
                continue
            if passed < -soon:
                if along[axis] == 0:
                    # On an axis across the slope, the corner never moves ahead
                    continue
                # The size at which it has
                times = liquidus_time[neighbor], liquidus_time[point]
                there = (times[0] - soon - times[1] - later) / abs(along[axis])
                unsure = 1.0e-14 * (abs(times[0]) + abs(times[1])) / abs(along[axis])
                quiet_size = min(quiet_size, there - nearly - unsure)
                continue
            # A point that a tip has entered is taken in any case. A corner without a sign,
            # on an axis across the slope, counts as the side of the envelope
            if sign == 0 and _is_held_back(point, neighbor, soon, points):
                quiet_size = -1.0
                continue
            a, b, c = _look_from(point, neighbor, points)
            captors[num], captured[num] = point, neighbor
            depth[num] = passed / slow
            cover[num] = size - (abs(a) + abs(b) + abs(c))
            corner[num] = int(sign) * (axis + 1)
            num += 1

        left = np.uint32(neighbors[point] & ~covered[point])
        while left != 0:
            n, left = _take_lowest(left)
            neighbor = point + jumps[n]
            if liquidus_time[neighbor] > time + soon:
                quiet_time = min(quiet_time, liquidus_time[neighbor])
                continue
            a, b, c = _look_from(point, neighbor, points)
            distance = abs(a) + abs(b) + abs(c)
            if size - distance > 0:
                covered[point] |= np.uint32(1 << n)
            else:
                quiet_size = min(quiet_size, distance)
        num = _write_covered(point, size, slow, tip, soon, num, points, reached)
        next_liquidus = min(next_liquidus, quiet_time)
        # An envelope of no size has no corners yet
        kept[point, _QUIET_SIZE] = max(quiet_size, -1.0) if size > 0 else -1.0
        kept[point, _QUIET_TIME] = quiet_time
    return num - first_row, num_left, next_liquidus


@_compile()
def _write_covered(point, size, slow, tip, soon, num, points, reached):
    """
    Write a row for each liquid point that an envelope covers and is not held back from.

    Returns the number of rows with these.
    """
    left = np.uint32(points.covered[point] & points.neighbors[point])
    while left != 0:
        n, left = _take_lowest(left)
        neighbor = point + points.jumps[n]
        if slow != 0 and _is_held_back(point, neighbor, soon, points):
            continue
        a, b, c = _look_from(point, neighbor, points)
        inside = size - (abs(a) + abs(b) + abs(c))
        reached.captors[num], reached.captured[num] = point, neighbor
        # In a thermal gradient, the envelope whose tip is furthest ahead wins
        ahead = tip - points.liquidus_time[neighbor]
        reached.depth[num] = ahead / slow if slow > 0 else inside
        reached.cover[num] = inside
        reached.corner[num] = 0
        num += 1
    return num


@_compile()
def _is_held_back(captor, captured, soon, points):
    """
    Whether a grain that trails would take a point from one that leads.

    Where two grains grow apart, liquid opens between them. A grain does not take a
    point of it by the side of an envelope while a grain whose tips are further ahead
    lies next to that point: the grain that leads fills the opening. One that trails
    by no more than the sharing distance is not held back.
    """
    # The time in which the liquidus moves on by the sharing distance
    shared = points.sharing_distance * points.slowness[captor]
    kinds, crystal, tip_time = points.kinds, points.crystal, points.tip_time
    # Every orientation whose tips are as far ahead as the furthest, but for the time
    # that counts as none, leads: else rounding picks one of two grains that lead
    # together, as on both sides of a track
    own = leading = tip_time[captor]
    left = points.neighbors[captured]
    while left != 0:
        n, left = _take_lowest(left)
        neighbor = captured + points.jumps[n]
        # A tip that is not ahead of those of the grain itself changes nothing
        if tip_time[neighbor] > own:
            leading = max(leading, tip_time[neighbor])
            if kinds[crystal[neighbor]] == kinds[crystal[captor]]:
                own = tip_time[neighbor]
    return own < leading - max(soon, shared)


@_compile()
def _move(row, to, reached):
    reached.captors[to] = reached.captors[row]
    reached.captured[to] = reached.captured[row]
    reached.depth[to], reached.cover[to] = reached.depth[row], reached.cover[row]
    reached.corner[to] = reached.corner[row]


@_compile()
def _has_neighbor(point, n, ids, dimensions):
    """Whether the neighbor at one of the offsets is inside the grid."""
    return (
        0 <= ids[point, 0] + _OFFSETS[n, 0] < dimensions[0]
        and 0 <= ids[point, 1] + _OFFSETS[n, 1] < dimensions[1]
        and 0 <= ids[point, 2] + _OFFSETS[n, 2] < dimensions[2]
    )


@_compile()
def _capture(num, time, reach, nearly, origin, best, points, reached):
    """
    Let the points of the first rows join the envelope that each belongs to.

    Returns the points, each once and in order, with the undercooling of each.
    """
    ids, centers = points.ids, points.centers
    captured = reached.captured[:num]
    places = np.empty((6, num), np.int64)
    for row in range(num):
        for i in range(3):
            places[i, row] = ids[reached.captors[row], i] + origin[i]
            places[3 + i, row] = ids[captured[row], i] + origin[i]
    mixed = _mix(places[0], places[1], places[2], places[3], places[4], places[5])
    depth, cover = reached.depth[:num], reached.cover[:num]
    chosen = _choose(
        captured, depth, cover, mixed, nearly, best, points.sharing_distance
    )
    captors, captured = reached.captors[chosen], captured[chosen]
    # The points in crystal axes, seen from the centers of the envelopes, and the tips
    # that entered them, which they take over
    local, corners = np.empty((len(chosen), 3)), np.zeros((len(chosen), 3))
    for row in range(len(chosen)):
        captor, point = captors[row], captured[row]
        local[row] = _look_from(captor, point, points)
        corner = reached.corner[chosen[row]]
        if corner != 0:
            corners[row, abs(corner) - 1] = np.sign(corner) * points.sizes[captor]
    new_sizes, new_centers = _get_new_envelopes(
        local, points.sizes[captors], reach, corners
    )
    undercoolings = np.empty(len(chosen))
    for row in range(len(chosen)):
        captor, point = captors[row], captured[row]
        crystal = points.crystal[captor]
        for i in range(3):
            centers[point, i] = centers[captor, i] + (
                points.rotations[crystal, i, 0] * new_centers[row, 0]
                + points.rotations[crystal, i, 1] * new_centers[row, 1]
                + points.rotations[crystal, i, 2] * new_centers[row, 2]
            )
        points.sizes[point] = new_sizes[row]
        points.crystal[point] = crystal
        past = time - points.liquidus_time[point]
        undercoolings[row] = max(points.cooling_rate[point] * past, 0.0)
    _join_front(captured, points)
    return captured, undercoolings


def _get_origin(material):
    """
    The place of the first point of the Material, counted in points.

    Half a spacing goes up for every block, where rounding to the even number would
    send two blocks of one grid, one point apart, to one place. And it does so within
    the tolerance for a tie: a block cut out of a Material that starts at half a
    spacing has its origin there but for rounding, which must not say whether it
    goes up.
    """
    places = np.asarray(material.origin) / np.asarray(material.spacing)
    return np.floor(places + 0.5 + _TIE).astype(int)


@_compile()
def _choose(captured, depth, cover, mixed, nearly, best, sharing_distance=0.0):
    """
    Of the envelopes that reach each point, the place of the one that it joins.

    A point joins the envelope that reached it first: the one whose tip is furthest
    ahead, or the one it is deepest in. Those within ``nearly`` of the deepest count
    as equally deep, and of those the ones that cover the point by as much as the
    best of them count as equal, so that the choice does not hang on the last digit,
    which differs between machines. Depths are measured from the deepest and not
    rounded to steps, since a step has edges at which the last digit decides again.
    Between equals the smallest of ``mixed`` decides. ``best`` is an array of -inf
    with a place for every point, and is left as it was. With a ``sharing_distance``
    above ``nearly``, envelopes within that of the deepest count as equally deep. How
    much they cover the point is still compared to within ``nearly``.
    """
    places = np.arange(len(captured))
    for measure, margin in ((depth, max(nearly, sharing_distance)), (cover, nearly)):
        for place in places:
            point = captured[place]
            best[point] = max(best[point], measure[place])
        level = np.empty(len(places), dtype=np.bool_)
        for i, place in enumerate(places):
            level[i] = measure[place] >= best[captured[place]] - margin
        best[captured[places]] = -np.inf
        places = places[level]
    # Point by point, and for each the smallest number, or the first of two alike
    places = places[np.argsort(captured[places], kind="mergesort")]
    num = 0
    for place in places:
        if num > 0 and captured[places[num - 1]] == captured[place]:
            if mixed[place] < mixed[places[num - 1]]:
                places[num - 1] = place
        else:
            places[num] = place
            num += 1
    return places[:num]


@_compile()
def _mix(*numbers):
    """
    A number for each row of whole numbers that is as good as random, but always
    the same for the same row: to choose between envelopes that reach a point at
    once. The rows are the places on the grid of the two points, along each axis,
    so that a point has the same number in a block cut out of the Material.
    """
    mixed = np.zeros(len(numbers[0]), dtype=np.uint64)
    for number in numbers:
        for row in range(len(mixed)):
            z = mixed[row] + np.uint64(number[row])
            z = z * np.uint64(0x9E3779B97F4A7C15)
            # The finishing steps of SplitMix64: every bit of the number reaches
            # every bit of the result
            z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            mixed[row] = z ^ (z >> np.uint64(31))
    # Few enough bits to be exact as a floating point number
    return (mixed >> np.uint64(11)).astype(np.int64)


@_compile()
def _get_new_envelopes(local, sizes, reach, corners=None):
    """
    The envelope of a point that was just captured.

    ``local`` is the centre of the captured point seen from the centre of the envelope
    that captured it, in crystal axes, and ``sizes`` the half diagonal of that
    envelope. The new envelope shares the corner of the old one that is nearest to the
    captured point, so the grain keeps its outline there, and is no larger than needed
    to reach the neighbors of the point. Where ``corners`` has the position of a
    corner of the old envelope, in place of zeros, that corner is shared. Returns the
    half diagonal of the new envelope and its centre, seen from the old centre in
    crystal axes.
    """
    new_sizes, new_centers = np.empty(len(local)), np.zeros_like(local)
    on_face = np.empty(3)
    for row in range(len(local)):
        size = sizes[row]
        # Fold into the octant with the face x + y + z = size, and drop onto that face
        x, y, z = abs(local[row, 0]), abs(local[row, 1]), abs(local[row, 2])
        for i, along in enumerate((x, y, z)):
            on_face[i] = along + (size - (x + y + z)) / 3
        # The first of the corners that are as near as the nearest, so that rounding
        # does not pick between corners that the point is level with
        nearly = np.max(on_face) - _TIE * reach
        nearest = 0
        while on_face[nearest] < nearly:
            nearest += 1
        sign = -1.0 if local[row, nearest] < 0 else 1.0
        if corners is not None:
            for i in range(3):
                if corners[row, i] != 0:
                    nearest, sign = i, np.sign(corners[row, i])
        edge = np.sqrt(2) * size
        new_edge = 0.0
        for shift in (1, 2):
            other = (nearest + shift) % 3
            # Where the point on the face falls along the edge from the nearest corner
            part = (on_face[other] - on_face[nearest] + size) / (2 * size)
            # A point that the tip has entered may lie outside the envelope, beyond
            # the edge
            part = min(max(part, 0.0), 1.0)
            to_nearest, to_other = part * edge, (1 - part) * edge
            half = 0.5 * (min(to_nearest, reach) + min(to_other, reach))
            new_edge = max(new_edge, 2 * half)
        new_sizes[row] = new_edge / np.sqrt(2)
        new_centers[row, nearest] = sign * (size - new_sizes[row])
    return new_sizes, new_centers


def _get_liquidus_slope(grid, liquidus_time):
    """Gradient of the liquidus time in s/m, from the neighbors that have one."""
    shape = tuple(grid.dimensions)
    values = np.ascontiguousarray(liquidus_time, dtype=float).reshape(shape)
    slope = np.zeros((*shape, 3))
    _fill_in_slopes(values, np.asarray(grid.spacing, dtype=float), slope)
    return slope.reshape(-1, 3)


@_compile(parallel=True)
def _fill_in_slopes(values, spacing, slope):
    nx, ny, nz = values.shape
    for i in prange(nx):
        for j in range(ny):
            for k in range(nz):
                if not np.isfinite(values[i, j, k]):
                    continue
                slope[i, j, k, 0] = _get_difference(values[:, j, k], i) / spacing[0]
                slope[i, j, k, 1] = _get_difference(values[i, :, k], j) / spacing[1]
                slope[i, j, k, 2] = _get_difference(values[i, j], k) / spacing[2]


@_compile()
def _get_difference(line, i):
    """From one point of a line to the next, at a point with a value."""
    here, last = line[i], len(line) - 1
    ahead = line[i + 1] - here if i < last else np.nan
    behind = here - line[i - 1] if i > 0 else np.nan
    # At the edge of the melt there is a difference to one side only. The next
    # difference to that side stands in for the other
    if np.isfinite(ahead):
        first, second = ahead, behind
        if not np.isfinite(behind) and i + 1 < last:
            second = line[i + 2] - line[i + 1]
    elif np.isfinite(behind):
        first, second = behind, np.nan
        if i > 1:
            second = line[i - 1] - line[i - 2]
    else:
        return 0.0
    if not np.isfinite(second):
        return first
    # The smaller of the two, or none if they differ in sign: where the melt of a later
    # track starts, the liquidus time jumps, which is not a slope
    if not first * second > 0:
        return 0.0
    return first if abs(first) < abs(second) else second


def _first_step(fastest, time, distance):
    # Long enough for the fastest envelope to grow the distance, to within a factor 2
    step = 1.0e-12
    while fastest(time + step) * step < distance:
        step = 2 * step
        if step > 1.0e6:
            raise ValueError(
                "The tip speed is zero, or too low to grow, at every undercooling that "
                "was tried. It must be above zero at some undercooling, and must not "
                "decrease above it."
            )
    return step


def _shorten_step(fastest, time, step, distance, law_so_far):
    # Halved until no envelope grows further than the distance. A trial step may ask for
    # an infinite speed that the front never reaches, but if no step is short enough, the
    # front is there, and the time would stand still
    speed = fastest(time + step)
    while speed * step > distance:
        step = step / 2
        if time + step == time:
            law_so_far.refuse(speed)
        speed = fastest(time + step)
    return step


def _find_edge_of_melt(grid, state):
    """Liquid points with a solid neighbor, and the nearest such neighbor of each."""
    liquid = np.nonzero(state == _LIQUID)[0]
    parents = _find_solid_neighbors(liquid, state.reshape(tuple(grid.dimensions)))
    at_edge = parents >= 0
    return liquid[at_edge], parents[at_edge]


@_compile()
def _find_solid_neighbors(points, state):
    """For each point the first solid neighbor in the order of the offsets, or -1."""
    nx, ny, nz = state.shape
    found = np.full(len(points), -1)
    for row, point in enumerate(points):
        i, j, k = point // (ny * nz), point // nz % ny, point % nz
        for n in range(len(_OFFSETS)):
            a, b, c = i + _OFFSETS[n, 0], j + _OFFSETS[n, 1], k + _OFFSETS[n, 2]
            if 0 <= a < nx and 0 <= b < ny and 0 <= c < nz and state[a, b, c] == _SOLID:
                found[row] = (a * ny + b) * nz + c
                break
    return found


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
        self._strides = np.array([dimensions[1] * dimensions[2], dimensions[2], 1])

    @cached_property
    def ids(self):
        """The place of each point along x, y and z, counted in points."""
        ids = np.indices(tuple(self.dimensions), dtype=np.int32)
        return np.ascontiguousarray(ids.reshape(3, -1).T)

    def get_positions(self, points):
        return self.ids[points] * self.spacing

    def get_jumps(self, offset):
        """How far the number of the neighbor at an offset is from that of a point."""
        return offset @ self._strides

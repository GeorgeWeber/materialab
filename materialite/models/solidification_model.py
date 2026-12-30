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

import dataclasses
import warnings

import numpy as np
from materialite.luck import reroll
from materialite.models.memory import forget
from materialite.models.model import Model
from materialite.tensor import Orientation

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


class SolidificationModel(Model):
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
        self.tip_speed = tip_speed
        self.step_fraction = step_fraction
        self.grain_label = grain_label
        self.orientation_label = orientation_label
        self.site_density = site_density
        self.nucleation_undercooling = nucleation_undercooling
        self.nucleation_spread = nucleation_spread
        self.seed = seed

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
        has_solid = "solid" in material.get_fields()
        absent = self.get_solid(material) == 0 if has_solid else None
        luck = self._get_luck(material)
        sites, site_undercoolings, site_rotations = self._get_sites(
            luck, melted, np.prod(material.spacing)
        )
        rotations = np.array(rotations)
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
        grains = grains.copy()
        grains[nucleated] = new_grains
        fields = {
            self.grain_label: grains[source],
            "capture_time": capture_time,
            "capture_undercooling": capture_undercooling,
        }
        if has_solid:
            # What a grain captured is metal now, whatever it was before it melted
            solid = np.array(material.extract("solid"))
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
        if "luck" in material.get_fields() and self.site_density > 0:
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
            fields[self.orientation_label] = Orientation(rotations[source], "p")
        return forget(material, melted).create_fields(fields)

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
    slowness = np.linalg.norm(slopes, axis=1)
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
    # Points with the same number have the same crystal orientation
    kinds = np.unique(rotations.reshape(num_points, 9), axis=0, return_inverse=True)[1]
    kinds = kinds.reshape(-1)
    num_kinds = int(kinds.max()) + 1 if num_points else 0
    leading_time = np.full(num_points, -np.inf)
    # The deepest that a point is in the envelopes that reach it in a time step
    best = np.full(num_points, -np.inf)

    def get_tips(points, ranks=(0,), point_rotations=None):
        """
        The corner of each envelope that is furthest ahead, where the liquid cools
        latest: its position, seen from the centre of the envelope in crystal axes,
        and the liquidus time there. Also for the corner that is second (rank 1)
        or third (2) of the three that point along the direction of cooling, if
        asked: a pair of position and time for each rank.
        """
        slope = slopes[points]
        if point_rotations is None:
            point_rotations = rotations[crystal[points]]
        along_axes = np.einsum("pji, pj -> pi", point_rotations, slope)
        rows = np.arange(len(points))
        axes = np.argsort(-np.abs(along_axes), axis=1, kind="stable")
        point_sizes = sizes[points]
        later = np.sum(slope * (centers[points] - grid.get_positions(points)), axis=1)
        centre_time = liquidus_time[points]
        found = []
        for rank in ranks:
            axis = axes[:, rank]
            along = along_axes[rows, axis]
            tips = np.zeros((len(points), 3))
            tips[rows, axis] = np.sign(along) * point_sizes
            found.append((tips, centre_time + (later + point_sizes * np.abs(along))))
        return found

    # Where each point of the front is in the list of them
    place_in_front = np.zeros(num_points, dtype=np.int64)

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
    num_started = 0

    front = np.empty(0, dtype=int)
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
        state[new] = _FRONT
        crystal[new] = new_parents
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
        # later track melted, and its undercooling would otherwise grow without end
        offsets = np.linalg.norm(centers[front] - grid.get_positions(front), axis=1)
        growing = front[sizes[front] < np.sqrt(3) * (reach + offsets)]
        waiting = starters[num_started:]
        waiting = waiting[state[waiting] == _LIQUID]

        # An envelope grows at the speed of its corner that is furthest ahead, which
        # is in hotter liquid than the centre of its point. With the undercooling of
        # the point, the front runs ahead by a part of the grid spacing, which is more
        # than the distance by which a tilted grain trails an aligned one. Where that
        # corner is does not change until the envelopes grow, so it is found once
        corner_times = get_tips(growing)[0][1]
        growing_rates = cooling_rate[growing]

        def tip_undercooling(time):
            return np.maximum(growing_rates * (time - corner_times), 0.0)

        def fastest(time):
            # A trial step can overshoot, so this may ask past the end of a law
            at_front = tip_undercooling(time)
            return np.max(trial_speed(np.append(at_front, undercooling(waiting, time))))

        if len(growing) + len(waiting) == 0:
            # Nothing happens until the next neighbor cools to the liquidus
            time = max(next_liquidus, np.nextafter(time, np.inf))
            step = stride = np.inf
        else:
            # The longest step in which no envelope grows too far
            step = 2 * stride if np.isfinite(stride) else _first_step(
                fastest, time, smallest * step_fraction
            )
            while fastest(time + step) * step > step_fraction * smallest:
                step = step / 2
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

            speed = 0.5 * (
                tip_speed(tip_undercooling(time))
                + tip_speed(tip_undercooling(time + step))
            )
            sizes[growing] += speed * step
            time = time + step

        # Liquid neighbors below the liquidus whose centre an envelope has reached
        captors, captured, depth, local, corners, cover = [], [], [], [], [], []
        beside, beside_times, beside_kinds = [], [], []
        has_liquid = np.zeros(len(front), dtype=bool)
        next_liquidus = np.inf
        front_rotations = rotations[crystal[front]]

        # The front of a grain is as far ahead as its tips. A liquid point that the
        # tip of an envelope has entered joins the grain when the tip has passed the
        # isotherm of the point, though the envelope may not cover its centre yet.
        # Else a grain whose tips pass between the points would trail by a part of
        # the spacing, and be overgrown by a grain that trails it in truth. Of two
        # tips in one point, the one that is further ahead wins
        all_tips = get_tips(front, (0, 1, 2), front_rotations)
        tips, tip_times = all_tips[0]
        place_in_front[front] = np.arange(len(front))
        for rank in range(3):
            # A crystal with two or three corners level, as at 45 degrees to the
            # direction of cooling, leads with each of them
            if rank == 0:
                tied, level_tips, level_times = np.arange(len(front)), tips, tip_times
            else:
                level_tips, level_times = all_tips[rank]
                margin = np.maximum(1.0e-9 * slowness[front] * sizes[front], soon)
                tied = np.nonzero(level_times >= tip_times - margin)[0]
                level_tips, level_times = level_tips[tied], level_times[tied]
                if len(tied) == 0:
                    break
            tip_positions = centers[front[tied]] + np.einsum(
                "pij, pj -> pi", front_rotations[tied], level_tips
            )
            steps = np.rint(tip_positions / spacing).astype(int)
            # Toward the tip, if it is further than the next point
            steps = np.clip(steps - grid.get_ids(front[tied]), -1, 1)
            moved = np.any(steps != 0, axis=1) & (slowness[front[tied]] > 0)
            neighbors, exists = grid.get_neighbors(front[tied[moved]], steps[moved])
            entered, neighbors = tied[moved][exists], neighbors[exists]
            entered_tips = level_tips[moved][exists]
            passed = level_times[moved][exists] - liquidus_time[neighbors]
            joins = (state[neighbors] == _LIQUID) & (passed >= -soon)
            joins &= liquidus_time[neighbors] <= time + soon
            entered, neighbors = entered[joins], neighbors[joins]
            separation = grid.get_positions(neighbors) - centers[front[entered]]
            captors.append(front[entered])
            captured.append(neighbors)
            depth.append(passed[joins] / slowness[front[entered]])
            local.append(
                np.einsum("pji, pj -> pi", front_rotations[entered], separation)
            )
            cover.append(sizes[front[entered]] - np.sum(np.abs(local[-1]), axis=1))
            # The point takes over the tip that entered it
            corners.append(entered_tips[joins])

        for offset in _OFFSETS:
            neighbors, exists = grid.get_neighbors(front, offset)
            liquid = exists & (state[neighbors] == _LIQUID)
            has_liquid |= liquid
            index = np.nonzero(liquid)[0]
            cooled = liquidus_time[neighbors[index]] <= time + soon
            if not np.all(cooled):
                later = liquidus_time[neighbors[index[~cooled]]]
                next_liquidus = min(next_liquidus, later.min())
            index = index[cooled]
            if len(index) == 0:
                continue
            beside.append(neighbors[index])
            beside_times.append(tip_times[index])
            beside_kinds.append(kinds[crystal[front[index]]])
            separation = grid.get_positions(neighbors[index]) - centers[front[index]]
            # In the axes of the crystal
            in_crystal = np.einsum("pji, pj -> pi", front_rotations[index], separation)
            inside = sizes[front[index]] - np.sum(np.abs(in_crystal), axis=1)
            reached = inside > 0
            index, neighbors = index[reached], neighbors[index[reached]]
            # In a thermal gradient, the envelope whose tip is furthest ahead wins
            points = front[index]
            ahead = tip_times[index] - liquidus_time[neighbors]
            ahead = ahead / np.where(slowness[points] > 0, slowness[points], 1.0)
            captors.append(points)
            captured.append(neighbors)
            depth.append(np.where(slowness[points] > 0, ahead, inside[reached]))
            local.append(in_crystal[reached])
            corners.append(np.zeros((len(points), 3)))
            cover.append(inside[reached])
        # A point with no liquid left around it has done its growing
        state[front[~has_liquid]] = _SOLID
        front = front[has_liquid]
        if sum(len(points) for points in captured) == 0:
            continue
        captors, captured = np.concatenate(captors), np.concatenate(captured)
        depth, local = np.concatenate(depth), np.concatenate(local)
        corners, cover = np.concatenate(corners), np.concatenate(cover)

        # Where two grains grow apart, liquid opens between them. A grain does not
        # take a point of it by the side of an envelope while a grain whose tips are
        # further ahead lies next to that point: the grain that leads fills the
        # opening. A point that a tip has entered is taken in any case
        beside, beside_times = np.concatenate(beside), np.concatenate(beside_times)
        beside_kinds = np.concatenate(beside_kinds)
        # Every orientation whose tips are as far ahead as the furthest, but for
        # the time that counts as none, leads: else rounding picks one of two
        # grains that lead together, as on both sides of a track
        np.maximum.at(leading_time, beside, beside_times)
        pairs = beside * num_kinds + beside_kinds
        order = np.lexsort((beside_times, pairs))
        last = np.ones(len(order), dtype=bool)
        last[:-1] = pairs[order][1:] != pairs[order][:-1]
        pairs, pair_times = pairs[order][last], beside_times[order][last]
        # How far ahead the orientation of each envelope is next to the point
        own = captured * num_kinds + kinds[crystal[captors]]
        place = np.minimum(np.searchsorted(pairs, own), len(pairs) - 1)
        own_times = np.where(pairs[place] == own, pair_times[place], -np.inf)
        own_times = np.maximum(own_times, tip_times[place_in_front[captors]])
        held_back = (
            np.all(corners == 0, axis=1)
            & (slowness[captors] > 0)
            & (own_times < leading_time[captured] - soon)
        )
        leading_time[beside] = -np.inf
        keep = ~held_back
        captors, captured, depth = captors[keep], captured[keep], depth[keep]
        local, corners, cover = local[keep], corners[keep], cover[keep]
        if len(captured) == 0:
            continue
        mixed = _mix(
            *(grid.get_ids(captors) + origin).T, *(grid.get_ids(captured) + origin).T
        )
        chosen = _choose(captured, depth, cover, mixed, _TIE * smallest, best)
        captors, captured, local = captors[chosen], captured[chosen], local[chosen]

        new_sizes, new_centers = _get_new_envelopes(
            local, sizes[captors], reach, corners[chosen]
        )
        centers[captured] = centers[captors] + np.einsum(
            "pij, pj -> pi", rotations[crystal[captors]], new_centers
        )
        sizes[captured] = new_sizes
        crystal[captured] = crystal[captors]
        state[captured] = _FRONT
        capture_time[captured] = time
        capture_undercooling[captured] = undercooling(captured, time)
        front = np.concatenate([front, captured])

    return crystal, capture_time, capture_undercooling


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


def _choose(captured, depth, cover, mixed, nearly, best):
    """
    Of the envelopes that reach each point, the place of the one that it joins.

    A point joins the envelope that reached it first: the one whose tip is furthest
    ahead, or the one it is deepest in. Those within ``nearly`` of the deepest count
    as equally deep, and of those the ones that cover the point by as much as the
    best of them count as equal, so that the choice does not hang on the last digit,
    which differs between machines. Depths are measured from the deepest and not
    rounded to steps, since a step has edges at which the last digit decides again.
    Between equals the smallest of ``mixed`` decides. ``best`` is an array of -inf
    with a place for every point, and is left as it was.
    """
    places = np.arange(len(captured))
    for measure in (depth, cover):
        np.maximum.at(best, captured[places], measure[places])
        level = measure[places] >= best[captured[places]] - nearly
        best[captured[places]] = -np.inf
        places = places[level]
    order = np.lexsort((places, mixed[places], captured[places]))
    first = np.ones(len(order), dtype=bool)
    first[1:] = captured[places][order][1:] != captured[places][order][:-1]
    return places[order[first]]


def _mix(*numbers):
    """
    A number for each row of whole numbers that is as good as random, but always
    the same for the same row: to choose between envelopes that reach a point at
    once. The rows are the places on the grid of the two points, along each axis,
    so that a point has the same number in a block cut out of the Material.
    """
    mixed = np.zeros(len(numbers[0]), dtype=np.uint64)
    with np.errstate(over="ignore"):
        for number in numbers:
            mixed = mixed + np.asarray(number).astype(np.int64).astype(np.uint64)
            mixed = mixed * np.uint64(0x9E3779B97F4A7C15)
            # The finishing steps of SplitMix64: every bit of the number reaches
            # every bit of the result
            mixed = (mixed ^ (mixed >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
            mixed = (mixed ^ (mixed >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
            mixed = mixed ^ (mixed >> np.uint64(31))
    # Few enough bits to be exact as a floating point number
    return (mixed >> np.uint64(11)).astype(np.int64)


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
    signs = np.where(local < 0, -1.0, 1.0)
    # Fold into the octant with the face x + y + z = size, and drop onto that face
    folded = np.abs(local)
    on_face = folded + ((sizes - folded.sum(axis=1)) / 3)[:, np.newaxis]
    # The first of the corners that are as near as the nearest, so that rounding
    # does not pick between corners that the point is level with
    nearly = on_face.max(axis=1) - _TIE * reach
    nearest = np.argmax(on_face >= nearly[:, np.newaxis], axis=1)
    rows = np.arange(len(local))
    if corners is not None:
        given = np.any(corners != 0, axis=1)
        axis = np.argmax(np.abs(corners), axis=1)
        nearest = np.where(given, axis, nearest)
        signs[given, axis[given]] = np.sign(corners[given, axis[given]])
    edge = np.sqrt(2) * sizes
    new_edge = np.zeros(len(local))
    for shift in (1, 2):
        other = (nearest + shift) % 3
        # Where the point on the face falls along the edge from the nearest corner
        part = (on_face[rows, other] - on_face[rows, nearest] + sizes) / (2 * sizes)
        # A point that the tip has entered may lie outside the envelope, beyond the edge
        part = np.clip(part, 0.0, 1.0)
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
        # At the edge of the melt there is a difference to one side only. The next
        # difference to that side stands in for the other
        further_ahead = np.full_like(along, np.nan)
        further_behind = np.full_like(along, np.nan)
        further_ahead[:-1] = ahead[1:]
        further_behind[1:] = behind[:-1]
        first = np.where(np.isfinite(ahead), ahead, behind)
        second = np.where(np.isfinite(behind), behind, further_ahead)
        second = np.where(np.isfinite(ahead), second, further_behind)
        second = np.where(np.isfinite(second), second, first)
        # The smaller of the two, or none if they differ in sign: where the melt of
        # a later track starts, the liquidus time jumps, which is not a slope
        with np.errstate(invalid="ignore"):
            smaller = np.where(np.abs(first) < np.abs(second), first, second)
            smaller = np.where(first * second > 0, smaller, 0.0)
        difference = np.where(np.isfinite(first), smaller, 0.0)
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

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


"""A furnace cycle after a print: recovery, new grains, grain growth and stress relief."""

import numbers
import warnings

import numpy as np
from materialite.hot_swap.temperature import UniformTemperature
from materialite.models import (
    BoundaryMigrationModel,
    Model,
    NucleationModel,
    RecoveryModel,
)
from materialite.models.boundary_migration_model import (
    grain_grid,
    point_values,
    set_point_fields,
)
from materialite.models.melt_by_melt import GatheredWarnings
from materialite.models.recovery_model import subgrain_radii
from materialite.models.small_strain_fft import (
    LoadSchedule,
    SmallStrainFFT,
    TemperatureHistory,
)
from materialite.tensor import Order2SymmetricTensor, Scalar
from scipy.special import lambertw, wrightomega

CELL_ENERGY = "cell_energy"
SMALL_GRAINS = "small_grains"
# As in NucleationModel: the least radius of a new grain in spacings, and over the critical one
SMALLEST = 2.5
ABOVE_CRITICAL = 1.2
# New grains this close to that radius, in spacings, appear with those that have reached it
NEARLY = 0.25
# The least that boundaries are moved at a time, in spacings. The fractions of a new grain can
# get lost in BoundaryMigrationModel if it is run for a shorter way over and over
SHORTEST = 0.25


class HeatTreatment(Model):
    """
    Heat a printed block in a furnace: it recovers, and new grains start and grow.

    Dislocations store energy. In hot metal their subgrains grow, which releases some of
    it (``RecoveryModel``). Where the energy that is left pays for a new boundary, new
    grains start (``NucleationModel``). Boundaries move, by the stored energy and by their
    curvature (``BoundaryMigrationModel``). Here the three take turns in short steps, with
    mobilities that follow the temperature of the furnace. With a ``constitutive_model``
    the stress that the print left relaxes as well.

    The stored energy comes from two places:

    - The stress run after Hot Swap, as the field ``stored_energy``. This is what the metal
      hardened while it cooled.
    - ``printed_energy``, for the cells of dislocations that freezing leaves. No model here
      works it out, so it has to be given.

    Parameters
    ----------
    furnace : UniformTemperature
        The temperature over time, in K and s.
    boundary_mobility : function
        Speed of a grain boundary per driving pressure, as a function of the temperature in
        K, such as ``lambda T: 1e-3 * np.exp(-120e3 / (8.314 * T))``. In m/(s MPa) if
        energies per volume are in MPa. It sets the clock, and differs by orders of
        magnitude between alloys.
    boundary_energy : float
        Energy per area of a grain boundary, in MPa m (1e-6 times the value in J/m^2).
    subgrain_radius : float
        Mean radius of the subgrains that the print left, in m.
    sites_per_area : float
        Subgrains per area of grain boundary that could become new grains, in 1/m^2.
    printed_energy : float, default 0
        Stored energy per volume of metal that melted and froze in the print, in MPa. For a
        density rho of dislocations it is about ``shear_modulus * burgers_vector**2 * rho
        / 2``.
    recovery_exponent : float, default 0
        How much stored energy leaves as subgrains grow. See ``RecoveryModel``. No new
        grains start from growing subgrains if it is 1 or more.
    subgrain_mobility_ratio : float, default 0.3
        Mobility of the walls of subgrains, as a share of that of grain boundaries. The
        default is that of copper in ``RecoveryModel``.
    constitutive_model : optional
        The model of the solid from the stress run, without ``Meltable``. The block is then
        free of outside loads, and its stress relaxes as far as the model creeps. The
        stress run needs ``remember=True``.
    periodic : bool, default False
        Whether grains continue from one side of the block on the other. The stress always
        does.
    seed : int, default 0
        For the places, sizes and orientations of the new grains.
    largest_growth : float, default 0.2
        How much the subgrains may grow in one step, relative to their size and where they
        grow fastest. A step also ends before a boundary passes more than two points, and
        when new grains are large enough for the grid. Boundaries move once they have at least
        a quarter of a spacing to go, so they can wait for some steps.

    Notes
    -----
    Every number above but the temperature has to be measured or fitted. The number of new
    grains depends strongly on ``printed_energy`` and ``subgrain_radius``.

    Grains need about ten points across. New grains appear once they are 2.5 spacings in
    radius. Until then they grow as balls that are only counted (``num_too_small`` below),
    in metal with the mean stored energy of the places where grains start. They take no
    stored energy from the grid until they appear. Use a spacing below ``5 * boundary_energy / stored energy``
    (``BoundaryMigrationModel`` warns above it).

    The share of new grains depends on the spacing, because old boundaries and new grains
    compete for the stored energy. Run a second spacing before you use it, and fit
    ``sites_per_area`` at the spacing that you will use.

    A long cycle can be split into several runs. Keep each one long enough for boundaries to
    move by a quarter of a spacing or more: new grains can stop growing in shorter ones.

    Boundaries of the grains of the print move into stored energy too, and at once, while new
    grains have to grow first. So metal can lose its stored energy without new grains.

    Left out: particles that hold boundaries back, such as carbides or the delta phase of
    In718, the formation of twins, differences between boundaries, and gradients of
    temperature in the part.

    Each run adds these to the Material:

    - ``is_recrystallized``: whether a point is in a grain that appeared in this run.
    - ``stored_energy`` and ``cell_energy``: what is left from hardening and from
      ``printed_energy``. Later runs start from both. The models of stress and grain
      growth know only the first. ``printed_energy`` is added once, in the first run. Remove
      ``cell_energy`` if you print on the block again: it does not know what melts later,
      and without it the next run starts afresh.
    - ``state["heat_treatment"]``: a dict of arrays, with a value at the start and after
      each step: ``time``, ``temperature``, ``recrystallized`` (share of the metal in new
      grains), ``num_grains``, ``num_too_small`` (new grains that the grid does not show
      yet), ``stored_energy`` (mean of the sum of both, in the metal) and, with a
      ``constitutive_model``, ``stress`` (mean von Mises stress in the metal, before the
      boundaries move in that step).
    - ``state["small_grains"]``: what a later run needs to go on where this one ended, such
      as the new grains that are still too small. Metal that is deformed in between starts
      more of them.

    Examples
    --------
    ::

        printed = plate.run(HotSwap(source, solidification=rule))
        treat = HeatTreatment(
            UniformTemperature([0, 1800, 5400, 7200], [300, 1423, 1423, 300]),
            boundary_mobility=lambda T: 5.7e3 * np.exp(-280e3 / (8.314 * T)),
            boundary_energy=0.8e-6,
            subgrain_radius=0.5e-6,
            sites_per_area=1e11,
            printed_energy=1.0,
        )
        treated = printed.run(treat)
    """

    def __init__(
        self,
        furnace,
        boundary_mobility,
        boundary_energy,
        subgrain_radius,
        sites_per_area,
        printed_energy=0.0,
        recovery_exponent=0.0,
        subgrain_mobility_ratio=0.3,
        constitutive_model=None,
        periodic=False,
        seed=0,
        largest_growth=0.2,
    ):
        if not isinstance(furnace, UniformTemperature):
            raise TypeError(
                "The furnace must be a UniformTemperature, not a "
                f"{type(furnace).__name__}."
            )
        if not callable(boundary_mobility):
            raise TypeError(
                "boundary_mobility must be a function of the temperature in K."
            )
        for name, value in [
            ("boundary_energy", boundary_energy),
            ("subgrain_radius", subgrain_radius),
            ("sites_per_area", sites_per_area),
            ("printed_energy", printed_energy),
            ("recovery_exponent", recovery_exponent),
            ("subgrain_mobility_ratio", subgrain_mobility_ratio),
            ("largest_growth", largest_growth),
        ]:
            if not isinstance(value, numbers.Real):
                raise TypeError(f"{name} must be a number, not {value!r}.")
            if not (np.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be 0 or more.")
        if largest_growth == 0:
            raise ValueError("largest_growth must be above zero.")
        self.furnace = furnace
        self.boundary_mobility = boundary_mobility
        self.boundary_energy = boundary_energy
        self.subgrain_radius = subgrain_radius
        self.sites_per_area = sites_per_area
        self.printed_energy = printed_energy
        self.recovery_exponent = recovery_exponent
        self.subgrain_mobility_ratio = subgrain_mobility_ratio
        self.constitutive_model = constitutive_model
        self.periodic = periodic
        self.seed = seed
        self.largest_growth = largest_growth
        # The models check the rest
        self._make_nucleation(None, sites_per_area)
        self._make_recovery(0.0)
        self._make_growth(0.0)

    def run(self, material, grain_label="grain"):
        """
        Parameters
        ----------
        material : Material
            From Hot Swap, or from the stress run after it, with an orientation for each
            grain and the same spacing along x, y and z.
        grain_label : str, default "grain"

        Returns
        -------
        Material
        """
        self.verify_material(material, [grain_label])
        if self.constitutive_model is not None:
            if "memory" not in material.get_fields():
                raise ValueError(
                    "There is no stress to relax. Run the stress simulation with "
                    "remember=True, or leave constitutive_model out."
                )
            if "stored_energy" not in material.get_fields():
                raise ValueError(
                    "The Material does not say how much energy hardening has stored. Run the "
                    'stress simulation with output_variables=["stored_energy"] and a model '
                    "that gives it, such as ElasticViscoplastic or IsotropicElasticPlastic."
                )
        spacing = grain_grid(material, grain_label, type(self).__name__)[0]
        solid = self.get_solid(material) > 0
        hardening, cells = self._find_energies(material, solid)
        last_old_grain = _get_highest_grain(material, grain_label)
        earlier = material.state.get(SMALL_GRAINS, {})
        num_runs = int(earlier.get("num_runs", 0))
        # A run that goes on from another one draws other grains
        rng = np.random.default_rng([self.seed, num_runs])
        sites = self._make_nucleation(rng, self.sites_per_area)
        small = _SmallGrains(
            self.boundary_energy, self.subgrain_radius, spacing, material.dimensions
        )
        already_started = 0.0
        waiting = 0.0  # travel for which the boundaries still have to move
        had_cells = CELL_ENERGY in material.get_fields()
        if earlier and had_cells:
            small.groups = np.array(earlier["groups"], dtype=float).reshape(-1, 3)
            already_started = float(earlier["already_started"])
        history = []

        def record(time, temperature):
            grain = np.asarray(material.extract(grain_label))[solid]
            row = {
                "time": time,
                "temperature": temperature,
                "recrystallized": np.mean(grain > last_old_grain),
                "num_grains": len(np.unique(grain)),
                "num_too_small": small.get_number(),
                "stored_energy": np.mean((hardening + cells)[solid]),
            }
            if self.constitutive_model is not None:
                stress = material.extract("stress").dev.norm.components[solid]
                row["stress"] = np.sqrt(1.5) * np.mean(stress)
            history.append(row)

        gathered = GatheredWarnings()
        with gathered:
            # Some subgrains are large enough from the start
            material = _set_energy(material, hardening + cells)
            expected = sites.expected_number(material, grain_label)
            small.add(material, expected - already_started)
            material = self._start_large(material, small, rng, grain_label)
            already_started = sites.expected_number(material, grain_label)
            material, hardening, cells = _tell_apart(material, hardening, cells)
        times, temperatures = self.furnace.times, self.furnace.temperatures
        record(times[0], temperatures[0])
        for ramp in zip(times[:-1], times[1:], temperatures[:-1], temperatures[1:]):
            if ramp[0] == ramp[1]:
                continue
            clock = _Clock(*ramp, self.boundary_mobility)
            time = clock.start
            while time < clock.end:
                with gathered:
                    material = _set_energy(material, hardening + cells)
                    push = small.get_push(material)
                    shortest = self._find_shortest_travel(material, spacing)
                    longest = self._find_longest_travel(material, solid, spacing)
                    to_go = max(shortest - waiting, 0.1 * shortest)
                    end = clock.find_time(
                        time, min(longest, max(small.find_travel(push), to_go))
                    )
                    # The integral of the mobility over the step. The models take the
                    # mobility and the time only as a product
                    travel = clock.get_travel(end) - clock.get_travel(time)
                    if self.constitutive_model is not None:
                        # This goes on from the memory, which holds only what hardening stored
                        material = self._relax(material, clock, time, end)
                        hardening = point_values(material, "stored_energy")
                        material = _set_energy(material, hardening + cells)
                    material = material.run(self._make_recovery(travel))
                    # Subgrains grow on, and more of them reach the size of a new grain.
                    # Those that had it before have had their chance
                    expected = sites.expected_number(material, grain_label)
                    recovered = material
                    waiting += travel
                    moves = waiting >= 0.9 * shortest or end == times[-1]
                    if moves:
                        material = material.run(
                            self._make_growth(waiting), grain_label=grain_label
                        )
                        waiting = 0.0
                    small.grow(material, travel, push)
                    small.add(recovered, expected - already_started, travel)
                    if moves:
                        # New grains have grown until now, as the others have
                        material = self._start_large(material, small, rng, grain_label)
                    already_started = sites.expected_number(material, grain_label)
                    material, hardening, cells = _tell_apart(material, hardening, cells)
                time = end
                record(time, clock.get_temperature(time))
        gathered.show()

        grain = np.asarray(material.extract(grain_label))
        material = set_point_fields(
            material, {CELL_ENERGY: cells, "is_recrystallized": grain > last_old_grain}
        )
        if not had_cells:
            earlier = {"printed_energy": self.printed_energy}
        material.state[SMALL_GRAINS] = {
            "groups": small.groups,
            "already_started": already_started,
            "num_runs": num_runs + 1,
            "printed_energy": earlier.get("printed_energy", 0.0),
        }
        material.state["heat_treatment"] = {
            name: np.array([row[name] for row in history]) for name in history[0]
        }
        return material

    def _find_energies(self, material, solid):
        """The stored energy at each point from hardening and from the cells."""
        fields = material.get_fields()
        hardening = np.zeros(material.num_points)
        if "stored_energy" in fields:
            hardening = point_values(material, "stored_energy")
        if CELL_ENERGY in fields:  # from an earlier heat treatment
            cells = point_values(material, CELL_ENERGY)
            before = material.state.get(SMALL_GRAINS, {}).get("printed_energy")
            if self.printed_energy > 0 and self.printed_energy != before:
                warnings.warn(
                    f"printed_energy={self.printed_energy:g} has no effect: this Material has "
                    "cell_energy from an earlier heat treatment. Give printed_energy in the "
                    "first one, or remove the field cell_energy to start afresh."
                )
        elif self.printed_energy == 0:
            cells = np.zeros(material.num_points)
        elif "capture_time" in fields:
            froze = np.isfinite(material.extract("capture_time"))
            cells = self.printed_energy * (froze & solid)
        else:
            raise ValueError(
                "printed_energy is for metal that melted and froze, and this Material has "
                "no capture_time that says where. Run Hot Swap first."
            )
        return hardening, cells

    def _find_longest_travel(self, material, solid, spacing):
        """
        How far boundaries travel in a step at most, per driving pressure. By then the
        subgrains that grow fastest have grown by largest_growth, or the stored energy has
        driven a boundary over two points.
        """
        energy = point_values(material, "stored_energy")
        stores = solid & (energy > 0)
        if not np.any(stores):
            return np.inf
        radius = subgrain_radii(material, energy, self.subgrain_radius)
        rate = self.subgrain_mobility_ratio * np.max(energy[stores] / radius[stores])
        return 1.0 / max(
            rate / self.largest_growth, np.max(energy[stores]) / (2.0 * spacing)
        )

    def _find_shortest_travel(self, material, spacing):
        """How far boundaries travel, per driving pressure, before it is time to move them."""
        pressure = np.max(point_values(material, "stored_energy"))
        return SHORTEST * spacing / max(pressure, self.boundary_energy / spacing)

    def _start_large(self, material, small, rng, grain_label):
        """Put the new grains that are large enough on the grid."""
        number = small.take_large(material)
        if number == 0:
            return material
        sites = self._make_nucleation(None, self.sites_per_area)
        expected = sites.expected_number(material, grain_label)
        if expected == 0:  # no place is left for them
            return material
        start = self._make_nucleation(rng, self.sites_per_area * number / expected)
        return material.run(start, grain_label=grain_label)

    def _relax(self, material, clock, start, end):
        free = Order2SymmetricTensor.zero()
        duration = end - start
        solver = SmallStrainFFT(
            LoadSchedule.from_constant_rates(free, free, np.ones(6)),
            temperature_history=TemperatureHistory(
                [clock.get_temperature(start), clock.get_temperature(end)],
                [0.0, duration],
            ),
            constitutive_model=self.constitutive_model,
            end_time=duration,
            initial_time_increment=min(1.0, duration),
            max_time_increment=max(duration / 5.0, min(1.0, duration)),
        )
        return material.run(solver, remember=True)

    def _make_recovery(self, travel):
        return RecoveryModel(
            mobility=self.subgrain_mobility_ratio * travel,
            time=1.0,
            subgrain_radius=self.subgrain_radius,
            recovery_exponent=self.recovery_exponent,
        )

    def _make_nucleation(self, rng, sites_per_area):
        return NucleationModel(
            boundary_energy=self.boundary_energy,
            sites_per_area=sites_per_area,
            subgrain_radius=self.subgrain_radius,
            periodic=self.periodic,
            rng=rng,
        )

    def _make_growth(self, travel):
        return BoundaryMigrationModel(
            mobility=travel,
            boundary_energy=self.boundary_energy,
            time=1.0,
            periodic=self.periodic,
        )


class _Clock:
    """
    How far boundaries travel, per driving pressure, as the furnace goes from one
    temperature to the next: the integral of the mobility over time.
    """

    def __init__(self, start, end, first, last, mobility):
        self.start, self.end = float(start), float(end)
        self._ends = first, last
        number = int(np.ceil(abs(last - first))) + 1  # every kelvin
        self._times = np.linspace(start, end, number + 1)
        values = [mobility(self.get_temperature(t)) for t in self._times]
        if any(np.ndim(value) > 0 for value in values):
            raise TypeError("boundary_mobility must give one number, not an array.")
        if not np.all(np.isfinite(values)) or min(values) < 0:
            raise ValueError("boundary_mobility must give numbers that are 0 or more.")
        means = 0.5 * (np.array(values[1:]) + np.array(values[:-1]))
        self._travel = np.append(0.0, np.cumsum(means * np.diff(self._times)))

    def get_temperature(self, time):
        return float(np.interp(time, [self.start, self.end], self._ends))

    def get_travel(self, time):
        return float(np.interp(time, self._times, self._travel))

    def find_time(self, time, travel):
        """When boundaries have travelled this much further, or the end if they don't."""
        goal = self.get_travel(time) + travel
        # A last step that is only a little longer saves a tiny one
        if goal * (1.0 + 1e-9) >= self._travel[-1]:
            return self.end
        found = float(np.interp(goal, self._travel, self._times))
        return found if found > time else self.end


class _SmallGrains:
    """
    New grains that are still too small for the grid, as groups that started together.

    NucleationModel starts grains with a radius of at least 2.5 spacings. At the size at
    which they really start they would be lost on the grid, and if they started so large,
    they would be ahead by the time that it takes to grow to that size, or fill the
    Material at once. So each group first grows here, as balls in metal with the mean
    stored energy of the places where grains start, and is put on the grid once it is
    large enough.
    """

    def __init__(self, boundary_energy, subgrain_radius, spacing, dimensions):
        self._boundary_energy = boundary_energy
        self._subgrain_radius = subgrain_radius
        self._smallest = SMALLEST * spacing
        self._large = (SMALLEST - NEARLY) * spacing
        directions = max(np.count_nonzero(np.asarray(dimensions) > 1), 1)
        unit_ball = {1: 2.0, 2: np.pi, 3: 4.0 * np.pi / 3.0}[directions]
        self._points = unit_ball * SMALLEST**directions
        self.groups = np.zeros((0, 3))  # number, radius, points with stored energy

    def get_number(self):
        return float(self.groups[:, 0].sum())

    def add(self, material, number, travel=0.0):
        """
        Start a group, a little above the radius from which a new grain can grow. They start
        one by one while boundaries travel, so on average they have grown for half of it.
        """
        if number > 1e-9:  # less is rounding
            push = self.get_push(material)
            critical = 2.0 * self._boundary_energy / push
            radius = ABOVE_CRITICAL * critical
            radius = _grow_balls(radius, critical, 0.5 * travel * push)
            group = [number, float(radius), _count_stores(material)]
            self.groups = np.vstack([self.groups, group])

    def grow(self, material, travel, push):
        """Let the groups grow in stored energy of ``push``. ``material`` is from afterwards."""
        groups = self.groups.copy()
        stores = _count_stores(material)
        if stores == 0:  # nothing is left to grow into
            groups = groups[:0]
        if len(groups):
            # Other grains may have taken the places of some
            groups[:, 0] *= np.minimum(stores / groups[:, 2], 1.0)
            groups[:, 2] = stores
            if push > 0:
                critical = 2.0 * self._boundary_energy / push
                groups[:, 1] = _grow_balls(groups[:, 1], critical, travel * push)
            groups = groups[groups[:, 1] > 0]  # the others have shrunk away
        self.groups = groups

    def find_travel(self, push):
        """
        How far boundaries travel, per driving pressure, until the next group is large enough.
        """
        # A hundredth of a grain is not worth a step
        radius = self.groups[self.groups[:, 0] > 0.01, 1]
        if np.any(radius >= self._large):
            return 0.0
        if push == 0:
            return np.inf
        critical = 2.0 * self._boundary_energy / push
        radius = radius[radius > critical]
        if radius.size == 0:
            return np.inf
        return _find_distance(radius.max(), self._smallest, critical) / push

    def take_large(self, material):
        """How many grains are now large enough for the grid. They leave their groups."""
        is_large = self.groups[:, 1] >= self._large
        number = float(self.groups[is_large, 0].sum())
        self.groups = self.groups[~is_large]
        stores = _count_stores(material)
        if self._points * number > 0.5 * stores:
            warnings.warn(
                f"{number:.3g} new grains start in {stores} points, which is too few "
                "points for each of them. Use a finer spacing, or check sites_per_area, "
                "subgrain_radius and the stored energy."
            )
        return number

    def get_push(self, material):
        """Mean stored energy, weighted by the chance that a new grain starts there."""
        energy = point_values(material, "stored_energy")
        radius = subgrain_radii(material, energy, self._subgrain_radius)
        stores = energy > 0
        if not np.any(stores):
            return 0.0
        energy, radius = energy[stores], radius[stores]
        exponent = -np.pi * (self._boundary_energy / (energy * radius)) ** 2
        return float(np.average(energy, weights=np.exp(exponent - exponent.max())))


def _find_distance(start, end, critical):
    """
    How far a flat boundary moves while a ball grows from one radius to another.

    The ball is slower: dr/ds = 1 - critical / r, so s = r + critical * log(r - critical).
    """
    return end - start + critical * np.log((end - critical) / (start - critical))


def _grow_balls(radius, critical, distance):
    """The radii of balls after a flat boundary has moved by a distance, or 0 if they have
    shrunk away. It is the inverse of ``_find_distance``."""
    above = radius / critical - 1.0
    with np.errstate(divide="ignore"):
        goal = above + np.log(np.abs(above)) + distance / critical
    grown = wrightomega(goal)
    shrunk = lambertw(-np.exp(np.minimum(goal, -1.0))).real
    return critical * (1.0 + np.where(above >= 0.0, grown, shrunk))


def _count_stores(material):
    """Points with stored energy, without those where the stress has only left a trace."""
    energy = point_values(material, "stored_energy")
    return np.count_nonzero(energy > 0.01 * max(energy.max(), 0.0))


def _get_highest_grain(material, grain_label):
    """The highest grain number that is in use, or was."""
    highest = [np.max(material.extract(grain_label))]
    table = material._regional_fields.get(grain_label)
    if table is not None:
        highest.append(table[grain_label].max())
    return max(highest)


def _tell_apart(material, hardening, cells):
    """
    Share the stored energy that is left between hardening and the cells, as it was before. The
    Material gets that from hardening.
    """
    before = hardening + cells
    left = point_values(material, "stored_energy") / np.where(before > 0, before, 1.0)
    hardening, cells = hardening * left, cells * left
    return _set_energy(material, hardening), hardening, cells


def _set_energy(material, energy):
    return set_point_fields(material, {"stored_energy": Scalar(energy, "p")})

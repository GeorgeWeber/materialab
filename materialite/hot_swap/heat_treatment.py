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

import warnings

import numpy as np
from materialite.hot_swap.temperature import UniformTemperature
from materialite.models import (
    BoundaryMigrationModel,
    Model,
    NucleationModel,
    RecoveryModel,
)
from materialite.models.boundary_migration_model import point_values, set_point_fields
from materialite.models.melt_by_melt import GatheredWarnings
from materialite.models.recovery_model import subgrain_radii
from materialite.models.small_strain_fft import (
    LoadSchedule,
    SmallStrainFFT,
    TemperatureHistory,
)
from materialite.tensor import Order2SymmetricTensor, Scalar

CELL_ENERGY = "cell_energy"
SMALL_GRAINS = "small_grains"
# As in NucleationModel: the least radius of a new grain in spacings, and over the critical one
SMALLEST = 2.5
ABOVE_CRITICAL = 1.2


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
        grow fastest. A step is also short enough that no boundary passes more than two
        points.

    Notes
    -----
    Every number above but the temperature has to be measured or fitted. The number of new
    grains depends strongly on ``printed_energy`` and ``subgrain_radius``.

    Grains need about ten points across. New grains appear once they are 2.5 spacings in
    radius. Until then they grow as balls that are only counted (``num_too_small`` below).
    Use a spacing below ``5 * boundary_energy / stored energy``
    (``BoundaryMigrationModel`` warns above it), and check your result with a finer one.

    Boundaries of the grains of the print move into stored energy too, and at once, while new
    grains have to grow first. So metal can lose its stored energy without new grains.

    Left out: particles that hold boundaries back, such as carbides or the delta phase of
    In718, the formation of twins, differences between boundaries, and gradients of
    temperature in the part.

    Each run adds these to the Material:

    - ``is_recrystallized``: whether a point is in a grain that started in this run.
    - ``stored_energy`` and ``cell_energy``: what is left from hardening and from
      ``printed_energy``. Later runs start from both. The models of stress and grain
      growth know only the first. Remove ``cell_energy`` if you print on the block again:
      it does not know what melts later.
    - ``state["heat_treatment"]``: a dict of arrays, with a value at the start and after
      each step: ``time``, ``temperature``, ``recrystallized`` (share of the metal in new
      grains),
      ``num_grains``, ``num_too_small`` (new grains that the grid does not show yet),
      ``stored_energy`` (mean of the sum of both, in the metal) and, with a
      ``constitutive_model``, ``stress`` (mean von Mises stress in the metal).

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
            ("printed_energy", printed_energy),
            ("subgrain_mobility_ratio", subgrain_mobility_ratio),
        ]:
            if not (np.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be 0 or more.")
        if not (np.isfinite(largest_growth) and largest_growth > 0):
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
        # The models check the other numbers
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
        solid = self.get_solid(material) > 0
        material, hardening, cells = self._find_energies(material, solid)
        last_old_grain = _get_highest_grain(material, grain_label)
        rng = np.random.default_rng(self.seed)
        sites = self._make_nucleation(rng, self.sites_per_area)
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

        times, temperatures = self.furnace.times, self.furnace.temperatures
        small = _SmallGrains(
            self.boundary_energy, self.subgrain_radius, SMALLEST * material.spacing[0]
        )
        with_cells = _set_energy(material, hardening + cells)
        already_started = sites.expected_number(with_cells, grain_label)
        if SMALL_GRAINS in material.state:  # from an earlier heat treatment
            small.groups = material.state[SMALL_GRAINS].copy()
        else:  # some subgrains are large enough from the start
            small.add(with_cells, already_started)
        record(times[0], temperatures[0])
        gathered = GatheredWarnings()
        for ramp in zip(times[:-1], times[1:], temperatures[:-1], temperatures[1:]):
            if ramp[0] == ramp[1]:
                continue
            clock = _Clock(*ramp, self.boundary_mobility)
            time = clock.start
            while time < clock.end:
                end = self._find_end_of_step(
                    clock, time, material, hardening + cells, solid
                )
                # The integral of the mobility over the step. The models take the
                # mobility and the time only as a product
                travel = clock.get_travel(end) - clock.get_travel(time)
                with gathered:
                    if self.constitutive_model is not None:
                        material = self._relax(material, clock, time, end)
                        hardening = point_values(material, "stored_energy")
                    before = hardening + cells
                    material = _set_energy(material, before)
                    material = material.run(self._make_recovery(travel))
                    # Subgrains grow on, and more of them reach the size of a new grain.
                    # Those that had it before have had their chance
                    expected = sites.expected_number(material, grain_label)
                    small.grow(material, travel)
                    small.add(material, expected - already_started)
                    number = small.take_large(material)
                    if number > 0 and expected > 0:
                        start_grains = self._make_nucleation(
                            rng, self.sites_per_area * number / expected
                        )
                        material = material.run(start_grains, grain_label=grain_label)
                    material = material.run(
                        self._make_growth(travel), grain_label=grain_label
                    )
                    already_started = sites.expected_number(material, grain_label)
                after = point_values(material, "stored_energy")
                left = after / np.where(before > 0, before, 1.0)
                hardening, cells = hardening * left, cells * left
                # The memory holds what hardening stored, and not the cells
                material = _set_energy(material, hardening)
                time = end
                record(time, clock.get_temperature(time))
        gathered.show()

        grain = np.asarray(material.extract(grain_label))
        material = set_point_fields(
            material, {CELL_ENERGY: cells, "is_recrystallized": grain > last_old_grain}
        )
        material.state[SMALL_GRAINS] = small.groups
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
        return _set_energy(material, hardening), hardening, cells

    def _find_end_of_step(self, clock, time, material, energy, solid):
        """
        The step ends when the subgrains that grow fastest have grown by largest_growth, or
        the stored energy has driven a boundary over two points.
        """
        stores = solid & (energy > 0)
        if not np.any(stores):
            return clock.end
        radius = subgrain_radii(material, energy, self.subgrain_radius)
        rate = self.subgrain_mobility_ratio * np.max(energy[stores] / radius[stores])
        rate = max(
            rate / self.largest_growth,
            np.max(energy[stores]) / (2.0 * material.spacing[0]),
        )
        return clock.find_time(time, 1.0 / rate)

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
        values = [float(mobility(self.get_temperature(t))) for t in self._times]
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

    def __init__(self, boundary_energy, subgrain_radius, smallest):
        self._boundary_energy = boundary_energy
        self._subgrain_radius = subgrain_radius
        self._smallest = smallest
        self.groups = np.zeros((0, 3))  # number, radius, points with stored energy

    def get_number(self):
        return float(self.groups[:, 0].sum())

    def add(self, material, number):
        """Start a group, a little above the radius from which a new grain can grow."""
        if number > 0:
            critical = 2.0 * self._boundary_energy / self._get_mean_energy(material)
            group = [number, ABOVE_CRITICAL * critical, _count_stores(material)]
            self.groups = np.vstack([self.groups, group])

    def grow(self, material, travel):
        """Let the groups grow for a while."""
        groups = self.groups
        stores = _count_stores(material)
        if stores == 0:  # nothing is left to grow into
            groups = groups[:0]
        if len(groups):
            # Other grains may have taken the places of some
            groups[:, 0] *= np.minimum(stores / groups[:, 2], 1.0)
            groups[:, 2] = stores
            curvature = 2.0 * self._boundary_energy / groups[:, 1]
            groups[:, 1] += travel * (self._get_mean_energy(material) - curvature)
            groups = groups[groups[:, 1] > 0]  # the others have shrunk away
        self.groups = groups

    def take_large(self, material):
        """How many grains are now large enough for the grid. They leave their groups."""
        is_large = self.groups[:, 1] >= self._smallest
        number = float(self.groups[is_large, 0].sum())
        self.groups = self.groups[~is_large]
        stores = _count_stores(material)
        if 4.0 / 3.0 * np.pi * SMALLEST**3 * number > 0.5 * stores:
            warnings.warn(
                f"{number:.3g} new grains start in {stores} points, which is too few "
                "points for each of them. Use a finer spacing, or check sites_per_area, "
                "subgrain_radius and the stored energy."
            )
        return number

    def _get_mean_energy(self, material):
        """Mean stored energy, weighted by the chance that a new grain starts there."""
        energy = point_values(material, "stored_energy")
        radius = subgrain_radii(material, energy, self._subgrain_radius)
        stores = energy > 0
        energy, radius = energy[stores], radius[stores]
        exponent = -np.pi * (self._boundary_energy / (energy * radius)) ** 2
        return float(np.average(energy, weights=np.exp(exponent - exponent.max())))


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


def _set_energy(material, energy):
    return set_point_fields(material, {"stored_energy": Scalar(energy, "p")})

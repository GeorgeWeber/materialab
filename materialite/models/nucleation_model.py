# Copyright 2025 United States Government as represented by the Administrator of the
# National Aeronautics and Space Administration.  All Rights Reserved.
#
# The Materialite platform is licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

"""New grains at grain boundaries, where dislocations have stored enough energy.

Deformation leaves subgrains in each grain. One at a grain boundary can grow into the metal
around it, as a new grain without dislocations, if the energy that it releases pays for its new
boundary: its radius must exceed 2 * boundary_energy / stored_energy [1]. With radii that follow
a Rayleigh distribution [2] of mean subgrain_radius, the expected number of new grains is

    sites_per_area * boundary area * exp(-pi * (boundary_energy / (stored_energy * subgrain_radius))**2)

added up over the boundaries. The boundary area is estimated from the neighbors that belong to
other grains [3], so the number depends on the size of the boundaries and not on the spacing of
the points. A 2D Material is a sheet as thick as its spacing across it. Empty points (solid = 0)
are walls: a face to one is no grain boundary, and no grain starts there.

This model has no temperature and no time. Run RecoveryModel first to let subgrains grow while the
metal is hot, as in [2]: it writes the field subgrain_radius, which is used here where it holds.
Compared with measured critical strains of copper (three grain sizes and three temperatures, [4],
Table 2), that gives about the measured change with temperature for subgrain radii near 1 um, but
not the change with grain size.

[1]: J. E. Bailey, P. B. Hirsch. The recrystallization process in some polycrystalline metals. Proceedings of the Royal Society A, 1962, 267:11-30. doi: 10.1098/rspa.1962.0080
[2]: H. S. Zurob, Y. Brechet, J. Dunlop. Quantitative criterion for recrystallization nucleation in single-phase alloys: prediction of critical strains and incubation times. Acta Materialia, 2006, 54:3983-3990. doi: 10.1016/j.actamat.2006.04.028
[3]: J. Ohser, F. Muecklich. Statistical Analysis of Microstructures in Materials Science. Wiley, 2000.
[4]: Y. Brechet, G. Martin. Nucleation problems in metallurgy of the solid state: recent developments and open questions. Comptes Rendus Physique, 2006, 7:959-976. doi: 10.1016/j.crhy.2006.10.014
"""

import itertools
import warnings

import numpy as np
from materialite.models import Model
from materialite.models.boundary_migration_model import (
    grain_grid,
    point_values,
    set_point_fields,
)
from materialite.models.memory import forget
from materialite.models.recovery_model import subgrain_radii
from materialite.tensor import Orientation, Scalar

_SMALLEST = 2.5  # radius of a new grain in spacings, the least that grows as it should
_ABOVE_CRITICAL = 1.2  # least radius over the critical one: nearer, the grid decides
# The area that each differing neighbor stands for, by number of dimensions and of steps to the
# neighbor: Crofton's formula, each direction weighted by its share of all directions [3]
_AREA = {
    1: {1: 0.5},
    2: {1: np.pi / 16.0, 2: np.pi / 16.0 / np.sqrt(2.0)},
    3: {1: 0.091556, 2: 0.073961 / np.sqrt(2.0), 3: 0.070391 / np.sqrt(3.0)},
}


class NucleationModel(Model):
    """Start new grains, without dislocations, on grain boundaries.

    Use it before BoundaryMigrationModel, which lets them grow. A new grain gets the next grain
    number, a random orientation if orientations are given per grain, zero stored energy, and no
    memory of being deformed. Its other values per grain, such as a phase, are those of the
    grain at its center.

    Each run draws new grains from the boundaries as they are now, so one run stands for all the
    nucleation of an anneal. In a loop over deformation, give the sites that become available in
    one pass: sites_per_area = rate * time of the pass.

    A new grain is a ball of deformed metal (points with stored energy), with a radius of at
    least 1.2 * 2 * boundary_energy / stored_energy and at least 2.5 spacings, so that it can
    grow. The number of new grains that start is drawn from the expected number (see
    ``expected_number``) and does not depend on the spacing. Some of them can vanish while
    they grow, so fit sites_per_area to the number of grains after growth. On a coarse spacing
    new grains start larger than they would be, so recrystallization runs ahead.

    Use it for metal of one phase: new grains pay no attention to phases.

    Parameters
    ----------
    boundary_energy : float
        Energy per area of a grain boundary (J/m^2 in SI).
    sites_per_area : float
        Subgrains per area of grain boundary that could become new grains (1/m^2 in SI).
        Fit it to a measured number of new grains.
    subgrain_radius : float
        Mean radius of the subgrains (m in SI). The number of new grains depends strongly on
        it: fit it to a measured grain size or critical strain. Where RecoveryModel recorded a
        radius (the field subgrain_radius), that one is used.
    periodic : bool, default False
        Whether the Material repeats itself, as for SmallStrainFFT.
    rng : numpy.random.Generator, optional
        Random number generator for the sites, sizes and orientations.

    Examples
    --------
    With micrometres and MPa:

    >>> nucleation = NucleationModel(
    ...     boundary_energy=0.625, sites_per_area=0.1, subgrain_radius=0.7
    ... )
    >>> annealing = BoundaryMigrationModel(mobility=1.0, boundary_energy=0.625, time=20.0)
    >>> recrystallized = material.run(nucleation).run(annealing)
    """

    def __init__(
        self,
        boundary_energy,
        sites_per_area,
        subgrain_radius,
        periodic=False,
        rng=None,
    ):
        values = (boundary_energy, sites_per_area, subgrain_radius)
        if not all(np.isfinite(x) and x >= 0 for x in values):
            raise ValueError(
                "boundary_energy, sites_per_area and subgrain_radius must be 0 or more"
            )
        if boundary_energy == 0 or subgrain_radius == 0:
            raise ValueError("boundary_energy and subgrain_radius must be more than 0")
        self.boundary_energy = boundary_energy
        self.sites_per_area = sites_per_area
        self.subgrain_radius = subgrain_radius
        self.periodic = periodic
        self.rng = np.random.default_rng() if rng is None else rng

    def expected_number(
        self, material, grain_label="grain", stored_energy_label="stored_energy"
    ):
        """The mean number of new grains that a run would start."""
        *_, expected = self._read(material, grain_label, stored_energy_label)
        return float(expected.sum())

    def run(
        self,
        material,
        grain_label="grain",
        stored_energy_label="stored_energy",
        orientation_label="orientation",
    ):
        """
        Parameters
        ----------
        material : Material
            With a field of grain numbers and one of stored energy, and the same spacing along
            each direction in which there is more than one point.
        grain_label : str, default "grain"
            The grain numbers.
        stored_energy_label : str, default "stored_energy"
            Energy per volume at each point, for example from the constitutive models.
        orientation_label : str, default "orientation"
            Orientations per grain, if there are any.

        Returns
        -------
        Material
            With the new grains.
        """
        a, shape, solid, grain, energy, radii, expected = self._read(
            material, grain_label, stored_energy_label
        )
        tables = material._regional_fields
        if orientation_label in material.fields.columns or any(
            orientation_label in table
            for region, table in tables.items()
            if region != grain_label
        ):
            raise ValueError(
                f"NucleationModel needs {orientation_label} per {grain_label}, to give new "
                f"grains their own: material.assign_random_orientations(region_label='{grain_label}')"
            )

        total = expected.sum()
        number = min(self.rng.poisson(total), np.count_nonzero(expected))
        if number == 0:
            return material
        centers = self.rng.choice(grain.size, number, replace=False, p=expected / total)
        critical = 2.0 * self.boundary_energy / energy[centers]
        # Rayleigh radii above the critical one
        radius = np.sqrt(
            critical**2
            + 4.0 / np.pi * radii[centers] ** 2 * self.rng.exponential(size=number)
        )
        radius = np.maximum.reduce(
            [radius, _ABOVE_CRITICAL * critical, np.full(number, _SMALLEST * a)]
        )

        # New grain numbers must not be in use anywhere
        used = [grain.max()]
        used += [t[grain_label].max() for t in tables.values() if grain_label in t]
        if "grain_fractions" in material.fields.columns:
            fractions = material.extract("grain_fractions").components
            used.append(fractions[:, : fractions.shape[1] // 2].max())
        first = int(max(used)) + 1

        new_grain = grain.copy()
        distance = np.full(grain.size, np.inf)
        for i, (center, r) in enumerate(zip(centers, radius)):
            points, d = _ball(center, r / a, shape, self.periodic)
            deformed = solid[points] & (energy[points] > 0)
            nearer = deformed & (d < distance[points])
            distance[points[nearer]] = d[nearer]
            new_grain[points[nearer]] = first + i
        seeded = new_grain != grain
        if seeded.mean() > 0.2:
            warnings.warn(
                f"The new grains fill {seeded.mean():.0%} of the Material before they grow. "
                "Use a finer spacing, unless their critical radius is this large."
            )

        table = tables.get(grain_label)
        if table is not None:
            rows = table.set_index(grain_label).loc[grain[centers]].reset_index()
            rows[grain_label] = np.arange(first, first + number)
            if orientation_label in rows:
                rows[orientation_label] = Orientation.random(
                    number, rng=self.rng, dims="p"
                )
            material = material.update_regional_field(grain_label, rows)

        stored = material.extract(stored_energy_label)
        energy = np.where(seeded, 0.0, energy)
        new_fields = {
            grain_label: new_grain,
            stored_energy_label: (
                Scalar(energy, "p") if isinstance(stored, Scalar) else energy
            ),
        }
        return forget(set_point_fields(material, new_fields), seeded)

    def _read(self, material, grain_label, stored_energy_label):
        """The spacing and shape, and at each point whether it has metal, its grain, stored
        energy, subgrain radius and expected number of new grains."""
        self.verify_material(material, [grain_label, stored_energy_label])
        a, shape, grain = grain_grid(material, grain_label, type(self).__name__)
        energy = point_values(material, stored_energy_label)

        # Across a 2D or 1D Material, faces are as wide as its spacing there
        face = np.prod(material.spacing) / a
        solid = self.get_solid(material) > 0
        area = _boundary_area(grain.reshape(shape), solid.reshape(shape), self.periodic)
        area = area.ravel() * face
        chance = np.zeros(grain.size)
        stores = solid & (energy > 0)
        radii = subgrain_radii(material, energy, self.subgrain_radius)
        _warn_of_large_subgrains(radii[stores], grain[solid], shape, a)
        ratio = self.boundary_energy / (energy[stores] * radii[stores])
        chance[stores] = np.exp(-np.pi * ratio**2)
        return (
            a,
            shape,
            solid,
            grain,
            energy,
            radii,
            self.sites_per_area * area * chance,
        )


def _warn_of_large_subgrains(radii, grain, shape, spacing):
    """A subgrain is part of a grain. One that recovery grew past it is a sign of
    wrong numbers, and NucleationModel would count new grains from it all the same."""
    if radii.size == 0:
        return
    directions = max(sum(n > 1 for n in shape), 1)
    unit_ball = {1: 2.0, 2: np.pi, 3: 4.0 * np.pi / 3.0}[directions]
    points = grain.size / np.unique(grain).size
    of_grain = spacing * (points / unit_ball) ** (1.0 / directions)
    of_subgrain = np.median(radii)
    if of_subgrain > of_grain:
        warnings.warn(
            f"The subgrains (radius {of_subgrain:.3g}) are larger than the grains "
            f"(radius {of_grain:.3g}), so the number of new grains means nothing. Check "
            "subgrain_radius, or the mobility and time of RecoveryModel, and their units."
        )


def _boundary_area(grain, solid, periodic):
    """The area of grain boundary at each point, in spacings squared."""
    weights = _AREA.get(sum(n > 1 for n in grain.shape), {})
    area = np.zeros(grain.shape)
    for step in itertools.product(
        *[(-1, 0, 1) if n > 1 else (0,) for n in grain.shape]
    ):
        if not any(step):
            continue
        differs = np.roll(grain, step, axis=(0, 1, 2)) != grain
        differs &= solid & np.roll(solid, step, axis=(0, 1, 2))
        if not periodic:  # beyond a face there is nothing
            for axis, s in enumerate(step):
                if s:
                    face = [slice(None)] * 3
                    face[axis] = 0 if s == 1 else -1
                    differs[tuple(face)] = False
        area += weights[sum(map(abs, step))] * differs
    return area


def _ball(center, radius, shape, periodic):
    """The points within a radius (in spacings) of a point, and their distances."""
    middle = np.array(np.unravel_index(center, shape))
    reach = [min(int(radius), n // 2 if periodic else n - 1) for n in shape]
    offsets = np.array(
        np.meshgrid(*[np.arange(-m, m + 1) for m in reach], indexing="ij")
    )
    offsets = offsets.reshape(3, -1)
    distance = np.linalg.norm(offsets, axis=0)
    inside = distance <= radius
    points = middle[:, None] + offsets[:, inside]
    distance = distance[inside]
    sizes = np.array(shape)[:, None]
    if periodic:
        points = points % sizes
    else:
        real = np.all((points >= 0) & (points < sizes), axis=0)
        points, distance = points[:, real], distance[real]
    return np.ravel_multi_index(points, shape), distance

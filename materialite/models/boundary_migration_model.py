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

"""Grain boundaries that move by their curvature and by stored energy, in physical units.

Each point holds a fraction of each grain near it. A boundary is about two points wide, with the
profile (1 + tanh(s / a)) / 2 across it (a is the spacing, s the distance). The reaction term of
the sharp phase field [1, 2] makes that profile an equilibrium wherever the boundary sits between
points, so no boundary sticks to the grid. In each step the fractions relax, which moves boundaries
by curvature, and are then multiplied by exp(-2 M E dt / a) and scaled to add to 1, which shifts a
flat boundary by exactly M (E_ahead - E_behind) dt.

[1]: A. Finel, Y. Le Bouar, B. Dabas, B. Appolaire, Y. Yamada, T. Mitsui. Sharp phase field method. Physical Review Letters, 2018, 121:025501. doi: 10.1103/PhysRevLett.121.025501
[2]: A. Dimokrati, Y. Le Bouar, M. Benyoucef, A. Finel. S-PFM model for ideal grain growth. Acta Materialia, 2020, 201:147-157. doi: 10.1016/j.actamat.2020.09.073
"""

import warnings

import numpy as np
from materialite.models import Model
from materialite.models.memory import forget
from materialite.tensor import Scalar
from numba import jit

_SLOTS = 6  # grains that can share a point
_CUT = 1.0e-8  # smaller fractions are dropped
_TANH2 = np.tanh(1.0) ** 2  # the profile is as wide as the spacing
# On the grid, curvature moves a profile this narrow more slowly than it should, by a factor
# that follows from the profile and the 27-point Laplacian
_CURVATURE = (2.0 + 3.0 * (1.0 / np.tanh(1.0) - 1.0) / np.sinh(1.0) ** 2) / 3.0


class BoundaryMigrationModel(Model):
    """Move grain boundaries for a length of time.

    A boundary moves at mobility * (stored energy ahead - stored energy behind -
    boundary_energy * curvature), so a ball of one grain in another, without stored energy, obeys
    R^2 = R0^2 - 4 * mobility * boundary_energy * time. Any consistent units, for example SI, or
    micrometres, seconds and MPa.

    A point that changes grain is a new crystal, without stored energy. So once a boundary has
    moved, there is nothing behind it and all the stored energy ahead drives it on, also where
    the grains on its two sides started with the same. The Material's memory of being deformed
    forgets the point too, so a later simulation starts it without stress or hardening. Other
    fields that describe the old crystal, such as output slip resistances, are not reset.

    Use it for metal of one phase: boundaries pay no attention to phases.

    All boundaries have the same mobility and energy. Grains thinner than about six points shrink
    too fast or vanish, and stored energy differences above 5 * boundary_energy / spacing move
    boundaries too slowly (a warning says so). No grains are nucleated here: see NucleationModel.

    Give orientations per grain (assign_random_orientations(region_label="grain")) so that they
    follow the boundaries.

    Parameters
    ----------
    mobility : float
        Boundary mobility: speed per driving pressure (m^4/(J s) in SI).
    boundary_energy : float
        Energy per area of a grain boundary (J/m^2 in SI).
    time : float
        How long the boundaries move.
    periodic : bool, default False
        Whether the Material repeats itself, as for SmallStrainFFT. Otherwise boundaries meet the
        faces of the Material at right angles. They meet empty points (the field "solid" is 0),
        such as pores, in the same way.

    Examples
    --------
    Anneal for an hour (micrometres and seconds), starting from a field "grain":

    >>> annealing = BoundaryMigrationModel(mobility=0.1, boundary_energy=0.6, time=3600.0)
    >>> annealed = material.run(annealing)
    """

    def __init__(self, mobility, boundary_energy, time, periodic=False):
        if not all(
            np.isfinite(x) and x >= 0 for x in (mobility, boundary_energy, time)
        ):
            raise ValueError("mobility, boundary_energy and time must be 0 or more")
        if boundary_energy == 0:
            raise ValueError(
                "boundary_energy must be more than 0: it holds boundaries together"
            )
        self.mobility = mobility
        self.boundary_energy = boundary_energy
        self.time = time
        self.periodic = periodic

    def run(
        self,
        material,
        grain_label="grain",
        stored_energy_label="stored_energy",
        fractions_label="grain_fractions",
    ):
        """
        Parameters
        ----------
        material : Material
            With a field of grain numbers, 0 or larger. The spacing must be the same along each
            direction in which there is more than one point.
        grain_label : str, default "grain"
            The grain numbers.
        stored_energy_label : str, default "stored_energy"
            Energy per volume at each point, if the field exists, for example of dislocations.
        fractions_label : str, default "grain_fractions"
            Where the boundaries are between the points. Written by this model, and read by the
            next run, so that a run can be split into many short ones. A point whose grain
            number was changed by something else starts afresh.

        Returns
        -------
        Material
            With new grain numbers, grain_fractions, and stored energy that is zero where the
            grain changed.
        """
        self.verify_material(material, [grain_label])
        a, shape, grain = grain_grid(material, grain_label, type(self).__name__)

        fields = material.get_fields()
        has_energy = stored_energy_label in fields
        energy = np.zeros(grain.size)
        if has_energy:
            stored = material.extract(stored_energy_label)
            energy = point_values(material, stored_energy_label)

        solid = self.get_solid(material) > 0

        ids = np.full((grain.size, _SLOTS), -1, np.int64)
        fractions = np.zeros((grain.size, _SLOTS))
        ids[:, 0] = grain
        fractions[:, 0] = 1.0
        if fractions_label in fields:
            kept = np.asarray(material.extract(fractions_label).components)
            same = kept[:, 0].astype(np.int64) == grain
            ids[same] = kept[same, :_SLOTS].astype(np.int64)
            fractions[same] = kept[same, _SLOTS:]

        # How far the boundaries can go in one step of an explicit scheme. Swept points have no
        # stored energy, so differences of it can come to be as large as its largest value
        spread = self.mobility * self.boundary_energy * self.time / (_CURVATURE * a**2)
        push = self.mobility * self.time / a
        contrast = max(energy.max(), 0.0) - min(energy.min(), 0.0)
        if contrast * a > 5.0 * self.boundary_energy:
            warnings.warn(
                f"Stored energy differences of {contrast:.3g} are large for a spacing of {a:.3g}: "
                "boundaries will move too slowly. Use a spacing below "
                f"{5.0 * self.boundary_energy / contrast:.3g}."
            )
        steps = int(max(1, np.ceil(spread / 0.15), np.ceil(push * contrast / 0.25)))

        swept = np.zeros(grain.size, bool)
        carried = np.empty_like(fractions)
        _extend(ids, grain, energy, shape, self.periodic, solid, carried)
        now = (ids, fractions, carried, grain, energy)
        new = tuple(x.copy() for x in now)
        for _ in range(steps):
            _step(now, new, shape, self.periodic, solid, spread / steps, push / steps)
            swept |= new[3] != now[3]
            now, new = new, now
        ids, fractions, _, grain, energy = now

        new_fields = {
            grain_label: grain,
            fractions_label: Scalar(np.hstack([ids.astype(float), fractions]), "ps"),
        }
        if has_energy:
            new_fields[stored_energy_label] = (
                Scalar(energy, "p") if isinstance(stored, Scalar) else energy
            )
        return forget(set_point_fields(material, new_fields), swept)


def grain_grid(material, grain_label, model_name):
    """The spacing, shape and grain numbers of a Material with equally spaced points."""
    spacing = material.spacing[material.dimensions > 1]
    if spacing.size and not np.allclose(spacing, spacing[0], atol=0.0):
        raise ValueError(f"{model_name} needs equal spacing along x, y and z")
    a = float(spacing[0]) if spacing.size else float(material.spacing[0])
    shape = tuple(int(n) for n in material.dimensions)
    grain = material.extract(grain_label)
    grain = np.asarray(getattr(grain, "components", grain))
    if not np.all((grain >= 0) & (grain == np.round(grain))):
        raise ValueError("grain numbers must be whole and not negative")
    return a, shape, grain.astype(np.int64)


def point_values(material, label):
    """The values of a field that is one finite number at each point. A series in time is
    refused: its last output may be from before the end of the simulation."""
    values = material.extract(label)
    values = np.array(getattr(values, "components", values), dtype=float)
    if values.shape != (material.num_points,) or not np.all(np.isfinite(values)):
        raise ValueError(
            f"{label} must be one finite number at each point, at one time"
        )
    return values


def set_point_fields(material, fields):
    """Add fields with a value at each point, replacing any that were given per region."""
    for region, table in list(material._regional_fields.items()):
        for label in fields:
            if label in table.columns and label != region:
                material = material.remove_field(label, in_regional_field=region)
    return material.create_fields(fields)


@jit(nopython=True)
def _neighbors(x, shape, periodic, solid, near):
    """The 27 points around x, itself in the middle. Beyond a face there is the face again, and
    where a point is empty there is x again."""
    nx, ny, nz = shape
    i, j, k = x // (ny * nz), (x // nz) % ny, x % nz
    n = 0
    for di in (-1, 0, 1):
        ii = (i + di) % nx if periodic else min(max(i + di, 0), nx - 1)
        for dj in (-1, 0, 1):
            jj = (j + dj) % ny if periodic else min(max(j + dj, 0), ny - 1)
            for dk in (-1, 0, 1):
                kk = (k + dk) % nz if periodic else min(max(k + dk, 0), nz - 1)
                y = (ii * ny + jj) * nz + kk
                near[n] = y if solid[y] else x
                n += 1


@jit(nopython=True)
def _extend(ids, grain, energy, shape, periodic, solid, carried):
    """The stored energy of each grain at each point that has some of it: the point's own for its
    main grain, and for the others the value carried out from the grain's own points."""
    near = np.empty(27, np.int64)
    for x in range(grain.size):
        for s in range(_SLOTS):
            carried[x, s] = energy[x] if ids[x, s] == grain[x] else np.nan
    changed = True
    while changed:
        changed = False
        found = carried.copy()
        for x in range(grain.size):
            for s in range(_SLOTS):
                if ids[x, s] < 0 or not np.isnan(carried[x, s]):
                    continue
                _neighbors(x, shape, periodic, solid, near)
                total = 0.0
                number = 0
                for y in near:
                    for r in range(_SLOTS):
                        if ids[y, r] == ids[x, s] and not np.isnan(carried[y, r]):
                            total += carried[y, r]
                            number += 1
                if number:
                    found[x, s] = total / number
                    changed = True
        carried[:] = found
    for x in range(grain.size):
        for s in range(_SLOTS):
            if np.isnan(carried[x, s]):
                carried[x, s] = energy[x]


@jit(nopython=True)
def _step(now, new, shape, periodic, solid, spread, push):
    """One time step, from the arrays in now to those in new. spread is mobility * boundary_energy
    * dt / spacing^2 (over _CURVATURE) and push is mobility * dt / spacing."""
    ids, fractions, carried, grain, energy = now
    new_ids, new_fractions, new_carried, new_grain, new_energy = new

    laplacian = np.empty(27)  # weights of the 27-point Laplacian
    n = 0
    for di in (-1, 0, 1):
        for dj in (-1, 0, 1):
            for dk in (-1, 0, 1):
                laplacian[n] = (-128.0, 14.0, 3.0, 1.0)[
                    abs(di) + abs(dj) + abs(dk)
                ] / 30.0
                n += 1

    # The grain that has a point to itself, or -1
    pure = np.empty(grain.size, np.int64)
    for x in range(grain.size):
        pure[x] = ids[x, 0] if ids[x, 1] < 0 else -1

    # For each grain at a point or around it
    size = 27 * _SLOTS
    local = np.empty(size, np.int64)  # its number
    value = np.empty(size)  # its fraction here
    rate = np.empty(size)  # how its fraction relaxes
    stored = np.empty(size)  # its stored energy here
    weight = np.empty(size)
    near = np.empty(27, np.int64)

    for x in range(grain.size):
        _neighbors(x, shape, periodic, solid, near)
        boundary = pure[x] < 0
        for y in near:
            boundary = boundary or pure[y] != pure[x]
        if not (boundary and solid[x]):
            new_ids[x] = ids[x]
            new_fractions[x] = fractions[x]
            new_carried[x] = energy[x]
            new_grain[x] = grain[x]
            new_energy[x] = energy[x]
            continue

        count = 0
        for n in range(27):
            y = near[n]
            for s in range(_SLOTS):
                g = ids[y, s]
                if g < 0:
                    break
                c = 0
                while c < count and local[c] != g:
                    c += 1
                if c == count:
                    local[c] = g
                    value[c] = rate[c] = stored[c] = weight[c] = 0.0
                    count += 1
                fraction = fractions[y, s]
                rate[c] += laplacian[n] * fraction
                if n == 13:
                    value[c] = fraction
                stored[c] += fraction * carried[y, s]
                weight[c] += fraction

        # Relax, keeping the sum of the fractions
        mean = 0.0
        for c in range(count):
            t = 2.0 * value[c] - 1.0
            rate[c] += t * _TANH2 * (1.0 - t * t) / (1.0 - t * t * _TANH2)
            mean += rate[c]
        mean /= count
        for c in range(count):
            value[c] = min(max(value[c] + spread * (rate[c] - mean), 0.0), 1.0)

        # Push by the stored energy
        least = np.inf
        for c in range(count):
            stored[c] /= weight[c]
            least = min(least, stored[c])
        total = 0.0
        for c in range(count):
            value[c] *= np.exp(-2.0 * push * (stored[c] - least))
            total += value[c]

        # Keep the largest fractions, largest first
        kept = 0.0
        number = 0
        for s in range(_SLOTS):
            best = -1
            for c in range(count):
                if value[c] > _CUT * total and (best < 0 or value[c] > value[best]):
                    best = c
            if best < 0:
                break
            new_ids[x, s] = local[best]
            new_fractions[x, s] = value[best]
            new_carried[x, s] = stored[best]
            kept += value[best]
            value[best] = -1.0
            number += 1
        for s in range(_SLOTS):
            if s < number:
                new_fractions[x, s] /= kept
            else:
                new_ids[x, s] = -1
                new_fractions[x, s] = 0.0

        new_grain[x] = new_ids[x, 0]
        # A point that another grain takes is a new crystal
        new_energy[x] = energy[x] if new_grain[x] == grain[x] else 0.0
        new_carried[x, 0] = new_energy[x]

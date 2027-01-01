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

"""Heating deformed metal: its subgrains grow, and with that it softens.

Deformation leaves at each point a stored energy per volume w and subgrains of mean radius R. At
temperature the stored energy pushes the subgrain walls [1],

    dR = mobility * w * dt,

and a wall that sweeps a region releases some of what was stored there, which is the assumption
made here:

    d ln w = -recovery_exponent * d ln R.

So w * R**recovery_exponent stays the same, and R / w grows steadily, as
(1 + recovery_exponent) * mobility * time. Two runs equal one run of their total time, exactly.

A subgrain of radius r at a grain boundary becomes a new grain if r * w > 2 * boundary_energy
[2], and w * R changes as R**(1 - recovery_exponent). So heating brings on recrystallization if
the exponent is below 1, and never does if it is 1 or more: recovery wins.

With an exponent of 0, as for copper, which recovers very little [3], subgrains only grow, and
NucleationModel after it counts more new grains the longer and hotter the metal was kept, as in
[1]. Fitted to one measured critical strain of copper, with the activation energy of boundary
diffusion, the strain at which recrystallization starts then changes with temperature about as
measured, if subgrain_radius is near 1 um (too little at 2 um). Its change with grain size is not
predicted: grain size only enters through the area of boundary, which hardly matters, and through
the stored energy, which our hardening laws don't make depend on it. Recovery exponents above 0
have not been compared with measured softening.

[1]: H. S. Zurob, Y. Brechet, J. Dunlop. Quantitative criterion for recrystallization nucleation in single-phase alloys: prediction of critical strains and incubation times. Acta Materialia, 2006, 54:3983-3990. doi: 10.1016/j.actamat.2006.04.028
[2]: J. E. Bailey, P. B. Hirsch. The recrystallization process in some polycrystalline metals. Proceedings of the Royal Society A, 1962, 267:11-30. doi: 10.1098/rspa.1962.0080
[3]: Y. Brechet, G. Martin. Nucleation problems in metallurgy of the solid state: recent developments and open questions. Comptes Rendus Physique, 2006, 7:959-976. doi: 10.1016/j.crhy.2006.10.014
"""

import numpy as np
from materialite.models import Model
from materialite.models.boundary_migration_model import set_point_fields
from materialite.models.memory import soften
from materialite.tensor import Scalar

_AFTER = "energy_after_recovery"  # tells how much of the stored energy is new since


class RecoveryModel(Model):
    """Keep deformed metal hot for a length of time.

    At each point with stored energy, subgrains grow and the stored energy falls. The field
    subgrain_radius records how far, and NucleationModel starts new grains from it. If the
    Material remembers being deformed (remember=True), later simulations start from the softened
    metal: each rise of a slip resistance or yield stress above its starting value shrinks by the
    square root of the fraction of stored energy that is left.

    Deforming the metal again builds new subgrains of radius subgrain_radius: the next run
    starts from a mean of the old and the new, by the stored energy that came with each. Points
    that melt in a stress simulation keep their record (remove the field subgrain_radius).
    Stresses stay as they are, so relax them with a simulation.

    IsotropicElasticPlastic hardens again as the recovered metal would, and its output
    eq_plastic_strains stays the strain that the metal has seen.

    Parameters
    ----------
    mobility : float
        Mobility of subgrain walls at the temperature: speed per driving pressure (m^4/(J s) in
        SI). It is a fraction of the grain boundary mobility, about 0.3 in copper [1], and has
        the same dependence on temperature.
    time : float
        How long the metal is kept hot.
    subgrain_radius : float
        Mean radius of the subgrains that deformation left (m in SI).
    recovery_exponent : float
        How much stored energy leaves as subgrains grow: 0 for none, as in copper, and 1 if all
        of it sits in the subgrain walls.

    Examples
    --------
    With micrometres, seconds and MPa:

    >>> recovery = RecoveryModel(
    ...     mobility=1.0e-3, time=3600.0, subgrain_radius=1.2, recovery_exponent=0.5
    ... )
    >>> softened = deformed_material.run(recovery)
    """

    def __init__(self, mobility, time, subgrain_radius, recovery_exponent):
        values = (mobility, time, subgrain_radius, recovery_exponent)
        if not all(np.isfinite(x) and x >= 0 for x in values):
            raise ValueError(
                "mobility, time, subgrain_radius and recovery_exponent must be 0 or more"
            )
        if subgrain_radius == 0:
            raise ValueError("subgrain_radius must be more than 0")
        self.mobility = mobility
        self.time = time
        self.subgrain_radius = subgrain_radius
        self.recovery_exponent = recovery_exponent

    def run(self, material, stored_energy_label="stored_energy"):
        """
        Parameters
        ----------
        material : Material
            With a field of stored energy per volume, for example from the constitutive models.
        stored_energy_label : str, default "stored_energy"
            The stored energy.

        Returns
        -------
        Material
            With less stored energy, and the field subgrain_radius (0 where there is no record),
            which the next run and NucleationModel read, so that a heating history can be split
            into many runs.
        """
        self.verify_material(material, [stored_energy_label])
        stored = material.extract(stored_energy_label)
        energy = np.array(getattr(stored, "components", stored), dtype=float)
        if energy.shape != (material.num_points,) or not np.all(np.isfinite(energy)):
            raise ValueError(
                f"{stored_energy_label} must be one finite number at each point, at one time"
            )
        radius = subgrain_radii(material, energy, self.subgrain_radius)

        stores = energy > 0
        power = 1.0 + self.recovery_exponent
        growth = np.ones_like(energy)
        growth[stores] += (
            power * self.mobility * self.time * energy[stores] / radius[stores]
        )
        left = growth ** (-self.recovery_exponent / power)
        energy = energy * left

        new_fields = {
            stored_energy_label: (
                Scalar(energy, "p") if isinstance(stored, Scalar) else energy
            ),
            "subgrain_radius": np.where(stores, radius * growth ** (1 / power), 0.0),
            _AFTER: energy,
        }
        return soften(set_point_fields(material, new_fields), left)


def subgrain_radii(material, energy, default):
    """
    The mean subgrain radius at each point: the default, or where RecoveryModel recorded one,
    that one. Metal deformed since then has new subgrains of the default radius beside the old
    ones, and the radius is their mean, weighted by the stored energy that came with each.
    """
    radius = np.full(energy.shape, float(default))
    fields = material.get_fields()
    if "subgrain_radius" not in fields or _AFTER not in fields:
        return radius
    recorded, after = [
        np.asarray(getattr(x, "components", x), dtype=float)
        for x in (material.extract("subgrain_radius"), material.extract(_AFTER))
    ]
    held = recorded > 0
    old = np.ones_like(energy)
    more = held & (energy > after)
    old[more] = after[more] / energy[more]
    radius[held] += old[held] * (recorded[held] - radius[held])
    return radius

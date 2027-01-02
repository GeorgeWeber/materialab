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

"""
The phase field of damage, for Coupled.

A Material keeps the damage that it has: a later run starts from it, until the metal melts.
With output_times, it has the damage of the last of them, so let them end at end_time.

Given the largest energy H that each point has stored (the field "driving_energy"), the
damage d, from 0 (intact) to 1 (broken), solves [1, 2]

    (Gc / l + 2 H) d - Gc l div(grad d) = 2 H,   d can't decrease

with toughness Gc and length l: the FieldModel of damage that is never stored, conducted
by Gc l, made at the rate 2 H (1 - d) - Gc d / l and irreversible. What the damage does to the stress is up to the
constitutive model, such as Damageable.

Where the field "liquid" is 1, such as from Meltable, there is no crack and none passes
through, as in a pore. Melting is the one thing that heals: what freezes starts without damage.
A point that is partly liquid can crack.

The toughness may be a function of the fields, such as of the temperature, the share that is
liquid, hydrogen from a FieldModel, or a field of the Material that marks grain
boundaries. Metal that is freezing is weak: this is how it cracks while it cools, as in
welding and additive manufacturing. With Damageable, the energy is the largest stored
since the metal was new, whatever the toughness then was: metal that becomes weak again,
as when heated beside a weld, cracks with what it stored before, which overstates it.
Damage that is held does not raise the damage beside it, so once a toughness has risen,
the flanks of an older crack are low.

[1]: B. Bourdin, G.A. Francfort, J.-J. Marigo. Numerical experiments in revisited brittle fracture. J. Mech. Phys. Solids, 2000, 48:797-826. doi: 10.1016/S0022-5096(99)00028-9
[2]: C. Miehe, M. Hofacker, F. Welschinger. A phase field model for rate-independent crack propagation: Robust algorithmic implementation based on operator splits. Comput. Methods Appl. Mech. Engrg., 2010, 199:2765-2778. doi: 10.1016/j.cma.2010.04.011
"""

import warnings

import numpy as np
from materialite.models.field import FieldModel, field_values
from materialite.tensor import Scalar


class _OldTemperature(dict):
    """The fields, which say so when a temperature is read that no model changes."""

    def __getitem__(self, label):
        if label == "temperature":
            warnings.warn(
                'the toughness reads the field "temperature" of the Material, which '
                "stays as it is in this run. To follow the temperature, give it with a "
                "model, such as RecordedTemperature, not as a temperature_history"
            )
        return super().__getitem__(label)


def damage_of(material):
    """The damage of each point of a Material: its field "damage", at the last time if it
    has several, or none."""
    if "damage" not in material.get_fields():
        return np.zeros(material.num_points)
    damage = material.extract("damage")
    damage = np.array(getattr(damage, "components", damage), dtype=float)
    if damage.ndim == 2:
        damage = damage[:, -1]
    if not np.all((damage >= 0) & (damage <= 1)):
        raise ValueError('The field "damage" must have values from 0 to 1.')
    return damage


def heal(material, points):
    """A Material without damage at points, such as those that melted."""
    if "damage" not in material.get_fields():
        return material
    damage = damage_of(material)
    if not np.any(damage[points] > 0):
        return material
    damage[points] = 0.0
    return material.create_fields({"damage": Scalar(damage, "p")})


class Damage(FieldModel):
    """
    A crack field that grows with the energy stored at each point. Use it in Coupled,
    together with a stress solver whose constitutive model is Damageable.

    Parameters
    ----------
    toughness : float, str or function
        Energy to make a crack, per area (N/mm with stresses in MPa and lengths in mm). A
        number, the label of a field of the Material, or a function ``f(fields)`` as in
        FieldModel: ``fields["temperature"]``, ``fields["liquid"]`` or a field of the
        Material, returning one value for each point. A function has to be positive
        where there is something solid. The temperature is that of a model in Coupled,
        such as RecordedTemperature or HeatConduction, not of the temperature_history of
        a solver. A number or field that is 0 marks an empty
        point, such as a pore: no damage there, and none spreads through it. Points where
        the field "solid" is zero are empty too.
    length : float
        Width scale of a crack, in the units of the grid spacing, at least two spacings. It
        is a property of the material, not of the grid: a smaller length makes it stronger.
    max_damage_increment : float, default 0.025
        Largest growth of the damage at any point in one load step. A step that damages
        more is redone shorter, down to the shortest step Coupled takes for this; a
        sudden break can pass it, with a warning.
    tolerance : float, default 2.0e-3
        The damage is settled when it is expected to change by less than this.

    Examples
    --------
    Metal that is weak while it freezes, where liquid films stay on grain boundaries.
    The Material has an array "boundary", 1 there and 0 elsewhere, and the liquid
    fraction of Meltable reaches 0.4 where the solid stops holding together::

        def toughness(fields):
            solid = np.clip(1.0 - fields["liquid"].components / 0.4, 0.0, 1.0)
            weak = 1.0e-6 + 5.0e-3 * solid**2
            return np.where(fields["boundary"] > 0, weak, 5.0e-3)

        Damage(toughness, length=2.0e-5)
    """

    needs = ("driving_energy",)

    def __init__(self, toughness, length, max_damage_increment=0.025, tolerance=2.0e-3):
        super().__init__(
            "damage",
            lambda fields: self._toughness * self.length,
            capacity=0.0,
            source=self._growth,
            tolerance=tolerance,
            max_change=max_damage_increment,
        )
        self.toughness = toughness
        self.length = length
        # Coupled estimates when damage is settled, as for the stress it acts on
        self.tolerances = {"damage": tolerance}

    def start(self, material):
        # A function is asked at each turn, with the fields as they then are
        asked = callable(self.toughness)
        toughness = field_values(material, 1.0 if asked else self.toughness)
        self._pore = np.zeros(material.num_points, bool)
        if "solid" in material.get_fields():  # no crack in a pore, nor through it
            self._pore = ~np.asarray(material.extract("solid") > 0)
            toughness = np.where(self._pore, 0.0, toughness)
        self._toughness = self._toughness_if_solid = toughness
        if not (np.all(toughness >= 0) and np.any(toughness > 0)):
            raise ValueError("toughness can't be negative or zero everywhere")
        if not self.length > 0:
            raise ValueError("length must be positive")
        # damage that the Material already has stays
        self.initial = damage_of(material)
        self._check_units = True
        return super().start(material)

    def change(self, fields, kept):
        """How much damage grew in metal that was there, which max_damage_increment
        limits: melting takes damage away, and what froze in this step had none."""
        growth = np.maximum((fields["damage"] - kept["damage"]).components, 0.0)
        if "liquid" in kept:
            growth = np.where(kept["liquid"].components >= 1.0, 0.0, growth)
        return {"damage": growth}

    def _held(self, damage, given):
        return True

    def iterate(self, fields, settled):
        # A liquid is as empty as a pore to a crack. Elsewhere damage can't decrease
        liquid = np.zeros(self._pore.shape, bool)
        if "liquid" in fields:
            liquid = fields["liquid"].components >= 1.0
        toughness = self._toughness_if_solid
        if callable(self.toughness):
            toughness = self._ask_toughness(fields, liquid)
        self._toughness = np.where(liquid, 0.0, toughness)
        if self._check_units and "_modulus" in fields:
            self._warn_of_units(fields["_modulus"].components)
        self.bounds = (np.where(liquid, 0.0, self._kept), 1.0)
        result = super().iterate(fields, settled)
        if result:  # exactly none in empty points, where the solver's remainder shows
            self._field.components[self._toughness == 0] = 0.0
        return result

    def _ask_toughness(self, fields, liquid):
        """The toughness function at the fields as they are."""
        known = {**self._of_material, **fields}
        if "temperature" in known and "temperature" not in fields:
            known = _OldTemperature(known)
        values = self.toughness(known)
        values = np.asarray(getattr(values, "components", values), dtype=float)
        values = np.broadcast_to(values, self._pore.shape)
        if not np.all(values[~self._pore & ~liquid] > 0):
            raise ValueError(
                "a toughness function must be positive wherever something is solid "
                "(and list Damage after the stress solver)"
            )
        return np.where(self._pore, 0.0, values)

    def _warn_of_units(self, modulus):
        """A crack starts at about 9/16 sqrt(modulus * toughness / (3 * length)). Over
        a tenth of the modulus, the numbers are not in one system of units."""
        modulus = np.broadcast_to(modulus, self._toughness.shape)
        solid = (self._toughness > 0) & (modulus > 0)
        if not np.any(solid):  # all molten: look again when something is solid
            return
        self._check_units = False
        # The weakest point: one that is tough on purpose says nothing about units
        energy = np.min(self._toughness[solid]) / self.length
        modulus = np.median(modulus[solid])
        if energy > 0.1 * modulus:
            strength = 9 / 16 * np.sqrt(modulus * energy / 3)
            warnings.warn(
                f"No crack would start below a stress of about {strength:.2g}, with a "
                f"stiffness of {modulus:.2g}: no solid is that strong. Check the units "
                "of toughness and length (N/mm with mm, MPa m with m, stresses in MPa; "
                "1 N/mm is 0.001 MPa m)."
            )

    def _growth(self, fields):
        """Damage made per volume. Empty points have only a pull to zero."""
        damage = fields["damage"].components
        energy = fields["driving_energy"].components
        empty = self._toughness == 0
        growth = 2.0 * energy * (1.0 - damage) - self._toughness / self.length * damage
        return np.where(empty, -damage, growth)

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
How any constitutive model answers once it is damaged.

The wrapped model sees the strain and answers with the effective stress s, that of its own
material without any damage. The damage d, from 0 (intact) to 1 (broken), lowers it:

    stress = g (s - c) + c,   g = (1 - d)^2 (1 - r) + r
    c = min(I : S : s / (I : S : I), 0) I

c is the part of s that a crack still carries when it is pressed shut: a negative pressure,
taken in the energy of the elastic compliance S, so that the two parts of the energy add up
for any elastic symmetry. r is the stiffness left in a crack. The damage is driven by the
largest energy H that each point has stored [1, 2, 3]:

    H = max over time of (s - c) : S : (s - c) / 2 + beta W - threshold,   H >= 0

with a share beta of the plastic work W. Nothing inside the wrapped model is used: its
plastic strain is the strain minus S : s. The split of the stress follows the idea of [4],
made orthogonal in the elastic energy [5].

[1]: C. Miehe, M. Hofacker, F. Welschinger. A phase field model for rate-independent crack propagation: Robust algorithmic implementation based on operator splits. Comput. Methods Appl. Mech. Engrg., 2010, 199:2765-2778. doi: 10.1016/j.cma.2010.04.011
[2]: B. Bourdin, G.A. Francfort, J.-J. Marigo. Numerical experiments in revisited brittle fracture. J. Mech. Phys. Solids, 2000, 48:797-826. doi: 10.1016/S0022-5096(99)00028-9
[3]: M.J. Borden, T.J.R. Hughes, C.M. Landis, A. Anvari, I.J. Lee. A phase-field formulation for fracture in ductile materials. Comput. Methods Appl. Mech. Engrg., 2016, 312:130-166. doi: 10.1016/j.cma.2016.09.005
[4]: H. Amor, J.-J. Marigo, C. Maurini. Regularized formulation of the variational brittle fracture with unilateral contact: Numerical experiments. J. Mech. Phys. Solids, 2009, 57:1209-1229. doi: 10.1016/j.jmps.2009.04.011
[5]: Q.-C. He, Q. Shao. Closed-form coordinate-free decompositions of the two-dimensional strain and stress for modeling tension-compression dissymmetry. J. Appl. Mech., 2019, 86:031007. doi: 10.1115/1.4042217
"""

import numpy as np
from materialite.models.damage import damage_of
from materialite.models.field import field_values
from materialite.tensor import Order2SymmetricTensor, Order4SymmetricTensor, Scalar

from .wrapper import Wrapper

IDENTITY = Order2SymmetricTensor.identity()


class Damageable(Wrapper):
    """
    A constitutive model that can be damaged: any other one, wrapped.

    Use it like any other constitutive model in SmallStrainFFT. In Coupled, it takes the
    field "damage", such as from Damage, and provides the field "driving_energy". For
    several phases, wrap the Multiphase, not each model in it.

    It continues a Material that remembers, whether the earlier run had Damageable or only
    the model inside it, and starts from the damage that the Material has. Properties of the
    model may depend on temperature. It stacks with Meltable in either order.

    Where a load is given as a stress, a broken body still carries it, on the little
    stiffness left in the crack: watch the strain.

    Parameters
    ----------
    model
        The constitutive model of the intact material, such as Elastic, ElasticViscoplastic
        or Multiphase.
    plastic_fraction : float or str, default 0.0
        Share of the plastic work that drives the damage. A number, or the label of a
        field of the Material.
    threshold : float or str, default 0.0
        Stored energy per volume (in units of stress) below which nothing is damaged.
        A number, or the label of a field of the Material.
    residual_stiffness : float, default 1.0e-3
        Share of the stiffness left in a crack, so that it can be solved.
    """

    def __init__(
        self, model, plastic_fraction=0.0, threshold=0.0, residual_stiffness=1.0e-3
    ):
        super().__init__(model)
        self.plastic_fraction = plastic_fraction
        self.threshold = threshold
        self.residual_stiffness = residual_stiffness
        self._fraction, self._threshold = plastic_fraction, threshold

    def set_material(self, material):
        self._damage_at_start = damage_of(material)
        self._fraction, self._threshold = (
            Scalar(field_values(material, v), "p") if isinstance(v, str) else v
            for v in (self.plastic_fraction, self.threshold)
        )
        if hasattr(self.model, "set_material"):
            self.model.set_material(material)

    def initialize(self, orientations):
        stiffness = self.model.initialize(orientations)
        num_points = self._num_points = len(orientations)
        if "p" not in stiffness.dims_str:
            stiffness = stiffness.repeat(num_points)
        self._set_stiffness(stiffness)
        zero = Scalar(np.zeros(num_points), "p")
        zero_tensor = Order2SymmetricTensor.zero().repeat(num_points)
        self.damage = Scalar(getattr(self, "_damage_at_start", zero.components), "p")
        # What is kept from one load step to the next. "unknown" marks points whose
        # plastic strain and stress before this run are not known
        self._kept = dict(
            history=zero,
            plastic_work=zero,
            plastic_strain=zero_tensor,
            effective_stress=zero_tensor,
            unknown=np.zeros(num_points, bool),
            anchor=None,
        )
        self._anchor = None
        self._closed = self._history_now = None
        return stiffness

    def _set_stiffness(self, stiffness):
        # A pore has no stiffness, and here no compliance: it stores nothing
        empty = stiffness.norm.apply(lambda n: 1.0 * (n == 0.0))
        self._compliance = (1.0 - empty) * (
            stiffness + empty * Order4SymmetricTensor.identity()
        ).inv
        self._volume = self._compliance @ IDENTITY  # S : I
        self._modulus = stiffness.norm / 3.0  # about Young's modulus, for Damage
        self._bulk = IDENTITY * self._volume + empty  # I : S : I

    def reorient(self, orientations, keep_strain=True):
        """Turn the lattice of the model inside, whose stiffness turns with it."""
        self.model.reorient(orientations, keep_strain)
        self._set_stiffness(self.model.stiffness_now())
        self._closed = self._history_now = None

    def get_own_memory(self):
        """The history, plastic work, plastic strain and effective stress of each point."""
        kept = self._kept
        unknown = np.where(kept["unknown"], np.nan, 0.0)[:, np.newaxis]
        return [
            kept["history"].components + unknown[:, 0],
            kept["plastic_work"].components + unknown[:, 0],
            kept["plastic_strain"].components + unknown,
            kept["effective_stress"].components + unknown,
        ]

    def set_own_memory(self, memory):
        """Start from the arrays of get_own_memory, side by side. NaN where an earlier run
        had no Damageable: then nothing was stored, and no plastic work counts."""
        unknown = np.isnan(memory[:, 0])
        memory = np.nan_to_num(memory.astype(float))
        history, work, plastic_strain, stress = np.split(memory, [1, 2, 8], axis=1)
        self._kept.update(
            history=Scalar(history[:, 0], "p"),
            plastic_work=Scalar(work[:, 0], "p"),
            plastic_strain=Order2SymmetricTensor(plastic_strain, "p"),
            effective_stress=Order2SymmetricTensor(stress, "p"),
            unknown=unknown,
        )

    def begin_step(self):
        """A new try at a load step, from what was kept."""
        if hasattr(self.model, "begin_step"):
            self.model.begin_step()
        self._anchor = self._kept["anchor"]
        self._closed = self._history_now = None

    def calculate_stress_and_tangent(self, strain, guess_stress, time_increment):
        # The wrapped model needs a guess of the effective stress. Undoing the damage of
        # the solver's guess would divide by almost nothing in a crack, so go on from the
        # last one solved
        if self._anchor is None:
            guess = guess_stress
        else:
            last_strain, last_stress, last_tangent = self._anchor
            guess = last_stress + last_tangent @ (strain - last_strain)
        stress, tangent, iterations = self.model.calculate_stress_and_tangent(
            strain, guess, time_increment
        )
        if not iterations:
            return stress, tangent, iterations
        self._anchor = (strain, stress, tangent)
        self._closed = self._history_now = None
        return (*self._degraded(), iterations)

    def receive(self, fields):
        """
        Take the damage. Returns the stress and tangent of the last strain with it, or
        None if nothing changed.
        """
        # A wrapper inside may take fields too, and then has a new answer
        inside = getattr(self.model, "receive", None)
        answer = None if inside is None else inside(fields)
        if answer is not None:
            self._anchor = (self._anchor[0], *answer)
            self._closed = self._history_now = None
        damage = fields.get("damage")
        if damage is None or np.array_equal(damage.components, self.damage.components):
            if answer is None:
                return None
        else:
            self.damage = damage
        return None if self._anchor is None else self._degraded()

    def send(self):
        """The fields that this model provides to the others."""
        history = self._kept["history"]
        if self._anchor is not None:
            history = self._history()[0]
        return {
            **getattr(self.model, "send", dict)(),
            "driving_energy": history,
            "_modulus": self._modulus,
        }

    @property
    def softened(self):
        """True if the stiffness varies so much that the solver should precondition."""
        return self.damage.components.max() > 0.2 or getattr(
            self.model, "softened", False
        )

    def forget(self, points):
        """New material has no damage and has stored nothing."""
        kept = Scalar(1.0 - points, "p")
        self.damage = self.damage * kept
        if self._kept["anchor"] is not None:
            strain, stress, tangent = self._kept["anchor"]
            self._kept["anchor"] = self._anchor = (
                strain * kept,
                stress * kept,
                tangent,
            )
        self._closed = self._history_now = None
        super().forget(points)

    def update_state_variables(self):
        history, plastic_work, plastic_strain = self._history()
        self._kept = dict(
            history=history,
            plastic_work=plastic_work,
            plastic_strain=plastic_strain,
            effective_stress=self._anchor[1],
            unknown=np.zeros(self._num_points, bool),
            anchor=self._anchor,
        )
        self.model.update_state_variables()

    def set_temperature(self, temperature):
        set_temperature = getattr(self.model, "set_temperature", None)
        if set_temperature is None or not set_temperature(temperature):
            return False
        # The energy and the plastic strain are reckoned with the stiffness of now
        self._set_stiffness(self.model.stiffness_now())
        self._closed = self._history_now = None
        return True

    def _pressure(self, stress):
        """I : S : stress / (I : S : I) where negative, else zero."""
        return (stress * self._volume / self._bulk).apply(lambda c: np.minimum(c, 0.0))

    def _history(self):
        """History and plastic work up to the strain solved last, and its plastic strain."""
        if self._history_now is None:
            strain, stress, _ = self._anchor
            kept = self._kept
            open_stress = stress - self._pressure(stress) * IDENTITY
            energy = 0.5 * (open_stress * (self._compliance @ open_stress))
            plastic_strain = strain - self._compliance @ stress
            last_plastic_strain = kept["plastic_strain"]
            last_stress = kept["effective_stress"]
            unknown = kept["unknown"]
            if np.any(unknown):
                # No plastic work counts in the step that finds them out
                last_plastic_strain = last_plastic_strain.copy()
                last_plastic_strain.components[unknown] = plastic_strain.components[
                    unknown
                ]
            # Trapezoid rule: the stress at the end of the step alone would move the
            # onset of damage with the step length
            middle = 0.5 * (stress + last_stress)
            work = kept["plastic_work"] + (
                middle * (plastic_strain - last_plastic_strain)
            ).apply(lambda w: np.maximum(w, 0.0))
            history = _larger(
                kept["history"], energy + self._fraction * work - self._threshold
            )
            self._history_now = history, work, plastic_strain
        return self._history_now

    def _degraded(self):
        """Stress and tangent of the last strain, with the damage as it is now."""
        _, stress, tangent = self._anchor
        if self._closed is None:  # the part that damage does not lower
            self._closed = self._closed_part(stress, tangent)
        closed, closed_tangent = self._closed
        g = (1.0 - self.damage) ** 2 * (1.0 - self.residual_stiffness) + (
            self.residual_stiffness
        )
        return (
            g * (stress - closed) + closed,
            g * (tangent - closed_tangent) + closed_tangent,
        )

    def _closed_part(self, stress, tangent):
        """c and dc / dstrain, made symmetric (it is when plastic flow keeps volume)."""
        pressure = self._pressure(stress)
        shut = pressure.apply(lambda c: 1.0 * (c < 0.0))
        row = tangent @ self._volume / self._bulk
        closed_tangent = shut * (0.5 * (IDENTITY.outer(row) + row.outer(IDENTITY)))
        return pressure * IDENTITY, closed_tangent


def _larger(first, second):
    return Scalar(np.maximum(first.components, second.components), first.dims_str)

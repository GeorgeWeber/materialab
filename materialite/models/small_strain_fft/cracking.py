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
Fracture for any constitutive model: a phase field of damage that evolves with the stress.

The wrapped model sees the strain and answers with the effective stress s, that of its own
material without any damage. The damage d, from 0 (intact) to 1 (broken), lowers it:

    stress = g (s - c) + c,   g = (1 - d)^2 (1 - r) + r
    c = min(I : S : s / (I : S : I), 0) I

c is the part of s that a crack still carries when it is pressed shut: a negative pressure,
taken in the energy of the elastic compliance S, so that the two parts of the energy add up
for any elastic symmetry. r is the stiffness left in a crack. The damage follows the largest
energy H that each point has stored [1, 2, 3]:

    (Gc / l + 2 H) d - Gc l div(grad d) = 2 H,   d can't decrease
    H = max over time of (s - c) : S : (s - c) / 2 + beta W - threshold,   H >= 0

with toughness Gc, length l, and a share beta of the plastic work W. Nothing inside the
wrapped model is used: its plastic strain is the strain minus S : s.

The split of the stress follows the idea of [4], made orthogonal in the elastic energy [5].
FFT solvers for such models are established, e.g. [6].

[1]: B. Bourdin, G.A. Francfort, J.-J. Marigo. Numerical experiments in revisited brittle fracture. J. Mech. Phys. Solids, 2000, 48:797-826. doi: 10.1016/S0022-5096(99)00028-9
[2]: C. Miehe, M. Hofacker, F. Welschinger. A phase field model for rate-independent crack propagation: Robust algorithmic implementation based on operator splits. Comput. Methods Appl. Mech. Engrg., 2010, 199:2765-2778. doi: 10.1016/j.cma.2010.04.011
[3]: M.J. Borden, T.J.R. Hughes, C.M. Landis, A. Anvari, I.J. Lee. A phase-field formulation for fracture in ductile materials. Comput. Methods Appl. Mech. Engrg., 2016, 312:130-166. doi: 10.1016/j.cma.2016.09.005
[4]: H. Amor, J.-J. Marigo, C. Maurini. Regularized formulation of the variational brittle fracture with unilateral contact: Numerical experiments. J. Mech. Phys. Solids, 2009, 57:1209-1229. doi: 10.1016/j.jmps.2009.04.011
[5]: Q.-C. He, Q. Shao. Closed-form coordinate-free decompositions of the two-dimensional strain and stress for modeling tension-compression dissymmetry. J. Appl. Mech., 2019, 86:031007. doi: 10.1115/1.4042217
[6]: Y. Chen, D. Vasiukov, L. Gelebart, C.H. Park. A FFT solver for variational phase-field modeling of brittle fracture. Comput. Methods Appl. Mech. Engrg., 2019, 349:167-190. doi: 10.1016/j.cma.2019.02.017
"""

import numpy as np
from materialite.models.small_strain_fft.field import solve_field
from materialite.tensor import Order2SymmetricTensor, Order4SymmetricTensor, Scalar

# Damage is settled when it is expected to change by less than this
_DAMAGE_TOLERANCE = 2.0e-3


class Cracking:
    """
    A constitutive model that can crack: any other one, with damage.

    Use it like any other constitutive model in SmallStrainFFT. The Material gets the field
    "damage", from 0 (intact) to 1 (broken).

    Too long a load step can give a wrong crack that satisfies the equations, so a step in
    which the damage grows by more than max_damage_increment is redone shorter. Give a
    small initial_time_increment all the same, and compare with a smaller one.

    Parameters
    ----------
    model
        The constitutive model of the intact material, such as Elastic, ElasticViscoplastic
        or Multiphase.
    toughness : float or str
        Energy to make a crack, per area (N/mm with stresses in MPa and lengths in mm). A
        number, or the label of a field of the Material.
    length : float
        Width scale of a crack, in the units of the grid spacing, at least two spacings. It
        is a property of the material, not of the grid: a smaller length makes it stronger.
    plastic_fraction : float, default 0.0
        Share of the plastic work that drives the crack.
    threshold : float, default 0.0
        Stored energy per volume (in units of stress) below which nothing is damaged.
    max_damage_increment : float, default 0.025
        Largest growth of the damage at any point in one load step.
    residual_stiffness : float, default 1.0e-3
        Share of the stiffness left in a crack, so that it can be solved.

    Examples
    --------
    ::

        constitutive_model = Cracking(elastic_model, toughness=0.5, length=0.04)
        material = material.run(SmallStrainFFT(..., constitutive_model=constitutive_model))
        material.plot("damage")
    """

    def __init__(
        self,
        model,
        toughness,
        length,
        plastic_fraction=0.0,
        threshold=0.0,
        max_damage_increment=0.025,
        residual_stiffness=1.0e-3,
    ):
        self.model = model
        self.toughness = toughness
        self.length = length
        self.plastic_fraction = plastic_fraction
        self.threshold = threshold
        self.max_damage_increment = max_damage_increment
        self.residual_stiffness = residual_stiffness
        self._dimensions = None

    def set_material(self, material):
        """Take the grid, and the toughness if it is a field."""
        self._dimensions = material.dimensions
        self._spacing = material.spacing
        toughness = self.toughness
        if isinstance(toughness, str):
            toughness = material.extract(toughness)
            toughness = getattr(toughness, "components", toughness)
        self._toughness = np.broadcast_to(
            np.asarray(toughness, dtype=float), material.num_points
        )
        if not (np.all(self._toughness > 0) and self.length > 0):
            raise ValueError("toughness and length must be positive")
        if hasattr(self.model, "set_material"):
            self.model.set_material(material)

    def initialize(self, orientations):
        if self._dimensions is None:
            raise ValueError(
                "Cracking needs the grid of a Material: use it in SmallStrainFFT"
            )
        stiffness = self.model.initialize(orientations)
        num_points = len(orientations)
        if "p" not in stiffness.dims_str:
            stiffness = stiffness.repeat(num_points)
        self._compliance = np.broadcast_to(stiffness.inv.components, (num_points, 6, 6))
        self._volume = self._compliance[:, :, :3].sum(axis=2)  # S : I
        self._bulk = self._volume[:, :3].sum(axis=1)  # I : S : I
        self.damage = np.zeros(num_points)
        # What is kept from one load step to the next
        self._accepted = dict(
            damage=self.damage,
            history=np.zeros(num_points),
            plastic_work=np.zeros(num_points),
            plastic_strain=np.zeros((num_points, 6)),
            effective_stress=np.zeros((num_points, 6)),
            anchor=None,
        )
        self._time_increment = None
        self._strain = self._anchor = None
        return stiffness

    def calculate_stress_and_tangent(self, strain, guess_stress, time_increment):
        if time_increment != self._time_increment:  # a new try at a load step
            self._time_increment = time_increment
            self._anchor = self._accepted["anchor"]
            self._changes = []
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
        return (*self._damaged(), iterations)

    def update_fields(self, time_increment):
        """
        Solve for the damage, given the stresses computed last. Returns the stress and
        tangent with that damage, how far the damage still is from settled, and its growth
        in this load step (both as multiples of what is accepted).
        """
        history, _, _ = self._driving_force()
        accepted = self._accepted["damage"]
        source = 2.0 * history
        damage = solve_field(
            self._toughness / self.length + source,
            self._toughness * self.length,
            source,
            self._dimensions,
            self._spacing,
            guess=self.damage,
        )
        damage = np.clip(damage, accepted, 1.0)
        change = np.max(np.abs(damage - self.damage))
        self.damage = damage
        # A small change doesn't mean settled: a crack can creep on for many iterations.
        # Estimate what is left if the changes keep shrinking as they did lately
        self._changes.append(change)
        remaining = change
        if len(self._changes) > 3 and change > 1.0e-12:
            ratio = (change / max(self._changes[-4], 1.0e-300)) ** (1.0 / 3.0)
            remaining = change / (1.0 - min(ratio, 0.98))
        growth = np.max(damage - accepted) / self.max_damage_increment
        return (*self._damaged(), remaining / _DAMAGE_TOLERANCE, growth)

    @property
    def softened(self):
        """True if the stiffness varies so much that the solver should precondition."""
        return self.damage.max() > 0.2

    def update_state_variables(self):
        history, plastic_work, plastic_strain = self._driving_force()
        self._accepted = dict(
            damage=self.damage,
            history=history,
            plastic_work=plastic_work,
            plastic_strain=plastic_strain,
            effective_stress=self._anchor[1].components,
            anchor=self._anchor,
        )
        self._time_increment = None
        self.model.update_state_variables()

    def calculate_thermal_strain(self, temperature_increment):
        return self.model.calculate_thermal_strain(temperature_increment)

    def postprocess(self, output_variables=None):
        outputs = self.model.postprocess(self._others(output_variables))
        outputs["damage"] = Scalar(self.damage, "p")
        return outputs

    def generate_outputs(self, output_variables=None):
        outputs = self.model.generate_outputs(self._others(output_variables))
        outputs["damage"] = Scalar(self.damage.copy(), "p")
        return outputs

    @staticmethod
    def _others(output_variables):
        if output_variables is None:
            return None
        return [v for v in output_variables if v != "damage"]

    def _pressure(self, stress):
        """I : S : stress / (I : S : I) where negative, else zero, at each point."""
        pressure = np.einsum("pm, pm -> p", stress, self._volume) / self._bulk
        return np.minimum(pressure, 0.0)

    def _driving_force(self):
        """History and plastic work up to the strain solved last, and its plastic strain."""
        strain, stress, _ = self._anchor
        stress = stress.components
        accepted = self._accepted
        elastic_strain = np.einsum("pmn, pn -> pm", self._compliance, stress)
        closed = self._pressure(stress)
        open_stress = stress.copy()
        open_stress[:, :3] -= closed[:, None]
        open_strain = elastic_strain - closed[:, None] * self._volume
        energy = 0.5 * np.einsum("pm, pm -> p", open_stress, open_strain)
        plastic_strain = strain.components - elastic_strain
        # Trapezoid rule: the stress at the end of the step alone would move the onset of
        # damage with the step length
        middle = 0.5 * (stress + accepted["effective_stress"])
        increment = plastic_strain - accepted["plastic_strain"]
        work = accepted["plastic_work"] + np.maximum(
            np.einsum("pm, pm -> p", middle, increment), 0.0
        )
        history = np.maximum(
            accepted["history"],
            energy + self.plastic_fraction * work - self.threshold,
        )
        return history, work, plastic_strain

    def _damaged(self):
        """Stress and tangent of the last solve, with the damage as it is now."""
        _, stress, tangent = self._anchor
        stress = stress.components
        num_points = len(stress)
        intact = (1.0 - self.damage) ** 2 * (1.0 - self.residual_stiffness)
        g = intact + self.residual_stiffness
        closed = self._pressure(stress)
        damaged = g[:, None] * stress
        damaged[:, :3] += ((1.0 - g) * closed)[:, None]
        tangent = np.broadcast_to(tangent.components, (num_points, 6, 6))
        damaged_tangent = g[:, None, None] * tangent
        # A closed crack keeps the stiffness of that pressure: add (1 - g) dc / dstrain,
        # made symmetric (it already is when plastic flow keeps the volume)
        shut = np.flatnonzero(closed < 0.0)
        row = np.einsum("pm, pmn -> pn", self._volume[shut], tangent[shut])
        row *= (0.5 * (1.0 - g[shut]) / self._bulk[shut])[:, None]
        kept = damaged_tangent[shut]
        kept[:, :3, :] += row[:, None, :]
        kept[:, :, :3] += row[:, :, None]
        damaged_tangent[shut] = kept
        return (
            Order2SymmetricTensor(damaged, "p"),
            Order4SymmetricTensor(damaged_tangent, "p"),
        )

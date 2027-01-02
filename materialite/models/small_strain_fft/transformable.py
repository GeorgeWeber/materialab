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
Crystals that turn into a new lattice under stress: twins and martensite, with any
constitutive model.

Each point holds shares f_a of lattices a (a = 0 the crystal as it was, then the
variants), none negative, together one. Lattice a has a shape strain E_a, the strain it
takes on free of stress (E_0 = 0), and a stored energy p_a (p_0 = 0). The constitutive
model sees the strain without the shape change,

    stress = model(strain - sum f_a E_a),

so that any model serves. Turning a volume from lattice a into lattice b releases,
for each volume turned,

    G_ab = stress : (E_b - E_a) - (p_b - p_a) - (H s_b - H s_a),

where H is the hardening and s_a is 0 for a = 0 and the share turned, 1 - f_0,
otherwise. One rule decides what happens: volume turns from a to b while G_ab exceeds
what turning it costs, and no more turns than a holds.

Over a load step, that rule is the minimum, over all allowed shares, of elastic energy
+ stored energy + hardening energy + the cost of what turned [1]. It has no rate: the
shares stay between 0 and 1 exactly, and a loop that unloads comes back. With one cost
this gives twins, which form under one sense of the shear only, and come back under the
other. With a stored energy above the cost, the crystal comes back on unloading
(pseudoelasticity); below it, it stays turned until heating raises the energy (shape
memory).

The shares are found point by point, by an active set method for the model linearized
at the last strain, repeated until the model agrees.

[1]: A. Mielke, F. Theil, V.I. Levitas. A variational formulation of rate-independent
phase transformations using an extremum principle. Arch. Ration. Mech. Anal., 2002,
162:137-177. doi: 10.1007/s002050200194
"""

import zlib

import numpy as np

from materialite.models.field import field_values
from materialite.tensor import (
    Order2SymmetricTensor,
    Order4SymmetricTensor,
    Orientation,
    Scalar,
)

from .temperature_dependence import PropertyTable
from .wrapper import Wrapper

# What the model's stress may be off, as a fraction, once the shares are accepted
_TOLERANCE = 1.0e-4
_MAX_ITERATIONS = 60
# How far a share moves the first time the model is asked again, and how fast that grows
_FIRST_MOVE, _GROWTH = 0.01, 1.5
# After a try at a step has failed, the tangent keeps this much stiffness where turning
# alone would leave none, as on the flat part of a loop without hardening, which stress
# control could not cross otherwise. Always keeping it would slow other runs down
_TANGENT_FLOOR = 1.0e-3
# How far past a half a share has to go before the lattice turns back
_MARGIN = 0.05


class Transformable(Wrapper):
    """
    A constitutive model whose crystal can turn into new lattices under stress: any
    other one, wrapped.

    Use it like any other constitutive model in SmallStrainFFT. The strain of turning
    is taken from the strain that the wrapped model sees, so a crystal plasticity model
    slips as before in the part that has not turned. Once more than half of a point has
    turned, the wrapped model works in the lattice of the largest variant there (its
    slip systems and stiffness turned with it), and back in the crystal's own once
    less than 0.45 has.

    The wrapped model describes both lattices: a new phase with its own stiffness or
    slip systems is not covered, nor is twinning inside a twin. Turning has no length
    or time of its own. The strains are small: a twinning shear of 0.13 is at the edge
    of that. When a lattice turns, thermal strain that it has already taken stays as it
    was, an eigenstrain stays in the axes of the crystal before turning, and lattice
    bending (burgers_vector) isn't followed, so the two don't go together.

    A Material that remembers (remember=True) keeps what has turned, and the next run
    starts from it. Once something has turned, that run needs Transformable with the
    same variants. A Damageable or Meltable model goes inside:
    Transformable(Damageable(model), variants, cost). Points with different crystals,
    as with Multiphase, can have different costs, and np.inf for none.
    stress_error_tolerance doesn't work with Transformable yet.

    Results, as fields of the Material: "transformed_fraction", the share of each point
    that has turned; "variant", the number of the variant whose lattice it is in (0 for
    the crystal's own, 1 for the first variant); "lattice_orientation". Ask for
    "variant_fractions" and "transformation_strain" in output_variables.

    Parameters
    ----------
    model
        The constitutive model of the crystal, such as Elastic, ElasticViscoplastic,
        IsotropicElasticPlastic, FlowModel or Multiphase.
    variants : Variants
        The lattices that the crystal can turn into.
    cost : float, array-like or str
        The energy per volume that turning costs, in units of stress: a number, one for
        each variant, or the label of a field of the Material. A twin that forms at the
        resolved shear stress tau has cost = tau * twinning shear. np.inf: no turning.
    energy : float, array-like or function, default 0.0
        The free energy per volume of a variant less that of the crystal as it was,
        both free of stress: a number, one for each variant, or a function of
        temperature (one number) that returns either. Positive: without stress the
        crystal goes back to what it was. The temperature comes as for other models,
        from temperature_history or the field "temperature".
    hardening : float, default 0.0
        How much the cost of turning rises as the share turned goes from 0 to 1.
    reversible : bool, default True
        If False, what has turned stays, as in TRIP steels.
    turn_lattice : bool, default True
        Whether the wrapped model works in the variant's lattice once it holds most of
        a point. It matters only if the variants have rotations.

    Examples
    --------
    Magnesium that slips and twins::

        twins = Variants.twin(
            plane=[1, 0, -1, 2],
            direction=[-1, 0, 1, 1],
            shear=0.129,
            symmetry="hexagonal",
            c_over_a=1.624,
        )
        model = Transformable(crystal_plasticity_model, twins, cost=0.129 * 15.0)

    A shape memory alloy whose martensite is stable below 250 K::

        def energy(temperature):
            return 0.2 * (temperature - 250.0)

        model = Transformable(Elastic(stiffness), martensite, cost=5.0, energy=energy)
    """

    # It turns the lattice of the models inside, which the others have to hear of
    goes_outside = True

    def __init__(
        self,
        model,
        variants,
        cost,
        energy=0.0,
        hardening=0.0,
        reversible=True,
        turn_lattice=True,
    ):
        super().__init__(model)
        self.variants = variants
        self.cost = cost
        self.energy = energy
        self.hardening = hardening
        self.reversible = reversible
        self.turn_lattice = turn_lattice
        if not isinstance(cost, str):
            self._check_cost(self._for_each_variant(cost, "cost"))
        if not hardening >= 0.0:
            raise ValueError("hardening must not be negative")
        self._table = None
        if callable(energy):

            def values(temperature):
                found = energy(temperature)
                if not hasattr(found, "dims_str") and np.ndim(found):
                    found = Scalar(self._for_each_variant(found, "energy"), "v")
                return found

            self._table = PropertyTable(values, "energy")
        elif not np.all(np.isfinite(self._for_each_variant(energy, "energy"))):
            raise ValueError("energy must be finite")
        rotations = variants.rotations.rotation_matrix
        self._turns = turn_lattice and not np.allclose(rotations, np.eye(3))
        self._empty = None

    def _for_each_variant(self, value, name):
        """value as an array: one number, or one for each variant."""
        value = np.asarray(value, dtype=float)
        if value.shape not in [(), (len(self.variants),)]:
            raise ValueError(
                f"{name} must be one number, or one for each of the "
                f"{len(self.variants)} variants"
            )
        return value

    def _check_cost(self, cost):
        if not np.all(cost >= 0.0):
            raise ValueError("cost must not be negative")

    def _cost_field(self, material, label):
        """A cost for each point, or for each point and variant, from a field."""
        field = material.extract(label)
        values = np.asarray(getattr(field, "components", field), dtype=float)
        dims = getattr(field, "dims_str", "pv" if values.ndim == 2 else "p")
        if dims != "pv":
            return field_values(material, label)[:, np.newaxis]
        if values.shape[1] != len(self.variants):
            raise ValueError(
                f"the field '{label}' needs one cost for each of the "
                f"{len(self.variants)} variants"
            )
        return values

    def set_material(self, material):
        if isinstance(self.cost, str):
            self._cost_of_points = self._cost_field(material, self.cost)
            self._check_cost(self._cost_of_points)
        # A pore has nothing that could turn
        self._empty = None
        if "solid" in material.get_fields():
            solid = material.extract("solid")
            self._empty = np.asarray(getattr(solid, "components", solid)) == 0.0
        if hasattr(self.model, "set_material"):
            self.model.set_material(material)

    def initialize(self, orientations):
        if self._turns and not hasattr(self.model, "reorient"):
            raise ValueError(
                f"{type(self.model).__name__} can't turn its lattice: it has no method "
                "'reorient'. Pass turn_lattice=False."
            )
        if self._turns and _bends(self.model):
            raise ValueError(
                "lattice bending (burgers_vector) isn't followed when a lattice turns. "
                "Pass turn_lattice=False, or leave out the burgers_vector."
            )
        stiffness = self.model.initialize(orientations)
        num_points = self._num_points = len(orientations)
        num_variants = len(self.variants)
        # Shape strains of the parent (none) and each variant, in the sample's axes
        strains = self.variants.shape_strains.rotate(orientations).reorder("pv")
        self._strains = np.zeros((num_points, num_variants + 1, 6))
        self._strains[:, 1:] = strains.components
        # How large the shape strains are, to compare stresses with costs
        self._size = np.linalg.norm(self._strains, axis=2).max(axis=1)
        self._size[self._size == 0.0] = 1.0

        cost = self._cost_of_points if isinstance(self.cost, str) else self.cost
        self._costs = np.zeros((num_points, num_variants + 1))
        self._costs[:, 1:] = cost
        if self._empty is not None:
            self._costs[self._empty, 1:] = np.inf

        self._orientations = orientations
        self._temperature = None
        shares = np.zeros((num_points, num_variants + 1))
        shares[:, 0] = 1.0
        self._old_shares = shares
        self._shares = shares.copy()
        self._lattice = np.zeros(num_points, int)
        # The last strain without the shape change, and the model's answer to it
        self._anchor = None
        self._last = None
        # A try at a load step that has not been kept
        self._trying = self._failed = False
        return stiffness

    @property
    def depends_on_temperature(self):
        return self._table is not None or getattr(
            self.model, "depends_on_temperature", False
        )

    def set_temperature(self, temperature):
        self._temperature = np.array(
            np.broadcast_to(temperature.components, self._num_points), dtype=float
        )
        inner = getattr(self.model, "set_temperature", None)
        dependent = False if inner is None else inner(temperature)
        return bool(dependent) or self._table is not None

    def calculate_thermal_strain(self, temperature_increment):
        # A temperature that only drives the transformation needs no expansion
        if self._table is not None and not getattr(
            self.model, "has_thermal_expansion", True
        ):
            return Order2SymmetricTensor.zero().repeat(self._num_points)
        return self.model.calculate_thermal_strain(temperature_increment)

    def _stored_energy(self):
        """p_a of each point and lattice."""
        energy = np.zeros((self._num_points, len(self.variants) + 1))
        if self._table is None:
            energy[:, 1:] = self.energy
        else:
            if self._temperature is None:
                raise ValueError(
                    "Transformable has an energy that depends on temperature, but no "
                    "temperature. Give the solver a temperature_history, or run it "
                    'with a model that has a "temperature" field.'
                )
            values = self._table(self._temperature).components
            energy[:, 1:] = values if values.ndim == 2 else values[:, np.newaxis]
        return energy

    def begin_step(self):
        """A new try at a load step, from what was kept."""
        if hasattr(self.model, "begin_step"):
            self.model.begin_step()
        self._shares = self._old_shares.copy()
        self._failed, self._trying = self._trying, True

    def calculate_stress_and_tangent(self, strain, guess_stress, time_increment):
        self._last = (strain, guess_stress, time_increment)
        strains, hardening = self._strains, self.hardening
        old_shares = self._old_shares
        stored = self._stored_energy()
        lower = np.zeros_like(old_shares)
        upper = np.ones_like(old_shares)
        if not self.reversible:
            lower[:, 1:] = old_shares[:, 1:]
        cost = self._costs.copy()
        never = ~np.isfinite(cost)
        lower[never] = upper[never] = old_shares[never]
        cost[never] = 0.0
        total = strain.components

        def shape(shares):
            return np.einsum("pa,pam->pm", shares, strains)

        def solve(shares, stress, stiffness):
            """
            The shares that the rule gives if the stress goes on as the model's
            stiffness says, and the stress and curvature that go with that.
            """
            strain_stiffness = np.einsum("pam,pmn->pan", strains, stiffness)
            curvature = np.einsum("pan,pbn->pab", strain_stiffness, strains)
            curvature[:, 1:, 1:] += hardening
            slope = stored - np.einsum("pam,pm->pa", strains, stress)
            slope[:, 1:] += hardening * (1.0 - shares[:, :1])
            size = np.linalg.norm(stress, axis=1)
            tolerance = 1.0e-9 * (size * self._size + cost.max(axis=1)) + 1.0e-14
            new, left = _solve_shares(
                shares, old_shares, slope, curvature, cost, lower, upper, tolerance
            )
            change = np.einsum("pmn,pn->pm", stiffness, shape(new - shares))
            return new, None if left else stress - change, strain_stiffness, curvature

        shares, guess = self._shares, guess_stress
        # The shares that the model last gave an answer for, or else the step's first
        answered, answered_guess = shares, guess_stress
        # Start from what the last answer of the model says about this strain
        if self._anchor is not None:
            anchor_strain, stress, stiffness = self._anchor
            change = total - shape(shares) - anchor_strain
            stress = stress + np.einsum("pmn,pn->pm", stiffness, change)
            new, stress, _, _ = solve(shares, stress, stiffness)
            if stress is not None:
                shares, guess = new, Order2SymmetricTensor(stress, "p")

        weight = np.ones(self._num_points)
        last_step, move = None, _FIRST_MOVE
        for _ in range(_MAX_ITERATIONS):
            seen = total - shape(shares)
            stress, stiffness, iterations = self.model.calculate_stress_and_tangent(
                Order2SymmetricTensor(seen, "p"), guess, time_increment
            )
            if not iterations:
                # A guess at the shares asked too much of the model. Go half of the
                # way back to what it could answer
                if np.array_equal(shares, answered):
                    return None, None, False
                middle = 0.5 * (shares + answered)
                shares = np.where(np.abs(middle - answered) < 1.0e-6, answered, middle)
                guess, last_step, move = answered_guess, None, _FIRST_MOVE
                # What misled here would mislead the next try at this step
                self._anchor = None
                continue
            answered, answered_guess = shares, stress
            stress = stress.components
            stiffness = np.broadcast_to(stiffness.components, (len(stress), 6, 6))
            new, expected, strain_stiffness, curvature = solve(
                shares, stress, stiffness
            )
            if expected is None:
                return None, None, False
            error = np.linalg.norm(expected - stress, axis=1)
            size = np.linalg.norm(stress, axis=1)
            allowed = _TOLERANCE * (size + cost.max(axis=1) / self._size) + 1.0e-10
            if np.all(error <= allowed):
                break
            # Where the linear guess overshoots and comes back, go part of the way
            # (Aitken's method, as in Irons and Tuck 1969)
            step = new - shares
            if last_step is not None:
                change = step - last_step
                length = (change * change).sum(axis=1)
                estimate = -weight * np.divide(
                    (last_step * change).sum(axis=1),
                    length,
                    out=-np.ones_like(length),
                    where=length > 0.0,
                )
                weight = np.clip(estimate, 0.05, 1.0)
            last_step = step
            part = np.where(error <= allowed, 1.0, weight)[:, np.newaxis]
            # A model that flows can be much stiffer over a short step than its last
            # tangent says, so shares move a little at first and further as it answers
            far = np.abs(step).max(axis=1, keepdims=True)
            part = np.minimum(part, move / np.maximum(far, move))
            move *= _GROWTH
            shares = shares + part * step
            guess = Order2SymmetricTensor(stress + part * (expected - stress), "p")
        else:
            return None, None, False

        self._shares = new
        self._anchor = (seen, stress, stiffness)
        tangent = _tangent(
            stiffness,
            strain_stiffness,
            curvature,
            _free(new, old_shares, cost, lower, upper),
            _TANGENT_FLOOR if self._failed else 1.0e-9,
        )
        return (
            Order2SymmetricTensor(expected, "p"),
            Order4SymmetricTensor(tangent, "p"),
            max(iterations, 1),
        )

    @property
    def receive(self):
        """receive of the model inside, if it takes fields, with the shares found
        again for its new answer."""
        receive = self.model.receive

        def through(fields):
            answer = receive(fields)
            if answer is None:
                return None
            stress, tangent, iterations = self.calculate_stress_and_tangent(*self._last)
            return (stress, tangent) if iterations else answer

        return through

    def send(self):
        """The fields that this model provides to the others."""
        inside = getattr(self.model, "send", dict)()
        turned = Scalar(1.0 - self._shares[:, 0], "p")
        return {**inside, "transformed_fraction": turned}

    def update_state_variables(self):
        self.model.update_state_variables()
        self._trying = False
        shares = _land(self._shares, 0.0)
        shares[:, 0] = np.maximum(1.0 - shares[:, 1:].sum(axis=1), 0.0)
        self._old_shares = _land(shares, 0.0, 1.0)
        self._shares = self._old_shares.copy()
        if self._turns:
            self._turn_lattice()

    def _turn_lattice(self):
        """
        The wrapped model works in the crystal's own lattice until more than half of a
        point has turned, then in that of the variant with the largest share.
        """
        shares, now = self._old_shares, self._lattice
        points = np.arange(len(shares))
        largest = 1 + np.argmax(shares[:, 1:], axis=1)
        # a variant keeps the lattice until another is clearly larger
        keeps = (now > 0) & (shares[points, now] > shares[points, largest] - _MARGIN)
        lattice = np.where(keeps, now, largest)
        # Turning the lattice changes the stress, which must not turn it back at once
        parent = np.where(now > 0, shares[:, 0] > 0.5 + _MARGIN, shares[:, 0] >= 0.5)
        self._set_lattice(np.where(parent, 0, lattice), keep_strain=True)

    def _set_lattice(self, lattice, keep_strain):
        if np.array_equal(lattice, self._lattice):
            return
        self._lattice = lattice
        self.model.reorient(self._lattice_orientations(), keep_strain)
        self._anchor = None

    def _lattice_orientations(self):
        turns = np.concatenate(
            [np.eye(3)[np.newaxis], self.variants.rotations.rotation_matrix]
        )
        return self._orientations @ Orientation(turns[self._lattice], "p")

    def _fingerprint(self):
        """A number for the variants, by which a later run knows them again."""
        shape_strains = self.variants.shape_strains.components
        rotations = self.variants.rotations.rotation_matrix.reshape(-1, 9)
        values = np.round(np.hstack([shape_strains, rotations]), 6) + 0.0
        return float(zlib.crc32(values.tobytes()))

    def get_own_memory(self):
        """Whose shares these are (a one and the variants' number), the share turned
        at each point, the shares, and which lattice the point is in."""
        lattices = np.eye(len(self.variants) + 1)[self._lattice]
        whose = np.tile([1.0, self._fingerprint()], (self._num_points, 1))
        turned = 1.0 - self._old_shares[:, :1]
        return [whose, turned, self._old_shares, lattices]

    def set_own_memory(self, memory):
        """Start from the arrays of get_own_memory, side by side. NaN where an earlier
        run had no Transformable, and zeros where the material is new: then nothing
        has turned."""
        memory = np.nan_to_num(memory.astype(float))
        kept, number, turned = memory[:, 0], memory[:, 1], memory[:, 2]
        others = (kept > 0) & (np.abs(number - kept * self._fingerprint()) > 0.5 * kept)
        if np.any(turned[others] > 1.0e-9):
            raise ValueError(
                "The Material remembers what turned into other variants than these. "
                "Give the same variants, or remove its field 'memory'."
            )
        shares, lattices = np.split(memory[:, 3:].copy(), 2, axis=1)
        shares[others], lattices[others] = 0.0, 0.0
        shares[:, 0] = np.maximum(1.0 - shares[:, 1:].sum(axis=1), 0.0)
        self._old_shares, self._shares = shares, shares.copy()
        self._anchor = None
        lattice = np.argmax(lattices, axis=1)
        if self._turns or lattice.any():
            # The remembered state of the model is in the axes of the turned lattice
            self._set_lattice(lattice, keep_strain=False)
        if not self._turns:
            self._set_lattice(np.zeros_like(lattice), keep_strain=True)

    def generate_outputs(self, output_variables=None):
        return self._outputs(self.model.generate_outputs, output_variables)

    def postprocess(self, output_variables=None):
        return self._outputs(self.model.postprocess, output_variables)

    def _outputs(self, outputs_inside, output_variables):
        shares = self._old_shares
        mine = {
            "transformed_fraction": Scalar(1.0 - shares[:, 0], "p"),
            "variant": Scalar(self._lattice.astype(float), "p"),
            "lattice_orientation": self._lattice_orientations(),
        }
        requested = {
            "variant_fractions": lambda: Scalar(shares[:, 1:].copy(), "pv"),
            "transformation_strain": lambda: Order2SymmetricTensor(
                np.einsum("pa,pam->pm", shares, self._strains), "p"
            ),
        }
        if output_variables is not None:
            mine.update({k: requested[k]() for k in output_variables if k in requested})
            output_variables = [
                v for v in output_variables if v not in mine and v not in requested
            ]
        return {**outputs_inside(output_variables), **mine}

    def __repr__(self):
        energy = self.energy
        if callable(energy):
            energy = getattr(energy, "__name__", "a function")
        return (
            f"Transformable({self.model!r}, {len(self.variants)} variants, "
            f"cost={self.cost!r}, energy={energy})"
        )


def _bends(model):
    """Whether a model, or one inside it, has lattice bending turned on."""
    if getattr(model, "burgers_vector", None) is not None:
        return True
    inside = [getattr(model, "wrapped", None), *getattr(model, "models", [])]
    return any(_bends(m) for m in inside if m is not None)


def _solve_shares(
    shares, old_shares, slope, curvature, cost, lower, upper, tolerance, max_sweeps=200
):
    """
    At each point, minimize over shares f, which sum to one and are between lower and
    upper,

        slope . (f - shares) + (f - shares) . curvature (f - shares) / 2
        + cost . |f - old_shares|.

    An active set method: move volume between the pair of lattices that gains the
    most, then take a Newton step for all lattices that are free to move, as far as
    the first bound or the first kink of the cost. Returns the shares and the number of
    points that did not get there.
    """
    shares = shares.copy()
    gradient = slope.copy()
    old_shares = _land(old_shares, lower, upper)  # a kink at a bound is the bound
    num_lattices = shares.shape[1]
    active = np.arange(len(shares))
    for _ in range(max_sweeps):
        f, old, c = shares[active], old_shares[active], cost[active]
        # what leaving a lattice gains, and what entering one costs
        leave = np.where(
            f > lower[active], gradient[active] - np.where(f > old, -c, c), -np.inf
        )
        enter = np.where(
            f < upper[active], gradient[active] + np.where(f >= old, c, -c), np.inf
        )
        a, b = np.argmax(leave, axis=1), np.argmin(enter, axis=1)
        rows = np.arange(active.size)
        gain = leave[rows, a] - enter[rows, b]
        going = gain > tolerance[active]
        active, a, b, gain = active[going], a[going], b[going], gain[going]
        if not active.size:
            break

        rows = np.arange(active.size)
        f, old, c = shares[active], old_shares[active], cost[active]
        room = np.minimum(f[rows, a] - lower[active, a], upper[active, b] - f[rows, b])
        kink = (c[rows, a] > 0) & (f[rows, a] > old[rows, a])
        room = np.where(kink, np.minimum(room, f[rows, a] - old[rows, a]), room)
        kink = (c[rows, b] > 0) & (f[rows, b] < old[rows, b])
        room = np.where(kink, np.minimum(room, old[rows, b] - f[rows, b]), room)
        k = (
            curvature[active, a, a]
            + curvature[active, b, b]
            - 2.0 * curvature[active, a, b]
        )
        moved = np.where(k > 0, np.minimum(gain / np.where(k > 0, k, 1.0), room), room)
        step = np.zeros((active.size, num_lattices))
        step[rows, a] = -moved
        step[rows, b] = moved
        shares[active] = _land(f + step, old, lower[active], upper[active])
        gradient[active] += np.einsum("pab,pb->pa", curvature[active], step)

        # Newton step for the free lattices
        free = _free(
            shares[active],
            old_shares[active],
            cost[active],
            lower[active],
            upper[active],
        )
        enough = free.sum(axis=1) >= 2
        if not enough.any():
            continue
        points, free = active[enough], free[enough]
        f, old, c = shares[points], old_shares[points], cost[points]
        downhill = -(gradient[points] + np.where(f >= old, c, -c))
        step = _newton(curvature[points], free, downhill[:, :, np.newaxis])[:, :, 0]
        # where each share next meets a bound or a kink
        target = np.where(step > 0, upper[points], lower[points])
        kink = (step > 0) & (f < old) & (c > 0)
        target = np.where(kink, np.minimum(old, upper[points]), target)
        kink = (step < 0) & (f > old) & (c > 0)
        target = np.where(kink, np.maximum(old, lower[points]), target)
        reach = np.full_like(step, np.inf)
        np.divide(target - f, step, out=reach, where=step != 0)
        part = np.clip(reach.min(axis=1), 0.0, 1.0)[:, np.newaxis]
        new = np.where((reach <= part) & (step != 0), target, f + part * step)
        shares[points] = new
        gradient[points] += np.einsum("pab,pb->pa", curvature[points], new - f)
    return shares, active.size


def _free(shares, old_shares, cost, lower, upper):
    """Lattices whose share can move either way at no jump in what it costs."""
    inside = (shares > lower + 1.0e-12) & (shares < upper - 1.0e-12)
    return inside & ((np.abs(shares - old_shares) > 1.0e-12) | (cost == 0.0))


def _newton(curvature, free, right, floor=1.0e-9):
    """
    Solve curvature d - x = right for the free lattices, with the entries of d summing
    to zero and d zero for the others. x is the same for all lattices. right has the
    shape (points, lattices, columns).
    """
    num_lattices = curvature.shape[1]
    diagonal = np.arange(num_lattices)
    block = np.where(free[:, :, None] & free[:, None, :], curvature, 0.0)
    # More variants than strain components leave directions without curvature
    ridge = floor * np.abs(curvature).max(axis=(1, 2)) + 1.0e-12
    block[:, diagonal, diagonal] += np.where(free, ridge[:, None], 1.0)
    matrix = np.zeros((len(curvature), num_lattices + 1, num_lattices + 1))
    matrix[:, :num_lattices, :num_lattices] = block
    matrix[:, :num_lattices, -1] = -1.0 * free
    matrix[:, -1, :num_lattices] = 1.0 * free
    # a point with nothing free keeps d = 0
    matrix[:, -1, -1] = np.where(free.any(axis=1), 0.0, 1.0)
    values = np.zeros((len(curvature), num_lattices + 1, right.shape[2]))
    values[:, :num_lattices] = np.where(free[:, :, None], right, 0.0)
    return np.linalg.solve(matrix, values)[:, :num_lattices]


def _tangent(stiffness, strain_stiffness, curvature, free, floor):
    """The change of stress with strain, with the free shares following along."""
    tangent = np.array(stiffness, dtype=float)
    points = np.flatnonzero(free.sum(axis=1) >= 2)
    if points.size:
        right = strain_stiffness[points]
        following = _newton(curvature[points], free[points], right, floor)
        tangent[points] -= np.einsum("pam,pan->pmn", right, following, optimize=True)
        tangent[points] = 0.5 * (tangent[points] + np.swapaxes(tangent[points], 1, 2))
    return tangent


def _land(shares, *targets):
    """Put shares that rounding left next to a kink or bound exactly on it."""
    for target in targets:
        shares = np.where(np.abs(shares - target) < 1.0e-12, target, shares)
    return shares

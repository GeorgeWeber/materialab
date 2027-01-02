# Copyright 2025 United States Government as represented by the Administrator of the
# National Aeronautics and Space Administration.  All Rights Reserved.
#
# The Materialite platform is licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

import logging

import numpy as np

from materialite import Order2SymmetricTensor, Order4SymmetricTensor, Scalar, Vector
from materialite.tensor import Order2Tensor

from .hardening_laws import recover_hardening, taylor_stored_energy
from .temperature_dependence import TemperatureDependentModel


def _at_points(value, points):
    """value at the chosen points, if it differs from point to point."""
    if isinstance(value, dict):
        return {k: _at_points(v, points) for k, v in value.items()}
    if getattr(value, "dims_str", "").startswith("p"):
        return value[points]
    return value


class _StepTooLarge(Exception):
    """A Newton matrix of the local solve was lost to overflow or rounding."""


class ElasticViscoplastic(TemperatureDependentModel):
    """
    Rate-dependent crystal plasticity with elastic and plastic strains.

    Besides its other state variables, it gives ``stored_energy``, the energy per volume of the
    dislocations that hardening added, which grain growth and recrystallization feed on:
    the mean over the slip systems of ``taylor_stored_energy`` of the rise of each slip
    resistance. ``taylor_constant`` is Taylor's constant for the resolved shear stress.
    ``shear_modulus`` is by default the average of the crystal's shear moduli over all
    orientations (Voigt), at room temperature if the stiffness depends on temperature.

    Give ``burgers_vector`` and smaller grains are stronger. Where slip varies in space,
    the lattice bends, which takes geometrically necessary dislocations. Their density at
    each point is the norm of Nye's tensor, curl Hp (Hp is the plastic distortion),
    divided by the Burgers vector b. By Taylor's relation it adds to every slip
    resistance,

        resistance**2 = own**2 + (taylor_constant * shear_modulus)**2 * b**2 * density,

    where "own" is the state variable "slip_resistances", which ``hardening_function``
    gives and is not changed.

    Haouala et al. (J. Mech. Phys. Solids 134, 2020, 103755) also start from curl Hp,
    but split it into densities of individual dislocation types by least squares, weigh
    them by interaction coefficients between slip systems, and let them shorten the
    dislocation mean free path. This model does none of the three.

    The only length to give is the Burgers vector, in the units of the Material's
    spacing; bending is measured over no less than the distance between dislocations,
    which follows from it. Each load step is hardened by the bending expected at its end.
    It gives "geometric_dislocation_density" (per length squared), and its energy is part
    of "stored_energy". It has no effect on first yield, only on hardening, and the model
    has no back stress. In Multiphase, every phase that deforms plastically needs a
    burgers_vector.
    """

    memory = [
        "_plastic_strains",
        "slip_resistances",
        "slip_system_shear_strains",
        "accumulated_slip",
    ]

    def __init__(
        self,
        stiffness,
        slip_systems,
        reference_slip_rate,
        rate_exponent,
        slip_resistance,
        hardening_function,
        hardening_properties,
        thermal_expansion_coefficients=None,
        taylor_constant=0.3,
        shear_modulus=None,
        burgers_vector=None,
    ):
        self.stiffness = stiffness
        self.burgers_vector = burgers_vector
        self._find_functions(
            hardening_properties,
            stiffness=stiffness,
            reference_slip_rate=reference_slip_rate,
            rate_exponent=rate_exponent,
            initial_slip_resistance=slip_resistance,
            thermal_expansion_coefficients=thermal_expansion_coefficients,
        )
        self.taylor_constant = taylor_constant
        self.shear_modulus = (
            _voigt_shear_modulus(self._at_start("stiffness"))
            if shear_modulus is None
            else shear_modulus
        )
        self._ref_modulus = float(
            self._at_start("stiffness")
            .directional_modulus(Vector([1, 0, 0]))
            .components
        )
        self.slip_systems = slip_systems
        self.reference_slip_rate = (
            reference_slip_rate
            if callable(reference_slip_rate)
            else Scalar(reference_slip_rate)
        )
        self.rate_exponent = (
            rate_exponent if callable(rate_exponent) else Scalar(rate_exponent)
        )
        self.initial_slip_resistance = slip_resistance
        if callable(slip_resistance):
            # Also remembered, so that a later run knows what hardening has added
            self.memory = [*type(self).memory, "_initial_slip_resistances"]
        self.hardening_function = hardening_function
        self.hardening_properties = hardening_properties
        self.thermal_expansion_coefficients = thermal_expansion_coefficients

        self.state_variables = dict()
        self.available_state_variables = [
            "slip_resistances",
            "plastic_strains",
            "slip_system_shear_strains",
            "stored_energy",
        ]
        if burgers_vector is not None:
            self.available_state_variables.append("geometric_dislocation_density")
        self._state_variable_info = None
        self._orientations = None
        self._logger = logging.getLogger("ElasticViscoplastic")

    def initialize(self, orientations):
        schmid_tensor = self.slip_systems.schmid_tensor.sym
        num_points = orientations.shape[0]
        num_slip_systems = schmid_tensor.shape[0]
        self._state_variable_info = dict(
            zip(
                self.available_state_variables,
                [
                    (Scalar, num_slip_systems),
                    (Order2SymmetricTensor, 0),
                    (Scalar, num_slip_systems),
                    (Scalar, 0),
                    (Scalar, 0),
                ],
            )
        )
        # What lattice bending adds to the square of every slip resistance
        self.state_variables["_bending"] = Scalar(np.zeros(num_points), "p")
        if self.burgers_vector is not None:
            self.state_variables["geometric_dislocation_density"] = Scalar(
                np.zeros(num_points), "p"
            )
        self._orientations = orientations
        self._forget_temperature()
        slip_resistances = Scalar.zero().repeat((num_points, num_slip_systems))
        if "initial_slip_resistance" in self._tables:
            # The strength of new metal is added once the temperature is known
            self.state_variables["_initial_slip_resistances"] = slip_resistances.copy()
        else:
            slip_resistances = slip_resistances + self.initial_slip_resistance
        # Replaced, if they depend on temperature, once it is known
        self._reference_slip_rate = self.reference_slip_rate
        self._rate_exponent = self.rate_exponent
        self._hardening_properties = self.hardening_properties
        plastic_strains = Order2SymmetricTensor.zero().repeat(num_points)
        slip_system_shear_strains = Scalar.zero().repeat((num_points, num_slip_systems))
        accumulated_slip = Scalar.zero().repeat(num_points)
        self.state_variables["orientations"] = orientations
        self.state_variables["stiffnesses"] = self._at_start("stiffness")
        self.state_variables["schmid_tensors"] = schmid_tensor
        self.state_variables["schmid_outer_schmid"] = schmid_tensor.outer(schmid_tensor)
        self.state_variables["slip_resistances"] = slip_resistances
        self.state_variables["old_slip_resistances"] = slip_resistances.copy()
        self.state_variables["plastic_strains"] = plastic_strains
        self.state_variables["_plastic_strains"] = plastic_strains.copy()
        self.state_variables["_old_plastic_strains"] = plastic_strains.copy()
        self.state_variables["slip_system_shear_strains"] = slip_system_shear_strains
        self.state_variables["old_slip_system_shear_strains"] = (
            slip_system_shear_strains.copy()
        )
        self.state_variables["accumulated_slip"] = accumulated_slip
        self.state_variables["old_accumulated_slip"] = accumulated_slip.copy()
        self.state_variables["stored_energy"] = Scalar.zero().repeat(num_points)

        if (
            self.thermal_expansion_coefficients is not None
            and "thermal_expansion_coefficients" not in self._tables
        ):
            self.state_variables["thermal_expansion_coefficients"] = (
                self.thermal_expansion_coefficients.rotate(orientations)
            )

        return self.state_variables["stiffnesses"].rotate(orientations)

    def _apply_temperature(self):
        if "stiffness" in self._tables:
            self.state_variables["stiffnesses"] = self._property("stiffness")
        for name in ("reference_slip_rate", "rate_exponent"):
            if name in self._tables:
                setattr(self, f"_{name}", self._property(name))
        if "initial_slip_resistance" in self._tables:
            # The resistance is that of new metal plus what hardening has added,
            # which stays as the temperature changes
            initial = self._property("initial_slip_resistance")
            initial = initial + 0.0 * self.state_variables["_initial_slip_resistances"]
            shift = initial - self.state_variables["_initial_slip_resistances"]
            for name in ("slip_resistances", "old_slip_resistances"):
                self.state_variables[name] = self.state_variables[name] + shift
            self.state_variables["_initial_slip_resistances"] = initial
        self._hardening_properties = self._get_hardening_properties()

    def reorient(self, orientations, keep_strain=True):
        """
        Give the points new lattice orientations, such as after twinning. Slip
        resistances stay with their slip systems. With keep_strain the plastic strain
        stays as it is in the sample; otherwise it turns with the lattice, as when the
        state in the crystal's axes is restored.
        """
        state = self.state_variables
        if keep_strain:
            old = state["orientations"]
            for name in ("_plastic_strains", "_old_plastic_strains"):
                state[name] = state[name].rotate(old).rotate(orientations.inv)
        state["orientations"] = self._orientations = orientations
        state["plastic_strains"] = state["_old_plastic_strains"].rotate(orientations)
        if "thermal_expansion_coefficients" in state:
            state["thermal_expansion_coefficients"] = (
                self.thermal_expansion_coefficients.rotate(orientations)
            )

    def calculate_stress_and_tangent(self, strains, guess_stresses, time_increment):
        self._require_temperature()
        arguments = (strains, guess_stresses, time_increment)
        # Keeping stresses within bounds saves most of the iterations. Where a metal
        # softens sharply within the step it can also lead them astray, so a step that
        # is not solved that way is tried again without.
        try:
            with np.errstate(all="ignore"):
                result = self._solve_local_problem(*arguments, limited=True)
            if result[0] is not None:
                return result
        except (_StepTooLarge, np.linalg.LinAlgError):
            pass
        try:
            return self._solve_local_problem(*arguments, limited=False)
        except _StepTooLarge:
            # Report no convergence so that the solver halves the time step
            self._logger.info("Singular matrix in material loop")
            return None, None, False

    def _solve_local_problem(self, strains, guess_stresses, time_increment, limited):
        TOLERANCE = 2.0e-5
        MAX_ITERATIONS = 60
        orientations = self.state_variables["orientations"]
        # Turning a symmetric tensor into or out of the crystal frames is a fourth
        # order tensor. Building it costs more than using it, so it is built once.
        rotation = Order4SymmetricTensor(orientations.rotation_matrix_mandel, "p")
        guess_stress_norms = guess_stresses.norm
        stresses = rotation.transpose @ guess_stresses
        strains = rotation.transpose @ strains

        old_plastic_strains = self.state_variables["_old_plastic_strains"]
        old_slip_resistances = self.state_variables["old_slip_resistances"]
        old_slip_system_shear_strains = self.state_variables[
            "old_slip_system_shear_strains"
        ]
        old_accumulated_slip = self.state_variables["old_accumulated_slip"]
        slip_resistances = self.state_variables["slip_resistances"]
        schmid_tensors = self.state_variables["schmid_tensors"]
        stiffnesses = self.state_variables["stiffnesses"]
        schmid_outer_schmid = self.state_variables["schmid_outer_schmid"]

        # Start from a stress that the solution could have
        if limited:
            stress_limits = self._limit_stresses(
                stiffnesses,
                strains - old_plastic_strains,
                old_slip_resistances.min("s"),
                time_increment,
            )
        else:
            stress_limits = Scalar(np.full(len(guess_stress_norms), 1.0e100), "p")
        excess = (
            stresses
            * schmid_tensors
            / (stress_limits * self._with_bending(old_slip_resistances, self._bending))
        ).abs.max("s")
        stresses = stresses * excess.apply(lambda x: 1.0 / np.maximum(x, 1.0))

        # What the iteration needs that may differ from point to point
        properties = (
            stiffnesses,
            self._reference_slip_rate,
            self._rate_exponent,
            self._hardening_properties,
        )
        converged = False
        iteration = 0
        num_points = len(guess_stress_norms)
        converged_percent = 0.0
        while not converged:
            iteration += 1
            if converged_percent >= 0.5:
                # Indices, so that a few points cost no more than they are
                not_converged = np.flatnonzero(~conv_check)
                subset = [_at_points(value, not_converged) for value in properties]
                (
                    stresses[not_converged],
                    stress_diff[not_converged],
                    slip_resistances[not_converged],
                    plastic_strains[not_converged],
                    slip_increments[not_converged],
                    jacobians[not_converged],
                ) = self._run_iteration(
                    *subset,
                    slip_resistances[not_converged],
                    schmid_tensors,
                    schmid_outer_schmid,
                    stresses[not_converged],
                    old_plastic_strains[not_converged],
                    time_increment,
                    strains[not_converged],
                    old_accumulated_slip[not_converged],
                    old_slip_resistances[not_converged],
                    stress_limits[not_converged],
                    self._bending[not_converged],
                )
            else:
                if iteration > 1:
                    del stress_diff, plastic_strains, slip_increments, jacobians
                (
                    stresses,
                    stress_diff,
                    slip_resistances,
                    plastic_strains,
                    slip_increments,
                    jacobians,
                ) = self._run_iteration(
                    *properties,
                    slip_resistances,
                    schmid_tensors,
                    schmid_outer_schmid,
                    stresses,
                    old_plastic_strains,
                    time_increment,
                    strains,
                    old_accumulated_slip,
                    old_slip_resistances,
                    stress_limits,
                    self._bending,
                )

            # Check convergence
            conv_check = np.logical_or(
                stress_diff.components <= TOLERANCE * guess_stress_norms.components,
                stress_diff.components / self._ref_modulus < 1.0e-12,
            )
            converged_percent = len(np.nonzero(conv_check)[0]) / num_points
            converged = np.all(conv_check)

            if iteration == MAX_ITERATIONS and not converged:
                self._logger.info("Too many iterations in material loop")
                return None, None, converged

        # The state kept is exactly what the reported slip gives
        slip_resistances = self.hardening_function(
            self._hardening_properties,
            old_accumulated_slip,
            old_slip_resistances,
            slip_increments / time_increment,
            time_increment,
        )
        d_sigma_d_epsilon = Order4SymmetricTensor(
            self._solve_jacobians(
                jacobians,
                np.broadcast_to(stiffnesses.components, jacobians.shape + (6, 6)),
            ),
            "p",
        )
        self._logger.debug(f"material iterations: {iteration}")

        self.state_variables["_plastic_strains"] = plastic_strains
        self.state_variables["slip_resistances"] = slip_resistances
        self.state_variables["slip_system_shear_strains"] = (
            old_slip_system_shear_strains + slip_increments
        )
        self.state_variables["accumulated_slip"] = (
            old_accumulated_slip + slip_increments.abs.sum("s")
        )

        return (
            rotation @ stresses,
            rotation @ d_sigma_d_epsilon @ rotation.transpose,
            iteration,
        )

    def _run_iteration(
        self,
        stiffnesses,
        reference_slip_rate,
        rate_exponent,
        hardening_properties,
        slip_resistances,
        schmid_tensors,
        schmid_outer_schmid,
        stresses,
        old_plastic_strains,
        time_increment,
        strains,
        old_accumulated_slip,
        old_slip_resistances,
        stress_limits,
        bending,
    ):
        prev_stresses = stresses.copy()
        resistances = self._with_bending(slip_resistances, bending)

        # Resolved shear stress
        resolved_shear_stresses = stresses * schmid_tensors

        # Plastic slip rate
        prefactor = (
            reference_slip_rate
            * (resolved_shear_stresses / resistances).abs ** (rate_exponent - 1)
            / resistances
        )

        plastic_slip_rates = prefactor * resolved_shear_stresses

        # Plastic strain rate
        plastic_strains = old_plastic_strains + Order2SymmetricTensor(
            plastic_slip_rates.components @ schmid_tensors.components * time_increment,
            "p",
        )

        # Derivative for N-R Jacobian
        derivatives = rate_exponent * prefactor
        jacobians = Order4SymmetricTensor.identity() + stiffnesses @ (
            Order4SymmetricTensor(
                (
                    (time_increment * derivatives.components)
                    @ schmid_outer_schmid.components.reshape(-1, 36)
                ).reshape(-1, 6, 6),
                "p",
            )
        )

        # Stress update
        residuals = stresses - stiffnesses @ (strains - plastic_strains)
        steps = Order2SymmetricTensor(
            -self._solve_jacobians(jacobians, residuals.components[:, :, None])[
                :, :, 0
            ],
            "p",
        )

        # Newton's method on a power law takes only about 1 / rate_exponent off a
        # stress that is far too high each time, so a step that overshoots costs
        # dozens of iterations. A point takes its whole step unless that carries a
        # slip system past what the solution can have, and then only up to there.
        changes = steps * schmid_tensors
        # Softening within the step leaves the limit where the step started
        largest = stress_limits * self._with_bending(
            slip_resistances.apply(
                lambda g: np.maximum(g, old_slip_resistances.components)
            ),
            bending,
        )
        room = (largest - changes.apply(np.sign) * resolved_shear_stresses) / (
            changes.abs + np.finfo(float).eps * largest
        )
        fractions = room.min("s").apply(lambda x: np.clip(x, 0.1, 1.0))
        stresses = prev_stresses + steps * fractions

        # Harden with the slip rates expected at the new stress, not the old one
        expected_slip_rates = (
            plastic_slip_rates.components
            + derivatives.components * (changes * fractions).components
        )
        expected_slip_rates[
            expected_slip_rates * plastic_slip_rates.components < 0.0
        ] = 0.0
        # Far from the solution a power law gives rates that no metal could have, and
        # hardening with them sends the iteration back and forth without end
        highest_rate = 1.0 / time_increment
        expected_slip_rates = np.clip(expected_slip_rates, -highest_rate, highest_rate)
        slip_resistances = self.hardening_function(
            hardening_properties,
            old_accumulated_slip,
            old_slip_resistances,
            Scalar(expected_slip_rates, "ps"),
            time_increment,
        )
        # How far from the solution: the whole step, also where only part was taken
        stress_diff = steps.norm
        slip_increments = plastic_slip_rates * time_increment

        return (
            stresses,
            stress_diff,
            slip_resistances,
            plastic_strains,
            slip_increments,
            jacobians,
        )

    def _with_bending(self, resistances, bending):
        """The slip resistances where the lattice is bent."""
        if self.burgers_vector is None:
            return resistances
        return (resistances**2 + bending).apply(np.sqrt)

    def _limit_stresses(
        self, stiffnesses, trial_strains, weakest_resistances, time_increment
    ):
        """
        For each point, a ratio of resolved shear stress to slip resistance that no
        slip system exceeds in the solution of the step.

        Let e be the elastic strain the step would have with no slip. Whatever slips,
        the stress does at most e : C : e / 4 of work on the plastic strain of the
        step. A power law does at least reference_slip_rate * time_increment *
        resistance * ratio ** (rate_exponent + 1) of work on each slip system. Leaving
        out the factor of four, and taking the weakest resistance at the start of the
        step, keeps the limit above the solution. It is applied to the larger of the
        current resistance and the one at the start, and so stays above the solution
        however much the metal hardens or softens within the step.
        """
        work = (stiffnesses @ trial_strains) * trial_strains + np.finfo(float).tiny
        return (
            work / (self._reference_slip_rate * time_increment * weakest_resistances)
        ) ** (1.0 / (self._rate_exponent + 1.0))

    def _solve_jacobians(self, jacobians, right_hand_sides):
        try:
            return np.linalg.solve(jacobians.components, right_hand_sides)
        except np.linalg.LinAlgError as error:
            # For a positive definite stiffness these matrices are invertible in
            # exact arithmetic. They only come out singular when the entries are
            # so large that the identity is lost to rounding, or overflow.
            if np.all(np.abs(jacobians.components) < 1 / np.finfo(float).eps):
                raise
            raise _StepTooLarge from error

    def stiffness_now(self):
        """The stiffness of each point, in the sample frame, at its temperature."""
        return self.state_variables["stiffnesses"].rotate(
            self.state_variables["orientations"]
        )

    def update_state_variables(self):
        reference_plastic_strains = self.state_variables["_plastic_strains"]
        self.state_variables["_old_plastic_strains"] = reference_plastic_strains.copy()
        self.state_variables["plastic_strains"] = reference_plastic_strains.rotate(
            self.state_variables["orientations"]
        )
        self.state_variables["old_slip_resistances"] = self.state_variables[
            "slip_resistances"
        ].copy()
        self.state_variables["old_slip_system_shear_strains"] = self.state_variables[
            "slip_system_shear_strains"
        ].copy()
        self.state_variables["old_accumulated_slip"] = self.state_variables[
            "accumulated_slip"
        ].copy()
        # The strength of new metal is a state variable if it depends on temperature
        initial = self.state_variables.get(
            "_initial_slip_resistances", self.initial_slip_resistance
        )
        self.state_variables["stored_energy"] = taylor_stored_energy(
            self.state_variables["slip_resistances"] - initial,
            self.taylor_constant,
            self.shear_modulus,
        ).mean("s")
        self._add_energy_of_bending()

    @property
    def _bending(self):
        # state, so that a step that is not kept takes it back
        return self.state_variables["_bending"]

    def _energy_of_bending(self):
        # Taylor's relation and energy of stored_energy, for the dislocations that bending
        # takes. Recovery does not remove them: they are part of the shape of the crystal
        return self._bending / (2.0 * self.taylor_constant**2 * self.shear_modulus)

    def _add_energy_of_bending(self):
        if self.burgers_vector is not None:
            self.state_variables["stored_energy"] = (
                self.state_variables["stored_energy"] + self._energy_of_bending()
            )

    def plastic_distortion(self):
        """
        The plastic distortion of each point, sum of slip * direction (x) normal, in the
        sample frame. None without a burgers_vector: nothing then needs it.
        """
        if self.burgers_vector is None:
            return None
        slips = self.state_variables["slip_system_shear_strains"]
        systems = self.slip_systems.schmid_tensor
        distortion = Order2Tensor(
            np.einsum("ps,sij->pij", slips.components, systems.components), "p"
        )
        return distortion.rotate(self.state_variables["orientations"])

    def dislocation_spacing(self):
        """
        The distance between dislocations at each point, by Taylor's relation
        resistance = taylor_constant * shear_modulus * burgers_vector / distance,
        with the mean of the resistances of the slip systems (without what bending
        adds). Bending is measured over no less.
        """
        resistances = self.state_variables["slip_resistances"].components.mean(axis=1)
        strength = self.taylor_constant * self.shear_modulus * self.burgers_vector
        return strength / np.maximum(resistances, 1.0e-12 * self.shear_modulus)

    def harden_by_bending(self, bending):
        """
        Take the norm of Nye's tensor at each point (1 / length), which hardens what
        follows, until the next one.
        """
        strength = self.taylor_constant * self.shear_modulus
        old = self._energy_of_bending()
        self.state_variables["_bending"] = Scalar(
            strength**2 * self.burgers_vector * bending, "p"
        )
        self.state_variables["geometric_dislocation_density"] = Scalar(
            bending / self.burgers_vector, "p"
        )
        self.state_variables["stored_energy"] = self.state_variables[
            "stored_energy"
        ] + (self._energy_of_bending() - old)

    def recover(self, left):
        """
        Keep the fraction ``left`` of the stored energy of hardening at each point. The
        energy of lattice bending (burgers_vector) stays: heat can't unbend a crystal.
        """
        # Of new metal, a state variable if it depends on temperature
        initial = self.state_variables.get(
            "_initial_slip_resistances", self.initial_slip_resistance
        )
        strengths, slip = recover_hardening(
            self.hardening_function,
            self._get_hardening_at_room_temperature(),
            getattr(initial, "components", initial),
            self.state_variables["slip_resistances"].components,
            self.state_variables["accumulated_slip"].components,
            left,
        )
        self.state_variables["slip_resistances"] = Scalar(strengths, "ps")
        self.state_variables["accumulated_slip"] = Scalar(slip, "p")
        self.update_state_variables()

    def postprocess(self, output_variables=None):
        outputs = self.generate_outputs(output_variables)
        self.state_variables = dict()
        return outputs

    def generate_outputs(self, output_variables=None):
        if output_variables is not None:
            outputs = {k: self.state_variables.get(k, None) for k in output_variables}
        else:
            outputs = dict()
        return outputs

    def calculate_thermal_strain(self, temperature_increment):
        if "thermal_expansion_coefficients" in self._tables:
            return self._integrate_thermal_expansion(temperature_increment).rotate(
                self._orientations
            )
        if self.thermal_expansion_coefficients is None:
            raise ValueError(
                "Thermal expansion coefficients not defined for this material."
            )
        else:
            coefficients = self.state_variables["thermal_expansion_coefficients"]
            return coefficients * temperature_increment

    def __repr__(self):
        stiffness = getattr(self.stiffness, "voigt", "a function of temperature")
        return (
            f"ElasticViscoplastic(stiffness={stiffness}, \n"
            + f"slip_systems={self.slip_systems}, \n"
            + f"reference_slip_rate={getattr(self.reference_slip_rate, 'components', 'a function')}, "
            + f"rate_exponent={getattr(self.rate_exponent, 'components', 'a function')}, "
            + f"initial_slip_resistance={self.initial_slip_resistance}, "
            + f"hardening_function={self.hardening_function.__name__}, "
            + f"hardening_properties={self.hardening_properties}, "
            + f"burgers_vector={self.burgers_vector}, "
            + f"taylor_constant={self.taylor_constant}, "
            + f"shear_modulus={self.shear_modulus})"
        )


def _voigt_shear_modulus(stiffness):
    """The shear modulus of the isotropic average of a stiffness."""
    identity = Order2SymmetricTensor.identity()
    trace = np.trace(stiffness.components)  # C_ijij
    return float((trace - ((stiffness @ identity) * identity).components / 3.0) / 10.0)

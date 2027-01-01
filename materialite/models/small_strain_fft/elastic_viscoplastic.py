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

from .hardening_laws import taylor_stored_energy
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
    ):
        self.stiffness = stiffness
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
                ],
            )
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

    def calculate_stress_and_tangent(self, strains, guess_stresses, time_increment):
        self._require_temperature()
        try:
            return self._solve_local_problem(strains, guess_stresses, time_increment)
        except _StepTooLarge:
            # Report no convergence so that the solver halves the time step
            self._logger.info("Singular matrix in material loop")
            return None, None, False

    def _solve_local_problem(self, strains, guess_stresses, time_increment):
        TOLERANCE = 2.0e-5
        MAX_ITERATIONS = 60
        orientations = self.state_variables["orientations"]
        guess_stress_norms = guess_stresses.norm
        stresses = guess_stresses.rotate(orientations.inv)
        strains = strains.rotate(orientations.inv)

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
                not_converged = np.logical_not(conv_check)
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
            stresses.rotate(orientations),
            d_sigma_d_epsilon.rotate(orientations),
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
    ):
        prev_stresses = stresses.copy()

        # Resolved shear stress
        resolved_shear_stresses = stresses * schmid_tensors

        # Plastic slip rate
        prefactor = (
            reference_slip_rate
            * (resolved_shear_stresses / slip_resistances).abs ** (rate_exponent - 1)
            / slip_resistances
        )

        plastic_slip_rates = prefactor * resolved_shear_stresses

        # Plastic strain rate
        plastic_strains = old_plastic_strains + Order2SymmetricTensor(
            plastic_slip_rates.components @ schmid_tensors.components * time_increment,
            "p",
        )

        # Derivative for N-R Jacobian
        derivatives = rate_exponent * prefactor
        jacobians = (
            Order4SymmetricTensor.identity()
            + time_increment
            * stiffnesses
            @ Order4SymmetricTensor(
                (
                    derivatives.components
                    @ schmid_outer_schmid.components.reshape(-1, 36)
                ).reshape(-1, 6, 6),
                "p",
            )
        )

        # Stress update
        residuals = stresses - stiffnesses @ (strains - plastic_strains)
        stresses = prev_stresses - Order2SymmetricTensor(
            self._solve_jacobians(jacobians, residuals.components[:, :, None])[:, :, 0],
            "p",
        )

        # Harden with the slip rates expected at the new stress, not the old one
        stress_changes = (stresses - prev_stresses) * schmid_tensors
        expected_slip_rates = (
            plastic_slip_rates.components
            + derivatives.components * stress_changes.components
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
        stress_diff = (stresses - prev_stresses).norm
        slip_increments = plastic_slip_rates * time_increment

        return (
            stresses,
            stress_diff,
            slip_resistances,
            plastic_strains,
            slip_increments,
            jacobians,
        )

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
            + f"taylor_constant={self.taylor_constant}, "
            + f"shear_modulus={self.shear_modulus})"
        )


def _voigt_shear_modulus(stiffness):
    """The shear modulus of the isotropic average of a stiffness."""
    identity = Order2SymmetricTensor.identity()
    trace = np.trace(stiffness.components)  # C_ijij
    return float((trace - ((stiffness @ identity) * identity).components / 3.0) / 10.0)

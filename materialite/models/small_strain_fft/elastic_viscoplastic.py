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

from .hardening_laws import recover_hardening, taylor_stored_energy


class ElasticViscoplastic:
    """
    Rate-dependent crystal plasticity with elastic and plastic strains.

    Besides its other state variables, it gives ``stored_energy``, the energy per volume of the
    dislocations that hardening added, which grain growth and recrystallization feed on:
    the mean over the slip systems of ``taylor_stored_energy`` of the rise of each slip
    resistance. ``taylor_constant`` is Taylor's constant for the resolved shear stress.
    ``shear_modulus`` is by default the average of the crystal's shear moduli over all
    orientations (Voigt).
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
        self.taylor_constant = taylor_constant
        self.shear_modulus = (
            _voigt_shear_modulus(stiffness) if shear_modulus is None else shear_modulus
        )
        self._ref_modulus = float(
            stiffness.directional_modulus(Vector([1, 0, 0])).components
        )
        self.slip_systems = slip_systems
        self.reference_slip_rate = Scalar(reference_slip_rate)
        self.rate_exponent = Scalar(rate_exponent)
        self.initial_slip_resistance = slip_resistance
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
        slip_resistances = (
            Scalar.zero().repeat((num_points, num_slip_systems))
            + self.initial_slip_resistance
        )
        plastic_strains = Order2SymmetricTensor.zero().repeat(num_points)
        slip_system_shear_strains = Scalar.zero().repeat((num_points, num_slip_systems))
        accumulated_slip = Scalar.zero().repeat(num_points)
        self.state_variables["orientations"] = orientations
        self.state_variables["stiffnesses"] = self.stiffness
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

        if self.thermal_expansion_coefficients is not None:
            self.state_variables["thermal_expansion_coefficients"] = (
                self.thermal_expansion_coefficients.rotate(orientations)
            )

        return self.stiffness.rotate(orientations)

    def calculate_stress_and_tangent(self, strains, guess_stresses, time_increment):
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

        converged = False
        iteration = 0
        num_points = len(guess_stress_norms)
        converged_percent = 0.0
        while not converged:
            iteration += 1
            if converged_percent >= 0.5:
                not_converged = np.logical_not(conv_check)
                (
                    stresses[not_converged],
                    stress_diff[not_converged],
                    slip_resistances[not_converged],
                    plastic_strains[not_converged],
                    slip_increments[not_converged],
                    jacobians_inv[not_converged],
                ) = self._run_iteration(
                    stiffnesses,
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
                    del stress_diff, plastic_strains, slip_increments, jacobians_inv
                (
                    stresses,
                    stress_diff,
                    slip_resistances,
                    plastic_strains,
                    slip_increments,
                    jacobians_inv,
                ) = self._run_iteration(
                    stiffnesses,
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
                (stress_diff / guess_stress_norms).components <= TOLERANCE,
                stress_diff.components / self._ref_modulus < 1.0e-12,
            )
            converged_percent = len(np.nonzero(conv_check)[0]) / num_points
            converged = np.all(conv_check)

            if iteration == MAX_ITERATIONS and not converged:
                self._logger.info("Too many iterations in material loop")
                return None, None, converged

        d_sigma_d_epsilon = jacobians_inv @ stiffnesses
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
            self.reference_slip_rate
            * (resolved_shear_stresses / slip_resistances).abs
            ** (self.rate_exponent - 1)
            / slip_resistances
        )

        plastic_slip_rates = prefactor * resolved_shear_stresses

        # Plastic strain rate
        plastic_strains = (
            old_plastic_strains
            + (plastic_slip_rates * schmid_tensors).sum("s") * time_increment
        )

        # Derivative for N-R Jacobian
        jacobians_inv = (
            Order4SymmetricTensor.identity()
            + time_increment
            * stiffnesses
            @ (self.rate_exponent * prefactor * schmid_outer_schmid).sum("s")
        ).inv

        # Stress update
        stresses = prev_stresses - jacobians_inv @ (
            stresses - stiffnesses @ (strains - plastic_strains)
        )
        slip_resistances = self.hardening_function(
            self.hardening_properties,
            old_accumulated_slip,
            old_slip_resistances,
            plastic_slip_rates,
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
            jacobians_inv,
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
        self.state_variables["stored_energy"] = taylor_stored_energy(
            self.state_variables["slip_resistances"] - self.initial_slip_resistance,
            self.taylor_constant,
            self.shear_modulus,
        ).mean("s")

    def recover(self, left):
        """Keep the fraction ``left`` of the stored energy at each point."""
        initial = self.initial_slip_resistance
        strengths, slip = recover_hardening(
            self.hardening_function,
            self.hardening_properties,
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
        if self.thermal_expansion_coefficients is None:
            raise ValueError(
                "Thermal expansion coefficients not defined for this material."
            )
        else:
            coefficients = self.state_variables["thermal_expansion_coefficients"]
            return coefficients * temperature_increment

    def __repr__(self):
        return (
            f"ElasticViscoplastic(stiffness={self.stiffness.voigt}, \n"
            + f"slip_systems={self.slip_systems}, \n"
            + f"reference_slip_rate={self.reference_slip_rate.components}, "
            + f"rate_exponent={self.rate_exponent.components}, "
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

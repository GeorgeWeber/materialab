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

import numpy as np
from materialite import Order2SymmetricTensor, Order4SymmetricTensor, Scalar

from .hardening_laws import recover_hardening, taylor_stored_energy
from .temperature_dependence import TemperatureDependentModel


def _solve_yield_condition(
    excess_stresses,
    plastic,
    first_slope,
    upper_limits,
    tolerances,
    min_width,
    max_iterations,
):
    """Find the plastic strain increment of every yielding point at once.

    This is false position with the Illinois rule, so it needs values of the
    hardening law but none of its derivatives. Returns the increments (None if
    some point did not converge) and the number of iterations.
    """
    lower = np.zeros_like(upper_limits)
    lower_excess = excess_stresses(lower)
    unsolved = plastic & ~(lower_excess <= tolerances)
    # Exact without hardening, and too large with it
    upper = np.where(unsolved, lower_excess / first_slope, 0.0)
    upper_excess = excess_stresses(upper)
    iteration = 1
    while True:
        # The width test ends the search at a jump in the hardening law
        unsolved &= ~(np.abs(upper_excess) <= tolerances)
        unsolved &= ~(np.abs(upper - lower) <= min_width * np.abs(upper))
        if not np.any(unsolved):
            return upper, iteration
        if iteration == max_iterations:
            return None, iteration
        iteration += 1

        # A softening law can put the root beyond the first upper end
        unbracketed = (lower_excess > 0.0) & (upper_excess > 0.0)
        difference = upper_excess - lower_excess
        secant = upper - upper_excess * (upper - lower) / np.where(
            difference == 0.0, 1.0, difference
        )
        # False position is fast on smooth laws. Bisection finishes off a jump
        inside = secant if iteration <= 20 else 0.5 * (lower + upper)
        trial = np.where(unbracketed, np.maximum(2.0 * upper, upper_limits), inside)
        trial = np.where(unsolved, trial, upper)
        trial_excess = excess_stresses(trial)

        # Keep the two ends on opposite sides of the root
        move = unsolved & (unbracketed | (trial_excess * upper_excess < 0.0))
        halve = unsolved & ~move
        lower = np.where(move, upper, lower)
        lower_excess = np.where(
            move,
            upper_excess,
            np.where(halve, 0.5 * lower_excess, lower_excess),
        )
        upper, upper_excess = trial, trial_excess


class IsotropicElasticPlastic(TemperatureDependentModel):
    """
    Von Mises plasticity with isotropic hardening.

    Besides its other state variables, it gives ``stored_energy``, the energy per volume of the
    dislocations that hardening added, which grain growth and recrystallization feed on:
    ``taylor_stored_energy`` of the rise of the yield stress. Here ``taylor_constant`` relates
    the yield stress to the dislocations, so it includes the Taylor factor of a polycrystal
    (about 3 for fcc metals, times 0.3).
    """

    memory = [
        "plastic_strains",
        "eq_plastic_strains",
        "yield_stresses",
        "recovered_strains",
    ]

    def __init__(
        self,
        modulus,
        shear_modulus,
        yield_stress,
        hardening_function,
        hardening_properties,
        thermal_expansion_coefficients=None,
        taylor_constant=0.9,
    ):
        self.taylor_constant = taylor_constant
        self.modulus = modulus
        self.shear_modulus = shear_modulus
        self._find_functions(
            hardening_properties,
            modulus=modulus,
            shear_modulus=shear_modulus,
            yield_stress=yield_stress,
            thermal_expansion_coefficients=thermal_expansion_coefficients,
        )
        if not {"modulus", "shear_modulus"} & self._tables.keys():
            self.bulk_modulus = (
                shear_modulus * modulus / (3 * (3 * shear_modulus - modulus))
            )
            self.stiffness = Order4SymmetricTensor.from_isotropic_constants(
                modulus, shear_modulus
            )

        self.yield_stress = (
            yield_stress if "yield_stress" in self._tables else Scalar(yield_stress)
        )
        if "yield_stress" in self._tables:
            # Also remembered, so that a later run knows what hardening has added
            self.memory = [*type(self).memory, "_initial_yield_stresses"]
        self.hardening_function = hardening_function
        self.hardening_properties = hardening_properties
        self.thermal_expansion_coefficients = thermal_expansion_coefficients
        self.state_variables = dict()
        self.available_state_variables = [
            "yield_stresses",
            "plastic_strains",
            "eq_plastic_strains",
            "stored_energy",
        ]
        self._state_variable_info = dict(
            zip(
                self.available_state_variables,
                [
                    (Scalar, 0),
                    (Order2SymmetricTensor, 0),
                    (Scalar, 0),
                    (Scalar, 0),
                ],
            )
        )

    def initialize(self, orientations):
        num_points = len(orientations)
        self._orientations = orientations
        self._forget_temperature()
        if {"modulus", "shear_modulus"} & self._tables.keys():
            self._set_elasticity(num_points, self._at_start)
        else:
            self._shear_modulus = self.shear_modulus
            self._bulk_modulus = self.bulk_modulus
            self.state_variables["stiffnesses"] = Order4SymmetricTensor(
                np.tile(self.stiffness.components, (num_points, 1, 1))
            )
        stiffnesses = self.state_variables["stiffnesses"]
        yield_stresses = self.yield_stress
        if "yield_stress" in self._tables:
            # The yield stress of new metal is added once the temperature is known
            yield_stresses = Scalar(0.0).repeat(num_points)
            self.state_variables["_initial_yield_stresses"] = yield_stresses.copy()
        self._hardening_properties = self.hardening_properties
        self.state_variables["plastic_strains"] = Order2SymmetricTensor.zero().repeat(
            num_points
        )
        self.state_variables["old_plastic_strains"] = (
            Order2SymmetricTensor.zero().repeat(num_points)
        )
        self.state_variables["eq_plastic_strains"] = Scalar(0.0).repeat(num_points)
        self.state_variables["old_eq_plastic_strains"] = Scalar(0.0).repeat(num_points)
        # Of the strain it has seen, what recovery has undone for hardening
        self.state_variables["recovered_strains"] = Scalar(0.0).repeat(num_points)
        yield_stresses = Scalar(0.0).repeat(num_points) + yield_stresses
        self.state_variables["yield_stresses"] = yield_stresses
        self.state_variables["old_yield_stresses"] = yield_stresses.copy()
        self.state_variables["stored_energy"] = Scalar(0.0).repeat(num_points)
        return stiffnesses

    def _set_elasticity(self, num_points, get):
        """Moduli and stiffness of each point, for moduli that depend on temperature."""
        values = (get("modulus"), get("shear_modulus"))
        modulus, shear_modulus = (
            v if isinstance(v, Scalar) else Scalar(v).repeat(num_points) for v in values
        )
        bulk_modulus = shear_modulus * modulus / (3 * (3 * shear_modulus - modulus))
        identity = Order2SymmetricTensor.identity()
        volumetric = identity.outer(identity)
        deviatoric = Order4SymmetricTensor.identity() - volumetric / 3.0
        self.state_variables["stiffnesses"] = (
            bulk_modulus * volumetric + 2.0 * shear_modulus * deviatoric
        )
        self._shear_modulus, self._bulk_modulus = shear_modulus, bulk_modulus

    def _apply_temperature(self):
        if {"modulus", "shear_modulus"} & self._tables.keys():
            self._set_elasticity(len(self._orientations), self._property)
        if "yield_stress" in self._tables:
            # The yield stress is that of new metal plus what hardening has added,
            # which stays as the temperature changes
            initial = self._property("yield_stress")
            shift = initial - self.state_variables["_initial_yield_stresses"]
            for name in ("yield_stresses", "old_yield_stresses"):
                self.state_variables[name] = self.state_variables[name] + shift
            self.state_variables["_initial_yield_stresses"] = initial
        self._hardening_properties = self._get_hardening_properties()

    def reorient(self, orientations, keep_strain=True):
        """Take new lattice orientations, which an isotropic metal doesn't feel."""
        self._orientations = orientations

    def calculate_stress_and_tangent(self, strains, guess_stresses, time_increment):
        # Yield condition tolerance, relative to the elastic predictor stress
        TOLERANCE = 1.0e-10
        MAX_ITERATIONS = 100
        # Narrowest interval of plastic strain worth searching, relative to its end
        MIN_WIDTH = 1.0e-12
        # Plastic strain step used to measure the slope of the hardening law
        SLOPE_STEP = 1.0e-8
        self._require_temperature()
        # Numbers, or Scalars with a value for each point
        shear_modulus, bulk_modulus = self._shear_modulus, self._bulk_modulus
        three_mu = 3.0 * getattr(shear_modulus, "components", shear_modulus)
        old_plastic_strains = self.state_variables["old_plastic_strains"]
        old_eq_plastic_strains = self.state_variables["old_eq_plastic_strains"]
        old_yield_stresses = self.state_variables["old_yield_stresses"]
        stiffnesses = self.state_variables["stiffnesses"]

        elastic_predictor_strains = strains - old_plastic_strains
        dev_elastic_predictor_strains = elastic_predictor_strains.dev
        dev_predictor_stresses = 2.0 * shear_modulus * dev_elastic_predictor_strains
        mean_stresses = bulk_modulus * elastic_predictor_strains.trace
        mises_predictor_stresses = np.sqrt(1.5) * dev_predictor_stresses.norm
        dims = mises_predictor_stresses.dims_str
        mises = mises_predictor_stresses.components
        # A point with no deviatoric stress is divided by one instead of zero
        nonzero_mises = Scalar(np.where(mises > 0.0, mises, 1.0), dims)
        stress_ratios = dev_predictor_stresses / nonzero_mises
        elastic_idx = mises <= old_yield_stresses.components * (1.0 + 1.0e-8)
        if np.all(elastic_idx):
            stresses = (
                dev_predictor_stresses
                + mean_stresses * Order2SymmetricTensor.identity()
            )
            self.state_variables["eq_plastic_strains"] = old_eq_plastic_strains
            self.state_variables["plastic_strains"] = old_plastic_strains
            self.state_variables["yield_stresses"] = old_yield_stresses
            return stresses, stiffnesses, 1

        def yield_stresses_after(increments):
            return self.hardening_function(
                self._hardening_properties,
                old_eq_plastic_strains - self.state_variables["recovered_strains"],
                old_yield_stresses,
                Scalar(increments / time_increment, dims),
                time_increment,
            )

        def excess_stresses(increments):
            # Von Mises stress left after the increment, minus the yield stress
            # that the same increment hardens the material to
            return (
                mises
                - three_mu * increments
                - yield_stresses_after(increments).components
            )

        increments, iteration = _solve_yield_condition(
            excess_stresses,
            plastic=~elastic_idx,
            first_slope=three_mu,
            upper_limits=mises / three_mu,
            tolerances=TOLERANCE * mises,
            min_width=MIN_WIDTH,
            max_iterations=MAX_ITERATIONS,
        )
        if increments is None:
            print("Too many iterations in material loop")
            return None, None, False

        eq_plastic_strain_increments = Scalar(increments, dims)
        yield_stresses = yield_stresses_after(increments)
        hardening_slopes = (
            yield_stresses_after(increments + SLOPE_STEP).components
            - yield_stresses.components
        ) / SLOPE_STEP
        # 1 / (3 mu + H) for the tangent. A law that drops faster than the stress
        # can follow (a jump) has no usable slope H
        slopes = three_mu + hardening_slopes + np.zeros_like(mises)
        slopes = np.where(slopes > 0.0, slopes, three_mu)
        compliances = Scalar(1.0 / slopes, dims)
        plastic_strains = (
            old_plastic_strains + 1.5 * stress_ratios * eq_plastic_strain_increments
        )
        self.state_variables["eq_plastic_strains"] = (
            old_eq_plastic_strains + eq_plastic_strain_increments
        )
        self.state_variables["plastic_strains"] = plastic_strains
        self.state_variables["yield_stresses"] = yield_stresses

        ratio = 3.0 * shear_modulus / nonzero_mises
        dev_stresses = (
            1.0 - ratio * eq_plastic_strain_increments
        ) * dev_predictor_stresses
        stresses = dev_stresses + mean_stresses * Order2SymmetricTensor.identity()

        i_outer_i = Order2SymmetricTensor.identity().outer(
            Order2SymmetricTensor.identity()
        )
        dev_identity = Order4SymmetricTensor.identity() - i_outer_i / 3.0
        stress_outer_stress = dev_predictor_stresses.outer(dev_predictor_stresses)
        term1 = 2.0 * shear_modulus * ratio * eq_plastic_strain_increments
        term2 = ratio**2 * (eq_plastic_strain_increments / nonzero_mises - compliances)
        d_sigma_d_epsilon = (
            stiffnesses - term1 * dev_identity + term2 * stress_outer_stress
        )
        d_sigma_d_epsilon[elastic_idx] = stiffnesses[elastic_idx]

        return stresses, d_sigma_d_epsilon, iteration

    def stiffness_now(self):
        """The stiffness of each point, at its temperature."""
        return self.state_variables["stiffnesses"]

    def update_state_variables(self):
        self.state_variables["old_plastic_strains"] = self.state_variables[
            "plastic_strains"
        ].copy()
        self.state_variables["old_eq_plastic_strains"] = self.state_variables[
            "eq_plastic_strains"
        ].copy()
        self.state_variables["old_yield_stresses"] = self.state_variables[
            "yield_stresses"
        ].copy()
        # The yield stress of new metal is a state variable if it depends on temperature
        initial = self.state_variables.get("_initial_yield_stresses", self.yield_stress)
        self.state_variables["stored_energy"] = taylor_stored_energy(
            self.state_variables["yield_stresses"] - initial,
            self.taylor_constant,
            self._shear_modulus,
        )

    def recover(self, left):
        """Keep the fraction ``left`` of the stored energy at each point."""
        # Of new metal, a state variable if it depends on temperature
        initial = self.state_variables.get("_initial_yield_stresses", self.yield_stress)
        strains = self.state_variables["eq_plastic_strains"].components
        stresses, hardening_strains = recover_hardening(
            self.hardening_function,
            self._get_hardening_at_room_temperature(),
            initial.components,
            self.state_variables["yield_stresses"].components,
            strains - self.state_variables["recovered_strains"].components,
            left,
        )
        self.state_variables["yield_stresses"] = Scalar(stresses, "p")
        self.state_variables["recovered_strains"] = Scalar(
            strains - hardening_strains, "p"
        )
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
            return self._integrate_thermal_expansion(temperature_increment)
        if self.thermal_expansion_coefficients is None:
            raise ValueError(
                "Thermal expansion coefficients not defined for this material."
            )
        else:
            return self.thermal_expansion_coefficients * temperature_increment

    def __repr__(self):
        return (
            f"IsotropicElasticPlastic(modulus={self.modulus}, "
            + f"shear_modulus={self.shear_modulus}, "
            + f"yield_stress={getattr(self.yield_stress, 'components', 'a function')}, "
            + f"hardening_function={self.hardening_function.__name__}, "
            + f"hardening_properties={self.hardening_properties}, "
            + f"taylor_constant={self.taylor_constant})"
        )

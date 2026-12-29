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
from materialite.models.small_strain_fft.history import HARDENING, SHAPE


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


class IsotropicElasticPlastic:
    history_variables = {
        "plastic_strains": SHAPE,
        "eq_plastic_strains": HARDENING,
        "yield_stresses": HARDENING,
    }

    def __init__(
        self,
        modulus,
        shear_modulus,
        yield_stress,
        hardening_function,
        hardening_properties,
        thermal_expansion_coefficients=None,
    ):
        self.modulus = modulus
        self.shear_modulus = shear_modulus
        self.bulk_modulus = (
            shear_modulus * modulus / (3 * (3 * shear_modulus - modulus))
        )
        self.stiffness = Order4SymmetricTensor.from_isotropic_constants(
            modulus, shear_modulus
        )

        self.yield_stress = Scalar(yield_stress)
        self.hardening_function = hardening_function
        self.hardening_properties = hardening_properties
        self.thermal_expansion_coefficients = thermal_expansion_coefficients
        self.state_variables = dict()
        self.available_state_variables = [
            "yield_stresses",
            "plastic_strains",
            "eq_plastic_strains",
        ]
        self._state_variable_info = dict(
            zip(
                self.available_state_variables,
                [
                    (Scalar, 0),
                    (Order2SymmetricTensor, 0),
                    (Scalar, 0),
                ],
            )
        )

    def initialize(self, orientations, history=None):
        num_points = len(orientations)
        if history is None:
            history = {
                "plastic_strains": Order2SymmetricTensor.zero().repeat(num_points),
                "eq_plastic_strains": Scalar(0.0).repeat(num_points),
                "yield_stresses": self.yield_stress,
            }
        stiffnesses = Order4SymmetricTensor(
            np.tile(self.stiffness.components, (num_points, 1, 1))
        )
        self.state_variables["stiffnesses"] = stiffnesses
        for name, value in history.items():
            self.state_variables[name] = value.copy()
            self.state_variables["old_" + name] = value.copy()
        return stiffnesses

    def calculate_stress_and_tangent(self, strains, guess_stresses, time_increment):
        # Yield condition tolerance, relative to the elastic predictor stress
        TOLERANCE = 1.0e-10
        MAX_ITERATIONS = 100
        # Narrowest interval of plastic strain worth searching, relative to its end
        MIN_WIDTH = 1.0e-12
        # Plastic strain step used to measure the slope of the hardening law
        SLOPE_STEP = 1.0e-8
        old_plastic_strains = self.state_variables["old_plastic_strains"]
        old_eq_plastic_strains = self.state_variables["old_eq_plastic_strains"]
        old_yield_stresses = self.state_variables["old_yield_stresses"]
        stiffnesses = self.state_variables["stiffnesses"]

        elastic_predictor_strains = strains - old_plastic_strains
        dev_elastic_predictor_strains = elastic_predictor_strains.dev
        dev_predictor_stresses = (
            2.0 * self.shear_modulus * dev_elastic_predictor_strains
        )
        mean_stresses = self.bulk_modulus * elastic_predictor_strains.trace
        mises_predictor_stresses = np.sqrt(1.5) * dev_predictor_stresses.norm
        dims = mises_predictor_stresses.dims_str
        mises = mises_predictor_stresses.components
        # A point with no deviatoric stress is divided by one instead of zero
        nonzero_mises = Scalar(np.where(mises > 0.0, mises, 1.0), dims)
        stress_ratios = dev_predictor_stresses / nonzero_mises
        elastic_idx = mises <= old_yield_stresses.components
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
                self.hardening_properties,
                old_eq_plastic_strains,
                old_yield_stresses,
                Scalar(increments / time_increment, dims),
                time_increment,
            )

        def excess_stresses(increments):
            # Von Mises stress left after the increment, minus the yield stress
            # that the same increment hardens the material to
            return (
                mises
                - 3.0 * self.shear_modulus * increments
                - yield_stresses_after(increments).components
            )

        increments, iteration = _solve_yield_condition(
            excess_stresses,
            plastic=~elastic_idx,
            first_slope=3.0 * self.shear_modulus,
            upper_limits=mises / (3.0 * self.shear_modulus),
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
        slopes = 3.0 * self.shear_modulus + hardening_slopes + np.zeros_like(mises)
        slopes = np.where(slopes > 0.0, slopes, 3.0 * self.shear_modulus)
        compliances = Scalar(1.0 / slopes, dims)
        plastic_strains = (
            old_plastic_strains + 1.5 * stress_ratios * eq_plastic_strain_increments
        )
        self.state_variables["eq_plastic_strains"] = (
            old_eq_plastic_strains + eq_plastic_strain_increments
        )
        self.state_variables["plastic_strains"] = plastic_strains
        self.state_variables["yield_stresses"] = yield_stresses

        ratio = 3.0 * self.shear_modulus / nonzero_mises
        dev_stresses = (
            1.0 - ratio * eq_plastic_strain_increments
        ) * dev_predictor_stresses
        stresses = dev_stresses + mean_stresses * Order2SymmetricTensor.identity()

        i_outer_i = Order2SymmetricTensor.identity().outer(
            Order2SymmetricTensor.identity()
        )
        dev_identity = Order4SymmetricTensor.identity() - i_outer_i / 3.0
        stress_outer_stress = dev_predictor_stresses.outer(dev_predictor_stresses)
        term1 = 2.0 * self.shear_modulus * ratio * eq_plastic_strain_increments
        term2 = ratio**2 * (eq_plastic_strain_increments / nonzero_mises - compliances)
        d_sigma_d_epsilon = (
            stiffnesses - term1 * dev_identity + term2 * stress_outer_stress
        )
        d_sigma_d_epsilon[elastic_idx] = stiffnesses[elastic_idx]

        return stresses, d_sigma_d_epsilon, iteration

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
            return self.thermal_expansion_coefficients * temperature_increment

    def __repr__(self):
        return (
            f"IsotropicElasticPlastic(modulus={self.modulus}, "
            + f"shear_modulus={self.shear_modulus}, "
            + f"yield_stress={self.yield_stress.components}, "
            + f"hardening_function={self.hardening_function.__name__}, "
            + f"hardening_properties={self.hardening_properties})"
        )

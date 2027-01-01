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

from materialite import Scalar


def _get_slip_increments(plastic_slip_rates, time_increment, properties):
    if "s" in plastic_slip_rates.dims_str:
        hardening_matrix = properties.get("hardening_matrix", None)
        if hardening_matrix is None:
            slip_rates = plastic_slip_rates.abs.sum("s")
        else:
            hardening_matrix = Scalar(hardening_matrix, "sa")
            slip_rates = (hardening_matrix * plastic_slip_rates.abs).sum("s")
            slip_rates = Scalar(slip_rates, "ps")
    else:
        slip_rates = plastic_slip_rates.abs
    return slip_rates * time_increment


def perfect_plasticity(
    properties,
    old_accumulated_slip,
    old_slip_resistances,
    plastic_slip_rates,
    time_increment,
):
    return old_slip_resistances


def linear(
    properties,
    old_accumulated_slip,
    old_slip_resistances,
    plastic_slip_rates,
    time_increment,
):
    slip_increments = _get_slip_increments(
        plastic_slip_rates, time_increment, properties
    )
    return old_slip_resistances + properties["hardening_rate"] * slip_increments


def voce(
    properties,
    old_accumulated_slip,
    old_slip_resistances,
    plastic_slip_rates,
    time_increment,
):
    slip_increments = _get_slip_increments(
        plastic_slip_rates, time_increment, properties
    )
    theta0 = properties["theta_0"]
    theta1 = properties["theta_1"]
    tau1 = properties["tau_1"]
    # A number, or a Scalar with a value for each point
    ratio = theta0 / tau1
    ratio = ratio.abs if isinstance(ratio, Scalar) else np.abs(ratio)
    exp_initial = (-ratio * old_accumulated_slip).apply(np.exp)
    exp_change = (-ratio * slip_increments).apply(np.exp)
    slip_resistances = (
        old_slip_resistances
        + theta1 * slip_increments
        - (ratio * tau1 - theta1) / ratio * exp_initial * (exp_change - 1)
        - theta1
        / ratio
        * exp_initial
        * (
            exp_change * (1 + ratio * (old_accumulated_slip + slip_increments))
            - 1
            - ratio * old_accumulated_slip
        )
    )
    return slip_resistances


def armstrong_frederick(
    properties,
    old_accumulated_slip,
    old_slip_resistances,
    plastic_slip_rates,
    time_increment,
):
    slip_increments = _get_slip_increments(
        plastic_slip_rates, time_increment, properties
    )
    hardening = properties["direct_hardening"]
    dynamic_recovery = properties["dynamic_recovery"]
    return old_slip_resistances + (
        hardening - dynamic_recovery * old_slip_resistances
    ) * slip_increments / (1 + dynamic_recovery * slip_increments)


def taylor_stored_energy(hardening, taylor_constant, shear_modulus):
    """
    Energy per volume of the dislocations that a metal gained by hardening.

    Taylor's relation says that dislocations of density rho raise the strength by
    s = taylor_constant * shear_modulus * b * sqrt(rho), and their energy is about
    rho * shear_modulus * b**2 / 2. The Burgers vector b cancels:

        stored energy = s**2 / (2 * taylor_constant**2 * shear_modulus)

    ``hardening`` is the rise s of the strength over its starting value. Softening below
    that value stores nothing. The result has the units of stress (energy per volume).
    """
    rise = hardening.apply(lambda s: np.maximum(s, 0.0))
    return rise**2 / (2.0 * taylor_constant**2 * shear_modulus)

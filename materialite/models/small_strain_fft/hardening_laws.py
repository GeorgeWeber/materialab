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
    """No hardening. No properties."""
    return old_slip_resistances


def linear(
    properties,
    old_accumulated_slip,
    old_slip_resistances,
    plastic_slip_rates,
    time_increment,
):
    """
    The strength grows by hardening_rate for each unit of slip.

    In a crystal model the strength is the slip resistance and slip is the shear on all
    slip systems added up; with the property hardening_matrix M, system a adds up
    M[s, a] times the shear on system s. In IsotropicElasticPlastic they are the yield
    stress and the equivalent plastic strain.
    """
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
    """
    Properties tau_1, theta_0 and theta_1. After slip g from the start, the strength has
    grown by (tau_1 + theta_1 * g) * (1 - exp(-theta_0 * g / tau_1)): it rises at
    theta_0 at first, and in the end at theta_1. Exact for a load step of any size.
    Strength and slip are as in ``linear``.
    """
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
    """
    Properties direct_hardening H and dynamic_recovery D. The strength s grows by
    (H - D * s) for each unit of slip, toward H / D. Strength and slip are as in
    ``linear``.

    The step is backward Euler, so its error grows with the load step: with one large
    step the strength comes out too low. Set max_time_increment and check that the
    answer holds when it is made smaller.
    """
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


def recover_hardening(
    hardening_function, properties, start, strengths, accumulated_slip, left
):
    """
    Strengths and accumulated slip after recovery, which leaves the fraction ``left`` of the
    stored energy: each rise of a strength above its start shrinks by sqrt(left). The
    accumulated slip goes back to where the metal, hardened from the start, had that much less
    rise, so that it hardens again as fast as it did there. Strengths are a number per point, or
    per point and slip system.
    """
    share = np.sqrt(left)
    start = np.broadcast_to(start, strengths.shape)
    by_system = strengths.ndim == 2
    rise = np.maximum(strengths - start, 0.0)
    strengths = strengths - (1.0 - (share[:, None] if by_system else share)) * rise

    def hardened(slip):
        """The mean rise after hardening from the start by this much slip."""
        if by_system:
            number = start.shape[1]
            rates, dims = np.tile(slip[:, None] / number, (1, number)), "ps"
        else:
            rates, dims = slip, "p"
        result = hardening_function(
            properties,
            Scalar(np.zeros_like(slip), "p"),
            Scalar(np.array(start), dims),
            Scalar(rates, dims),
            1.0,
        )
        result = getattr(result, "components", result) - start
        return result.mean(axis=1) if by_system else result

    now = hardened(accumulated_slip)
    target = now * share
    low, high = np.zeros_like(accumulated_slip), accumulated_slip.copy()
    for _ in range(50):
        middle = 0.5 * (low + high)
        below = hardened(middle) < target
        low, high = np.where(below, middle, low), np.where(below, high, middle)
    slip = np.where((now > 0) & (left < 1), 0.5 * (low + high), accumulated_slip)
    return strengths, slip

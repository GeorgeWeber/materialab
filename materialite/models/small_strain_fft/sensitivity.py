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
"""Forward sensitivities of SmallStrainFFT results to material parameters.

Differentiating the converged equations of each time step (implicit function
theorem), rather than the iterations that solve them, gives the derivative of
the discrete solution. Forward mode is used because there are few parameters,
whole stress-strain curves are wanted, and no trajectory has to be stored.

At one material point, in the crystal frame, the converged step satisfies::

    stress = C : (strain - plastic_strain)
    plastic_strain = old_plastic_strain + dt * sum_s rate_s * schmid_s
    rate_s = rate_0 * |tau_s / g_s|**(n - 1) * (tau_s / g_s)
    g_s = hardening(old_g_s, old_accumulated_slip, slip_increment_s)

Differentiating with respect to a parameter and eliminating g gives::

    d(stress) = tangent : d(strain) + explicit

where "tangent" is the consistent tangent, including hardening, and "explicit"
collects the parameter and history terms. Equilibrium, G(stress) = applied
stress with G the projection onto compatible fields, then gives one linear
problem per parameter for the strain field::

    G(tangent : d(strain)) = -G(explicit)

The consistent tangent is not symmetric when the material hardens, so this is
solved with BiCGSTAB rather than the MINRES used for equilibrium.

This is the classical direct differentiation method for path-dependent
plasticity (Michaleris, Tortorelli and Vidal, Int. J. Numer. Methods Eng.,
1994, 37:2471-2499), applied to the FFT scheme of this solver.
"""

import numpy as np
from scipy.sparse.linalg import LinearOperator, bicgstab

from materialite.models.small_strain_fft.elastic_viscoplastic import (
    ElasticViscoplastic,
)
from materialite.models.small_strain_fft.hardening_laws import (
    armstrong_frederick,
    linear,
    perfect_plasticity,
    voce,
)
from materialite.tensor import Order4SymmetricTensor


class Sensitivity:
    """Derivatives of SmallStrainFFT results with respect to material parameters.

    Parameters
    ----------
    parameters : list of str, or dict
        Names from "C11", "C12", "C44" (cubic elastic constants),
        "slip_resistance" (initial value), "reference_slip_rate",
        "rate_exponent" and the keys of the hardening properties.

        A dict defines custom parameters as directions in the space of model
        inputs, ``{name: {input: direction}}``. For example,
        ``{"basal": {"slip_resistance": [1, 1, 1, 0, 0, 0]}}`` is a common
        change of the first three slip resistances, and ``"stiffness"`` takes a
        fourth-order tensor.
    linear_solver_tolerance : float
        Relative tolerance of the linear solve for each parameter.

    Attributes
    ----------
    times : ndarray, shape (records,)
        The output times of the run, or every time step if none were given.
    stress, strain : ndarray, shape (records, 6)
        Volume means at those times, in the Mandel basis.
    d_stress, d_strain : ndarray, shape (records, parameters, 6)
        Their derivatives. The order of parameters is ``self.names``.
    stress_field, strain_field : ndarray, shape (parameters, points, 6)
        Pointwise derivatives after the last time step.

    Notes
    -----
    The derivatives are those of the converged solution for the sequence of time
    steps that was taken. They are only as accurate as the converged state they
    are evaluated at. Only a single ElasticViscoplastic material with one of the
    built-in hardening laws is supported.
    """

    def __init__(self, parameters, linear_solver_tolerance=1.0e-8):
        self.parameters = parameters
        self.names = list(parameters)
        self.linear_solver_tolerance = linear_solver_tolerance

    def initialize(self, model):
        num_parameters = len(self.names)
        self._history = {
            k: [] for k in ["times", "stress", "strain", "d_stress", "d_strain"]
        }
        # A constitutive model can bring its own pointwise linearization. See
        # _linearize_viscoplastic for what the returned function has to do.
        if hasattr(model, "linearizer"):
            self._linearize, num_points = model.linearizer(self.parameters)
            self.stress_field = np.zeros((num_parameters, num_points, 6))
            self.strain_field = np.zeros((num_parameters, num_points, 6))
            return
        if not isinstance(model, ElasticViscoplastic):
            raise NotImplementedError(
                f"no linearization for constitutive model {type(model).__name__}"
            )
        if model.hardening_function not in _HARDENING_DERIVATIVES:
            raise NotImplementedError(
                f"no derivatives for hardening function {model.hardening_function.__name__}"
            )
        self._model = model
        state = model.state_variables
        num_points, num_slip_systems = state["slip_resistances"].components.shape
        self._rotation = state["orientations"].rotation_matrix_mandel
        directions = self.parameters
        if not isinstance(directions, dict):
            directions = {name: _named_direction(name) for name in directions}
        self._directions = [
            _complete_direction(directions[name], model, num_slip_systems)
            for name in self.names
        ]

        self._d_plastic_strain = np.zeros((num_parameters, num_points, 6))
        self._d_accumulated_slip = np.zeros((num_parameters, num_points))
        self._d_resistance = np.zeros((num_parameters, num_points, num_slip_systems))
        for k, direction in enumerate(self._directions):
            self._d_resistance[k] = direction["slip_resistance"]

        self.stress_field = np.zeros((num_parameters, num_points, 6))
        self.strain_field = np.zeros((num_parameters, num_points, 6))
        self._linearize = self._linearize_viscoplastic

    def advance(self, stress, strain, time, time_increment, project, record=True):
        """Differentiate one converged time step.

        Must be called before the constitutive model updates its state variables.
        ``project`` maps a (points, 6) array to the flattened projected field.
        """
        tangent, explicit, update_history = self._linearize(stress, time_increment)
        num_points = tangent.shape[0]
        size = num_points * 6

        def matvec(x):
            return project(np.einsum("pij, pj -> pi", tangent, x.reshape(-1, 6)))

        operator = LinearOperator(shape=(size, size), matvec=matvec, dtype=float)
        for k, name in enumerate(self.names):
            right_hand_side = -project(explicit[k])
            # BiCGSTAB has absolute breakdown thresholds, and a parameter can have
            # almost no effect yet, so solve for a right-hand side of unit size
            norm = np.linalg.norm(right_hand_side)
            solution, info = np.zeros(size), 0
            if norm > 0.0:
                solution, info = bicgstab(
                    operator,
                    right_hand_side / norm,
                    rtol=self.linear_solver_tolerance,
                    atol=0.0,
                    maxiter=1000,
                )
            if info != 0:
                raise ValueError(f"sensitivity solve for {name} did not converge")
            self.strain_field[k] = norm * solution.reshape(-1, 6)

        self.stress_field = (
            np.einsum("pij, kpj -> kpi", tangent, self.strain_field) + explicit
        )
        update_history(self.stress_field, self.strain_field)
        if not record:
            return

        self._history["times"].append(time)
        self._history["stress"].append(stress.components.mean(axis=0))
        self._history["strain"].append(strain.components.mean(axis=0))
        self._history["d_stress"].append(self.stress_field.mean(axis=1))
        self._history["d_strain"].append(self.strain_field.mean(axis=1))

    def __getattr__(self, name):
        history = self.__dict__.get("_history", {})
        if name in history:
            return np.array(history[name])
        raise AttributeError(name)

    def _linearize_viscoplastic(self, stress, time_increment):
        """Pointwise linearization of the converged step, in the specimen frame.

        Returns the consistent tangent (points, 6, 6), the derivative of stress
        at fixed strain (parameters, points, 6), and a function that advances the
        history derivatives once the total stress derivative is known.
        """
        model = self._model
        state = model.state_variables
        rotation = self._rotation
        schmid = state["schmid_tensors"].components
        stiffness = model.stiffness.components
        reference_rate = model.reference_slip_rate.components
        exponent = model.rate_exponent.components
        resistance = state["slip_resistances"].components
        num_points, num_slip_systems = resistance.shape

        # Converged state in the crystal frame
        crystal_stress = np.einsum("pji, pj -> pi", rotation, stress.components)
        elastic_strain = np.linalg.solve(stiffness, crystal_stress.T).T
        ratio = crystal_stress @ schmid.T / resistance
        rate = reference_rate * np.abs(ratio) ** (exponent - 1) * ratio
        sign = np.sign(rate)

        # rate_s depends on stress (through tau_s) and on g_s
        rate_by_tau = (
            exponent * reference_rate * np.abs(ratio) ** (exponent - 1) / resistance
        )
        rate_by_resistance = -exponent * rate / resistance

        # slip_increment_s = dt * sum_r interaction_sr * |rate_r|
        interaction = _interaction_matrix(model, num_slip_systems)
        partials = _HARDENING_DERIVATIVES[model.hardening_function](
            model.hardening_properties,
            state["old_slip_resistances"].components,
            state["old_accumulated_slip"].components[:, np.newaxis],
            time_increment * np.abs(rate) @ interaction.T,
        )
        partials = {
            k: np.broadcast_to(v, resistance.shape) for k, v in partials.items()
        }

        # Eliminate g: (I - coupling * rate_by_resistance) dg = rhs
        coupling = time_increment * np.einsum(
            "ps, sr, pr -> psr", partials["slip_increment"], interaction, sign
        )
        matrix = (
            np.eye(num_slip_systems) - coupling * rate_by_resistance[:, np.newaxis, :]
        )

        explicit_rates = []
        right_hand_sides = [coupling @ (rate_by_tau[:, :, np.newaxis] * schmid)]
        log_ratio = np.log(np.where(ratio == 0.0, 1.0, np.abs(ratio)))
        for k, direction in enumerate(self._directions):
            explicit_rate = rate * (
                direction["reference_slip_rate"] / reference_rate
                + direction["rate_exponent"] * log_ratio
            )
            explicit_resistance = (
                partials["old_resistance"] * self._d_resistance[k]
                + partials["old_accumulated_slip"]
                * self._d_accumulated_slip[k, :, np.newaxis]
            )
            for name, value in direction["hardening"].items():
                explicit_resistance = explicit_resistance + partials[name] * value
            rhs = explicit_resistance + np.einsum(
                "psr, pr -> ps", coupling, explicit_rate
            )
            explicit_rates.append(explicit_rate)
            right_hand_sides.append(rhs[:, :, np.newaxis])

        solutions = np.linalg.solve(matrix, np.concatenate(right_hand_sides, axis=2))
        resistance_by_stress = solutions[:, :, :6]
        explicit_resistances = np.moveaxis(solutions[:, :, 6:], 2, 0)

        rate_by_stress = (
            rate_by_tau[:, :, np.newaxis] * schmid
            + rate_by_resistance[:, :, np.newaxis] * resistance_by_stress
        )
        plastic_by_stress = time_increment * np.einsum(
            "sm, psn -> pmn", schmid, rate_by_stress
        )
        inverse = np.linalg.inv(np.eye(6) + stiffness @ plastic_by_stress)
        tangent = inverse @ stiffness

        explicit_stress = np.zeros_like(self._d_plastic_strain)
        for k, direction in enumerate(self._directions):
            explicit_rates[k] = (
                explicit_rates[k] + rate_by_resistance * explicit_resistances[k]
            )
            explicit_plastic = (
                self._d_plastic_strain[k] + time_increment * explicit_rates[k] @ schmid
            )
            explicit_stress[k] = np.einsum(
                "pij, pj -> pi",
                inverse,
                elastic_strain @ direction["stiffness"].T
                - explicit_plastic @ stiffness.T,
            )

        def update_history(d_stress, d_strain):
            for k in range(len(self._directions)):
                d_crystal_stress = np.einsum("pji, pj -> pi", rotation, d_stress[k])
                d_resistance = explicit_resistances[k] + np.einsum(
                    "psn, pn -> ps", resistance_by_stress, d_crystal_stress
                )
                d_rate = explicit_rates[k] + np.einsum(
                    "psn, pn -> ps", rate_by_stress, d_crystal_stress
                )
                self._d_resistance[k] = d_resistance
                self._d_plastic_strain[k] += time_increment * d_rate @ schmid
                self._d_accumulated_slip[k] += time_increment * np.sum(
                    sign * d_rate, axis=1
                )

        return (
            rotation @ tangent @ np.swapaxes(rotation, 1, 2),
            np.einsum("pij, kpj -> kpi", rotation, explicit_stress),
            update_history,
        )


def _named_direction(name):
    cubic = {"C11": (1, 0, 0), "C12": (0, 1, 0), "C44": (0, 0, 1)}
    if name in cubic:
        return {"stiffness": Order4SymmetricTensor.from_cubic_constants(*cubic[name])}
    return {name: 1.0}


def _complete_direction(direction, model, num_slip_systems):
    hardening_names = set(model.hardening_properties or {}) - {"hardening_matrix"}
    completed = {
        "stiffness": np.zeros((6, 6)),
        "slip_resistance": np.zeros(num_slip_systems),
        "reference_slip_rate": 0.0,
        "rate_exponent": 0.0,
        "hardening": {},
    }
    for name, value in direction.items():
        if name == "stiffness":
            completed[name] = getattr(value, "components", np.asarray(value))
        elif name == "slip_resistance":
            completed[name] = np.broadcast_to(value, num_slip_systems)
        elif name in completed and name != "hardening":
            completed[name] = value
        elif name in hardening_names:
            completed["hardening"][name] = value
        else:
            raise ValueError(f"unknown material parameter: {name}")
    return completed


def _interaction_matrix(model, num_slip_systems):
    matrix = (model.hardening_properties or {}).get("hardening_matrix", None)
    if matrix is None:
        return np.ones((num_slip_systems, num_slip_systems))
    # Same index order as hardening_laws: sum_s matrix[s, a] * |rate_s|
    return np.asarray(matrix, dtype=float).T


# Partial derivatives of each hardening law: by old slip resistance, old accumulated
# slip, slip increment, and each hardening property.


def _perfect_plasticity_derivatives(properties, old_resistance, old_slip, increment):
    return {"old_resistance": 1.0, "old_accumulated_slip": 0.0, "slip_increment": 0.0}


def _linear_derivatives(properties, old_resistance, old_slip, increment):
    return {
        "old_resistance": 1.0,
        "old_accumulated_slip": 0.0,
        "slip_increment": properties["hardening_rate"],
        "hardening_rate": increment,
    }


def _voce_derivatives(properties, old_resistance, old_slip, increment):
    # The law is g = old_g + V(slip + increment) - V(slip) with
    # V(x) = theta_1 * x - (tau_1 + theta_1 * x) * exp(-r * x), r = |theta_0 / tau_1|
    theta0 = properties["theta_0"]
    theta1 = properties["theta_1"]
    tau1 = properties["tau_1"]
    r = np.abs(theta0 / tau1)
    start, end = old_slip, old_slip + increment

    def slope(x):
        return theta1 - (theta1 - r * (tau1 + theta1 * x)) * np.exp(-r * x)

    def by_r(x):
        return x * (tau1 + theta1 * x) * np.exp(-r * x)

    change_by_r = by_r(end) - by_r(start)
    return {
        "old_resistance": 1.0,
        "old_accumulated_slip": slope(end) - slope(start),
        "slip_increment": slope(end),
        "theta_0": change_by_r * np.sign(theta0 / tau1) / tau1,
        "theta_1": end * (1 - np.exp(-r * end)) - start * (1 - np.exp(-r * start)),
        "tau_1": np.exp(-r * start) - np.exp(-r * end) - change_by_r * r / tau1,
    }


def _armstrong_frederick_derivatives(properties, old_resistance, old_slip, increment):
    hardening = properties["direct_hardening"]
    recovery = properties["dynamic_recovery"]
    denominator = 1 + recovery * increment
    return {
        "old_resistance": 1 / denominator,
        "old_accumulated_slip": 0.0,
        "slip_increment": (hardening - recovery * old_resistance) / denominator**2,
        "direct_hardening": increment / denominator,
        "dynamic_recovery": -increment
        * (old_resistance + hardening * increment)
        / denominator**2,
    }


_HARDENING_DERIVATIVES = {
    perfect_plasticity: _perfect_plasticity_derivatives,
    linear: _linear_derivatives,
    voce: _voce_derivatives,
    armstrong_frederick: _armstrong_frederick_derivatives,
}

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

import logging

import numpy as np

from materialite import Order2SymmetricTensor, Order4SymmetricTensor, Scalar, Vector
from materialite.tensor import Order2Tensor

from .temperature_dependence import TemperatureDependentModel

# Names that the model or the solver use for their own results
_TAKEN_NAMES = (
    "orientations",
    "plastic_strains",
    "thermal_expansion_coefficients",
    "temperature",
    "stress",
    "strain",
    "thermal_strain",
)


class FlowModel(TemperatureDependentModel):
    """
    A constitutive model made of elasticity and a flow rule that you write.

    The stress is ``stiffness @ (strain - plastic_strain)``. The flow rule says
    how fast the plastic strain and any internal state change at a given stress
    and state. That is all you write: the model is integrated implicitly
    (backward Euler) at every point, and the derivatives that needs are taken
    numerically, so there are none to derive.

    Parameters
    ----------
    stiffness : Order4SymmetricTensor
        Elastic stiffness in the crystal frame.
    flow_rule : callable
        ``flow_rule(stress, state)`` returns ``(plastic_strain_rate, state_rates)``.
        ``stress`` is an Order2SymmetricTensor with one entry for each of some
        points, in the crystal frame. ``state`` is a dict of tensors for the
        same points. The first result is an Order2SymmetricTensor and the second
        a dict with the keys of ``state``. It must treat each point on its own.
    state : dict, optional
        Starting value of each internal variable: a number, a Scalar or an
        Order2SymmetricTensor (in the crystal frame) for every point alike, or
        a tensor with a "p" dimension for one value at each of the model's
        points.
    thermal_expansion_coefficients : Order2SymmetricTensor, optional
        As for the other constitutive models.
    burgers_vector : float, optional
        Give it, in the units of the Material's spacing, and the flow rule finds in
        ``state["geometric_dislocation_density"]`` (per length squared) the dislocations
        that the bending of the lattice takes where plastic strain varies in space, so
        that smaller grains or particles can be stronger. By Taylor's relation,
        ``resistance = sqrt(own**2 + (c * shear_modulus * burgers_vector)**2 * density)``.
        A flow rule gives only the symmetric rate, so the bending is that of the plastic
        strain, which is right where the plastic flow has no spin of its own. A crystal
        model with its spin is ElasticViscoplastic.

    The stiffness and the expansion coefficients may be functions of temperature, as
    in the other constitutive models. When the solver has a temperature, the flow rule
    finds that of its points in ``state["temperature"]``.

    Examples
    --------
    Power-law creep::

        def creep(stress, state):
            mises = np.sqrt(1.5) * stress.dev.norm
            rate = (mises / 200.0) ** 5
            return 1.5 * rate / mises * stress.dev, {}

        constitutive_model = FlowModel(stiffness, flow_rule=creep)
    """

    def __init__(
        self,
        stiffness,
        flow_rule,
        state=None,
        thermal_expansion_coefficients=None,
        burgers_vector=None,
    ):
        self.stiffness = stiffness
        self.burgers_vector = burgers_vector
        self._find_functions(
            stiffness=stiffness,
            thermal_expansion_coefficients=thermal_expansion_coefficients,
        )
        self._ref_modulus = float(
            self._at_start("stiffness")
            .directional_modulus(Vector([1, 0, 0]))
            .components
        )
        self.flow_rule = flow_rule
        state = state or {}
        names = _TAKEN_NAMES
        if burgers_vector is not None:
            names = (*names, "geometric_dislocation_density")
        taken = [k for k in state if k in names or k.startswith("_")]
        if taken:
            raise ValueError(f"the state can't use these names: {taken}")
        self.initial_state = dict()
        for k, v in state.items():
            v = v if isinstance(v, Order2SymmetricTensor) else Scalar(v)
            # whole numbers would otherwise be kept, and hardening cut off
            v = type(v)(v.components.astype(float), v.dims_str)
            if "p" in v.dims_str:
                v = v.reorder("p" + v.dims_str.replace("p", ""))
            self.initial_state[k] = v
        self.thermal_expansion_coefficients = thermal_expansion_coefficients

        self.state_variables = dict()
        self.available_state_variables = ["plastic_strains", *self.initial_state]
        self._state_variable_info = {"plastic_strains": (Order2SymmetricTensor, 0)}
        if burgers_vector is not None:
            self.available_state_variables.append("geometric_dislocation_density")
            self._state_variable_info["geometric_dislocation_density"] = (Scalar, 0)
        for k, v in self.initial_state.items():
            entries = v.dims_str.replace("p", "")
            size = v.shape[-1] if isinstance(v, Scalar) and entries else 0
            self._state_variable_info[k] = (type(v), size)
        self._logger = logging.getLogger("FlowModel")

    def initialize(self, orientations):
        num_points = len(orientations)
        state = dict()
        for k, v in self.initial_state.items():
            values = v.components
            if "p" not in v.dims_str:
                values = np.broadcast_to(values, (num_points, *values.shape))
            elif len(values) != num_points:
                raise ValueError(
                    f"the starting value of {k!r} has {len(values)} points, but the "
                    f"model has {num_points} (in Multiphase, those of its phase)"
                )
            state[k] = np.array(values)
        self.state_variables = {
            "orientations": orientations,
            "_state": state,
            "_old_state": state,
            "_plastic_strains": np.zeros((num_points, 6)),
            "_old_plastic_strains": np.zeros((num_points, 6)),
        }
        self._report(self.state_variables)
        self._orientations = orientations
        self._forget_temperature()
        if self.burgers_vector is not None:
            self.harden_by_bending(np.zeros(num_points))
        # In the crystal frame: one stiffness, or one for each point
        self._stiffness = self._at_start("stiffness")
        if (
            self.thermal_expansion_coefficients is not None
            and "thermal_expansion_coefficients" not in self._tables
        ):
            self.state_variables["thermal_expansion_coefficients"] = (
                self.thermal_expansion_coefficients.rotate(orientations)
            )
        return self._stiffness.rotate(orientations)

    def set_temperature(self, temperature):
        # The flow rule may depend on temperature even if no property does
        self._keep_temperature(temperature)
        if "stiffness" in self._tables:
            self._stiffness = self._property("stiffness")
        return bool(self._tables)

    def reorient(self, orientations, keep_strain=True):
        """
        Give the points new lattice orientations, such as after twinning. With
        keep_strain the plastic strain and tensor states stay as they are in the
        sample; otherwise they turn with the lattice, as when the state in the
        crystal's axes is restored.
        """
        variables = self.state_variables
        if keep_strain:
            old = variables["orientations"]

            def turned(values):
                tensor = Order2SymmetricTensor(values, "p").rotate(old)
                return tensor.rotate(orientations.inv).components

            for name in ("_plastic_strains", "_old_plastic_strains"):
                variables[name] = turned(variables[name])
            for name in ("_state", "_old_state"):
                variables[name] = {
                    k: (
                        turned(v)
                        if isinstance(self.initial_state[k], Order2SymmetricTensor)
                        else v
                    )
                    for k, v in variables[name].items()
                }
        variables["orientations"] = self._orientations = orientations
        if "thermal_expansion_coefficients" in variables:
            variables["thermal_expansion_coefficients"] = (
                self.thermal_expansion_coefficients.rotate(orientations)
            )
        self._report(variables)

    def calculate_stress_and_tangent(self, strains, guess_stresses, time_increment):
        TOLERANCE = 2.0e-5
        MAX_ITERATIONS = 100
        self._require_temperature()
        orientations = self.state_variables["orientations"]
        strains = strains.rotate(orientations.inv).components
        stresses = guess_stresses.rotate(orientations.inv).components.copy()
        stiffness = self._stiffness.components
        pointwise = stiffness.ndim == 3

        def of(points):
            return stiffness[points] if pointwise else stiffness

        def times_stiffness(strain, points):
            if pointwise:
                return np.einsum("pj,pjk->pk", strain, stiffness[points])
            return strain @ stiffness

        temperature = self._temperature
        old_plastic_strains = self.state_variables["_old_plastic_strains"]
        old_state = self.state_variables["_old_state"]
        state = {k: v.copy() for k, v in self.state_variables["_state"].items()}
        # Small against any stress of interest, large against rounding
        difference = 1.0e-9 * self._ref_modulus

        num_points = len(stresses)
        jacobians = np.zeros((num_points, 6, 6))
        plastic_strains = np.zeros((num_points, 6))
        # Zero stress is always a safe place to fall back towards. Its error is the
        # elastic trial stress (nothing flows at zero stress, unless the state says
        # otherwise).
        accepted_stresses = np.zeros_like(stresses)
        accepted_state = {k: v.copy() for k, v in state.items()}
        accepted_errors = np.linalg.norm(
            times_stiffness(strains - old_plastic_strains, slice(None)), axis=1
        )
        active = np.arange(num_points)
        # A stress too small to matter
        negligible = 1.0e-12 * self._ref_modulus
        # How far to move each state variable towards its new value, and by how
        # much it was off the last time
        relaxation = {k: np.ones(num_points) for k in state}
        state_errors = {k: np.zeros_like(v) for k, v in state.items()}

        with np.errstate(over="ignore", invalid="ignore"):
            for iteration in range(1, MAX_ITERATIONS + 1):
                stress = stresses[active]
                x = {k: v[active] for k, v in state.items()}
                at = None if temperature is None else temperature[active]
                bent = self.state_variables.get("geometric_dislocation_density")
                bent = None if bent is None else bent.components[active]
                flow, rates = self._evaluate(stress, x, at, bent)
                if iteration == 1 and np.isnan(flow).any():
                    bad = np.flatnonzero(np.isnan(flow).any(axis=1))[0]
                    raise ValueError(
                        "the flow rule returned NaN at the stress "
                        f"{stress[bad].tolist()} (Mandel components, crystal frame)"
                    )

                # Numerical derivatives with respect to the six stress components
                d_flow = np.empty((len(active), 6, 6))
                d_rates = {
                    k: np.empty((len(active), 6, *v.shape[1:])) for k, v in x.items()
                }
                for j in range(6):
                    nudged = stress.copy()
                    nudged[:, j] += difference
                    flow_j, rates_j = self._evaluate(nudged, x, at, bent)
                    d_flow[:, :, j] = (flow_j - flow) / difference
                    for k in x:
                        d_rates[k][:, j] = (rates_j[k] - rates[k]) / difference

                residual = stress - times_stiffness(
                    strains[active]
                    - old_plastic_strains[active]
                    - time_increment * flow,
                    active,
                )
                errors = np.linalg.norm(residual, axis=1)

                # Where the last step overshot wildly (the error is larger than the
                # stress itself), go half as far
                allowed = np.maximum(
                    2.0 * accepted_errors[active], np.linalg.norm(stress, axis=1)
                )
                # Going back is no use from where we would go back to
                distance = np.linalg.norm(stress - accepted_stresses[active], axis=1)
                overshot = ~(errors <= allowed) & ~(
                    (distance <= negligible) & np.isfinite(errors)
                )
                if overshot.any():
                    back = active[overshot]
                    halfway = 0.5 * (stresses[back] + accepted_stresses[back])
                    stresses[back] = np.where(
                        np.isfinite(halfway), halfway, 0.5 * accepted_stresses[back]
                    )
                    for k in state:
                        state[k][back] = accepted_state[k][back]
                kept = ~overshot
                points = active[kept]
                accepted_stresses[points] = stress[kept]
                accepted_errors[points] = errors[kept]
                for k in state:
                    accepted_state[k][points] = x[k][kept]

                # Newton step
                jacobian = np.eye(6) + time_increment * of(points) @ d_flow[kept]
                try:
                    change = -np.linalg.solve(jacobian, residual[kept][:, :, None])
                except np.linalg.LinAlgError:
                    self._logger.info("Singular matrix in material loop")
                    return None, None, False
                change = change[:, :, 0]
                new_stress = stress[kept] + change
                stresses[points] = new_stress
                jacobians[points] = jacobian
                plastic_strains[points] = old_plastic_strains[
                    points
                ] + time_increment * (
                    flow[kept] + np.einsum("pij,pj->pi", d_flow[kept], change)
                )

                size = np.linalg.norm(change, axis=1)
                converged = np.isfinite(size) & (
                    (size <= TOLERANCE * np.linalg.norm(new_stress, axis=1))
                    | (size / self._ref_modulus < 1.0e-12)
                )
                # The state follows the new stress
                for k in state:
                    new = old_state[k][points] + time_increment * (
                        rates[k][kept]
                        + np.einsum("pj...,pj->p...", d_rates[k][kept], change)
                    )
                    error = new - x[k][kept]
                    small = np.abs(error) <= TOLERANCE * np.abs(new) + 1.0e-12
                    converged &= small.all(axis=tuple(range(1, small.ndim)))
                    # A state that acts strongly on itself overshoots back and
                    # forth, so go only part of the way (Aitken's method, as in
                    # Irons and Tuck 1969)
                    if iteration > 1:
                        relaxation[k][points] = self._relaxation(
                            relaxation[k][points], state_errors[k][points], error
                        )
                    state_errors[k][points] = error
                    weight = relaxation[k][points].reshape(-1, *[1] * (error.ndim - 1))
                    state[k][points] = x[k][kept] + weight * error

                # A converged point takes the whole step
                for k in state:
                    state[k][points[converged]] = x[k][kept][converged] + (
                        state_errors[k][points[converged]]
                    )
                active = np.concatenate([active[overshot], points[~converged]])
                if not len(active):
                    break
            else:
                self._logger.info("Too many iterations in material loop")
                return None, None, False

        self._logger.debug(f"material iterations: {iteration}")
        self.state_variables["_state"] = state
        self.state_variables["_plastic_strains"] = plastic_strains

        tangent = np.linalg.solve(
            jacobians, np.broadcast_to(stiffness, jacobians.shape)
        )
        return (
            Order2SymmetricTensor(stresses, "p").rotate(orientations),
            Order4SymmetricTensor(tangent, "p").rotate(orientations),
            iteration,
        )

    @staticmethod
    def _relaxation(previous, old_errors, errors):
        entries = tuple(range(1, errors.ndim))
        change = errors - old_errors
        size = (change * change).sum(axis=entries)
        estimate = -previous * np.divide(
            (old_errors * change).sum(axis=entries),
            size,
            out=-np.ones_like(size),
            where=size > 0.0,
        )
        return np.clip(estimate, 0.1, 1.0)

    def plastic_distortion(self):
        """The plastic strain of each point, in the sample frame, if the flow rule is
        told how the lattice bends. None otherwise."""
        if self.burgers_vector is None:
            return None
        strains = Order2SymmetricTensor(
            self.state_variables["_old_plastic_strains"], "p"
        )
        return Order2Tensor(
            strains.rotate(self.state_variables["orientations"]).cartesian, "p"
        )

    def dislocation_spacing(self):
        """
        A flow rule does not say how far apart its dislocations are. 300 Burgers
        vectors is typical of a worked metal (0.08 um in copper), and matters only
        to points closer than that.
        """
        return 300.0 * self.burgers_vector

    def harden_by_bending(self, bending):
        """Take the norm of Nye's tensor at each point (1 / length), for what follows."""
        self.state_variables["geometric_dislocation_density"] = Scalar(
            bending / self.burgers_vector, "p"
        )

    def _evaluate(self, stresses, state, temperatures=None, densities=None):
        """The flow rule, from arrays to arrays."""
        # Flow directions such as dev(stress) / norm(dev(stress)) do not exist
        # without shear, so the flow rule is never asked about such a stress
        shear = stresses - stresses[:, :3].mean(axis=1, keepdims=True) * np.array(
            [1.0, 1.0, 1.0, 0.0, 0.0, 0.0]
        )
        difference = 1.0e-9 * self._ref_modulus
        no_shear = np.linalg.norm(shear, axis=1) < difference
        if no_shear.any():
            stresses = stresses.copy()
            stresses[no_shear] += difference * np.array(
                [2.0, -1.0, -1.0, 1.0, 1.0, 1.0]
            )
        tensors = {k: self._as_tensor(k, v) for k, v in state.items()}
        if temperatures is not None:
            tensors["temperature"] = Scalar(temperatures, "p")
        if densities is not None:
            tensors["geometric_dislocation_density"] = Scalar(densities, "p")
        result = self.flow_rule(Order2SymmetricTensor(stresses, "p"), tensors)
        if not (
            isinstance(result, tuple)
            and len(result) == 2
            and isinstance(result[0], Order2SymmetricTensor)
            and isinstance(result[1], dict)
        ):
            raise ValueError(
                "the flow rule must return (plastic_strain_rate, state_rates): an "
                "Order2SymmetricTensor and a dict with a rate for each state"
            )
        flow, rates = result
        if rates.keys() != state.keys():
            raise ValueError(
                f"the flow rule returned rates for {list(rates)}, "
                f"but the state is {list(state)}"
            )
        arrays = dict()
        for k, v in state.items():
            rate = getattr(rates[k], "components", rates[k])
            # one rate for each point serves every entry of a state such as "s"
            if np.shape(rate) == (len(v),) and v.ndim == 2:
                rate = np.asarray(rate)[:, None]
            try:
                arrays[k] = np.broadcast_to(rate, v.shape)
            except ValueError:
                raise ValueError(
                    f"the rate of {k!r} has shape {np.shape(rate)}, which does not "
                    f"fit that state's {v.shape} (points first)"
                ) from None
        return np.broadcast_to(flow.components, stresses.shape), arrays

    def get_memory(self):
        """What a time step starts from, as arrays with a row for each point."""
        plastic_strains = self.state_variables["_old_plastic_strains"]
        state = self.state_variables["_old_state"].values()
        num_points = len(plastic_strains)
        return [plastic_strains, *[v.reshape(num_points, -1) for v in state]]

    def set_memory(self, memory):
        """Start from the arrays of get_memory, side by side."""
        state, end = dict(), 6
        for k, v in self.state_variables["_old_state"].items():
            start, end = end, end + v[0].size
            state[k] = memory[:, start:end].reshape(v.shape).astype(float)
        self.state_variables["_state"] = state
        self.state_variables["_plastic_strains"] = memory[:, :6].astype(float)
        self.update_state_variables()

    def stiffness_now(self):
        """The stiffness of each point, in the sample frame, at its temperature."""
        return self._stiffness.rotate(self._orientations)

    def update_state_variables(self):
        self.state_variables["_old_state"] = self.state_variables["_state"]
        self.state_variables["_old_plastic_strains"] = self.state_variables[
            "_plastic_strains"
        ]
        self._report(self.state_variables)

    def _report(self, state_variables):
        """Put the accepted state under its public names, in the sample frame."""
        orientations = state_variables["orientations"]
        state_variables["plastic_strains"] = Order2SymmetricTensor(
            state_variables["_old_plastic_strains"], "p"
        ).rotate(orientations)
        for k, v in state_variables["_old_state"].items():
            value = self._as_tensor(k, v)
            if isinstance(value, Order2SymmetricTensor):
                value = value.rotate(orientations)
            state_variables[k] = value

    def _as_tensor(self, name, values):
        """A state variable's array, one row for each point, as its tensor."""
        initial = self.initial_state[name]
        return type(initial)(values, "p" + initial.dims_str.replace("p", ""))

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
        stiffness = "a function of temperature"
        if "stiffness" not in self._tables:
            stiffness = np.round(self.stiffness.voigt, 3)
        return (
            f"FlowModel(stiffness={stiffness}, "
            f"flow_rule={getattr(self.flow_rule, '__name__', self.flow_rule)}, "
            f"state={list(self.initial_state)})"
        )

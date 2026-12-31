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

# Names that the model or the solver use for their own results
_TAKEN_NAMES = (
    "orientations",
    "plastic_strains",
    "thermal_expansion_coefficients",
    "stress",
    "strain",
    "thermal_strain",
)
# The six directions a symmetric stress can be nudged in
_DIRECTIONS = Order2SymmetricTensor(np.eye(6), "s")
# A stress with shear, to add to one without
_SHEAR = Order2SymmetricTensor([2.0, -1.0, -1.0, 1.0, 1.0, 1.0])


class FlowModel:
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
    ):
        self.stiffness = stiffness
        self._ref_modulus = float(
            stiffness.directional_modulus(Vector([1, 0, 0])).components
        )
        self.flow_rule = flow_rule
        state = state or {}
        taken = [k for k in state if k in _TAKEN_NAMES or k.startswith("_")]
        if taken:
            raise ValueError(f"the state can't use these names: {taken}")
        self.initial_state = dict()
        for k, v in state.items():
            # whole numbers would otherwise be kept, and hardening cut off
            v = 1.0 * (v if isinstance(v, Order2SymmetricTensor) else Scalar(v))
            if "p" in v.dims_str:
                v = v.reorder("p" + v.dims_str.replace("p", ""))
            self.initial_state[k] = v
        self.thermal_expansion_coefficients = thermal_expansion_coefficients

        self.state_variables = dict()
        self.available_state_variables = ["plastic_strains", *self.initial_state]
        self._state_variable_info = {"plastic_strains": (Order2SymmetricTensor, 0)}
        for k, v in self.initial_state.items():
            entries = v.dims_str.replace("p", "")
            size = v.shape[-1] if isinstance(v, Scalar) and entries else 0
            self._state_variable_info[k] = (type(v), size)
        self._logger = logging.getLogger("FlowModel")

    def initialize(self, orientations):
        num_points = len(orientations)
        for k, v in self.initial_state.items():
            if "p" in v.dims_str and len(v) != num_points:
                raise ValueError(
                    f"the starting value of {k!r} has {len(v)} points, but the "
                    f"model has {num_points} (in Multiphase, those of its phase)"
                )
        state = {
            k: Scalar(np.ones(num_points)) * v for k, v in self.initial_state.items()
        }
        no_strain = Order2SymmetricTensor.zero().repeat(num_points)
        self.state_variables = {
            "orientations": orientations,
            "_state": state,
            "_old_state": state,
            "_plastic_strains": no_strain,
            "_old_plastic_strains": no_strain,
        }
        self._report(self.state_variables)
        if self.thermal_expansion_coefficients is not None:
            self.state_variables["thermal_expansion_coefficients"] = (
                self.thermal_expansion_coefficients.rotate(orientations)
            )
        return self.stiffness.rotate(orientations)

    def calculate_stress_and_tangent(self, strains, guess_stresses, time_increment):
        TOLERANCE = 2.0e-5
        MAX_ITERATIONS = 100
        orientations = self.state_variables["orientations"]
        strains = strains.rotate(orientations.inv)
        stresses = guess_stresses.rotate(orientations.inv)
        old_plastic_strains = self.state_variables["_old_plastic_strains"]
        old_state = self.state_variables["_old_state"]
        state = {k: v.copy() for k, v in self.state_variables["_state"].items()}
        # Small against any stress of interest, large against rounding
        difference = 1.0e-9 * self._ref_modulus

        num_points = len(stresses)
        jacobians = Order4SymmetricTensor.identity().repeat(num_points)
        plastic_strains = old_plastic_strains.copy()
        # Zero stress is always a safe place to fall back towards. Its error is the
        # elastic trial stress (nothing flows at zero stress, unless the state says
        # otherwise).
        accepted_stresses = 0.0 * stresses
        accepted_state = {k: v.copy() for k, v in state.items()}
        accepted_errors = (self.stiffness @ (strains - old_plastic_strains)).norm
        active = np.arange(num_points)
        # A stress too small to matter
        negligible = 1.0e-12 * self._ref_modulus
        # How far to move each state variable towards its new value, and by how
        # much it was off the last time
        relaxation = {k: Scalar(np.ones(num_points)) for k in state}
        state_errors = {k: 0.0 * v for k, v in state.items()}

        with np.errstate(divide="ignore", over="ignore", invalid="ignore"):
            for iteration in range(1, MAX_ITERATIONS + 1):
                stress = stresses[active]
                x = {k: v[active] for k, v in state.items()}
                flow, rates = self._evaluate(stress, x)
                if iteration == 1 and np.isnan(flow.norm.components).any():
                    bad = np.flatnonzero(np.isnan(flow.norm.components))[0]
                    raise ValueError(
                        "the flow rule returned NaN at the stress "
                        f"{stress[bad].components.tolist()} "
                        "(Mandel components, crystal frame)"
                    )

                # Numerical derivatives with respect to the six stress components
                d_flow = Order4SymmetricTensor.zero()
                nudged_rates = []
                for direction in _DIRECTIONS:
                    nudged_flow, nudged = self._evaluate(
                        stress + difference * direction, x
                    )
                    d_flow = d_flow + ((nudged_flow - flow) / difference).outer(
                        direction
                    )
                    nudged_rates.append(nudged)

                # Backward Euler: stress = stiffness @ (strain - plastic strain)
                residual = stress - self.stiffness @ (
                    strains[active]
                    - old_plastic_strains[active]
                    - time_increment * flow
                )
                errors = residual.norm

                # Where the last step overshot wildly (the error is larger than the
                # stress itself), go half as far
                within = (
                    errors.components <= 2.0 * accepted_errors[active].components
                ) | (errors.components <= stress.norm.components)
                # Going back is no use from where we would go back to
                distance = (stress - accepted_stresses[active]).norm.components
                overshot = ~within & ~(
                    (distance <= negligible) & np.isfinite(errors.components)
                )
                if overshot.any():
                    back = active[overshot]
                    halfway = 0.5 * (stresses[back] + accepted_stresses[back])
                    lost = ~np.isfinite(halfway.norm.components)
                    halfway[lost] = 0.5 * accepted_stresses[back][lost]
                    stresses[back] = halfway
                    for k in state:
                        state[k][back] = accepted_state[k][back]
                kept = ~overshot
                points = active[kept]
                accepted_stresses[points] = stress[kept]
                accepted_errors[points] = errors[kept]
                for k in state:
                    accepted_state[k][points] = x[k][kept]

                # Newton step
                jacobian = (
                    Order4SymmetricTensor.identity()
                    + time_increment * self.stiffness @ d_flow[kept]
                )
                try:
                    change = -jacobian.solve(residual[kept])
                except np.linalg.LinAlgError:
                    self._logger.info("Singular matrix in material loop")
                    return None, None, False
                new_stress = stress[kept] + change
                stresses[points] = new_stress
                jacobians[points] = jacobian
                plastic_strains[points] = old_plastic_strains[
                    points
                ] + time_increment * (flow[kept] + d_flow[kept] @ change)

                size = change.norm.components
                converged = np.isfinite(size) & (
                    (size <= TOLERANCE * new_stress.norm.components)
                    | (size / self._ref_modulus < 1.0e-12)
                )
                # The state follows the new stress, to first order: each rate changes
                # by its derivative along each direction, times that part of the step
                steps = [(change * e) / difference for e in _DIRECTIONS]
                for k in state:
                    rate = follow = rates[k][kept]
                    for step, nudged in zip(steps, nudged_rates):
                        follow = follow + step * (nudged[k][kept] - rate)
                    new = old_state[k][points] + time_increment * follow
                    error = new - x[k][kept]
                    small = np.abs(error.components) <= (
                        TOLERANCE * np.abs(new.components) + 1.0e-12
                    )
                    converged &= small.all(axis=tuple(range(1, small.ndim)))
                    # A state that acts strongly on itself overshoots back and
                    # forth, so go only part of the way (Aitken's method, as in
                    # Irons and Tuck 1969)
                    if iteration > 1:
                        relaxation[k][points] = self._relaxation(
                            relaxation[k][points], state_errors[k][points], error
                        )
                    state_errors[k][points] = error
                    state[k][points] = x[k][kept] + relaxation[k][points] * error

                # A converged point takes the whole step
                for k in state:
                    state[k][points[converged]] = (
                        x[k][kept][converged] + state_errors[k][points[converged]]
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

        tangent = jacobians.solve(self.stiffness)
        return (
            stresses.rotate(orientations),
            tangent.rotate(orientations),
            iteration,
        )

    @staticmethod
    def _relaxation(previous, old_errors, errors):
        def over_entries(product):
            for dim in product.dims.replace("p", ""):
                product = product.sum(dim)
            return product

        change = errors - old_errors
        size = over_entries(change * change)
        estimate = -previous * over_entries(old_errors * change) / size
        unchanged = ~(size.components > 0.0)
        estimate[unchanged] = previous[unchanged]
        return estimate.apply(lambda weight: np.clip(weight, 0.1, 1.0))

    def _evaluate(self, stress, state):
        """The flow rule, each rate shaped like what it is the rate of."""
        # Flow directions such as dev(stress) / norm(dev(stress)) do not exist
        # without shear, so the flow rule is never asked about such a stress
        difference = 1.0e-9 * self._ref_modulus
        no_shear = stress.dev.norm.components < difference
        if no_shear.any():
            stress = stress.copy()
            stress[no_shear] = stress[no_shear] + difference * _SHEAR
        result = self.flow_rule(stress, dict(state))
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
        shaped = dict()
        for k, v in state.items():
            # one rate for each point serves every entry of a state such as "s"
            try:
                rate = rates[k]
                if isinstance(rate, np.ndarray):
                    rate = type(v)(rate)
                shaped[k] = 0.0 * v + rate
                fits = shaped[k].shape == v.shape and type(shaped[k]) is type(v)
            except (TypeError, ValueError):
                fits = False
            if not fits:
                shape = np.shape(getattr(rates[k], "components", rates[k]))
                raise ValueError(
                    f"the rate of {k!r} has shape {shape}, which does not fit that "
                    f"state's {v.shape} (points first)"
                )
        flow = 0.0 * stress + flow
        if flow.shape != stress.shape:
            raise ValueError(
                f"the plastic strain rate has shape {flow.shape}, but there is one "
                f"for each of {len(stress)} points (is a sum over slip systems missing?)"
            )
        return flow, shaped

    def update_state_variables(self):
        self.state_variables["_old_state"] = self.state_variables["_state"]
        self.state_variables["_old_plastic_strains"] = self.state_variables[
            "_plastic_strains"
        ]
        self._report(self.state_variables)

    def _report(self, state_variables):
        """Put the accepted state under its public names, in the sample frame."""
        orientations = state_variables["orientations"]
        state_variables["plastic_strains"] = state_variables[
            "_old_plastic_strains"
        ].rotate(orientations)
        for k, v in state_variables["_old_state"].items():
            if isinstance(v, Order2SymmetricTensor):
                v = v.rotate(orientations)
            state_variables[k] = v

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
            f"FlowModel(stiffness={np.round(self.stiffness.voigt, 3)}, "
            f"flow_rule={getattr(self.flow_rule, '__name__', self.flow_rule)}, "
            f"state={list(self.initial_state)})"
        )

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

from materialite import Order2SymmetricTensor, Order4SymmetricTensor
from materialite.models.small_strain_fft.history import (
    get_history_variables,
    get_state,
    initialize_from_history,
)


class Multiphase:
    def __init__(self, phases, models, indices, num_points):
        self.phases = phases
        self.models = models
        self.indices = indices
        self.num_points = num_points
        self.available_state_variables = []
        for m in self.models:
            new_state_variables = m.available_state_variables
            if new_state_variables is not None:
                self.available_state_variables += m.available_state_variables
        self._output_variable_info = None

    @classmethod
    def from_material(cls, material, phase_label, phases, constitutive_models):
        phase_indices = material.get_region_indices(region_label=phase_label)
        return cls(
            phases, constitutive_models, [phase_indices[p] for p in phases], material.num_points
        )

    @property
    def history_variables(self):
        return {k: v for m in self.models for k, v in get_history_variables(m).items()}

    def initialize(self, orientations, history=None):
        tangent = Order4SymmetricTensor.zero().repeat(self.num_points)
        for m, i in zip(self.models, self.indices):
            if history is None:
                tangent_i = m.initialize(orientations[i])
            else:
                history_i = {
                    k: _drop_unused(history[k][i]) for k in m.history_variables
                }
                tangent_i = initialize_from_history(m, orientations[i], history_i)
                if np.any(tangent_i.components):
                    self._check_unused(m, {k: v[i] for k, v in history.items()})
            tangent[i] = tangent_i
        return tangent

    def _check_unused(self, model, history):
        # E.g., a new elastic phase would take the plastic strains that were there for elastic
        used = ["stress", "strain", "thermal_strain", *model.history_variables]
        for name in [n for n in history if n not in used]:
            values = history[name].components.reshape(len(history[name]), -1)
            known = np.sum(~np.isnan(values).all(axis=1))
            if known:
                raise ValueError(
                    f"Can't continue from the last simulation: {type(model).__name__} doesn't use history_{name}, "
                    + f"but {known} of its points have it. They probably belonged to a different phase."
                )

    def get_state(self):
        """
        State variables that a later simulation needs to continue from this one. Values are
        NaN at points where the constitutive model doesn't have a variable.
        """
        states = [get_state(m, len(i)) for m, i in zip(self.models, self.indices)]
        combined = dict()
        for name in self.history_variables:
            values = [s[name] for s in states if name in s]
            shape = np.max([v.components.shape[1:] for v in values], axis=0).astype(int)
            components = np.full((self.num_points, *shape), np.nan)
            for state, i in zip(states, self.indices):
                if name in state:
                    v = state[name].components
                    components[(i, *[slice(n) for n in v.shape[1:]])] = v
            combined[name] = type(values[0])(components, values[0].dims_str)
        return combined

    def calculate_stress_and_tangent(self, strain, guess_stress, time_increment):
        stress = Order2SymmetricTensor.zero().repeat(self.num_points)
        tangent = Order4SymmetricTensor.zero().repeat(self.num_points)
        iterations = []
        for m, i in zip(self.models, self.indices):
            stress_i, tangent_i, converged = m.calculate_stress_and_tangent(
                strain[i], guess_stress[i], time_increment
            )
            if not converged:
                return None, None, converged
            stress[i] = stress_i
            tangent[i] = tangent_i
            iterations.append(converged)
        return stress, tangent, np.max(iterations)

    def calculate_thermal_strain(self, temperature_increment):
        thermal_strain = Order2SymmetricTensor.zero().repeat(self.num_points)
        for m, i in zip(self.models, self.indices):
            # Outside the temperature history the increment is one number for all points
            pointwise = "p" in temperature_increment.dims_str
            thermal_strain[i] = m.calculate_thermal_strain(
                temperature_increment[i] if pointwise else temperature_increment
            )
        return thermal_strain

    def update_state_variables(self):
        for m in self.models:
            m.update_state_variables()

    def postprocess(self, output_variables):
        outputs = self.generate_outputs(output_variables)
        for m in self.models:
            m.state_variables = dict()
        return outputs

    def generate_outputs(self, output_variables=None):
        outputs = dict()
        if output_variables is None:
            return outputs
        if self._output_variable_info is None:
            self._output_variable_info = dict()
            for v in output_variables:
                if v not in self.available_state_variables:
                    raise ValueError(
                        f"output variable {v} is not available in any constitutive models in this simulation"
                    )
                shape_v = 0
                for m in self.models:
                    type_vm, shape_vm = m._state_variable_info.get(v, (None, None))
                    if type_vm is None:
                        continue
                    shape_v = shape_vm if shape_vm > shape_v else shape_v
                    type_v = type_vm
                shape_v = [self.num_points, shape_v] if shape_v > 0 else self.num_points
                self._output_variable_info[v] = (type_v, shape_v)
        for v in output_variables:
            type_v, shape_v = self._output_variable_info[v]
            data_v = type_v.zero().repeat(shape_v)
            for m, i in zip(self.models, self.indices):
                data_vm = m.state_variables.get(v, None)
                if data_vm is None:
                    continue
                try:
                    data_v[i] = data_vm
                except ValueError:
                    data_v[i, : data_vm.shape[-1]] = data_vm
            outputs[v] = data_v
        return outputs


def _drop_unused(tensor):
    # Phases can have different numbers of slip systems
    if tensor.num_dims == 1:
        return tensor
    used = ~np.all(np.isnan(tensor.components), axis=0)
    return tensor[:, used]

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
from materialite.tensor import Order2Tensor


class Multiphase:
    def __init__(self, phases, models, indices, num_points):
        self.phases = phases
        self.models = models
        self.indices = indices
        self.num_points = num_points
        # Bending is felt from neighbor to neighbor, across phases too: a phase that
        # deforms without saying how much would pass for one that stays rigid
        bends = [getattr(m, "burgers_vector", None) is not None for m in self.models]
        if any(bends):
            for m, bend in zip(self.models, bends):
                if not bend and m.available_state_variables is not None:
                    raise ValueError(
                        "with a burgers_vector in one phase, every phase that deforms "
                        f"plastically needs one, and {type(m).__name__} has none"
                    )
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
            phases,
            constitutive_models,
            [phase_indices[p] for p in phases],
            material.num_points,
        )

    def initialize(self, orientations):
        tangent = Order4SymmetricTensor.zero().repeat(self.num_points)
        for m, i in zip(self.models, self.indices):
            tangent_i = m.initialize(orientations[i])
            tangent[i] = tangent_i
        return tangent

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

    def update_state_variables(self):
        for m in self.models:
            m.update_state_variables()

    def plastic_distortion(self):
        """The plastic distortion of the phases that give one, and zero elsewhere."""
        distortions = [
            getattr(m, "plastic_distortion", lambda: None)() for m in self.models
        ]
        if all(d is None for d in distortions):
            return None
        distortion = Order2Tensor(np.zeros((self.num_points, 3, 3)), "p")
        for d, i in zip(distortions, self.indices):
            if d is not None:
                distortion[i] = d
        return distortion

    def dislocation_spacing(self):
        """The distance between dislocations at each point, in the phases that bend."""
        spacing = np.zeros(self.num_points)
        for m, i in zip(self.models, self.indices):
            if getattr(m, "burgers_vector", None) is not None:
                spacing[i] = m.dislocation_spacing()
        return spacing

    def harden_by_bending(self, bending):
        for m, i in zip(self.models, self.indices):
            if getattr(m, "burgers_vector", None) is not None:
                m.harden_by_bending(bending[i])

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

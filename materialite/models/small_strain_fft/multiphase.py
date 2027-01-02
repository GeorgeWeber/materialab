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

import copy

import numpy as np

from materialite import Order2SymmetricTensor, Order4SymmetricTensor
from materialite.models.memory import unwrap
from materialite.tensor import Order2Tensor


class Multiphase:
    def __init__(self, phases, models, indices, num_points):
        # Wrappers, such as Meltable or Damageable, and what else makes material new
        if any(hasattr(m, "wrapped") or hasattr(m, "new_material") for m in models):
            raise NotImplementedError(
                "Wrap the whole model, as Damageable(Multiphase(...)), rather than its "
                "phases"
            )
        self.phases = phases
        # A model holds the state of its own points, so phases cannot share one
        self.models = [
            copy.deepcopy(m) if any(m is n for n in models[:i]) else m
            for i, m in enumerate(models)
        ]
        self.indices = indices
        self.num_points = num_points
        # Bending is felt from neighbor to neighbor, across phases too: a phase that
        # deforms without saying how much would pass for one that stays rigid
        inside = [unwrap(m) for m in self.models]
        bends = [getattr(m, "burgers_vector", None) is not None for m in inside]
        if any(bends):
            for m, bend in zip(inside, bends):
                if not bend and getattr(m, "memory", None) != []:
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

    @property
    def depends_on_temperature(self):
        return any(getattr(m, "depends_on_temperature", False) for m in self.models)

    @property
    def has_thermal_expansion(self):
        return any(getattr(m, "has_thermal_expansion", True) for m in self.models)

    def reorient(self, orientations, keep_strain=True):
        """Give the points new lattice orientations in the phases that can turn."""
        for m, i in zip(self.models, self.indices):
            if hasattr(m, "reorient"):
                m.reorient(orientations[i], keep_strain)

    def set_temperature(self, temperature):
        pointwise = "p" in temperature.dims_str
        dependent = [
            m.set_temperature(temperature[i] if pointwise else temperature)
            for m, i in zip(self.models, self.indices)
            if hasattr(m, "set_temperature")
        ]
        return any(dependent)

    def stiffness_now(self):
        """The stiffness of each point, in the sample frame, at its temperature."""
        stiffness = Order4SymmetricTensor.zero().repeat(self.num_points)
        for m, i in zip(self.models, self.indices):
            stiffness[i] = m.stiffness_now()
        return stiffness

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

    def plastic_distortion(self):
        """The plastic distortion of the phases that give one, and zero elsewhere."""
        distortions = [
            getattr(unwrap(m), "plastic_distortion", lambda: None)()
            for m in self.models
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
            if getattr(unwrap(m), "burgers_vector", None) is not None:
                spacing[i] = unwrap(m).dislocation_spacing()
        return spacing

    def harden_by_bending(self, bending):
        for m, i in zip(self.models, self.indices):
            if getattr(unwrap(m), "burgers_vector", None) is not None:
                unwrap(m).harden_by_bending(bending[i])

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
                if isinstance(shape_v, list):
                    data_v[i, : data_vm.shape[-1]] = data_vm
                else:
                    data_v[i] = data_vm
            outputs[v] = data_v
        return outputs

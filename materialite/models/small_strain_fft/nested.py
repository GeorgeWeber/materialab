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

"""
Lets scales nest: a small Material acts as the constitutive model at each point of a bigger one.

``Nested(grains, crystal)`` is used like any other constitutive model. Each point of the bigger
Material holds its own copy of ``grains``, which is strained as much as the point and answers with
its average stress. So nobody has to invent a model for what many grains do together.

All copies are solved at once, as one simulation of many separate boxes. The stiffness that the
bigger simulation needs is the answer of each box to six small strains, so it works for every
constitutive model, also for one that is itself nested.

This is the FE2 method [1, 2] with FFTs on both scales, and it makes the same assumption: what is
inside a point is much smaller than the distance over which the load changes.

[1]: F. Feyel, J.-L. Chaboche. FE2 multiscale approach for modelling the elastoviscoplastic behaviour of long fibre SiC/Ti composite materials. Computer Methods in Applied Mechanics and Engineering, 2000, 183:309–330. doi: 10.1016/S0045-7825(99)00224-8
[2]: J. Kochmann, S. Wulfinghoff, L. Ehle, J. Mayer, B. Svendsen, S. Reese. Efficient and accurate two-scale FE-FFT-based prediction of the effective material behavior of elasto-viscoplastic polycrystals. Computational Mechanics, 2018, 61:751–764. doi: 10.1007/s00466-017-1476-2
"""

from copy import deepcopy

import numpy as np
from materialite.material import Material
from materialite.models.memory import (
    _ENDS,
    get_state,
    identify,
    set_state,
    write_memory,
)
from materialite.models.small_strain_fft.load_schedule import LoadSchedule
from materialite.models.small_strain_fft.minres import minres
from materialite.models.small_strain_fft.multiphase import Multiphase
from materialite.models.small_strain_fft.small_strain_fft import SmallStrainFFT
from materialite.tensor import (
    Order2SymmetricTensor,
    Order4SymmetricTensor,
    Orientation,
    Scalar,
)
from scipy.fft import irfftn, rfftn
from scipy.sparse.linalg import LinearOperator


class Nested:
    """
    A constitutive model that is a small Material.

    Parameters
    ----------
    material : Material or list of Materials
        What is inside a point. With a list, each point gets its own Material; they all need the
        same dimensions. Different random grains in each point cost nothing extra, and average out
        what is special about a few grains. The orientation of a point turns what is inside.
    constitutive_model
        Constitutive model at the points of the small Material.
    orientation_label : str, default "orientation"
        Field of the small Material that contains its orientations.
    tolerance : float, default 1.0e-4
        Largest stress imbalance inside, relative to the stress. Keep it well below the
        ``global_tolerance`` of the simulation, but above the tolerance of the constitutive model.
    """

    memory = ["inside"]

    def __init__(
        self,
        material,
        constitutive_model,
        orientation_label="orientation",
        tolerance=1.0e-4,
    ):
        self.materials = (
            [material] if isinstance(material, Material) else list(material)
        )
        if hasattr(constitutive_model, "get_own_memory"):
            raise NotImplementedError(
                f"{type(constitutive_model).__name__} can't be used inside a point yet. "
                "Wrap the Nested model instead."
            )
        self.constitutive_model = constitutive_model
        self.orientation_label = orientation_label
        self.tolerance = tolerance
        self.state_variables = dict()
        self.available_state_variables = None
        self._state_variable_info = dict()

        self._dimensions = tuple(int(n) for n in self.materials[0].dimensions)
        self._size = self.materials[0].num_points
        if any(tuple(m.dimensions) != self._dimensions for m in self.materials):
            raise ValueError(
                "The Materials inside the points need the same dimensions."
            )
        # They share one projection, which depends on the ratios of the spacings
        active = self.materials[0].dimensions > 1
        shapes = [m.spacing[active] / np.max(m.spacing[active]) for m in self.materials]
        if not np.allclose(shapes, shapes[0]):
            raise ValueError(
                "The Materials inside the points need the same ratios of spacings."
            )
        if len(self.materials) > 1 and isinstance(constitutive_model, Multiphase):
            raise ValueError(
                "Multiphase knows the phases of one Material, so it can't be used with a list of Materials."
            )
        # With a mean strain of zero, the projection keeps only what is out of balance inside
        zero = Order2SymmetricTensor.zero()
        solver = SmallStrainFFT(
            LoadSchedule.from_constant_rates(zero, zero, stress_mask=np.zeros(6))
        )
        solver._dimensions = self.materials[0].dimensions
        solver._spacing = self.materials[0].spacing
        solver._G_type = "staggered"
        self._projection = solver._get_projection_operator()
        if any(np.any(solver.get_solid(m) < 1) for m in self.materials):
            raise ValueError(
                "Nested can't have pores or surfaces inside a point yet (field solid)."
            )

        self._fingerprints = [self._get_fingerprint(m) for m in self.materials]
        self._orientations = None
        self._model = None
        self._solutions = None

    def initialize(self, orientations):
        num_points = len(orientations)
        if len(self.materials) not in (1, num_points):
            raise ValueError(
                f"There are {len(self.materials)} Materials for {num_points} points."
            )
        self._orientations = orientations
        self._model, tangents = self._initialize_inside(self.materials, num_points)
        self._smallest_stress = 1.0e-10 * np.abs(tangents).max()
        zeros = np.zeros((num_points, self._size, 6))
        self._solutions = [(zeros, zeros, *self._get_responses(tangents))] * 2
        self._store_state()
        return self._get_mean_tangents()

    def calculate_stress_and_tangent(self, strains, guess_stresses, time_increment):
        MAX_ITERATIONS = 20
        mean_strains = strains.rotate(self._orientations.inv).components

        # Start from the closest solution: the end of the last time step, or the latest one
        changes = [mean_strains - e.mean(axis=1) for e, *_ in self._solutions]
        closest = np.argmin([np.linalg.norm(change) for change in changes])
        change = changes[closest][:, np.newaxis, :, np.newaxis]
        strains, stresses, strain_responses, stress_responses = self._solutions[closest]
        strains = strains + (strain_responses @ change)[..., 0]
        if not np.any(stresses):
            stresses = (stress_responses @ change)[..., 0]

        for _ in range(MAX_ITERATIONS):
            stresses, tangents, iterations = self._model.calculate_stress_and_tangent(
                Order2SymmetricTensor(strains.reshape(-1, 6), "p"),
                Order2SymmetricTensor(stresses.reshape(-1, 6), "p"),
                time_increment,
            )
            if not iterations:
                return None, None, iterations
            stresses = stresses.components.reshape(strains.shape)
            tangents = tangents.components.reshape(*strains.shape, 6)
            imbalance = self._project(stresses[..., np.newaxis])
            average_stress = np.sqrt(np.mean(np.sum(stresses**2, axis=-1)))
            allowed = self.tolerance * max(average_stress, self._smallest_stress)
            if np.max(np.abs(imbalance)) <= allowed:
                break
            strains = strains - self._solve(tangents, imbalance)[..., 0]
        else:
            return None, None, False

        self._solutions[1] = (strains, stresses, *self._get_responses(tangents))
        self._store_state()
        mean_stresses = Order2SymmetricTensor(stresses.mean(axis=1), "p")
        return (
            mean_stresses.rotate(self._orientations),
            self._get_mean_tangents(),
            iterations,
        )

    def update_state_variables(self):
        inside = self.state_variables["inside"].components
        inside = inside[:, 1:].reshape(len(inside) * self._size, -1)
        set_state(self._model, inside[:, 12:])
        strains, stresses = [
            values.reshape(-1, self._size, 6)
            for values in (inside[:, :6], inside[:, 6:12])
        ]
        self._solutions = [(strains, stresses, *self._solutions[1][2:])] * 2

    def postprocess(self, output_variables=None):
        outputs = self.generate_outputs(output_variables)
        self.state_variables = dict()
        self._model = self._solutions = None
        return outputs

    def generate_outputs(self, output_variables=None):
        if output_variables is not None:
            outputs = {k: self.state_variables.get(k, None) for k in output_variables}
        else:
            outputs = dict()
        return outputs

    def calculate_thermal_strain(self, temperature_increment):
        raise ValueError("Nested can't be used with a temperature history.")

    def look_inside(self, material, point):
        """
        Take the small Material out of a point, after a simulation with ``remember=True``.

        Parameters
        ----------
        material : Material
            The bigger Material.
        point : int
            Number of the point in the bigger Material.

        Returns
        -------
        Material
            The small Material with its ``strain`` and ``stress``, not turned by the orientation of
            the point. It remembers them, so it can be deformed further by itself.
        """
        memory = material.extract("memory").components[[point]]
        # What the model remembers, without what wrappers and the solver add after it
        width = int(memory[0, _ENDS[-3]])
        state = memory[:, _ENDS[-1] : _ENDS[-1] + width]
        matches = np.abs(state[0, 0] - self._fingerprints) < 1.0e-6
        if not np.any(matches):
            raise ValueError(
                f"None of the Materials of this model is in point {point}."
            )
        inside = self.materials[np.argmax(matches)]
        nested = Nested(inside, self.constitutive_model, self.orientation_label)
        nested.initialize(Orientation.identity().repeat(1))
        identities = identify(nested._model, self._size)
        set_state(nested, state)
        strains, stresses = nested._solutions[0][:2]
        fields = {
            "strain": Order2SymmetricTensor(strains[0], "p"),
            "stress": Order2SymmetricTensor(stresses[0], "p"),
        }
        inside = inside.create_fields(fields)
        orientations = inside.extract(self.orientation_label)
        no_strain = Order2SymmetricTensor.zero().repeat(self._size)
        return write_memory(
            inside,
            nested._model,
            identities,
            orientations,
            np.ones(self._size),
            *fields.values(),
            no_strain,
            no_strain,
        )

    def _get_fingerprint(self, material):
        """One number that is different for other orientations or phases."""
        rotations = material.extract(self.orientation_label).rotation_matrix
        phases = getattr(self.constitutive_model, "indices", [])
        values = np.concatenate([rotations.ravel(), *phases])
        return np.random.default_rng(0).random(len(values)) @ values

    def _initialize_inside(self, materials, num_points):
        """Constitutive model and tangents of all points inside all points."""
        rotations = [
            m.extract(self.orientation_label).rotation_matrix for m in materials
        ]
        rotations = np.concatenate(rotations * (num_points // len(materials)))
        model = deepcopy(self.constitutive_model)
        if isinstance(model, Multiphase):
            starts = self._size * np.arange(num_points)[:, np.newaxis]
            indices = [(starts + i).ravel() for i in model.indices]
            model = Multiphase(model.phases, model.models, indices, len(rotations))
        tangents = model.initialize(Orientation(rotations, "p")).components
        return model, tangents.reshape(num_points, self._size, 6, 6)

    def _store_state(self):
        """Remember the Material inside each point, with the strain, stress and state inside."""
        strains, stresses = self._solutions[1][:2]
        num_points = len(strains)
        state = get_state(self._model, num_points * self._size)
        values = [strains, stresses, state.reshape(num_points, self._size, -1)]
        inside = np.concatenate(values, axis=-1).reshape(num_points, -1)
        fingerprints = np.broadcast_to(self._fingerprints, num_points)
        self.state_variables["inside"] = Scalar(np.c_[fingerprints, inside], "ps")

    def _get_responses(self, tangents):
        """Change of the strain and stress inside for each mean strain of one."""
        imbalance = self._project(tangents)
        strain_responses = np.eye(6) - self._solve(tangents, imbalance)
        return strain_responses, tangents @ strain_responses

    def _get_mean_tangents(self):
        stress_responses = self._solutions[1][3]
        tangents = Order4SymmetricTensor(stress_responses.mean(axis=1), "p")
        return tangents.rotate(self._orientations)

    def _solve(self, tangents, imbalance):
        """Strains with a mean of zero that cause this imbalance."""

        def get_imbalance(strains):
            return self._project(tangents @ strains.reshape(imbalance.shape)).ravel()

        size = imbalance.size
        operator = LinearOperator((size, size), matvec=get_imbalance, dtype="float")
        strains, _ = minres(A=operator, b=imbalance.ravel(), rtol=1.0e-3)
        return strains.reshape(imbalance.shape)

    def _project(self, stresses):
        """The part of the stress inside each point that is out of balance."""
        axes = (1, 2, 3)
        grids = stresses.reshape(len(stresses), *self._dimensions, 6, -1)
        projected = self._projection @ rfftn(grids, axes=axes)
        return irfftn(projected, self._dimensions, axes=axes).reshape(stresses.shape)

    def __repr__(self):
        return (
            f"Nested(materials={len(self.materials)} of {self._dimensions} points, "
            + f"constitutive_model={self.constitutive_model})"
        )

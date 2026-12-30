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
from materialite.models.model import Model
from materialite.tensor import Vector


class Displacement(Model):
    """The displacement that a solved strain field implies.

    For strain from SmallStrainFFT with its default staggered grid, which this inverts exactly.
    The result is the periodic fluctuation plus the mean strain times position, at the points,
    with no mean rotation. Points must be cubes.

    Parameters
    ----------
    strain_field : str, default "strain"

    Examples
    --------
    >>> solved = polycrystal.run(SmallStrainFFT(load_schedule, end_time=1.0,
    ...                          constitutive_model=law)).run(Displacement())
    """

    def __init__(self, strain_field="strain"):
        self.strain_field = strain_field

    def run(self, material, displacement_label="displacement"):
        material = self.verify_material(material, [self.strain_field])
        if not np.allclose(material.spacing, material.spacing[0]):
            raise ValueError(
                "Points must be cubes: spacing must be the same on all axes."
            )
        shape = tuple(material.dimensions)
        strain = material.extract(self.strain_field)
        strain = strain.components.reshape(shape + (6,))
        mean = strain.mean((0, 1, 2))

        waves = np.meshgrid(
            *[2 * np.pi * np.fft.fftfreq(n) for n in shape], indexing="ij"
        )
        forward = [np.exp(1j * k) - 1 for k in waves]
        backward = [-np.conj(f) for f in forward]
        # Mandel strain from staggered displacement, in Fourier space
        operator = np.zeros(shape + (6, 3), dtype=complex)
        for i in range(3):
            operator[..., i, i] = forward[i]
        for c, (i, j) in zip((3, 4, 5), ((1, 2), (0, 2), (0, 1))):
            operator[..., c, i] = backward[j] / np.sqrt(2)
            operator[..., c, j] = backward[i] / np.sqrt(2)

        spectrum = np.fft.fftn(strain - mean, axes=(0, 1, 2))
        adjoint = np.conj(np.swapaxes(operator, -1, -2))
        normal = adjoint @ operator
        normal[0, 0, 0] = np.eye(3)
        solution = np.linalg.solve(normal, adjoint @ spectrum[..., None])[..., 0]
        solution[0, 0, 0] = 0
        faces = np.fft.ifftn(solution, axes=(0, 1, 2)).real

        # u_i lives on the faces normal to axis i; average the two faces of each point
        centers = np.stack(
            [
                (faces[..., i] + np.roll(faces[..., i], -1, axis=i)) / 2
                for i in range(3)
            ],
            -1,
        )
        index = np.stack(np.indices(shape), -1)
        positions = material.origin + index * material.spacing
        rows, columns = [0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]
        mean_matrix = np.zeros((3, 3))
        for value, i, j in zip(mean, rows, columns):
            mean_matrix[i, j] = mean_matrix[j, i] = value / (
                1 if i == j else np.sqrt(2)
            )
        displacement = positions @ mean_matrix + centers * material.spacing
        return material.create_fields(
            {displacement_label: Vector(displacement.reshape(-1, 3))}
        )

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

"""Functions of tensors that need no Material.

Call them directly, or on the fields of a Material with ``Material.apply``.
"""

import numpy as np

from materialite.tensor import Order2SymmetricTensor, Vector


def displacement_from_strain(strain, dimensions, spacing, origin=(0.0, 0.0, 0.0)):
    """The displacement that a solved strain field implies.

    For strain from SmallStrainFFT with its default staggered grid, which this inverts
    exactly. The result is the periodic fluctuation plus the mean strain times position, at
    the points, with no mean rotation.

    Parameters
    ----------
    strain : Order2SymmetricTensor
        One for each point of the grid.
    dimensions : sequence of 3 int
    spacing : sequence of 3 float
        The same on all axes: points must be cubes.
    origin : sequence of 3 float, optional
        Position of the first point.

    Returns
    -------
    Vector
        One for each point.

    Examples
    --------
    >>> material = material.apply(
    ...     displacement_from_strain,
    ...     "strain",
    ...     "dimensions",
    ...     "spacing",
    ...     return_="displacement",
    ... )
    """
    if not np.allclose(spacing, spacing[0]):
        raise ValueError("Points must be cubes: spacing must be the same on all axes.")
    shape = tuple(dimensions)
    strain = strain.components.reshape(shape + (6,))
    mean = strain.mean((0, 1, 2))

    waves = np.meshgrid(*[2 * np.pi * np.fft.fftfreq(n) for n in shape], indexing="ij")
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
        [(faces[..., i] + np.roll(faces[..., i], -1, axis=i)) / 2 for i in range(3)],
        -1,
    )
    positions = np.asarray(origin) + np.stack(np.indices(shape), -1) * spacing
    mean_matrix = Order2SymmetricTensor(mean).cartesian
    displacement = positions @ mean_matrix + centers * spacing
    return Vector(displacement.reshape(-1, 3))


def strain_from_displacement(displacement, dimensions, spacing):
    """The strain of a displacement field: the stretch U - I of F = R U.

    Turning is not strain, however large. Gradients are central differences.

    Parameters
    ----------
    displacement : Vector
        One for each point of the grid.
    dimensions : sequence of 3 int
        An axis of one point has no gradient along it.
    spacing : sequence of 3 float

    Returns
    -------
    Order2SymmetricTensor
        One for each point, in the axes before the deformation.
    """
    shape = tuple(dimensions)
    values = displacement.components.reshape(shape + (3,))
    gradient = np.tile(np.eye(3), shape + (1, 1))
    for axis, size in enumerate(shape):
        if size > 1:
            gradient[..., axis] += np.gradient(values, spacing[axis], axis=axis)
    _, stretches, directions = np.linalg.svd(gradient.reshape(-1, 3, 3))
    stretch = np.swapaxes(directions, -1, -2) @ (stretches[..., None] * directions)
    return Order2SymmetricTensor.from_cartesian(stretch - np.eye(3))

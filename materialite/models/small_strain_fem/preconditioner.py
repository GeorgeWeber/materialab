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
#
# This preconditioner is based on the following reference:
# [1]: R.E. Lynch, J.R. Rice, D.H. Thomas. Direct solution of partial difference equations by tensor product methods. Numerische Mathematik, 1964, 6:185-199. doi: 10.1007/BF01386067

import numpy as np
from scipy.linalg import eigh

from materialite.models.small_strain_fem.voxel_elements import BASIS
from materialite.tensor import Scalar, Vector

# Names of the grid directions' modes
MODES = {"x": "a", "y": "b", "z": "c"}


def _line_matrices(num_elements, spacing, periodic):
    """Stiffness and mass matrices of linear elements along a line."""
    size = num_elements if periodic else num_elements + 1
    stiffness, mass = np.zeros((size, size)), np.zeros((size, size))
    for element in range(num_elements):
        ends = [element, (element + 1) % size]
        for i, row in enumerate(ends):
            for j, column in enumerate(ends):
                stiffness[row, column] += (1.0 if i == j else -1.0) / spacing
                mass[row, column] += (2.0 if i == j else 1.0) * spacing / 6.0
    return stiffness, mass


class Preconditioner:
    """
    The exact inverse for a box of one isotropic material, ignoring how the three
    components of the displacement are coupled.

    Without the coupling, each component's matrix is a sum of products of
    matrices along the three directions, so it is inverted by their
    eigenvectors (fast diagonalization). This holds for faces that are held or
    free as a whole, and for periodic directions; its iterations then do not grow
    with the size of the grid.
    """

    def __init__(self, grid, held_faces):
        # held_faces[c][d]: whether component c is held on the low and high face of d
        self.grid = grid
        self.parts = dict()
        for c in "xyz":
            modes, values, keep = dict(), dict(), dict()
            for d, size in zip("xyz", grid.dimensions):
                stiffness, mass = _line_matrices(
                    size, grid.spacing[d], grid.periodic[d]
                )
                low, high = held_faces[c][d]
                keep[d] = (int(low), int(high))
                free = slice(int(low), stiffness.shape[0] - int(high))
                stiffness, mass = stiffness[free, free], mass[free, free]
                if len(stiffness):
                    value, vectors = eigh(stiffness, mass)
                else:
                    value, vectors = np.zeros(0), np.zeros((0, 0))
                modes[d] = Scalar(vectors, d + MODES[d]).reorder(MODES[d] + d)
                values[d] = Scalar(value, MODES[d])
            self.parts[c] = (modes, values, keep)

    def __call__(self, residual, bulk_modulus, shear_modulus):
        result = Vector(np.zeros(residual.components.shape), "xyz")
        for c, (modes, values, keep) in self.parts.items():
            field = residual * BASIS[c]
            index = tuple(
                slice(low, n - high)
                for (low, high), n in zip(keep.values(), field.shape)
            )
            field = field[index]
            if field.components.size == 0:
                continue
            for d in "xyz":
                field = (modes[d] * field).sum(d)
            stiffer = bulk_modulus + shear_modulus / 3.0
            operator = sum(
                (values[d] * (shear_modulus + (stiffer if d == c else 0.0)))
                for d in "xyz"
            )
            smallest = 1.0e-10 * np.max(operator.components)
            inverse = operator.apply(
                lambda v: np.where(v > smallest, 1.0, 0.0)
                / np.where(v > smallest, v, 1.0)
            )
            field = field * inverse
            for d in "xyz":
                field = (modes[d] * field).sum(MODES[d])
            field = field.reorder("xyz")
            for d in "xyz":
                field = field.pad(d, before=keep[d][0], after=keep[d][1])
            result = result + field * BASIS[c]
        return result

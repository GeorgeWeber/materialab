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

"""
A second linear solver for SmallStrainFFT, for stiffness that varies strongly but
smoothly, as around a crack. There it needs several times fewer iterations. It gains
nothing elsewhere, and loses on pores, so it is not used otherwise.

The unknowns are the displacements (strain = B u + mean strain), preconditioned with
J^1/2 G J^1/2, where G is the Green operator of the average stiffness and J the inverse
diagonal of the matrix, scaled to one for a uniform body [1].

[1]: M. Ladecky et al. Jacobi-accelerated FFT-based solver for smooth high-contrast data. 2025, arXiv: 2508.02613
"""

import numpy as np
from materialite.models.field import conjugate_gradient
from materialite.tensor import Order2SymmetricTensor
from scipy.fft import irfftn, rfftn


class GreenJacobiSolver:
    """
    Parameters
    ----------
    strain_operator : array (frequencies, 6, 3)
        B in Fourier space, on the frequencies of rfftn.
    dimensions : array
        Those of the Material.
    stress_basis : array (6, m)
        Orthonormal columns that span the directions of the mean strain that are unknown
        because their stress is given.
    """

    def __init__(self, strain_operator, dimensions, stress_basis):
        self.grid = tuple(int(n) for n in dimensions)
        self.points = int(np.prod(self.grid))
        # The components of the mean that take part, and the unknown directions in them
        self.mixed = np.flatnonzero(np.any(stress_basis != 0, axis=1))
        self.basis = stress_basis[self.mixed]
        self.B = np.moveaxis(strain_operator, 0, -1).reshape(
            6, 3, *self.grid[:2], -1
        )  # (strain component, displacement component, frequencies)
        # Most of B is zero, so its products are written out as their nonzero terms
        self.terms = [
            (a, i) for a in range(6) for i in range(3) if np.any(self.B[a, i])
        ]
        self.B_adjoint = np.conj(self.B)
        # Terms of the diagonal of B' C B: the transform of the product of two stencils,
        # for each displacement component i and strain components a and b
        stencil = irfftn(self.B, self.grid, axes=(2, 3, 4))
        self.diagonal_terms = []
        for i in range(3):
            for a in range(6):
                for b in range(a, 6):
                    product = stencil[a, i] * stencil[b, i] * (1 if a == b else 2)
                    if np.any(np.abs(product) > 1.0e-12):
                        self.diagonal_terms.append((i, a, b, np.conj(rfftn(product))))

    def solve(self, tangent, residual_stress, tolerance):
        """
        The strain correction, an Order2SymmetricTensor, that balances residual_stress
        (the wanted stress minus the present one) for the tangent.
        """
        grid, mixed, basis, B = self.grid, self.mixed, self.basis, self.B
        tangent = np.broadcast_to(tangent.components, (self.points, 6, 6))
        residual_stress = np.broadcast_to(residual_stress.components, (self.points, 6))
        reference = tangent.mean(axis=0)
        size = 3 * self.points

        def strain(x):
            u = rfftn(x[:size].reshape(3, *grid), axes=(1, 2, 3))
            e = np.zeros((6, *u.shape[1:]), dtype=complex)
            for a, i in self.terms:
                e[a] += B[a, i] * u[i]
            e = irfftn(e, grid, axes=(1, 2, 3))
            e = e.reshape(6, -1).T.copy()
            e[:, mixed] += basis @ x[size:]
            return e

        def force(stress):
            s = rfftn(stress.T.reshape(6, *grid), axes=(1, 2, 3))
            f = np.zeros((3, *s.shape[1:]), dtype=complex)
            for a, i in self.terms:
                f[i] += self.B_adjoint[a, i] * s[a]
            f = irfftn(f, grid, axes=(1, 2, 3))
            return np.concatenate([f.ravel(), stress[:, mixed].sum(axis=0) @ basis])

        def matvec(x):
            return force(np.matmul(tangent, strain(x)[:, :, None])[:, :, 0])

        # Green operator of the average stiffness
        operator = np.einsum(
            "aixyz, ab, bjxyz -> xyzij", np.conj(B), reference, B, optimize=True
        )
        operator[0, 0, 0] = np.eye(3)
        green = np.linalg.inv(operator)
        green[0, 0, 0] = 0.0
        green = np.moveaxis(green, (-2, -1), (0, 1))
        mean_stiffness = self.points * reference[np.ix_(mixed, mixed)]
        green_mean = np.linalg.inv(basis.T @ mean_stiffness @ basis)

        # Jacobi scaling, one for a uniform body with the average stiffness
        diagonal = np.zeros((3, *B.shape[2:]), dtype=complex)
        transforms = dict()
        uniform = np.zeros(3)
        for i, a, b, weight in self.diagonal_terms:
            if (a, b) not in transforms:
                transforms[a, b] = rfftn(tangent[:, a, b].reshape(grid))
            diagonal[i] += weight * transforms[a, b]
            uniform[i] += weight[0, 0, 0].real * reference[a, b]
        diagonal = irfftn(diagonal, grid, axes=(1, 2, 3))
        uniform = uniform[:, None, None, None]
        stiff = diagonal > 1.0e-12 * uniform  # points without stiffness are left alone
        scale = np.where(stiff, np.sqrt(uniform / np.where(stiff, diagonal, 1.0)), 0.0)

        def precondition(r):
            z = rfftn(scale * r[:size].reshape(3, *grid), axes=(1, 2, 3))
            z = np.einsum("ijxyz, jxyz -> ixyz", green, z)
            z = scale * irfftn(z, grid, axes=(1, 2, 3))
            return np.concatenate([z.ravel(), green_mean @ r[size:]])

        x = conjugate_gradient(matvec, precondition, force(residual_stress), tolerance)
        return Order2SymmetricTensor(strain(x), "p")

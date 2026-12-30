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
import scipy.sparse as sp


class Smooth:
    """The motion is smooth.

    The motion is a cubic B-spline on a grid of control points, and second derivatives of it
    cost energy. ``length`` is the one setting that matters: features of the motion much
    shorter than it are smoothed away. It is a length, so it keeps its meaning when the noise,
    the contrast or the number of points change.

    A motion that changes volume unevenly costs more: plastic flow keeps volume, so where the
    scans say little this is the better guess.

    Parameters
    ----------
    length : float, optional
        In points. By default it is chosen from the data: blocks of the scans are hidden, the
        motion is fitted to the rest, and the length that best predicts the hidden blocks is
        kept. The candidates run from two thirds to two and a half times the typical distance
        between features.
    node_spacing : int, default 8
        Distance between control points, in points.
    volume : float, default 3.0
        How much more uneven changes of volume are resisted than other bending. A uniform
        change of volume is always free. Raise it to 10 for noisy scans of a flowing metal,
        and set 0 for foams, growing damage or anything else whose volume varies from place
        to place.
    """

    def __init__(self, length=None, node_spacing=8, volume=3.0):
        self.length, self.node_spacing, self.volume = length, node_spacing, volume

    def roughness(self, grid, rotation):
        """What the motion costs: a quadratic form of its control values, one axis after
        another, as a sparse matrix.

        The control values are the motion beyond a first rigid guess, whose rotation is
        given: volume is a matter of the motion as the material sees it, turned back."""
        each_axis = sp.block_diag([grid.bending()] * grid.dimensions)
        back = sp.kron(rotation.T, sp.identity(int(np.prod(grid.sizes))))
        change = grid.volume_gradient() @ back
        return (each_axis + self.volume * (change.T @ change)).tocsr()


class SplineGrid:
    """Cubic B-spline control points every ``spacing`` points."""

    def __init__(self, shape, spacing):
        self.shape, self.spacing, self.dimensions = shape, spacing, len(shape)
        self.sizes = [int(np.ceil(n / spacing)) + 3 for n in shape]

    def basis(self, positions):
        """What takes control values to values at the positions, see the two classes below.

        Pass a shape as positions when the positions are all the points of a grid of that
        shape: the sums then factorize by axis, which is far faster and uses little memory.
        """
        if isinstance(positions, tuple):
            return _OnPoints(self, positions)
        return _Scattered(self, positions)

    def _along(self, axis, positions):
        """The four control indices and weights of positions along one axis."""
        s = positions / self.spacing
        first = np.clip(np.floor(s).astype(int), 0, self.sizes[axis] - 4)
        u = s - first
        weights = np.stack(
            [
                (1 - u) ** 3,
                3 * u**3 - 6 * u**2 + 4,
                -3 * u**3 + 3 * u**2 + 3 * u + 1,
                u**3,
            ],
            1,
        )
        return first[:, None] + np.arange(4), weights / 6

    def bending(self):
        """Sum of squared second differences of the control values, as a sparse matrix."""
        stencils = {0: [1.0], 1: [-1.0, 1.0], 2: [1.0, -2.0, 1.0]}
        total = 0
        for a in range(self.dimensions):
            for b in range(a, self.dimensions):
                order = [(a == c) + (b == c) for c in range(self.dimensions)]
                difference = sp.identity(1)
                for size, m in zip(self.sizes, order):
                    difference = sp.kron(
                        difference,
                        sp.diags(stencils[m], range(m + 1), shape=(size - m, size)),
                    )
                total = total + (1 if a == b else 2) * (difference.T @ difference)
        return total.tocsr()

    def volume_gradient(self):
        """Differences of the divergence of the control values, from the control values of
        all axes to all the differences, as a sparse matrix."""

        def difference(sizes, axis):
            """Difference along one axis, mean of the two neighbors along the others."""
            out = sp.identity(1)
            for other, size in enumerate(sizes):
                stencil = [-1.0, 1.0] if other == axis else [0.5, 0.5]
                out = sp.kron(out, sp.diags(stencil, [0, 1], shape=(size - 1, size)))
            return out

        axes = range(self.dimensions)
        divergence = sp.hstack([difference(self.sizes, a) for a in axes])
        cells = [size - 1 for size in self.sizes]
        return sp.vstack([difference(cells, a) @ divergence for a in axes]).tocsr()


class _Scattered:
    """Basis at arbitrary positions, as a sparse matrix."""

    def __init__(self, grid, positions):
        columns = np.zeros((len(positions), 1), dtype=int)
        values = np.ones((len(positions), 1))
        for axis, size in enumerate(grid.sizes):
            index, weights = grid._along(axis, positions[:, axis])
            columns = columns[:, :, None] * size + index[:, None, :]
            columns = columns.reshape(len(positions), -1)
            values = (values[:, :, None] * weights[:, None, :]).reshape(
                len(positions), -1
            )
        rows = np.repeat(np.arange(len(positions)), columns.shape[1])
        self.matrix = sp.csr_matrix(
            (values.ravel(), (rows, columns.ravel())),
            shape=(len(positions), int(np.prod(grid.sizes))),
        )

    def values(self, control):
        """(number of control points, k) -> (number of positions, k)"""
        return self.matrix @ control

    def adjoint(self, field):
        """(number of positions,) -> (number of control points,)"""
        return self.matrix.T @ field

    def gram(self, weight):
        """matrix.T @ diag(weight) @ matrix"""
        return self.matrix.T @ sp.diags(weight) @ self.matrix


class _OnPoints:
    """Basis at all the points of a grid: the same operations, factorized axis by axis."""

    def __init__(self, grid, shape):
        self.shape, self.sizes = shape, grid.sizes
        self.matrices, self.pairs = [], []
        for axis, (n, size) in enumerate(zip(shape, grid.sizes)):
            index, weights = grid._along(axis, np.arange(n) + 0.5)
            matrix = np.zeros((n, size))
            np.put_along_axis(matrix, index, weights, axis=1)
            # products of basis functions up to three control points apart
            pairs = np.zeros((n, size, 7))
            for offset in range(-3, 4):
                inside = slice(max(-offset, 0), size - max(offset, 0))
                shifted = slice(max(offset, 0), size - max(-offset, 0))
                pairs[:, inside, offset + 3] = matrix[:, inside] * matrix[:, shifted]
            self.matrices.append(matrix)
            self.pairs.append(pairs)

        d = len(shape)
        rows = np.indices([v for size in grid.sizes for v in (size, 7)])
        row, column, inside = 0, 0, True
        for axis, size in enumerate(grid.sizes):
            i, j = rows[2 * axis], rows[2 * axis] + rows[2 * axis + 1] - 3
            row, column = row * size + i, column * size + j
            inside = inside & (j >= 0) & (j < size)
        self.rows, self.columns, self.inside = row[inside], column[inside], inside

    def values(self, control):
        out = control.reshape(tuple(self.sizes) + (-1,))
        for axis, matrix in enumerate(self.matrices):
            out = np.moveaxis(np.tensordot(matrix, out, (1, axis)), 0, axis)
        return out.reshape(-1, control.shape[1])

    def adjoint(self, field):
        out = field.reshape(self.shape)
        for matrix in self.matrices:
            out = np.tensordot(out, matrix, (0, 0))
        return out.ravel()

    def gram(self, weight):
        out = weight.reshape(self.shape)
        for pairs in self.pairs:
            out = np.tensordot(out, pairs, (0, 0))
        size = int(np.prod(self.sizes))
        return sp.csr_matrix(
            (out[self.inside], (self.rows, self.columns)), shape=(size, size)
        )

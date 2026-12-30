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
from materialite.models.model import Model
from materialite.tensor import Order2SymmetricTensor, Vector
from scipy.sparse.linalg import spsolve

from .rigid import closest_rigid, search
from .smooth import Smooth, SplineGrid
from .terms import Image, active_axes, point_positions


class Registration(Model):
    """Where did every point of this Material go in another scan of it, and how was it strained?

    One smooth motion is fitted to everything the two scans should agree on. Its rigid part is
    the registration of the scans; the stretch of its gradient is the strain, so that turning a
    specimen can never read as strain.

    Parameters
    ----------
    after : Material
        The later scan. Same spacing; the grid may have another size.
    match : str, term or list of terms
        What should line up. A field name stands for Image(field). See
        materialite.models.registration.terms for writing a new term.
    prior : Smooth, optional
        What the motion may look like.
    start : tuple of (rotation, shift), optional
        A first guess of the rigid motion, in the form this model writes to ``state``. By
        default it is searched for: every angle in 2D, the shift only in 3D.
    blurs : sequence of float, default (4, 2, 1)
        Widths in points of the coarse-to-fine levels. The first sets how far a feature may be
        from its place after the start and still be found.

    Notes
    -----
    Run on the first scan. Adds a displacement field (the whole motion, in length units) and a
    strain field (stretch minus identity in the axes of the first scan, averaged as the material
    moves, pores included). In a 2D Material only the in-plane parts are measured and the rest
    are zero. The state gets ``rotation`` and ``shift`` (a point at x goes to
    rotation @ (x - middle) + middle + shift, to the nearest rigid motion) and
    ``smoothing_length`` in points.

    The method is global digital image correlation (Besnard, Hild and Roux, Exp. Mech. 46,
    2006) on a B-spline free-form deformation (Rueckert et al., IEEE TMI 18, 1999), solved by
    Gauss-Newton from coarse to fine.

    Examples
    --------
    >>> moved = before.run(Registration(after, "gray"))
    >>> strain = moved.extract("strain")
    """

    def __init__(
        self,
        after,
        match,
        prior=None,
        start=None,
        blurs=(4.0, 2.0, 1.0),
    ):
        if isinstance(match, (list, tuple)) and not match:
            raise ValueError("match needs at least one term.")
        if isinstance(match, str):
            match = [Image(match)]
        elif not isinstance(match, (list, tuple)):
            match = [match]
        self.after = after
        self.match = list(match)
        self.prior = Smooth() if prior is None else prior
        self.start = start
        self.blurs = tuple(blurs)

    def run(self, material, displacement_label="displacement", strain_label="strain"):
        axes = self._check_grids(material)
        shape = tuple(material.dimensions[a] for a in axes)
        spacing = material.spacing[axes[0]]
        positions = point_positions(shape)
        for term in self.match:
            if hasattr(term, "field"):
                self.verify_material(material, [term.field])
                self.verify_material(self.after, [term.field])
        terms = [term.bind(material, self.after) for term in self.match]

        rotation, shift = self._start(material, terms, axes)
        middle = np.array(shape) / 2

        def rigid(x):
            return (x - middle) @ rotation.T + middle + shift

        grid = SplineGrid(shape, self.prior.node_spacing)
        bending = grid.bending()
        length = self.prior.length
        if length is None:
            length = self._choose_length(terms, grid, bending, rigid)

        control = self._fit(terms, grid, bending, rigid, length)
        moved = rigid(positions) + grid.basis(shape).values(control)

        offset = (self.after.origin - material.origin)[axes]
        displacement = np.zeros((material.num_points, 3))
        displacement[:, axes] = (moved - positions) * spacing + offset
        strain = np.zeros((material.num_points, 3, 3))
        strain[np.ix_(range(material.num_points), axes, axes)] = _stretch(
            moved.reshape(shape + (len(shape),))
        )

        result = material.create_fields(
            {
                displacement_label: Vector(displacement),
                strain_label: Order2SymmetricTensor.from_cartesian(strain),
            }
        )
        matrix, mean_first, mean_second = closest_rigid(positions, moved)
        whole_rotation = np.eye(3)
        whole_rotation[np.ix_(axes, axes)] = matrix
        whole_shift = np.zeros(3)
        whole_shift[axes] = (
            mean_second - middle - (mean_first - middle) @ matrix.T
        ) * spacing + offset
        result.state["rotation"] = whole_rotation
        result.state["shift"] = whole_shift
        result.state["smoothing_length"] = float(length)
        return result

    def _check_grids(self, material):
        axes = active_axes(material)
        if len(axes) < 2 or axes != active_axes(self.after):
            raise ValueError(
                "Both Materials must be 2D or both 3D, along the same axes."
            )
        spacings = np.concatenate(
            [material.spacing[axes], self.after.spacing[axes]]
        ).astype(float)
        if not np.allclose(spacings, spacings[0]):
            raise ValueError(
                "Both Materials need the same spacing, equal along every axis."
            )
        return axes

    def _start(self, material, terms, axes):
        """Rotation and shift in units of points, along the active axes."""
        if self.start is not None:
            rotation, shift = self.start
            offset = (self.after.origin - material.origin)[axes]
            return (
                np.asarray(rotation)[np.ix_(axes, axes)],
                (np.asarray(shift)[axes] - offset) / material.spacing[axes[0]],
            )
        for term in terms:
            if hasattr(term, "images"):
                return search(*term.images)
        return np.eye(len(axes)), np.zeros(len(axes))

    def _choose_length(self, terms, grid, bending, rigid, share=0.2, seed=0):
        """Hide blocks, fit on the rest, keep the length that predicts what was hidden."""
        distances = [t.spacing for t in terms if hasattr(t, "spacing")]
        if not distances:
            return 2.0 * grid.spacing
        spacing = min(distances)
        block = max(int(1.3 * spacing), 4)
        rng = np.random.default_rng(seed)
        blocks = rng.random([n // block + 1 for n in grid.shape]) < share

        def is_hidden(points):
            index = (points / block).astype(int).clip(0, np.array(blocks.shape) - 1)
            return blocks[tuple(index.T)]

        hidden = [is_hidden(term.points) for term in terms]
        if not all(0 < out.mean() < 1 for out in hidden):
            return float(spacing)  # too small to hide anything
        lengths = spacing * np.array([0.67, 1.0, 1.5, 2.5])
        scores = np.zeros((len(lengths), len(terms)))
        for row, length in enumerate(lengths):
            control = self._fit(terms, grid, bending, rigid, length, hidden)
            for column, (term, out) in enumerate(zip(terms, hidden)):
                if not out.any():
                    continue
                basis = grid.basis(getattr(term, "grid_shape", None) or term.points)
                positions = rigid(term.points) + basis.values(control)
                square = (term(positions)[0][out] ** 2).sum(1)
                # a few changed or mismatched places must not decide
                scores[row, column] = np.minimum(square, 0.25).mean()
        relative = scores / np.maximum(scores.mean(0), 1e-30)
        weights = [getattr(term, "weight", 1.0) for term in terms]
        return float(lengths[np.argmin(relative @ weights)])

    def _fit(self, terms, grid, bending, rigid, length, hidden=None):
        """Gauss-Newton on the control values, one level of blur after another."""
        _tell(terms, "reset")
        d = grid.dimensions
        num_points = np.prod(grid.shape)
        bases = [
            grid.basis(getattr(term, "grid_shape", None) or term.points)
            for term in terms
        ]
        starts = [rigid(term.points) for term in terms]
        control = np.zeros((np.prod(grid.sizes), d))
        if hidden is None:
            hidden = [np.zeros(len(term.points), dtype=bool) for term in terms]
        for level, blur in enumerate(self.blurs):
            _tell(terms, "level", blur)
            # Coarse levels are also stiffer, which keeps features from being mismatched.
            stiffness = (length * blur / self.blurs[-1]) ** 4
            for _ in range(12):
                hessian = [[0] * d for _ in range(d)]
                gradient = [0] * d
                information = 0.0
                weights = []
                for term, basis, start, out in zip(terms, bases, starts, hidden):
                    residual, slope, weight = term(start + basis.values(control))
                    weight = np.where(out, 0.0, weight)
                    mean_square = (weight[:, None] * residual**2).sum() / max(
                        weight.sum() * residual.shape[1], 1
                    )
                    floor = getattr(term, "noise_floor", 1e-12)
                    weight = weight * getattr(term, "weight", 1.0)
                    weight = weight / max(mean_square, floor)
                    weights.append(weight)
                    information += (weight[:, None, None] * slope**2).sum()
                    for i in range(d):
                        gradient[i] = gradient[i] + basis.adjoint(
                            weight * (slope[:, :, i] * residual).sum(1)
                        )
                        for j in range(i, d):
                            product = (slope[:, :, i] * slope[:, :, j]).sum(1)
                            hessian[i][j] = hessian[i][j] + basis.gram(weight * product)
                if information <= 0:
                    raise ValueError(
                        "The two scans do not overlap anywhere. Check start."
                    )
                # The penalty is scaled by the information in the data, so that length
                # is a length whatever the noise and contrast are.
                penalty = (
                    information
                    / d
                    / num_points
                    * stiffness
                    * grid.spacing ** (d - 4)
                    * bending
                )
                blocks = [
                    [hessian[i][j] if i <= j else hessian[j][i].T for j in range(d)]
                    for i in range(d)
                ]
                for i in range(d):
                    blocks[i][i] = blocks[i][i] + penalty
                matrix = sp.bmat(blocks, format="csc")
                damping = 1e-6 * matrix.diagonal().mean()
                matrix = matrix + damping * sp.identity(matrix.shape[0])
                force = np.concatenate(
                    [gradient[i] + penalty @ control[:, i] for i in range(d)]
                )
                step = spsolve(matrix, -force, permc_spec="MMD_AT_PLUS_A")
                step = step.reshape(d, -1).T
                step *= min(1.0, blur / (np.abs(step).max() + 1e-12))

                def cost(values):
                    total = (values * (penalty @ values)).sum()
                    for term, basis, start, weight in zip(
                        terms, bases, starts, weights
                    ):
                        residual = term(start + basis.values(values))[0]
                        total += (weight[:, None] * residual**2).sum()
                    return total

                current = cost(control)
                for _ in range(6):  # never accept a step that makes the fit worse
                    if cost(control + step) < current:
                        break
                    step = step / 2
                else:
                    break
                control = control + step
                if np.abs(step).max() < 0.02:
                    break
            if level >= 1:
                for term, basis, start in zip(terms, bases, starts):
                    _tell([term], "update", start + basis.values(control))
        return control


def _tell(terms, method, *arguments):
    """Call an optional method on the terms that have it."""
    for term in terms:
        if hasattr(term, method):
            getattr(term, method)(*arguments)


def _stretch(positions):
    """U - I of the polar decomposition F = R U of the gradient of a map."""
    d = positions.shape[-1]
    gradient = np.stack(np.gradient(positions, axis=tuple(range(d))), -1)
    _, values, vt = np.linalg.svd(gradient)
    stretch = np.swapaxes(vt, -1, -2) @ (values[..., None] * vt)
    return (stretch - np.eye(d)).reshape(-1, d, d)

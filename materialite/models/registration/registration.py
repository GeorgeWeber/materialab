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

import warnings

import numpy as np
import scipy.sparse as sp
from scipy.linalg import solve
from scipy.sparse.linalg import cg, spsolve
from materialite.functions import strain_from_displacement
from materialite.models.model import Model
from materialite.tensor import Vector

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
    deformed_material : Material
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
    Run on the first scan, the reference. Adds a displacement field (the whole motion, in length units) and a
    strain field (stretch minus identity in the axes of the first scan, averaged as the material
    moves, pores included). In a 2D Material only the in-plane parts are measured and the rest
    are zero. The state gets ``rotation`` and ``shift`` (a point at x goes to
    rotation @ (x - middle) + middle + shift, to the nearest rigid motion) and
    ``smoothing_length`` in points.

    Check ``state["match"]`` and ``state["unmatched"]`` before using a result. Once one scan
    is laid on the other they are compared block by block: ``match`` is the correlation in
    the typical block, ``unmatched`` the share of blocks that do not correlate, and the
    ``residual`` field shows where. A warning is raised when the match is below 0.6 or more
    than 8% of blocks are unmatched. A good match does not by itself prove that the strain
    is right. A warning is also raised when the first scan has fewer than three separate
    features, such as a single pore: nothing then shows how it turned, and the match can
    still look perfect.

    Limits, measured on virtual pore scans of 192 x 192 points with about 14 points between
    pores:

    - Strain that varies over a short distance is smoothed away. A wave of strain five or six
      pore spacings long came back within about 15% of its size, and a swirl of seven
      spacings, varying in both directions, within 40%. A wave three spacings long could be
      lost altogether.
    - Shifts up to half the scan and uniform stretches up to 15% were found. At 20% some
      pairs failed, with a warning.
    - In 3D, a 48-point cube took about 1 minute on one core, 96 points 1.5 minutes, and 128
      points 3 minutes and 3 GB. Larger volumes have not been run.

    On a real bending test (an example shipped with SUN-DIC), small loads agreed with patch
    tracking to a tenth of a point. At the largest deflection, about 40 points, part of the
    specimen was lost, and the warning said so. On clean scans a carefully tuned elastix
    registration was slightly more accurate than this model.

    The method is global digital image correlation (Besnard, Hild and Roux, Exp. Mech. 46,
    2006) on a B-spline free-form deformation (Rueckert et al., IEEE TMI 18, 1999), solved by
    Gauss-Newton from coarse to fine.

    Examples
    --------
    >>> registration_model = Registration(deformed_material, match="gray")
    >>> material = reference_material.run(registration_model)
    >>> strain = material.extract("strain")
    """

    # a warning is raised below this correlation of the two scans after registration, or
    # when more than this share of their blocks does not correlate at all
    smallest_match = 0.6
    largest_unmatched = 0.08
    # points along each side of the box on which the smoothing length is chosen
    largest_trial = {2: 128, 3: 40}

    def __init__(
        self,
        deformed_material,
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
        self.deformed_material = deformed_material
        self.match = list(match)
        self.prior = Smooth() if prior is None else prior
        self.start = start
        self.blurs = tuple(blurs)

    def run(
        self,
        material,
        displacement_label="displacement",
        strain_label="strain",
        residual_label="residual",
    ):
        axes = self._check_grids(material)
        shape = tuple(material.dimensions[a] for a in axes)
        spacing = material.spacing[axes[0]]
        positions = point_positions(shape)
        for term in self.match:
            if hasattr(term, "field"):
                self.verify_material(material, [term.field])
                self.verify_material(self.deformed_material, [term.field])
        terms = [term.bind(material, self.deformed_material) for term in self.match]
        if all(getattr(term, "too_few", False) for term in terms):
            warnings.warn(
                "The first scan has fewer than three separate features, too few to show "
                "how it turned or strained, so the displacement and strain are not to be "
                "trusted."
            )

        rotation, shift = self._start(material, terms, axes)
        turned = np.eye(3)
        turned[np.ix_(axes, axes)] = rotation
        _tell(terms, "align", turned)
        middle = np.array(shape) / 2

        def rigid(x):
            return (x - middle) @ rotation.T + middle + shift

        grid = SplineGrid(shape, self.prior.node_spacing)
        roughness = self.prior.roughness(grid, rotation)
        length = self.prior.length
        if length is None:
            length = self._choose_length(material, axes, terms, rotation, rigid)

        if length > 2 * grid.spacing:  # a smooth motion needs fewer control points
            grid = SplineGrid(shape, length / 2)
            roughness = self.prior.roughness(grid, rotation)
        control = self._fit(terms, grid, roughness, rigid, length)
        new_positions = rigid(positions) + grid.basis(shape).values(control)

        offset = (self.deformed_material.origin - material.origin)[axes]
        displacement = np.zeros((material.num_points, 3))
        displacement[:, axes] = (new_positions - positions) * spacing + offset
        displacement = Vector(displacement)
        strain = strain_from_displacement(
            displacement, material.dimensions, material.spacing
        )

        fields = {displacement_label: displacement, strain_label: strain}
        match = None
        compared = [term for term in terms if hasattr(term, "compare")]
        if compared:
            moved = [rigid(t.points) + _motion(grid, control, t) for t in compared]
            found = [t.compare(where) for t, where in zip(compared, moved)]
            blocks = [scores if len(scores) else np.zeros(1) for scores, _ in found]
            match = float(min(np.median(scores) for scores in blocks))
            unmatched = float(max(np.mean(scores < 0.3) for scores in blocks))
            fields[residual_label] = found[0][1]
        result = material.create_fields(fields)
        matrix, mean_first, mean_second = closest_rigid(positions, new_positions)
        whole_rotation = np.eye(3)
        whole_rotation[np.ix_(axes, axes)] = matrix
        whole_shift = np.zeros(3)
        whole_shift[axes] = (
            mean_second - middle - (mean_first - middle) @ matrix.T
        ) * spacing + offset
        result.state["rotation"] = whole_rotation
        result.state["shift"] = whole_shift
        result.state["smoothing_length"] = float(length)
        if match is not None:
            result.state["match"] = match
            result.state["unmatched"] = unmatched
            problem = None
            if match < self.smallest_match:
                problem = (
                    f"do not match well (match {match:.2f}, where 1 is perfect and 0 is "
                    "unrelated), so the displacement and strain are not to be trusted"
                )
            elif unmatched > self.largest_unmatched:
                problem = (
                    f"do not match in {100 * unmatched:.0f}% of the blocks compared, where "
                    "the displacement and strain are not to be trusted"
                )
            if problem:
                warnings.warn(
                    f"After registration the two scans {problem}. Check that they show the "
                    "same region, look at the residual field, and if the motion is large "
                    "give start."
                )
        return result

    def _check_grids(self, material):
        axes = active_axes(material)
        if len(axes) < 2 or axes != active_axes(self.deformed_material):
            raise ValueError(
                "Both Materials must be 2D or both 3D, along the same axes."
            )
        spacings = np.concatenate(
            [material.spacing[axes], self.deformed_material.spacing[axes]]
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
            offset = (self.deformed_material.origin - material.origin)[axes]
            return (
                np.asarray(rotation)[np.ix_(axes, axes)],
                (np.asarray(shift)[axes] - offset) / material.spacing[axes[0]],
            )
        for term in terms:
            if hasattr(term, "images"):
                return search(*term.images)
        return np.eye(len(axes)), np.zeros(len(axes))

    def _choose_length(self, material, axes, terms, rotation, rigid, seed=0):
        """Hide blocks, fit on the rest, keep the length that predicts what was hidden.

        The blocks are dealt into three folds and each is hidden once, so every part of
        the scans is predicted. Large scans are judged on a box from their middle, which
        keeps the cost of choosing independent of their size."""
        shape = [material.dimensions[axis] for axis in axes]
        side = self.largest_trial[len(axes)]
        if max(shape) > side and all(hasattr(term, "field") for term in self.match):
            corner = np.array([max(n - side, 0) // 2 for n in shape])
            box = material.crop_by_id(
                **{
                    "xyz"[axis]: (low, low + min(n, side) - 1)
                    for axis, low, n in zip(axes, corner, shape)
                }
            )
            shape = [min(n, side) for n in shape]
            terms = self._bind(box, rotation, axes)
            whole = rigid

            def rigid(x):
                return whole(x + corner)

        # Images decide the length when there are any: they are sampled everywhere, while
        # terms such as orientation maps say something only along grain boundaries.
        terms = [t for t in terms if hasattr(t, "compare")] or terms
        distances = [t.spacing for t in terms if hasattr(t, "spacing")]
        grid = SplineGrid(shape, self.prior.node_spacing)
        if not distances:
            return 2.0 * grid.spacing
        spacing = min(distances)
        block = max(int(1.3 * spacing), 4)
        rng = np.random.default_rng(seed)
        fold_of = rng.integers(0, 3, [n // block + 1 for n in shape])

        def folds(points):
            index = (points / block).astype(int).clip(0, np.array(fold_of.shape) - 1)
            return fold_of[tuple(index.T)]

        which = [folds(term.points) for term in terms]
        if any((w == fold).all() for w in which for fold in range(3)):
            return float(spacing)  # too small to hide anything

        roughness = self.prior.roughness(grid, rotation)
        lengths = spacing * np.array([0.25, 0.35, 0.5, 0.7, 1.0, 1.5, 2.5, 4.0])
        lengths = np.unique(np.maximum(lengths, 0.5 * grid.spacing))

        def misses(length):
            """For each term, how badly the hidden blocks are predicted."""
            total = np.zeros(len(terms))
            for fold in range(3):
                hidden = [w == fold for w in which]
                control = self._fit(
                    terms, grid, roughness, rigid, length, hidden, trial=True
                )
                for column, (term, out) in enumerate(zip(terms, hidden)):
                    basis = grid.basis(getattr(term, "grid_shape", None) or term.points)
                    positions = rigid(term.points) + basis.values(control)
                    square = (term(positions)[0][out] ** 2).sum(1)
                    # a few changed or mismatched places must not decide
                    total[column] += np.minimum(square, 0.25).sum()
            return total

        middle = int(np.argmin(np.abs(lengths - 0.7 * spacing)))
        found = {i: misses(lengths[i]) for i in {middle, len(lengths) - 1}}
        unit = np.maximum(found[middle], 1e-30)
        weights = np.array([getattr(term, "weight", 1.0) for term in terms])

        def value(i):
            if i not in found:
                found[i] = misses(lengths[i])
            return (found[i] / unit) @ weights

        same = 1.001  # misses this close cannot be told apart
        for step in (
            -1,
            1,
        ):  # walk away from a middle length while it does not get worse
            i = middle
            while 0 <= i + step < len(lengths) and value(i + step) <= same * value(i):
                i += step
        # where the data cannot tell, the smoother motion
        smallest = min(value(i) for i in found)
        return float(lengths[max(i for i in found if value(i) <= same * smallest)])

    def _bind(self, material, rotation, axes):
        terms = [term.bind(material, self.deformed_material) for term in self.match]
        turned = np.eye(3)
        turned[np.ix_(axes, axes)] = rotation
        _tell(terms, "align", turned)
        return terms

    def _fit(self, terms, grid, roughness, rigid, length, hidden=None, trial=False):
        """Gauss-Newton on the control values, one level of blur after another. A trial,
        which only compares lengths, stops sooner."""
        smallest_step = 0.05 if trial else 0.02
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
                    if trial:  # everything with something to follow is hidden
                        return control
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
                    * roughness
                )
                blocks = [
                    [hessian[i][j] if i <= j else hessian[j][i].T for j in range(d)]
                    for i in range(d)
                ]
                data = sp.bmat(blocks)
                # scaled by the data alone: a stiff penalty must not slow what it leaves free
                damping = 1e-6 * data.diagonal().mean()
                matrix = (data + penalty).tocsc()
                matrix = matrix + damping * sp.identity(matrix.shape[0])
                force = np.concatenate(gradient) + penalty @ control.T.ravel()
                step = _solve(matrix, -force, d).reshape(d, -1).T
                step *= min(1.0, blur / (np.abs(step).max() + 1e-12))

                def cost(values):
                    total = values.T.ravel() @ (penalty @ values.T.ravel())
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
                if np.abs(step).max() < smallest_step:
                    break
            if level >= 1:
                for term, basis, start in zip(terms, bases, starts):
                    _tell([term], "update", start + basis.values(control))
        return control


def _solve(matrix, right_side, dimensions):
    """Solve a symmetric positive system. In 3D, control points reach so many neighbors
    that a sparse factorization fills in badly: a dense one is much faster for small
    systems, and conjugate gradients for large ones."""
    size = matrix.shape[0]
    if size <= 6000 and matrix.nnz > 0.03 * size**2:
        return solve(matrix.toarray(), right_side, assume_a="pos")
    if dimensions == 3:
        # a step only has to point well downhill: the fit iterates anyway
        preconditioner = sp.diags(1.0 / matrix.diagonal())
        step, _ = cg(
            matrix.tocsr(), right_side, rtol=1e-2, maxiter=1000, M=preconditioner
        )
        return step
    return spsolve(matrix, right_side, permc_spec="MMD_AT_PLUS_A")


def _motion(grid, control, term):
    """The motion beyond the rigid guess, at the points of a term."""
    basis = grid.basis(getattr(term, "grid_shape", None) or term.points)
    return basis.values(control)


def _tell(terms, method, *arguments):
    """Call an optional method on the terms that have it."""
    for term in terms:
        if hasattr(term, method):
            getattr(term, method)(*arguments)

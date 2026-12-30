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

from math import factorial

import numpy as np
from scipy.ndimage import (
    distance_transform_edt,
    gaussian_filter,
    label,
    median_filter,
)
from scipy.spatial.transform import Rotation

from .terms import active_axes, point_positions, sample


class OrientationMap:
    """The orientation maps of the two scans, such as from EBSD or HEDM.

    Grains turn as a body deforms, so the orientations are not asked to be equal. What has to
    line up is where orientation changes: every grain may turn on its own, and the motion is
    measured from where its boundaries went.

    Each orientation is turned into a few numbers that change smoothly with it and are the
    same for all its symmetric equivalents, so no grains need to be identified or paired.

    Parameters
    ----------
    field : str, default "orientation"
        Name of the Orientation field in both Materials.
    symmetry : {"cubic", "hexagonal"}, default "cubic"
    boundary_angle : float, default 5
        Neighbouring points that differ by more than about this many degrees belong to
        different grains.
    weight : float, default 0.3
        Relative to the other terms. It is below 1 because neighboring points of a boundary
        are not independent: they all sit on the same edge between points.
    """

    def __init__(
        self, field="orientation", symmetry="cubic", boundary_angle=5.0, weight=0.3
    ):
        if symmetry not in ("cubic", "hexagonal"):
            raise ValueError("symmetry must be 'cubic' or 'hexagonal'.")
        self.field, self.symmetry = field, symmetry
        self.boundary_angle, self.weight = boundary_angle, weight

    def bind(self, reference_material, deformed_material):
        return _OrientationMap(self, reference_material, deformed_material)


class _OrientationMap:
    noise_floor = 1e-4

    def __init__(self, term, reference_material, deformed_material):
        self.symmetry, self.weight = term.symmetry, term.weight
        axes = active_axes(reference_material)
        self.shape = tuple(reference_material.dimensions[a] for a in axes)
        self.deformed_shape = tuple(deformed_material.dimensions[a] for a in axes)
        reference = reference_material.extract(term.field).rotation_matrix
        deformed = deformed_material.extract(term.field).rotation_matrix
        self.rotations = deformed.reshape(-1, 3, 3)
        self.basis = _basis(self.symmetry)

        colors = self._colors(reference.reshape(-1, 3, 3))
        self.scale = np.sqrt(((colors - colors.mean(0)) ** 2).sum(1).mean()) or 1.0
        self.threshold = _color_step(self.symmetry, term.boundary_angle) / self.scale
        self.colors = self._cleaned(self._channels(colors, self.shape))
        self.align(np.eye(3))

        boundary = self.images[0] > 0
        labels, count = label(~boundary)
        nearest = distance_transform_edt(boundary, return_indices=True)[1]
        self.grains = labels[tuple(nearest)].ravel()
        self.num_grains = count + 1
        self.depth = distance_transform_edt(~boundary).ravel()

        self.points = point_positions(self.shape)
        self.grid_shape = self.shape
        self.spacing = 0.5 * (boundary.size / max(count, 1)) ** (1 / boundary.ndim)

    def align(self, rotation):
        """Take the rigid turn between the scans out of the second map."""
        colors = self._colors(np.matmul(rotation.T, self.rotations))
        channels = self._channels(colors, self.deformed_shape)
        self.deformed_colors = self._cleaned(channels)
        self.images = (
            self._boundaries(self.colors),
            self._boundaries(self.deformed_colors),
        )

    def _colors(self, rotations):
        return _colors(rotations, self.symmetry) @ self.basis.T

    def _channels(self, colors, shape):
        return colors.T.reshape((-1,) + shape) / self.scale

    def _cleaned(self, channels):
        """Replace single mis-indexed points by the median of their neighbors."""
        median = np.stack([median_filter(c, 3) for c in channels])
        wrong = np.sqrt(((channels - median) ** 2).sum(0)) > self.threshold
        return np.where(wrong, median, channels)

    def _boundaries(self, channels):
        boundary = np.zeros(channels.shape[1:], dtype=bool)
        for axis in range(boundary.ndim):
            step = np.sqrt((np.diff(channels, axis=axis + 1) ** 2).sum(0))
            jump = step > self.threshold
            low = [slice(None)] * boundary.ndim
            high = [slice(None)] * boundary.ndim
            low[axis], high[axis] = slice(None, -1), slice(1, None)
            boundary[tuple(low)] |= jump
            boundary[tuple(high)] |= jump
        return boundary.astype(float)

    def level(self, blur):
        smooth = lambda channels: np.stack([gaussian_filter(c, blur) for c in channels])
        self.first = smooth(self.colors).reshape(len(self.colors), -1).T
        self.second = smooth(self.deformed_colors)
        self.gradients = [np.gradient(channel) for channel in self.second]
        self.interior = self.depth > blur + 1
        self.near = self.depth <= 2 * blur + 1

    def __call__(self, positions):
        residual = np.stack([sample(c, positions) for c in self.second], -1)
        residual -= self.first
        gradient = np.stack(
            [
                np.stack([sample(g, positions) for g in channel], -1)
                for channel in self.gradients
            ],
            1,
        )
        shape = np.array(self.deformed_shape)
        inside = np.all((positions > 1) & (positions < shape - 1), axis=1)

        # each grain's own change of orientation, read from its interior
        count = inside & self.interior
        sizes = np.maximum(
            np.bincount(self.grains[count], minlength=self.num_grains), 1
        )
        for column in range(residual.shape[1]):
            total = np.bincount(
                self.grains[count], residual[count, column], self.num_grains
            )
            residual[:, column] -= (total / sizes)[self.grains]
        # only points near boundaries inform the fit, so only they set its noise level
        return residual, gradient, (inside & self.near).astype(float)


def _colors(rotations, symmetry):
    """Numbers that depend smoothly on orientation and respect crystal symmetry.

    The columns of a rotation matrix are the crystal axes in sample coordinates.
    """
    if symmetry == "cubic":
        return sum(_powers(rotations[:, :, i], 4) for i in range(3))
    angles = np.radians([0.0, 60.0, 120.0])
    basal = [rotations @ np.array([np.cos(a), np.sin(a), 0.0]) for a in angles]
    return np.concatenate(
        [_powers(rotations[:, :, 2], 2), sum(_powers(v, 6) for v in basal)], axis=1
    )


def _basis(symmetry):
    """Directions in which colors differ at all, to carry fewer numbers around."""
    colors = _colors(Rotation.random(500, random_state=0).as_matrix(), symmetry)
    _, values, directions = np.linalg.svd(colors - colors.mean(0), full_matrices=False)
    return directions[values > 1e-8 * values[0]]


def _powers(vectors, degree):
    """Components of v x v x ... x v, weighted so that their dot products are (v.w)**degree."""
    columns = []
    for i in range(degree + 1):
        for j in range(degree + 1 - i):
            k = degree - i - j
            count = factorial(degree) / (factorial(i) * factorial(j) * factorial(k))
            columns.append(
                np.sqrt(count)
                * vectors[:, 0] ** i
                * vectors[:, 1] ** j
                * vectors[:, 2] ** k
            )
    return np.stack(columns, axis=1)


def _color_step(symmetry, degrees):
    """How far apart the colors of two orientations this many degrees apart typically are."""
    start = Rotation.random(200, random_state=0)
    axis = Rotation.random(200, random_state=1).apply([1.0, 0.0, 0.0])
    end = Rotation.from_rotvec(np.radians(degrees) * axis) * start
    step = _colors(end.as_matrix(), symmetry) - _colors(start.as_matrix(), symmetry)
    return np.median(np.sqrt((step**2).sum(1)))

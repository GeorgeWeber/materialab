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

"""What two scans should agree on.

A term says which points of the first scan are compared, and how badly they disagree when they
are placed somewhere in the second. Terms are passed to Registration as a list and their
misfits add, each divided by its own noise. No base class is needed: a term is any object with
a ``bind(reference_material, deformed_material)`` method that returns an object with

- ``points``: (N, d) positions in the first scan, in units of points (point i is at i + 1/2),
- ``__call__(positions)``: given where those points are in the second scan, the residual (N, k),
  its gradient with respect to the position (N, k, d), and a weight for each point (N,).

It may also have ``weight``; ``noise_floor``, the smallest believable mean square residual;
``spacing``, the typical distance between features; ``images``, two arrays to search for the
rigid start; ``grid_shape``, when the points are all the points of a grid of that shape (much
faster); ``align(rotation)``, told the rigid turn found at the start; and ``level(blur)``,
``update(positions)`` and ``reset()`` to change between the levels of the coarse-to-fine fit.

For example, markers whose positions are known in both scans::

    class Markers:
        def __init__(self, first, second):
            self.points, self.second = first, second

        def bind(self, reference_material, deformed_material):
            return self

        def __call__(self, positions):
            gradient = np.broadcast_to(np.eye(2), (len(positions), 2, 2))
            return positions - self.second, gradient, np.ones(len(positions))
"""

import numpy as np
from scipy.ndimage import (
    binary_dilation,
    find_objects,
    gaussian_filter,
    label,
    map_coordinates,
    spline_filter,
)


def active_axes(material):
    return [axis for axis, size in enumerate(material.dimensions) if size > 1]


def point_positions(shape):
    """Positions of all points of a grid, in units of points. Point i sits at i + 1/2."""
    axes = [np.arange(n) + 0.5 for n in shape]
    return np.stack(np.meshgrid(*axes, indexing="ij"), -1).reshape(-1, len(shape))


def sample(image, positions, fill=None):
    """Linear interpolation of an array at positions in units of points."""
    mode = {"mode": "nearest"} if fill is None else {"mode": "constant", "cval": fill}
    return map_coordinates(image, (positions - 0.5).T, order=1, **mode)


class Image:
    """A field that both scans have, such as CT gray values or a pore segmentation.

    Gray values carry more than a black-and-white segmentation of the same scan: where a
    surface lies, to a fraction of a point. Give gray values when you have them. The two scans
    may differ in contrast, and in brightness by any smooth trend up to quadratic, such as
    uneven illumination: neither is taken for motion.

    Parameters
    ----------
    field : str
        Name of the field in both Materials.
    weight : float, default 1.0
        Relative to the other terms.
    drop_changed : bool, default True
        Stop using places where the two scans disagree over an area of at least half a pore,
        such as a pore that closed or two that merged. For two-phase scans; turn it off for
        textured images.
    """

    def __init__(self, field, weight=1.0, drop_changed=True):
        self.field, self.weight, self.drop_changed = field, weight, drop_changed

    def bind(self, reference_material, deformed_material):
        return _Image(
            self,
            rescaled(reference_material, self.field),
            rescaled(deformed_material, self.field),
        )


def rescaled(material, field):
    """A scalar field as an array over the active axes, scaled to its own range."""
    values = material.extract(field).astype(float)
    low, high = np.percentile(values, [0.1, 99.9])
    if high <= low:
        low, high = values.min(), values.max()
    if high <= low:
        raise ValueError(f"Field '{field}' is constant in one of the scans.")
    shape = [material.dimensions[axis] for axis in active_axes(material)]
    return ((values - low) / (high - low)).reshape(shape)


def smooth_trends(shape):
    """Every polynomial up to quadratic over a grid, one in each column."""
    along = [np.linspace(-1, 1, n) for n in shape]
    axes = [a.ravel() for a in np.meshgrid(*along, indexing="ij")]
    columns = [np.ones(len(axes[0])), *axes]
    columns += [a * b for i, a in enumerate(axes) for b in axes[i:]]
    return np.stack(columns, 1)


def match_brightness(second, first, trends, weight):
    """What is left of second - first once first has been given the gain and the smooth
    trend in brightness that bring it closest to second."""
    design = np.column_stack([trends, first])
    weighted = design * weight[:, None]
    fit = np.linalg.lstsq(weighted.T @ design, weighted.T @ second, rcond=None)[0]
    return second - design @ fit


class _Image:
    noise_floor = 1e-4

    def __init__(self, term, first, second):
        self.weight, self.drop_changed = term.weight, term.drop_changed
        self.images = (first, second)
        self.grid_shape = first.shape
        self.points = point_positions(first.shape)
        self.trends = smooth_trends(first.shape)
        self.reset()

        # Features (pores) are the smaller of the two phases. They are read from lightly
        # smoothed scans so that noise is not mistaken for them.
        self.solid = gaussian_filter(first, 1.0) > 0.5
        self.smoothed = gaussian_filter(second, 1.0)
        features = self.solid if self.solid.mean() <= 0.5 else ~self.solid
        labels = label(features)[0]
        sizes = np.bincount(labels.ravel())[1:]
        sizes = sizes[sizes >= 5]
        self.size = np.median(sizes) if len(sizes) else 5.0
        self.spacing = (first.size / max(len(sizes), 1)) ** (1 / first.ndim)
        # One or two features cannot show a turn, unless one is a network that reaches
        # across the scan, such as a lattice.
        network = any(
            all(2 * (s.stop - s.start) > n for s, n in zip(box, first.shape))
            for box in find_objects(labels)
        )
        self.too_few = len(sizes) < 3 and not network

    def level(self, blur):
        first, second = self.images
        self.first = gaussian_filter(first, blur).ravel()
        smoothed = gaussian_filter(second, blur)
        self.gradients = np.gradient(smoothed)
        # Read with a cubic spline: linear interpolation averages noise away between points,
        # which rewards a motion for bending points there.
        self.second = spline_filter(smoothed, order=3, mode="nearest")

    def __call__(self, positions):
        seen = map_coordinates(
            self.second,
            (positions - 0.5).T,
            order=3,
            mode="nearest",
            prefilter=False,
        )
        gradient = np.stack([sample(g, positions) for g in self.gradients], -1)
        shape = np.array(self.second.shape)
        inside = np.all((positions > 1) & (positions < shape - 1), axis=1)
        weight = inside * self.changed
        residual = match_brightness(seen, self.first, self.trends, weight)
        return residual[:, None], gradient[:, None, :], weight

    def compare(self, positions):
        """How well the second scan, read at these positions, agrees with the first.

        Returns the correlation in each small block of the first scan that has features in
        it, between -1 and 1, and the difference at every point, NaN where a point has left
        the second scan."""
        first, second = self.images
        inside = np.all(
            (positions >= 0.5) & (positions <= np.array(second.shape) - 0.5), axis=1
        ).reshape(first.shape)
        difference = match_brightness(
            sample(second, positions),
            first.ravel(),
            self.trends,
            inside.ravel().astype(float),
        )
        difference = difference.reshape(first.shape)
        difference[~inside] = np.nan

        smooth_first = gaussian_filter(first, 1.0)
        pulled = sample(self.smoothed, positions).reshape(first.shape)
        smallest, largest = (16, 32) if first.ndim == 2 else (10, 20)
        side = int(min(max(3 * self.spacing, smallest), largest))
        features = self.solid if self.solid.mean() <= 0.5 else ~self.solid
        counts = [max(n // side, 1) for n in first.shape]
        scores = []
        for index in np.ndindex(*counts):
            block = tuple(
                slice(i * n // c, (i + 1) * n // c)
                for i, n, c in zip(index, first.shape, counts)
            )
            use = inside[block]
            # a block with nothing to see, or mostly outside, says nothing
            if use.mean() < 0.5 or features[block][use].sum() < 10:
                continue
            a, b = smooth_first[block][use], pulled[block][use]
            if a.std() < 0.3 * smooth_first.std():
                continue
            scores.append(np.corrcoef(a, b)[0, 1] if b.std() > 0 else 0.0)
        return np.array(scores), difference.ravel()

    def reset(self):
        self.changed = np.ones(self.images[0].size)

    def update(self, positions):
        if not self.drop_changed:
            return
        disagree = (sample(self.smoothed, positions) > 0.5) != self.solid.ravel()
        labels, count = label(disagree.reshape(self.solid.shape))
        big = np.bincount(labels.ravel(), minlength=count + 1) > 0.5 * self.size
        big[0] = False
        self.changed = 1.0 - binary_dilation(big[labels], iterations=3).ravel()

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

import warnings
from copy import copy

import numpy as np
from materialite.border import Bordered, BorderSearch, _get_values, find_border
from materialite.keyed_random import get_places
from materialite.material import Feature, Material
from materialite.mesh import Mesh
from materialite.tensor import Vector


class Part:
    """
    A shape that is too large to calculate at once, and a way to get regions of it.

    A Part stores no points. Each region is an ordinary Material, calculated when it is
    cut from the part.

    Parameters
    ----------
    shape : str, Path, pyvista.DataSet, Feature, or callable
        An STL file or another closed surface (see ``Mesh``), a Feature such as Sphere,
        or a function of the coordinates x, y, and z that returns True inside the part.
    spacing : float or array-like
        Distance between points, in the units of the shape. Every region has its points
        on the same grid, which passes through the coordinates (0, 0, 0).
    process : callable, optional
        Function that takes a Material and returns a Material. It can use models,
        ``apply``, and any other code. The material it receives has the coordinates and
        two more fields: "inside" is True inside the part, and "seed" has the same
        value everywhere, for random numbers that are tied to place (``KeyedRandom``).
    bounds : array-like, shape (2, 3), optional
        Smallest and largest x, y, and z of the part. Needed for a Feature or a
        function, unless each region is given by its full coordinate ranges.
    border : int or array-like, default 0
        Points to add around each region while it is calculated, in any form that
        ``Bordered`` takes. See ``find_border``.
    seed : int, default 0
        Value of the field "seed".

    Notes
    -----
    Without a border, a region is calculated as if nothing surrounds it. This works for
    any process and is what a study of random regions usually needs, but the region is
    then only a sample of the material and not a match to the same place in the whole
    part.

    To match the whole part, the process has to depend only on the material nearby, and
    its random numbers have to be tied to place. ``find_border`` tests both.

    Examples
    --------
    >>> def make_grains(material):
    ...     num_grains = material.num_points // 125
    ...     material = material.create_voronoi(num_grains, "grain")
    ...     return material.assign_random_orientations("grain")
    >>> part = Part("bracket.stl", spacing=0.01, process=make_grains)
    >>> region = part.crop(x=[4.0, 4.3], y=[0.0, 0.3], z=[1.0, 1.3])
    >>> regions = list(part.sample(20, dimensions=[16, 16, 16]))
    """

    def __init__(self, shape, spacing, process=None, bounds=None, border=0, seed=0):
        if not isinstance(shape, Feature) and not callable(shape):
            shape = Mesh(shape)
        self.shape = shape
        self.spacing = np.broadcast_to(np.asarray(spacing, dtype=float), 3)
        self.process = process
        self.bounds = getattr(shape, "bounds", None) if bounds is None else bounds
        self.border = border
        self.seed = seed

    def __repr__(self):
        lines = ["Part"]
        if self.bounds is not None:
            size = np.ptp(self.bounds, axis=0)
            num_points = np.prod(size / self.spacing + 1)
            lines.append(
                f"size: {size}, or {num_points:.2g} points with spacing {self.spacing}"
            )
        lines.append(
            f"regions: calculated with a border of {self.border} points"
            if np.any(self.border)
            else "regions: calculated alone, so they are samples and do not match the whole part"
        )
        return "\n    ".join(lines)

    def crop(self, x=None, y=None, z=None):
        """
        Calculate the region within the given coordinate ranges.

        Parameters
        ----------
        x, y, z : tuple, optional
            Coordinate ranges (min, max), with both ends included. The default is the
            full extent of the part.

        Returns
        -------
        Material
        """
        if self.bounds is None and (x is None or y is None or z is None):
            raise ValueError("Give x, y, and z, or create the part with bounds.")
        ranges = [
            np.asarray(self.bounds)[:, i] if r is None else r
            for i, r in enumerate((x, y, z))
        ]
        first, last = self._get_grid_range(np.transpose(ranges))
        if np.any(last < first):
            raise ValueError(
                f"The region has no points in it. The spacing of the part is {self.spacing}."
            )
        return self._calculate(first, last - first + 1)

    def sample(self, num_regions, dimensions, seed=None):
        """
        Calculate regions at random places that are fully inside the part.

        Every place where the region fits is equally likely, so regions can overlap.

        Parameters
        ----------
        num_regions : int
            Number of regions.
        dimensions : int or array-like
            Number of points in each region along x, y, and z.
        seed : int, optional
            Seed for the places. The default is the seed of the part.

        Returns
        -------
        iterator of Material
            Each region is calculated when it is asked for, so that not all of them have
            to be in memory. Use ``list`` to get all of them.
        """
        dimensions = np.broadcast_to(dimensions, 3)
        seed = self.seed if seed is None else seed
        places = self._get_random_places(num_regions, dimensions, seed)
        return self._calculate_sample(places, dimensions)

    def find_border(self, label, region, tolerance=0.0, **options):
        """
        Find the border that a region needs to match the whole part.

        Parameters
        ----------
        label : str
            Field to compare.
        region : Material
            Region of this part. Only its place and size are used.
        tolerance : float, default 0.0
            Largest difference to accept.
        **options
            Other parameters of ``materialite.border.find_border``.

        Returns
        -------
        BorderSearch
            Print it to read whether a border works and, if none does, why. Give it to
            ``with_border`` to use the border.
        """
        window = Material(region.dimensions, region.origin, region.spacing)
        window = window.create_uniform_field("seed", self.seed)
        return find_border(self._run, window, label, tolerance, **options)

    def with_border(self, border):
        """
        Return the same part, with a border for its regions.

        Parameters
        ----------
        border : BorderSearch, int, or array-like
            Result of ``find_border``, or a border in any form that ``Bordered`` takes.

        Returns
        -------
        Part
        """
        if isinstance(border, BorderSearch):
            if border.border is None:
                raise ValueError(border.message)
            border = border.border
        part = copy(self)
        part.border = border
        return part

    def _calculate(self, first, dimensions):
        region = Material(dimensions, first * self.spacing, self.spacing)
        region = region.create_uniform_field("seed", self.seed)
        if np.any(self.border):
            return region.run(Bordered(self._run, self.border))
        return self._run(region)

    def _run(self, material):
        # Whole numbers of spacings give the same rounding in every region
        is_inside = self._check_inside(get_places(material) * self.spacing)
        material = material.create_fields({"inside": is_inside})
        return material if self.process is None else self.process(material)

    def _check_inside(self, points):
        if isinstance(self.shape, Feature):
            return self.shape.check_inside(Vector(points))
        return np.broadcast_to(np.asarray(self.shape(*points.T), bool), len(points))

    def _get_grid_range(self, bounds):
        # Whole numbers of spacings from (0, 0, 0) to the first and last points
        low, high = np.asarray(bounds) / self.spacing
        first, last = np.ceil(low - 1.0e-6), np.floor(high + 1.0e-6)
        return first.astype(np.int64), last.astype(np.int64)

    def _get_random_places(self, num_regions, dimensions, seed):
        if self.bounds is None:
            raise ValueError("Create the part with bounds to take random regions.")
        first, last = self._get_grid_range(self.bounds)
        last = last - dimensions + 1
        rng = np.random.default_rng(seed)
        corners = np.indices((2, 2, 2)).reshape(3, -1).T * (dimensions - 1)
        points = np.indices(dimensions).reshape(3, -1).T
        places = []
        num_misses = 0 if np.all(last >= first) else MAX_MISSES
        while num_misses < MAX_MISSES:
            # The corners rule out most places that do not fit
            trials = rng.integers(first, last + 1, (1000, 3))
            trial_corners = (trials[:, np.newaxis] + corners).reshape(-1, 3)
            fits = self._check_inside(trial_corners * self.spacing).reshape(-1, 8)
            num_misses += len(trials)
            for place in trials[fits.all(axis=1)]:
                if self._check_inside((place + points) * self.spacing).all():
                    places.append(place)
                    num_misses = 0
                if len(places) == num_regions:
                    return places
        raise ValueError(
            f"Found room for {len(places)} regions of {dimensions} points inside the part, and none in the last {MAX_MISSES} random places. Use a smaller region or a smaller spacing."
        )

    def _calculate_sample(self, places, dimensions):
        previous = None
        for i, place in enumerate(places):
            region = self._calculate(place, dimensions)
            if i == 1:
                _warn_about_copies(previous, region)
            previous = region
            yield region


MAX_MISSES = 100_000


def _warn_about_copies(region, other):
    if not (isinstance(region, Material) and isinstance(other, Material)):
        return
    given = ["x", "y", "z", "x_id", "y_id", "z_id", "seed", "inside"]
    labels = region.get_fields().columns.difference(given)
    for label in labels.intersection(other.get_fields().columns):
        values = _get_values(region, label)
        if np.all(values == values[0]):
            continue
        if np.array_equal(values, _get_values(other, label)):
            warnings.warn(
                f"The field {label} is identical in two random regions, so they are not independent samples. Look for a fixed seed in the process."
            )

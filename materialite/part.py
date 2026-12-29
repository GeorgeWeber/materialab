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
from materialite.border import Bordered, BorderSearch, _get_components, find_border
from materialite.keyed_random import get_places
from materialite.material import Feature, Material
from materialite.mesh import Mesh
from materialite.region_study import find_average
from materialite.tensor import Order2SymmetricTensor, Vector
from scipy.ndimage import distance_transform_edt, map_coordinates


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
        Points outside the part are ordinary points until the process treats them
        differently.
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

    Each region runs the process again. If its random numbers are not tied to place,
    even the same region gets new grains each time.

    To match the whole part, the process has to depend only on the material nearby, and
    its random numbers have to be tied to place. ``find_border`` tests both. To try
    other surroundings it changes "seed" outside the region, so use the whole field
    (``KeyedRandom.from_material``) and not only its first value.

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
        self._border_labels = []
        self._loads = None

    def __repr__(self):
        lines = ["Part"]
        if self.bounds is not None:
            size = np.ptp(self.bounds, axis=0)
            num_points = np.prod(size / self.spacing + 1)
            lines.append(
                f"size: {size}, or {num_points:.2g} points with spacing {self.spacing}"
            )
        labels = " and ".join(self._border_labels)
        checked = f", checked for {labels} only" if labels else ""
        lines.append(
            f"regions: calculated with a border of {self.border} points{checked}"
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
        dimensions = last - first + 1
        if not np.any(self._check_inside(_get_box(first, dimensions) * self.spacing)):
            raise ValueError(
                f"No point of the region is inside the part. The bounds of the part are {self.bounds}. Check the units."
            )
        return self._calculate(first, dimensions)

    def sample(self, num_regions, dimensions, seed=None):
        """
        Calculate regions at random places that are fully inside the part.

        Every place where the region fits is equally likely, so regions can overlap.
        Regions are boxes along x, y, and z. In a curved wall, large regions fit only
        where the wall is along an axis, so use ``find_places`` to see where they are.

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
        return self._calculate_sample(self.find_places(num_regions, dimensions, seed))

    def find_places(self, num_regions, dimensions, seed=None):
        """
        Find the places of the regions that ``sample`` calculates.

        Use this to calculate the regions in another order or on several processors.
        The parameters are those of ``sample``.

        Returns
        -------
        list of dict
            The coordinate ranges x, y, and z of each region, for ``crop``.

        Examples
        --------
        >>> places = part.find_places(20, dimensions=[16, 16, 16])
        >>> regions = [part.crop(**place) for place in places]
        """
        dimensions = np.broadcast_to(dimensions, 3)
        seed = self.seed if seed is None else seed
        places = self._get_random_places(num_regions, dimensions, seed)
        size = dimensions - 1
        return [
            dict(zip("xyz", np.transpose([p, p + size] * self.spacing))) for p in places
        ]

    def find_average(self, get_property, relative_accuracy, **options):
        """
        Find the average of a property over random regions, to a given accuracy.

        This picks the number of regions and their size. Each region is calculated
        whole, and again as eight separate blocks. If that changes the average, the
        regions are too small, and it continues with regions twice as wide. If the
        random differences between regions are too large, it adds regions.

        Parameters
        ----------
        get_property : str or callable
            Name of a field, for its average over the region. Or a function that takes a
            region, as the process returned it, and returns one number.
        relative_accuracy : float
            Error to accept, as a fraction of the average (e.g., 0.01).
        size : int, default 16
            Width in points of the first regions. Half of it should be more than a grain.
        max_size : int, default 64
            Largest width to try.
        max_regions : int, default 100
            Largest number of regions of each size.
        seed : int, optional
            Seed for the places. The default is the seed of the part.
        verbose : bool, default False
            Print each step.

        Returns
        -------
        RegionStudy
            Print it to read the average, its error, and, if it is not settled, why. Use
            ``is_settled`` in code.

        Notes
        -----
        The error has 95% confidence. It assumes that the effect of the size keeps
        shrinking as it did between the last two sizes. All regions lie fully inside the
        part, so the average leaves out what is special about its surface.

        A property that depends on the size of the region itself, such as a maximum, has
        no average that settles, and the result says so.

        Examples
        --------
        >>> def get_modulus(region):
        ...     return region.extract("stress").cartesian[:, 2, 2].mean() / 0.001
        >>> study = part.find_average(get_modulus, relative_accuracy=0.01)
        >>> print(study)
        """
        return find_average(self, get_property, relative_accuracy, **options)

    def find_border(self, label, region, relative_tolerance=0.0, **options):
        """
        Find the border that a region needs to match the whole part.

        Parameters
        ----------
        label : str or list of str
            Field or fields to compare. Give every field that has to match, because one
            field can need a wider border than another.
        region : Material
            Region of this part. Only its place and size are used.
        relative_tolerance : float, default 0.0
            Largest difference to accept, as a fraction. For integers it is the fraction
            of points that differ, and otherwise the average size of the difference
            divided by the average size of the values. It is not in the units of the
            field, and single points can differ by more.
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
        return find_border(self._run, window, label, relative_tolerance, **options)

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
            labels = border.labels
            border = border.border
        else:
            labels = []
        part = copy(self)
        part.border, part._border_labels = border, labels
        return part

    def with_loads(self, coarse):
        """
        Return the same part, with the loads that a coarse calculation found.

        The material that the process receives then has two more fields, "part_strain"
        and "part_stress": the smooth strain and stress at each point if there were no
        grains. ``RegionStress`` uses them.

        Parameters
        ----------
        coarse : Material
            Material with a coarse grid that covers the part, and with the fields
            "strain" and "stress", for one time or several. The field "solid" is the
            fraction of each point that is inside the part. Get it from
            ``ShapeStress``, or make it from the result of another program.

        Returns
        -------
        Part
        """
        part = copy(self)
        part._loads = _CoarseLoads(coarse)
        return part

    def _calculate(self, first, dimensions):
        region = Material(dimensions, first * self.spacing, self.spacing)
        region = region.create_uniform_field("seed", self.seed)
        if np.any(self.border):
            return region.run(Bordered(self._run, self.border))
        return self._run(region)

    def _run(self, material):
        # Whole numbers of spacings give the same rounding in every region
        points = get_places(material) * self.spacing
        is_inside = self._check_inside(points)
        material = material.create_fields({"inside": is_inside})
        if self._loads is not None:
            material = material.create_fields(
                self._loads.interpolate(points, is_inside)
            )
        if self.process is None:
            return material
        result = self.process(material)
        if result is None:
            raise TypeError("The process returned None. It has to return a Material.")
        return result

    def _check_inside(self, points):
        return _check_inside(self.shape, points)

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
        points = _get_box(0, dimensions)
        places = []
        num_misses = 0 if np.all(last >= first) else MAX_MISSES
        while len(places) < num_regions and num_misses < MAX_MISSES:
            # The corners rule out most places that do not fit
            trials = rng.integers(first, last + 1, (1000, 3))
            trial_corners = (trials[:, np.newaxis] + corners).reshape(-1, 3)
            fits = self._check_inside(trial_corners * self.spacing).reshape(-1, 8)
            num_misses += len(trials)
            for place in trials[fits.all(axis=1)]:
                if self._check_inside((place + points) * self.spacing).all():
                    places.append(place)
                    num_misses = 0
        if len(places) >= num_regions:
            return places[:num_regions]
        raise ValueError(
            f"Found room for {len(places)} regions of {dimensions} points inside the part, and none in the last {MAX_MISSES} random places. Use a smaller region or a smaller spacing."
        )

    def _calculate_sample(self, places):
        previous = None
        for i, place in enumerate(places):
            region = self.crop(**place)
            if i == 1:
                _warn_about_copies(previous, region)
            previous = region
            yield region


MAX_MISSES = 100_000

# Strains in points with less metal than this are not used
MIN_SOLID = 0.3


class _CoarseLoads:
    """Strain and stress between the points of a coarse grid."""

    def __init__(self, coarse):
        fields = coarse.get_fields().columns
        for label in ("strain", "stress"):
            if label not in fields:
                raise ValueError(f"The coarse material has no field {label}.")
        self.coarse = coarse
        solid = np.ones(coarse.num_points)
        if "solid" in fields:
            solid = coarse.extract("solid")
        is_solid = solid.reshape(coarse.dimensions) >= min(MIN_SOLID, solid.max())
        # Give each other point the values of the closest point with metal
        nearest = distance_transform_edt(
            ~is_solid, coarse.spacing, return_distances=False, return_indices=True
        )
        self.values = {
            f"part_{label}": self._get_grid(label)[tuple(nearest)]
            for label in ("strain", "stress")
        }

    def interpolate(self, points, is_inside):
        ids = (points - self.coarse.origin) / self.coarse.spacing
        # A single layer of points stands for a part that is the same along that axis
        last = self.coarse.dimensions - 1
        misses = np.maximum(-ids, ids - last)[is_inside][:, last > 0]
        if np.any(misses > 0.5 + 1.0e-6):
            raise ValueError(
                "The coarse calculation does not cover this region of the part."
            )
        return {k: self._interpolate(v, ids) for k, v in self.values.items()}

    def _get_grid(self, label):
        components = self.coarse.extract(label).components
        return components.reshape(*self.coarse.dimensions, *components.shape[1:])

    def _interpolate(self, values, ids):
        shape = values.shape[3:]
        columns = np.moveaxis(values.reshape(*values.shape[:3], -1), -1, 0)
        result = [map_coordinates(c, ids.T, order=1, mode="nearest") for c in columns]
        result = np.stack(result, axis=-1).reshape(-1, *shape)
        return Order2SymmetricTensor(result, "pt" if len(shape) == 2 else "p")


def _check_inside(shape, points):
    if isinstance(shape, Feature):
        return shape.check_inside(Vector(points))
    return np.broadcast_to(np.asarray(shape(*points.T), bool), len(points))


def _get_box(first, dimensions):
    return first + np.indices(dimensions).reshape(3, -1).T


def _warn_about_copies(region, other):
    if not (isinstance(region, Material) and isinstance(other, Material)):
        return
    given = ["x", "y", "z", "x_id", "y_id", "z_id", "seed", "inside"]
    labels = region.get_fields().columns.difference(given)
    for label in labels.intersection(other.get_fields().columns):
        values = _get_components(region, label)
        if np.all(values == values[0]):
            continue
        if np.array_equal(values, _get_components(other, label)):
            warnings.warn(
                f"The field {label} is identical in two random regions, so they are not independent samples. Look for a fixed seed in the process."
            )

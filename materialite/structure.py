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
Numbers that describe the grains and the texture of a Material.

``compare_materials`` says whether two groups of Materials differ. The functions here give the
numbers a metallographer would report for one Material, so that a simulated structure can be
compared with a measurement or with a textbook value:

- grains: ``find_grains``, ``describe_grains`` (size and shape of each grain), and
  ``mean_intercepts`` (the line intercept grain size along x, y, and z);
- texture: ``pole_figure``, ``fiber_fraction``, ``component_fraction``, and ``texture_index``;
- grain boundaries: ``disorientation`` and ``grain_boundaries`` (area and misorientation angle
  of each boundary between two grains).

Conventions:

- All angles are in degrees.
- The rotation matrix of an Orientation takes the components of a vector in the crystal axes to
  its components in the axes of the Material, as everywhere in Materialite.
- A unit cell is "cubic" (also "fcc", "bcc") or "hexagonal" (also "hcp"). Crystal directions are
  given in Cartesian crystal axes, with the hexagonal c axis along z and an a axis along x.
- A periodic Material repeats after as many points as it has along an axis. Grains from
  ``Material.create_voronoi(periodic=True)`` repeat after one point less, so the first and the
  last layer of points are the same grains: crop off the last layer along each axis (for 25
  points, ``material[:24, :24, :24]``) before using ``periodic=True`` here.
- A point of the grid stands for a box of the size of the spacing around it. In a Material that
  is one point thick, grains are described in the plane: "volume" is an area and "diameter" is
  the diameter of a circle.

What these functions don't do: they don't fit an orientation distribution function, and they
don't give the axis of a misorientation, so special boundaries (twins, coincident site lattices)
can't be picked out yet.
"""

from itertools import product
from numbers import Number

import numpy as np
import pandas as pd
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.special import gamma

from materialite.get_ipf_colors import get_symmetry_operators
from materialite.material import Material
from materialite.tensor import Orientation

_MAX_PAIRS = 2_000_000
_CHUNK = 100_000


# --------------------------------------------------------------------------------------------
# Grains
# --------------------------------------------------------------------------------------------


def find_grains(material, label, grain_label="grain", periodic=False):
    """
    Number the grains: connected sets of points with the same value of a field.

    Process models often reuse a value (a spin, or one of a few orientations) for grains that
    don't touch. This gives each connected piece its own number, so that it counts as one
    grain. Points are connected through the faces of their boxes, not through edges or corners.

    Parameters
    ----------
    material : Material
    label : str
        Field with one value per grain, such as a spin, a region number, or an orientation.
        Orientations are the same if their rotation matrices are, to 8 decimals: symmetry is
        not considered, and neither are small differences inside a grain.
    grain_label : str, default "grain"
        Name of the new field. Grains are numbered from 0 in the order of their first point.
        It can't be a field that has fields by region, which wouldn't fit the new numbers.
    periodic : bool or list of bool, default False
        Whether grains continue across the faces of the Material, for all or for each of x, y, z.

    Returns
    -------
    Material
        New Material with the grain numbers as a field.
    """
    if grain_label in material._regional_fields:
        raise ValueError(
            f"{grain_label} has fields by region, which wouldn't fit the new grain numbers. Use another grain_label"
        )
    grid = _grid(material, label, any_values=True)
    periodic = _periodic_axes(periodic, grid.shape)
    numbers = np.arange(grid.size).reshape(grid.shape)
    rows, columns = [], []
    for axis in range(3):
        a, b = _neighbors(grid, axis, periodic[axis])
        same = a == b
        i, j = _neighbors(numbers, axis, periodic[axis])
        rows.append(i[same])
        columns.append(j[same])
    rows, columns = np.concatenate(rows), np.concatenate(columns)
    graph = coo_matrix(
        (np.ones(len(rows), dtype=bool), (rows, columns)), shape=(grid.size, grid.size)
    )
    _, grains = connected_components(graph, directed=False)
    # Number the grains by their first point, so the numbers don't depend on scipy
    _, first = np.unique(grains, return_index=True)
    order = np.empty(len(first), dtype=int)
    order[np.argsort(first)] = np.arange(len(first))
    return material.create_fields({grain_label: _ungrid(material, order[grains])})


def describe_grains(material, region_label="region", periodic=False):
    """
    Size and shape of every grain.

    The shape of a grain is described by the ellipsoid with the same second moments (the same
    spread of its volume about its centroid in every direction). For a grain that is an
    ellipsoid, this is the grain itself. For a box with sides L, the axes are 1.29 L.

    Parameters
    ----------
    material : Material
    region_label : str, default "region"
        Field with the number of the grain at each point. All points with the same number are
        one grain, even if they don't touch: see ``find_grains``.
    periodic : bool or list of bool, default False
        Whether grains continue across the faces of the Material, for all or for each of x, y, z.
        A grain should be shorter than half the Material along a periodic axis.

    Returns
    -------
    pandas.DataFrame
        One row per grain, sorted by grain number, with the columns:

        - the grain number, under ``region_label``;
        - ``num_points`` and ``volume``;
        - ``diameter`` of the sphere with the same volume;
        - ``axis_1``, ``axis_2``, ``axis_3``: full lengths of the axes of the ellipsoid, longest
          first (``axis_3`` is 0 in a Material that is one point thick);
        - ``aspect_ratio``: shortest axis divided by longest axis, so 1 for an equiaxed grain;
        - ``long_x``, ``long_y``, ``long_z``: unit vector along the longest axis. Its sign means
          nothing. For an equiaxed grain, its direction means nothing either;
        - ``on_border``: whether the grain touches a face of the Material that isn't periodic,
          so that part of it may be cut off.

        The table can be given to ``Material.create_regional_fields``.
    """
    grid = _grid(material, region_label)
    shape = np.array(grid.shape)
    periodic = _periodic_axes(periodic, shape)
    spacing = _spacing(material)
    used = shape > 1
    num_axes = int(used.sum())
    if num_axes == 0:
        raise ValueError("A Material with a single point has no grains to describe")
    regions, grain = np.unique(grid, return_inverse=True)
    grain = grain.reshape(grid.shape)
    num_grains = len(regions)
    num_points = np.bincount(grain.ravel(), minlength=num_grains)
    volume = num_points * np.prod(spacing[used])
    # Volume of a ball with radius 1 in 1, 2, or 3 dimensions
    unit_ball = np.pi ** (num_axes / 2.0) / gamma(num_axes / 2.0 + 1.0)
    diameter = 2.0 * (volume / unit_ball) ** (1.0 / num_axes)

    indices = np.indices(grid.shape).reshape(3, -1)
    flat = grain.ravel()
    offsets = np.zeros((3, grid.size))
    on_border = np.zeros(num_grains, dtype=bool)
    for axis in np.flatnonzero(used):
        n = shape[axis]
        position = indices[axis].astype(float)
        if periodic[axis]:
            # Center of each grain on a circle, so that a grain across a face stays whole
            angle = 2.0 * np.pi * position / n
            sine = np.bincount(flat, weights=np.sin(angle), minlength=num_grains)
            cosine = np.bincount(flat, weights=np.cos(angle), minlength=num_grains)
            center = np.arctan2(sine, cosine) * n / (2.0 * np.pi)
            position = (position - center[flat] + n / 2.0) % n - n / 2.0
        else:
            at_face = (indices[axis] == 0) | (indices[axis] == n - 1)
            on_border[flat[at_face]] = True
        mean = np.bincount(flat, weights=position, minlength=num_grains) / num_points
        offsets[axis] = (position - mean[flat]) * spacing[axis]

    moments = np.zeros((num_grains, 3, 3))
    for i, j in product(range(3), repeat=2):
        if i <= j:
            sums = np.bincount(
                flat, weights=offsets[i] * offsets[j], minlength=num_grains
            )
            moments[:, i, j] = moments[:, j, i] = sums / num_points
    # Each point is a box, which has a spread of its own
    moments[:, used, used] += spacing[used] ** 2.0 / 12.0
    spread, directions = np.linalg.eigh(moments)
    # A ball with radius r in k dimensions has a second moment of r^2 / (k + 2) along each axis
    axes = 2.0 * np.sqrt((num_axes + 2.0) * np.maximum(spread[:, ::-1], 0.0))
    long_direction = directions[:, :, -1]

    return pd.DataFrame(
        {
            region_label: regions,
            "num_points": num_points,
            "volume": volume,
            "diameter": diameter,
            "axis_1": axes[:, 0],
            "axis_2": axes[:, 1],
            "axis_3": axes[:, 2],
            "aspect_ratio": axes[:, num_axes - 1] / axes[:, 0],
            "long_x": long_direction[:, 0],
            "long_y": long_direction[:, 1],
            "long_z": long_direction[:, 2],
            "on_border": on_border,
        }
    )


def mean_intercepts(material, region_label="region", periodic=False):
    """
    Mean length of the pieces into which grain boundaries cut lines along x, y, and z.

    This is the line intercept grain size of metallography, measured on every line of points.
    The three lengths differ if grains are elongated: columnar grains along z give a long
    intercept along z. For equiaxed grains of one size, the intercept is about 2/3 of the grain
    diameter. Pieces shorter than the spacing are missed: for grains 10 points wide, the
    intercept is about 3% too long.

    Parameters
    ----------
    material : Material
    region_label : str, default "region"
        Field with the number of the grain at each point.
    periodic : bool or list of bool, default False
        Whether grains continue across the faces of the Material, for all or for each of x, y, z.
        If not, the pieces cut off by the faces count as whole pieces, which makes the intercept
        too short if grains aren't much smaller than the Material.

    Returns
    -------
    dict
        Mean intercept length along "x", "y", and "z". It is nan along an axis with one point.
    """
    grid = _grid(material, region_label)
    periodic = _periodic_axes(periodic, grid.shape)
    spacing = _spacing(material)
    intercepts = {}
    for axis, name in enumerate("xyz"):
        n = grid.shape[axis]
        if n == 1:
            intercepts[name] = float("nan")
            continue
        a, b = _neighbors(grid, axis, periodic[axis])
        crossings = (a != b).sum(axis=axis)
        # A periodic line is a ring: as many pieces as crossings, or one piece without any
        pieces = np.maximum(crossings, 1) if periodic[axis] else crossings + 1
        intercepts[name] = float(n * spacing[axis] * pieces.size / pieces.sum())
    return intercepts


# --------------------------------------------------------------------------------------------
# Texture
# --------------------------------------------------------------------------------------------


def pole_figure(
    orientations,
    pole,
    unit_cell="cubic",
    num_polar=9,
    num_azimuth=36,
    orientation_label="orientation",
):
    """
    Density of a crystal direction (and the directions symmetry makes equal to it) over the
    directions of the Material, in multiples of the density without texture.

    Opposite directions count as one, so only the half of the sphere with z >= 0 is covered. A
    pole in the xy plane counts half at each of its two ends.
    It is cut into bins of equal area: ``num_polar`` rings between the z axis and the xy plane,
    each cut into ``num_azimuth`` pieces around z. Without texture, every bin is 1.

    Parameters
    ----------
    orientations : Material or Orientation
        A Material is weighted by volume. Orientations given directly count equally.
    pole : list of 3 floats
        Crystal direction in Cartesian crystal axes, such as [1, 1, 1]. It doesn't have to be
        a unit vector. In a cubic crystal, this is also the normal of the plane (1 1 1).
    unit_cell : str, default "cubic"
    num_polar, num_azimuth : int
        Number of bins. With few grains, use fewer bins: the scatter of a bin is about
        1 / sqrt(number of poles in it).
    orientation_label : str, default "orientation"
        Field of a Material with the orientations.

    Returns
    -------
    density : numpy.ndarray, shape (num_polar, num_azimuth)
        ``density[i, j]`` is for polar angles between ``polar[i]`` and ``polar[i + 1]``.
    polar : numpy.ndarray
        Edges of the rings: angles from the z axis, from 0 to 90.
    azimuth : numpy.ndarray
        Edges of the pieces: angles from the x axis about z, from 0 to 360.
    """
    if num_polar < 1 or num_azimuth < 1:
        raise ValueError(
            "A pole figure needs at least one bin: check num_polar and num_azimuth"
        )
    matrices, weights = _orientations(orientations, orientation_label)
    poles = _equivalent_directions(pole, unit_cell)
    # Rings of equal height on a sphere have equal area
    cosine_edges = np.linspace(0.0, 1.0, num_polar + 1)
    angle_edges = np.linspace(0.0, 2.0 * np.pi, num_azimuth + 1)
    counts = np.zeros((num_polar, num_azimuth))
    for start in range(0, len(matrices), _CHUNK):
        part = slice(start, start + _CHUNK)
        in_material = np.einsum("pij, sj -> psi", matrices[part], poles).reshape(-1, 3)
        pole_weights = np.repeat(weights[part], len(poles))
        # A pole in the xy plane is on the edge of the half sphere twice: half to each side
        in_plane = np.abs(in_material[:, 2]) < 1.0e-9
        in_material = np.where(in_material[:, 2:] < 0.0, -in_material, in_material)
        in_material = np.vstack([in_material, -in_material[in_plane]])
        pole_weights[in_plane] /= 2.0
        pole_weights = np.concatenate([pole_weights, pole_weights[in_plane]])
        cosine = np.clip(in_material[:, 2], 0.0, 1.0)
        angle = np.arctan2(in_material[:, 1], in_material[:, 0]) % (2.0 * np.pi)
        counts += np.histogram2d(
            cosine, angle, bins=[cosine_edges, angle_edges], weights=pole_weights
        )[0]
    density = counts[::-1] / counts.sum() * counts.size
    polar = np.degrees(np.arccos(cosine_edges[::-1]))
    return density, polar, np.degrees(angle_edges)


def fiber_fraction(
    orientations,
    crystal_direction,
    material_direction,
    tolerance=15.0,
    unit_cell="cubic",
    orientation_label="orientation",
):
    """
    Volume fraction with a crystal direction along a direction of the Material.

    For example, the fraction of a build with <100> within 15 degrees of the build direction.
    Directions that symmetry makes equal to the crystal direction count as well, and so do
    opposite directions.

    Parameters
    ----------
    orientations : Material or Orientation
        A Material is weighted by volume. Orientations given directly count equally.
    crystal_direction : list of 3 floats
        In Cartesian crystal axes, such as [1, 0, 0].
    material_direction : list of 3 floats
        In the axes of the Material, such as [0, 0, 1].
    tolerance : float, default 15
        Largest angle between the two directions, in degrees.
    unit_cell : str, default "cubic"
    orientation_label : str, default "orientation"
        Field of a Material with the orientations.

    Returns
    -------
    float
        Between 0 and 1. Without texture, a cubic crystal gives 3 (1 - cos(tolerance)) for
        <100>, 6 times for <110>, and 4 times for <111>, as long as the tolerance is small
        enough that the directions don't share crystals.
    """
    matrices, weights = _orientations(orientations, orientation_label)
    directions = _equivalent_directions(crystal_direction, unit_cell)
    in_crystal = np.einsum("pji, j -> pi", matrices, _unit(material_direction))
    cosine = np.abs(in_crystal @ directions.T).max(axis=1)
    inside = cosine >= np.cos(np.radians(tolerance)) - 1.0e-12
    return float(weights[inside].sum() / weights.sum())


def component_fraction(
    orientations,
    component,
    tolerance=15.0,
    unit_cell="cubic",
    orientation_label="orientation",
):
    """
    Volume fraction near an ideal orientation (a texture component such as cube or Goss).

    Parameters
    ----------
    orientations : Material or Orientation
        A Material is weighted by volume. Orientations given directly count equally.
    component : Orientation
        A single orientation, for example ``Orientation.from_miller_indices([0, 1, 1],
        [1, 0, 0])`` for Goss.
    tolerance : float, default 15
        Largest disorientation from the component, in degrees.
    unit_cell : str, default "cubic"
    orientation_label : str, default "orientation"
        Field of a Material with the orientations.

    Returns
    -------
    float
        Between 0 and 1. Without texture, a cubic crystal gives
        24 (tolerance - sin(tolerance)) / pi, with the tolerance in radians and at most 45
        degrees: 0.023 for 15 degrees.
    """
    matrices, weights = _orientations(orientations, orientation_label)
    if not isinstance(component, Orientation) or component.rotation_matrix.shape != (
        3,
        3,
    ):
        raise ValueError("Give a single Orientation as the component")
    ideal = np.asarray(component.rotation_matrix, dtype=float)
    angles = _disorientation(matrices, ideal, _symmetry(unit_cell))
    inside = angles <= tolerance + 1.0e-9
    return float(weights[inside].sum() / weights.sum())


def texture_index(
    orientations,
    resolution=10.0,
    unit_cell="cubic",
    orientation_label="orientation",
    rng=None,
):
    """
    Strength of the texture as one number: 1 without texture, larger for sharper textures.

    The texture index is the average of the squared orientation density. It is estimated here
    without fitting a density: two crystals picked at random are within ``resolution`` of each
    other more often than without texture, and the ratio of the two chances is the texture
    index of the density smoothed over that angle. A single crystal gives the largest value
    possible for the resolution (148 for a cubic crystal at 10 degrees).

    If a Material has one orientation per grain, pairs of different grains are picked, weighted
    by volume. Otherwise, pairs of different points are picked.

    Parameters
    ----------
    orientations : Material or Orientation
    resolution : float, default 10
        Largest disorientation, in degrees, at which two crystals count as alike. At most half
        the smallest rotation angle of the crystal symmetry (45 for cubic, 30 for hexagonal).
        A finer resolution needs more grains: the scatter without texture is about
        1 / sqrt(chance x number of pairs), with a chance of 0.0068 for cubic at 10 degrees.
    unit_cell : str, default "cubic"
    orientation_label : str, default "orientation"
        Field of a Material with the orientations.
    rng : numpy.random.Generator, optional
        Used to pick pairs if there are too many to use them all (above 2000 orientations).
        The default always gives the same answer.

    Returns
    -------
    float
    """
    matrices, weights = _orientations(orientations, orientation_label)
    symmetry = _symmetry(unit_cell)
    chance = _chance_within(resolution, symmetry)
    num = len(matrices)
    if num < 2:
        raise ValueError("The texture index needs at least 2 orientations")
    if num * (num - 1) // 2 <= _MAX_PAIRS:
        i, j = np.triu_indices(num, k=1)
        pair_weights = weights[i] * weights[j]
    else:
        rng = np.random.default_rng(0) if rng is None else rng
        probability = weights / weights.sum()
        i = rng.choice(num, size=_MAX_PAIRS, p=probability)
        j = rng.choice(num, size=_MAX_PAIRS, p=probability)
        different = i != j
        i, j = i[different], j[different]
        pair_weights = np.ones(len(i))
    alike = np.zeros(len(i), dtype=bool)
    for start in range(0, len(i), _CHUNK):
        part = slice(start, start + _CHUNK)
        angles = _disorientation(matrices[i[part]], matrices[j[part]], symmetry)
        alike[part] = angles <= resolution
    return float(pair_weights[alike].sum() / pair_weights.sum() / chance)


# --------------------------------------------------------------------------------------------
# Grain boundaries
# --------------------------------------------------------------------------------------------


def disorientation(first, second, unit_cell="cubic"):
    """
    Smallest rotation angle that takes one crystal to another, in degrees.

    Symmetry gives a crystal several orientations that can't be told apart. This is the
    smallest angle among all of them, also called the misorientation angle.

    Parameters
    ----------
    first, second : Orientation
        The same number of orientations each, or a single orientation for one of them.
    unit_cell : str, default "cubic"

    Returns
    -------
    numpy.ndarray or float
        At most 62.8 degrees for cubic crystals and 93.8 degrees for hexagonal crystals.
    """
    if not isinstance(first, Orientation) or not isinstance(second, Orientation):
        raise ValueError("Give two Orientations")
    a = np.asarray(first.rotation_matrix, dtype=float)
    b = np.asarray(second.rotation_matrix, dtype=float)
    if a.ndim > 2 and b.ndim > 2 and a.shape != b.shape:
        raise ValueError(
            f"Give the same number of orientations twice, or a single one: not {a.shape[:-2]} and {b.shape[:-2]}"
        )
    angles = _disorientation(a, b, _symmetry(unit_cell))
    return float(angles) if angles.ndim == 0 else angles


def grain_boundaries(
    material,
    region_label="region",
    orientation_label="orientation",
    unit_cell="cubic",
    periodic=False,
):
    """
    Area and misorientation angle of the boundary between every pair of grains that touch.

    A histogram of ``misorientation`` weighted by ``area`` is the misorientation distribution
    of the grain boundaries. Without texture, and without a link between neighbors, cubic
    crystals give the Mackenzie distribution: mean 40.7 degrees, most boundaries near 45.

    The area is counted in faces between points, so it is larger than the true area of a
    boundary that isn't along the grid: by 1.5 times on average for boundaries in all
    directions. Shares of the total area are less affected.

    Parameters
    ----------
    material : Material
    region_label : str, default "region"
        Field with the number of the grain at each point.
    orientation_label : str, default "orientation"
        Field with the orientations, by grain or by point. If the orientation varies inside a
        grain, the average orientation of the grain is used: each point is first written the
        way symmetry allows that is nearest to the first point of the grain, so it doesn't
        matter how symmetry writes the points. The average is good for a spread of a few
        degrees inside a grain. For a spread of 40 degrees, it can be more than 10 degrees
        off, because points far from the first one are written the wrong way: cut such
        grains into subgrains first. Use None to skip the angles.
    unit_cell : str, default "cubic"
    periodic : bool or list of bool, default False
        Whether grains continue across the faces of the Material, for all or for each of x, y, z.

    Returns
    -------
    pandas.DataFrame
        One row per pair of grains, with the columns ``first`` and ``second`` (grain numbers,
        ``first`` the smaller one), ``area``, and ``misorientation`` in degrees.
    """
    grid = _grid(material, region_label)
    periodic = _periodic_axes(periodic, grid.shape)
    spacing = _spacing(material)
    used = np.array(grid.shape) > 1
    regions, grain = np.unique(grid, return_inverse=True)
    grain = grain.reshape(grid.shape)
    num_grains = len(regions)
    pairs, areas = [], []
    for axis in np.flatnonzero(used):
        a, b = _neighbors(grain, axis, periodic[axis])
        boundary = a != b
        a, b = a[boundary], b[boundary]
        pairs.append(np.minimum(a, b) * num_grains + np.maximum(a, b))
        others = used & (np.arange(3) != axis)
        areas.append(np.full(len(a), np.prod(spacing[others])))
    # A Material with a single point has no axes, and no boundaries
    pairs = np.concatenate([np.zeros(0, dtype=int), *pairs])
    areas = np.concatenate([np.zeros(0), *areas])
    pairs, inverse = np.unique(pairs, return_inverse=True)
    first, second = pairs // num_grains, pairs % num_grains
    table = {
        "first": regions[first],
        "second": regions[second],
        "area": np.bincount(inverse, weights=areas, minlength=len(pairs)),
    }
    if orientation_label is not None:
        symmetry = _symmetry(unit_cell)
        matrices = _grain_orientations(
            material, region_label, orientation_label, regions, symmetry
        )
        table["misorientation"] = _disorientation(
            matrices[first], matrices[second], symmetry
        )
    return pd.DataFrame(table)


# --------------------------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------------------------


def _grid(material, label, any_values=False):
    """Values of a field as an array with the dimensions of the Material."""
    fields = material.fields
    if label not in fields:
        if label in material.get_fields():
            raise ValueError(
                f"{label} is a field by region. Give the field with the region of each point"
            )
        raise ValueError(f"{label} is not a field")
    values = fields[label].to_numpy()
    names = (str, bytes, Number, np.generic)
    if values.dtype == object and not all(isinstance(v, names) for v in values):
        # Orientations, tensors, and arrays are only equal to themselves, or not in one piece
        if not any_values or not all(isinstance(v, Orientation) for v in values):
            raise ValueError(
                f"{label} needs numbers or text that name the grains, not objects such as orientations or tensors"
            )
        # Rounded, so that matrices that are equal up to the last decimals are equal
        matrices = np.round([v.rotation_matrix for v in values], 8)
        _, values = np.unique(
            matrices.reshape(len(values), -1), axis=0, return_inverse=True
        )
        values = values.reshape(-1)
    grid = np.empty(tuple(int(n) for n in material.dimensions), dtype=values.dtype)
    grid[_point_indices(material)] = values
    return grid


def _ungrid(material, values):
    """Values in the order of the points of the Material, from an array in grid order."""
    shape = tuple(int(n) for n in material.dimensions)
    return np.asarray(values).reshape(shape)[_point_indices(material)]


def _point_indices(material):
    return tuple(material.fields[k].to_numpy() for k in ("x_id", "y_id", "z_id"))


def _spacing(material):
    return np.asarray(material.spacing, dtype=float)


def _periodic_axes(periodic, shape):
    periodic = np.asarray(periodic)
    if periodic.dtype.kind in "iu" and np.isin(periodic, (0, 1)).all():
        periodic = periodic.astype(bool)
    if periodic.dtype != bool or periodic.shape not in ((), (3,)):
        raise ValueError(
            f"periodic should be True, False, or one of them for each of x, y, z, not {periodic.tolist()}"
        )
    # Along an axis with one point, a point would be its own neighbor
    return np.broadcast_to(periodic, 3) & (np.asarray(shape) > 1)


def _neighbors(grid, axis, periodic):
    """Each point and the next one along an axis."""
    if periodic:
        return grid, np.roll(grid, -1, axis=axis)
    n = grid.shape[axis]
    first = np.take(grid, np.arange(n - 1), axis=axis)
    return first, np.take(grid, np.arange(1, n), axis=axis)


def _unit(direction):
    direction = np.asarray(direction, dtype=float)
    length = np.linalg.norm(direction)
    if direction.shape != (3,) or length == 0.0:
        raise ValueError(
            f"A direction needs 3 numbers that aren't all zero, not {direction}"
        )
    return direction / length


def _symmetry(unit_cell):
    """Rotations that leave the crystal unchanged, as an array of rotation matrices."""
    try:
        return get_symmetry_operators(str(unit_cell)).astype(float)
    except ValueError:
        raise ValueError(
            f'The unit cell should be "cubic" or "hexagonal", not {unit_cell}'
        ) from None


def _equivalent_directions(direction, unit_cell):
    """Unit vectors that symmetry makes equal to a crystal direction, one of each opposite pair."""
    directions = _symmetry(unit_cell) @ _unit(direction)
    kept = []
    for d in directions:
        if not any(abs(abs(d @ k) - 1.0) < 1.0e-9 for k in kept):
            kept.append(d)
    return np.array(kept)


def _disorientation(first, second, symmetry):
    """Disorientation angles in degrees between arrays of rotation matrices."""
    # The rotation between the crystals, seen from the first crystal. Symmetry of the two
    # crystals combines into one symmetry rotation, and the angle follows from the trace.
    between = np.einsum("...ki, ...kj -> ...ij", first, second)
    trace = np.einsum("...ij, sij -> ...s", between, symmetry).max(axis=-1)
    return np.degrees(np.arccos(np.clip((trace - 1.0) / 2.0, -1.0, 1.0)))


def _chance_within(angle, symmetry):
    """Chance that two crystals without texture have a disorientation below an angle."""
    traces = np.einsum("sii -> s", symmetry)
    smallest = np.degrees(
        np.arccos(np.clip((np.sort(traces)[-2] - 1.0) / 2.0, -1.0, 1.0))
    )
    if not 0.0 < angle <= smallest / 2.0 + 1.0e-9:
        raise ValueError(
            f"The resolution should be above 0 and at most {smallest / 2.0:.0f} degrees for this unit cell, not {angle}"
        )
    # Share of all rotations with an angle below this one, for each of the equal orientations
    radians = np.radians(angle)
    return len(symmetry) * (radians - np.sin(radians)) / np.pi


def _orientations(orientations, orientation_label):
    """Rotation matrices with shape (number, 3, 3) and the weight of each."""
    if isinstance(orientations, Orientation):
        matrices = np.asarray(orientations.rotation_matrix, dtype=float).reshape(
            -1, 3, 3
        )
        return matrices, np.ones(len(matrices))
    if not isinstance(orientations, Material):
        raise ValueError(
            f"Give a Material or an Orientation, not {type(orientations).__name__}"
        )
    material = orientations
    for region_label, table in material._regional_fields.items():
        if orientation_label in table:
            matrices = _matrices(table[orientation_label])
            counts = material.fields[region_label].value_counts()
            weights = counts.reindex(table[region_label], fill_value=0).to_numpy()
            present = weights > 0
            return matrices[present], weights[present].astype(float)
    if orientation_label not in material.fields:
        raise ValueError(f"{orientation_label} is not a field")
    matrices = _matrices(material.fields[orientation_label])
    return matrices, np.ones(len(matrices))


def _matrices(column):
    values = column.to_list()
    if not all(
        isinstance(v, Orientation) and v.rotation_matrix.shape == (3, 3) for v in values
    ):
        raise ValueError(f"{column.name} is not a field of orientations")
    return np.array([v.rotation_matrix for v in values], dtype=float)


def _grain_orientations(material, region_label, orientation_label, regions, symmetry):
    """One rotation matrix per grain, in the order of the grain numbers given."""
    table = material._regional_fields.get(region_label)
    if table is not None and orientation_label in table:
        matrices = pd.Series(list(_matrices(table[orientation_label])))
        matrices.index = table[region_label].to_numpy()
        return np.array(matrices.reindex(regions).to_list())
    fields = material.get_fields()
    if orientation_label not in fields:
        raise ValueError(f"{orientation_label} is not a field")
    matrices = _matrices(fields[orientation_label])
    grain = np.searchsorted(regions, fields[region_label].to_numpy())
    # Symmetry can write the points of a grain in ways that are far apart as matrices. Write
    # each point the way that is nearest to the first point of its grain.
    first = np.unique(grain, return_index=True)[1]
    reference = matrices[first][grain]
    for start in range(0, len(matrices), _CHUNK):
        part = slice(start, start + _CHUNK)
        between = np.einsum("pki, pkj -> pij", reference[part], matrices[part])
        nearest = np.einsum("pij, sij -> ps", between, symmetry).argmax(axis=1)
        matrices[part] = matrices[part] @ symmetry[nearest].transpose(0, 2, 1)
    sums = np.zeros((len(regions), 3, 3))
    np.add.at(sums, grain, matrices)
    # The rotation nearest to the average matrix. Good while the spread in a grain is small.
    u, _, vt = np.linalg.svd(sums)
    flip = np.ones((len(regions), 3))
    flip[:, 2] = np.sign(np.linalg.det(u @ vt))
    return (u * flip[:, None, :]) @ vt

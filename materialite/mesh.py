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

import numpy as np
import pyvista as pv
from materialite.material import Feature
from materialite.tensor import Vector
from numba import njit, prange


class Mesh(Feature):
    """
    Feature whose shape is a closed surface, such as an STL file.

    Parameters
    ----------
    surface : str, Path, or pyvista.DataSet
        A file that PyVista can read (STL, PLY, OBJ, VTP, and others), or a mesh. The
        surface must be closed. It can have several bodies, and points where they
        overlap are inside. For a cavity, the triangles must face into the cavity, as
        the STL format asks.
    scale : float, default 1.0
        Factor for all lengths. Use 0.001 to get meters from a file in millimeters.

    Examples
    --------
    >>> material = material.insert_feature(Mesh("bracket.stl"), {"phase": 1})
    """

    def __init__(self, surface, scale=1.0):
        surface = surface if isinstance(surface, pv.DataSet) else pv.read(surface)
        # Merge the corners that triangles share, which an STL file stores repeatedly
        surface = surface.extract_surface(algorithm=None).triangulate().clean()
        if surface.n_open_edges > 0:
            raise ValueError(
                f"The surface is not closed, so its inside is not defined. It has {surface.n_open_edges} open edges."
            )
        # Turn single triangles that face the other way from the rest of their body
        surface = surface.compute_normals(
            point_normals=False, consistent_normals=True, split_vertices=False
        )
        triangles = surface.regular_faces
        self._corners = scale * surface.points[triangles].astype(np.float64)
        self._cells = _sort_into_cells(self._corners)

    @property
    def bounds(self):
        """Smallest and largest x, y, and z of the surface, with shape (2, 3)."""
        return np.array(
            [self._corners.min(axis=(0, 1)), self._corners.max(axis=(0, 1))]
        )

    def check_inside(self, points):
        points = np.atleast_2d(Vector(points).components)
        # Move the points very slightly so that none is exactly on a face or below an edge
        size = np.ptp(self.bounds, axis=0).max()
        return _is_inside(points + size * SHIFT, self._corners, *self._cells)


SHIFT = 1.0e-9 * np.sqrt([2.0, 3.0, 5.0])


def _sort_into_cells(corners):
    # Sort the triangles into the cells of a square grid, as seen along z
    low, high = corners[..., :2].min(axis=1), corners[..., :2].max(axis=1)
    origin = low.min(axis=0)
    num_cells = int(np.clip(np.sqrt(len(corners)), 1, 1000))
    size = (high.max(axis=0) - origin) / num_cells * (1 + 1.0e-9)
    first = np.clip(((low - origin) / size).astype(np.int64) - 1, 0, num_cells - 1)
    last = np.clip(((high - origin) / size).astype(np.int64) + 1, 0, num_cells - 1)
    starts, triangles = _fill_cells(first, last, num_cells)
    return origin, size, num_cells, starts, triangles


@njit
def _fill_cells(first, last, num_cells):
    starts = np.zeros(num_cells**2 + 1, dtype=np.int64)
    for is_counting in (True, False):
        if not is_counting:
            starts = np.cumsum(starts)
            triangles = np.empty(starts[-1], dtype=np.int64)
            ends = starts.copy()
        for t in range(len(first)):
            for i in range(first[t, 0], last[t, 0] + 1):
                for j in range(first[t, 1], last[t, 1] + 1):
                    cell = i * num_cells + j
                    if is_counting:
                        starts[cell + 1] += 1
                    else:
                        triangles[ends[cell]] = t
                        ends[cell] += 1
    return starts, triangles


@njit(parallel=True)
def _is_inside(points, corners, origin, size, num_cells, starts, triangles):
    # Follow a line from each point along z. It leaves the shape where the surface faces
    # up and enters where it faces down. A point is inside if these do not cancel.
    result = np.zeros(len(points), dtype=np.int64)
    for p in prange(len(points)):
        x, y, z = points[p]
        i = int(np.floor((x - origin[0]) / size[0]))
        j = int(np.floor((y - origin[1]) / size[1]))
        if not (0 <= i < num_cells and 0 <= j < num_cells):
            continue
        cell = i * num_cells + j
        for t in triangles[starts[cell] : starts[cell + 1]]:
            a, b, c = corners[t]
            area_a = (b[0] - x) * (c[1] - y) - (c[0] - x) * (b[1] - y)
            area_b = (c[0] - x) * (a[1] - y) - (a[0] - x) * (c[1] - y)
            area_c = (a[0] - x) * (b[1] - y) - (b[0] - x) * (a[1] - y)
            is_crossed = (area_a > 0) == (area_b > 0) == (area_c > 0)
            area = area_a + area_b + area_c
            if is_crossed and area != 0:
                height = (area_a * a[2] + area_b * b[2] + area_c * c[2]) / area
                if height > z:
                    result[p] += 1 if area > 0 else -1
    return result != 0

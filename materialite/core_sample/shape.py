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
The shape of a part as the field "solid" of a Material.

``read_shape`` builds on ``Part`` by George Weber's lab (``materialite/part.py`` on the
branch ``feature/coupon``): how it takes a surface or a file, the check that the surface
is closed, the limit on the number of points and the use of ``voxelize_binary_mask`` come
from there.
"""

import numpy as np
import pyvista as pv

from materialite.material import Material


def read_shape(shape, spacing, scale=1.0):
    """
    A Material with the field "solid": 1 inside of a closed surface, 0 outside.

    It builds on ``Part`` by George Weber's lab, see the top of this file.

    Each point stands for the box of metal around it. The Material is as large as the
    surface, whose lowest corner moves to the corner of the first box: layer k along z
    lies between k and k + 1 times the spacing. For a block, ball or cylinder no file
    is needed: use ``Material.insert_feature`` with {"solid": 1}.

    A file can hold several bodies. Where they overlap there is metal. A body whose
    triangles face inward, as those of a cavity do, takes metal away.

    Parameters
    ----------
    shape : str or pyvista.PolyData
        A closed surface, or a file with one, such as an STL. z is the direction in
        which the part is built.
    spacing : float or sequence of float
        Distance between points along x, y and z in m. Along z it is the height of a
        layer.
    scale : float, default 1.0
        Length in m of one unit of the surface: 1e-3 for a file in mm.

    Returns
    -------
    Material
    """
    if not isinstance(shape, pv.PolyData):
        shape = pv.read(shape)
    if not isinstance(shape, pv.PolyData):
        shape = shape.extract_surface(algorithm=None)
    # Where two bodies touch, more than two faces can share an edge
    ends = shape.extract_feature_edges(
        feature_edges=False, manifold_edges=False, non_manifold_edges=False
    )
    if ends.n_cells:
        raise ValueError("The surface of the shape must be closed.")
    shape = shape.triangulate().scale(scale, inplace=False)
    spacing = np.broadcast_to(np.asarray(spacing, dtype=float), 3)
    low, high = np.reshape(shape.bounds, (3, 2)).T
    dimensions = np.maximum(np.ceil((high - low) / spacing - 1e-3), 1).astype(int)
    if np.prod(dimensions, dtype=float) > 1e9:
        raise ValueError(
            f"The shape would have {dimensions} points. Check the spacing and the scale."
        )
    # Moved to the origin, and in units of the spacing, so that no length is tiny
    shape = shape.translate(-low, inplace=False).scale(1 / spacing, inplace=False)
    grid = pv.ImageData(dimensions=dimensions, origin=(0.5, 0.5, 0.5))
    count = np.zeros(dimensions, dtype=np.int64)
    volumes = []
    for body in shape.split_bodies():
        body = body.extract_surface(algorithm=None)
        corners = body.points[body.regular_faces]
        volume = np.sum(np.linalg.det(corners - corners[0, 0])) / 6
        inside = body.voxelize_binary_mask(reference_volume=grid)["mask"]
        inside = inside.reshape(dimensions, order="F") > 0
        count += inside if volume > 0 else -inside.astype(np.int64)
        volumes.append(volume)
    # In a file that is inside out as a whole, metal takes away and cavities add
    solid = (count if sum(volumes) > 0 else -count) > 0
    if not solid.any():
        raise ValueError("No point lies inside of the shape. Use a smaller spacing.")
    material = Material(
        dimensions=dimensions, origin=spacing / 2, spacing=spacing.tolist()
    )
    return material.create_fields({"solid": solid.astype(np.int64).ravel()})

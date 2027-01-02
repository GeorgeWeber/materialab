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
How much the crystal lattice bends where plastic deformation varies in space.

A loop in the lattice that does not close, once the plastic distortion H is taken
into account, has dislocations through it. Their Burgers vector per unit area is
Nye's tensor, curl H. Its norm, divided by the length of one Burgers vector, is the
density of dislocations that the bending requires.

The grid differences are upwind: each component of H is compared with the neighbour
that it exceeds most, in size with its own sign, and with none if it exceeds neither
(Godunov's rule for fronts). A point is hardened for having slipped more than its
neighbours, never for having slipped less, which keeps the fields smooth and lets the
answer settle as the points get finer. Metal that never slipped holds no dislocations.

A density of dislocations has no meaning over less than the distance between them.
Where the points are closer than that, the differences are taken over that distance.
The value at exactly that distance is interpolated between the two points around it,
so that a jump keeps its Burgers vector however many points lie across the distance.
"""

import numpy as np


def lattice_bending(distortion, dimensions, spacing, shortest=0.0, empty=None):
    """
    Norm of Nye's tensor at each point of a periodic grid.

    Parameters
    ----------
    distortion : Order2Tensor
        Plastic distortion of each point, in the sample frame.
    dimensions, spacing : array-like
        Points, and distance between them, along x, y and z.
    shortest : float or numpy.ndarray, optional
        The shortest distance over which to take a difference, for all points or for
        each: the distance between dislocations.
    empty : numpy.ndarray of bool, optional
        Points without solid metal: pores and liquid. Nothing is bent against them,
        so no difference is taken into or across one.

    Returns
    -------
    numpy.ndarray
        One number per point, in units of 1 / length.
    """
    field = distortion.components.reshape(*dimensions, 3, 3)
    way = np.sign(field)
    num_points = int(np.prod(dimensions))
    shortest = np.broadcast_to(shortest, (num_points,)).reshape(*dimensions, 1, 1)
    metal = np.ones((*dimensions, 1, 1), dtype=bool)
    if empty is not None:
        metal = ~empty.reshape(*dimensions, 1, 1)

    derivatives = [np.zeros_like(field)] * 3
    for i in range(3):
        if dimensions[i] == 1:
            continue
        # The distance differenced over: the shortest, and at least one point
        distance = np.maximum(shortest, spacing[i])
        # The same in points, no further than where the directions meet round the grid
        span = np.minimum(distance / spacing[i], max((dimensions[i] - 1) // 2, 1))
        whole = np.floor(span)
        part = span - whole
        # How far each component exceeds the values behind it and before it
        excess = []
        for side in (1, -1):
            largest, is_open, last = 0.0, metal, field
            for k in range(1, int(np.ceil(span.max())) + 1):
                is_open = is_open & np.roll(metal, side * k, i)
                here = np.roll(field, side * k, i)
                # The points within the distance, and the value at exactly that distance
                end = (k == whole + 1) & (part > 0)
                value = np.where(end, last + part * (here - last), here)
                compared = is_open & ((k <= whole) | end)
                largest = np.maximum(largest, (field - value) * way * compared)
                last = here
            excess.append(largest / distance)
        back, fore = excess
        derivatives[i] = np.where(back >= fore, back, -fore) * way

    x, y, z = derivatives
    nye = np.stack(
        [
            y[..., :, 2] - z[..., :, 1],
            z[..., :, 0] - x[..., :, 2],
            x[..., :, 1] - y[..., :, 0],
        ],
        axis=-1,
    )
    return np.sqrt(np.einsum("...ij,...ij", nye, nye)).ravel()

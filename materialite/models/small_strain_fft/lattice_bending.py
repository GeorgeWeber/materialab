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

The grid differences are upwind (Godunov's rule for fronts). Between a point and a
neighbour, H is taken to run in a straight line, and the difference is divided where
that line comes closest to zero: each of the two takes the part on its own side. Where H
only grows from the neighbour to the point, the point takes all of it and the neighbour
none. Along each direction a point keeps the larger of its two parts. So a point is
hardened for holding more plastic distortion than its neighbours, which keeps the
fields smooth and lets the answer settle as the points get finer, and metal that never
slipped holds no dislocations. All nine components are divided at the same place, so a
jump is counted once, also where a component changes sign, and a compatible jump
across a plane that the grid holds without jags has no dislocations. A jagged
interface shows some that are not there, as it does with central differences.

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
    shortest = np.broadcast_to(shortest, (int(np.prod(dimensions)),)).reshape(
        *dimensions
    )
    metal = np.ones(dimensions, dtype=bool)
    if empty is not None:
        metal = ~empty.reshape(*dimensions)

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
        # The largest part of a difference on this point's side, and its size
        derivative = np.zeros_like(field)
        most = np.zeros(dimensions)
        for side in (1, -1):  # behind, then ahead
            is_open, last = metal, np.zeros_like(field)
            for k in range(1, int(np.ceil(span.max())) + 1):
                is_open = is_open & np.roll(metal, side * k, i)
                jump = field - np.roll(field, side * k, i)
                squared = np.einsum("...ij,...ij", jump, jump)
                share = np.einsum("...ij,...ij", field, jump)
                share = np.clip(share / np.where(squared > 0, squared, 1.0), 0.0, 1.0)
                here = share[..., None, None] * jump
                # The points within the distance, and the value at exactly that distance
                end = (k == whole + 1) & (part > 0)
                value = np.where(
                    end[..., None, None],
                    last + part[..., None, None] * (here - last),
                    here,
                )
                size = np.linalg.norm(value, axis=(-2, -1))
                take = is_open & ((k <= whole) | end) & (size > most)
                most = np.where(take, size, most)
                derivative = np.where(take[..., None, None], side * value, derivative)
                last = here
        derivatives[i] = derivative / distance[..., None, None]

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

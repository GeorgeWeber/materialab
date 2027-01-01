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
that it is furthest ahead of, in the direction it is going, and with none if it is
ahead of neither (Godunov's rule for fronts). A point is hardened for running ahead,
never for lagging, which keeps the fields smooth and lets the answer settle as the
points get finer.

A density of dislocations has no meaning over less than the distance between them.
Where the points are closer than that, the differences are taken over that distance.
"""

import numpy as np


def unwrapped(model):
    """The constitutive model inside wrappers such as Damageable and Meltable."""
    while hasattr(model, "wrapped"):
        model = model.wrapped
    return model


def lattice_bending(distortion, going, dimensions, spacing, shortest=0.0, empty=None):
    """
    Norm of Nye's tensor at each point of a periodic grid.

    Parameters
    ----------
    distortion : Order2Tensor
        Plastic distortion of each point, in the sample frame.
    going : Order2Tensor
        Its latest change, which says which way each component is going. Where it is
        at rest, the way it has come says it.
    dimensions, spacing : array-like
        Points, and distance between them, along x, y and z.
    shortest : float or numpy.ndarray, optional
        The shortest distance over which to take a difference, for all points or for
        each: the distance between dislocations.
    empty : numpy.ndarray of bool, optional
        Points without metal, such as pores. Nothing is bent against a free surface,
        so no difference is taken into or across one.

    Returns
    -------
    numpy.ndarray
        One number per point, in units of 1 / length.
    """
    field = distortion.components.reshape(*dimensions, 3, 3)
    going = going.components.reshape(field.shape)
    way = np.where(np.where(going != 0.0, going, field) < 0.0, -1.0, 1.0)
    num_points = int(np.prod(dimensions))
    shortest = np.broadcast_to(shortest, (num_points,)).reshape(*dimensions, 1, 1)
    metal = np.ones((*dimensions, 1, 1), dtype=bool)
    if empty is not None:
        metal = ~empty.reshape(*dimensions, 1, 1)

    derivatives = [np.zeros_like(field)] * 3
    for i in range(3):
        if dimensions[i] == 1:
            continue
        reach = int(np.ceil(shortest.max() / spacing[i]))
        reach = min(max(reach, 1), dimensions[i] // 2)
        # How far ahead of the points behind it and before it each component is
        back, fore = 0.0, 0.0
        open_back, open_fore = metal, metal
        for k in range(1, reach + 1):
            distance = np.maximum(k * spacing[i], shortest)
            # The neighbour, and any further point that is within the shortest distance
            near = (k == 1) | ((k - 1) * spacing[i] < shortest)
            open_back = open_back & np.roll(metal, k, i)
            open_fore = open_fore & np.roll(metal, -k, i)
            lead = (field - np.roll(field, k, i)) * way / distance
            back = np.maximum(back, lead * (open_back & near))
            lead = (field - np.roll(field, -k, i)) * way / distance
            fore = np.maximum(fore, lead * (open_fore & near))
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

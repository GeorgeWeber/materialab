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

The grid differences are one-sided, averaged over every choice of side. A point that
both of its neighbours along an axis are ahead of, in the direction it is going, takes
no difference along that axis. Without this exception a point that lags is hardened
for lagging, falls further behind, and the fields blow up.
"""

import itertools

import numpy as np


def unwrapped(model):
    """The constitutive model inside wrappers such as Damageable and Meltable."""
    while hasattr(model, "wrapped"):
        model = model.wrapped
    return model


def lattice_bending(distortion, going, dimensions, spacing, empty=None):
    """
    Norm of Nye's tensor at each point of a periodic grid.

    Parameters
    ----------
    distortion : Order2Tensor
        Plastic distortion of each point, in the sample frame.
    going : Order2Tensor
        Its latest change, which says which way each point is going.
    dimensions, spacing : array-like
        Points, and distance between them, along x, y and z.
    empty : numpy.ndarray of bool, optional
        Points without metal, such as pores. Nothing is bent against a free surface,
        so no difference is taken into one.

    Returns
    -------
    numpy.ndarray
        One number per point, in units of 1 / length.
    """
    field = distortion.components.reshape(*dimensions, 3, 3)
    going = going.components.reshape(field.shape)
    axes = [i for i in range(3) if dimensions[i] > 1]
    sides = dict()
    for i in axes:
        ahead = (np.roll(field, -1, i) - field) / spacing[i]
        if empty is not None:
            hole = empty.reshape(dimensions)
            ahead = ahead * ~(hole | np.roll(hole, -1, i))[..., None, None]
        behind = np.roll(ahead, 1, i)
        lagging = (np.einsum("...ij,...ij", ahead, going) > 0) & (
            np.einsum("...ij,...ij", behind, going) < 0
        )
        keep = ~lagging[..., None, None]
        sides[i] = (ahead * keep, behind * keep)

    norms = 0.0
    flat = np.zeros_like(field)
    for choice in itertools.product((0, 1), repeat=len(axes)):
        derivatives = [flat, flat, flat]
        for i, side in zip(axes, choice):
            derivatives[i] = sides[i][side]
        x, y, z = derivatives
        nye = np.stack(
            [
                y[..., :, 2] - z[..., :, 1],
                z[..., :, 0] - x[..., :, 2],
                x[..., :, 1] - y[..., :, 0],
            ],
            axis=-1,
        )
        norms = norms + np.sqrt(np.einsum("...ij,...ij", nye, nye))
    return (norms / 2 ** len(axes)).ravel()

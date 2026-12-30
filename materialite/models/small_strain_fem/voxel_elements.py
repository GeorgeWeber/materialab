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
#
# The elements are trilinear bricks with one constitutive point each. The other
# parts of the strain have the stiffness of assumed-strain ("physical") hourglass
# stabilization, following
# [1]: D.P. Flanagan, T. Belytschko. A uniform strain hexahedron and quadrilateral with orthogonal hourglass control. International Journal for Numerical Methods in Engineering, 1981, 17:679-706. doi: 10.1002/nme.1620170504
# [2]: T. Belytschko, L.P. Bindeman. Assumed strain stabilization of the eight node hexahedral element. Computer Methods in Applied Mechanics and Engineering, 1993, 105:225-260. doi: 10.1016/0045-7825(93)90124-G
# [3]: M.A. Puso. A highly efficient enhanced assumed strain physically stabilized hexahedral element. International Journal for Numerical Methods in Engineering, 2000, 49:1029-1064
# [4]: M. Schneider. Voxel-based finite elements with hourglass control in fast Fourier transform-based computational homogenization. International Journal for Numerical Methods in Engineering, 2022. doi: 10.1002/nme.7114

import numpy as np

from materialite.tensor import (
    Order2SymmetricTensor,
    Order2Tensor,
    Scalar,
    Vector,
)

# Unit vectors along the three directions of the grid
BASIS = {"x": Vector.X, "y": Vector.Y, "z": Vector.Z}


def _slice_along(tensor, dim, start, stop):
    index = [slice(None)] * len(tensor.dims_str)
    index[tensor.dims_str.index(dim)] = slice(start, stop)
    return tensor[tuple(index)]


def _split(field, dim):
    """The mean and half the difference of each pair of neighbors along dim."""
    low = _slice_along(field, dim, None, -1)
    high = _slice_along(field, dim, 1, None)
    return (low + high) * 0.5, (high - low) * 0.5


class VoxelElements:
    """
    One brick element centered on each point of a grid, with nodes at its corners.

    Inside an element the displacement is a mean plus parts linear in x, y and z,
    in xy, xz and yz, and in xyz. ``parts`` finds them from the nodes, and
    ``assemble`` is its transpose: it takes forces on the parts to the nodes.
    Node fields have the dimensions "xyz", and so do element fields.
    """

    def __init__(self, dimensions, spacing, periodic=""):
        self.dimensions = tuple(int(n) for n in dimensions)
        self.spacing = dict(zip("xyz", [float(h) for h in spacing]))
        self.periodic = {d: d in periodic for d in "xyz"}
        self.nodes = tuple(
            n if self.periodic[d] else n + 1 for d, n in zip("xyz", self.dimensions)
        )
        self.volume = float(np.prod(list(self.spacing.values())))

    def parts(self, displacement):
        parts = {"": displacement}
        for dim in "xyz":
            new_parts = dict()
            for key, field in parts.items():
                if self.periodic[dim]:
                    field = field.pad(dim, after=1, mode="wrap")
                new_parts[key], new_parts[key + dim] = _split(field, dim)
            parts = new_parts
        return parts

    def _transpose_split(self, field, dim, which):
        # The transpose of the mean (which=0) or half difference (which=1) of
        # neighbors is the same operation on the field with one more value at
        # each end, up to a sign for the difference
        if self.periodic[dim]:
            field = field.pad(dim, before=1, mode="wrap")
        else:
            field = field.pad(dim, before=1, after=1)
        result = _split(field, dim)[which]
        return result if which == 0 else -result

    def assemble(self, forces):
        parts = dict(forces)
        for dim in "zyx":
            merged = dict()
            for key, field in parts.items():
                which = int(key.endswith(dim))
                rest = key[:-1] if which else key
                term = self._transpose_split(field, dim, which)
                merged[rest] = merged[rest] + term if rest in merged else term
            parts = merged
        return parts[""]

    def gradient(self, parts):
        """Gradient of the displacement at the element centers."""
        gradient = Order2Tensor.zero()
        for d in "xyz":
            gradient = gradient + (parts[d] * (2.0 / self.spacing[d])).outer(BASIS[d])
        return gradient

    def stress_forces(self, stress):
        """Forces of a stress that is uniform in each element."""
        return {
            d: (stress @ BASIS[d]) * (self.volume * 2.0 / self.spacing[d])
            for d in "xyz"
        }

    def stabilization_forces(self, parts, young_modulus, shear_modulus, lame):
        """
        Forces of the parts of the strain that vary across an element.

        The strain that varies linearly along a direction sees plane stress in
        the two directions across it, with no shear into its own direction
        (which would stiffen bending). The strain that varies bilinearly has one
        component, in uniaxial stress. Neither resists a change of volume more
        than a change of shape, so nearly incompressible materials don't lock.
        The moduli are Scalars with one value per element.
        """
        forces = dict()

        def add(columns, stress, weight):
            for d, key in columns:
                force = (stress @ BASIS[d]) * (
                    weight * self.volume * 2.0 / self.spacing[d]
                )
                forces[key] = forces[key] + force if key in forces else force

        def strain_of(columns):
            gradient = Order2Tensor.zero()
            for d, key in columns:
                gradient = gradient + (parts[key] * (2.0 / self.spacing[d])).outer(
                    BASIS[d]
                )
            return gradient.sym

        for direction in "xyz":
            columns = [
                (d, "".join(sorted(direction + d))) for d in "xyz" if d != direction
            ]
            across = Order2Tensor.identity() - BASIS[direction].outer(BASIS[direction])
            strain = (across @ strain_of(columns) @ across).sym
            stress = (
                2.0 * shear_modulus * strain + (lame * strain.trace) * across.sym
            )
            add(columns, stress, 1.0 / 3.0)
        for direction in "xyz":
            columns = [(direction, "xyz")]
            axis = BASIS[direction].outer(BASIS[direction]).sym
            stress = (young_modulus * (strain_of(columns) * axis)) * axis
            add(columns, stress, 1.0 / 9.0)
        return forces


def isotropic_moduli(tangent):
    """Bulk and shear modulus of the isotropic average of each point's tangent."""
    identity = Order2SymmetricTensor.identity()
    bulk = identity * (tangent @ identity) * (1.0 / 9.0)
    trace = Scalar(0.0)
    for component in np.eye(6):
        basis = Order2SymmetricTensor(component)
        trace = trace + basis * (tangent @ basis)
    shear = ((trace - bulk * 3.0) * 0.1).apply(lambda m: np.maximum(m, 0.0))
    return bulk, shear


def plane_stress_moduli(bulk, shear):
    """Young's modulus and the plane stress Lame modulus."""

    def divide(numerator, denominator):
        positive = denominator.apply(lambda d: np.where(d > 0, d, 1.0))
        return numerator / positive

    young = divide(9.0 * bulk * shear, 3.0 * bulk + shear)
    lame = divide(
        2.0 * shear * (3.0 * bulk - 2.0 * shear), 3.0 * bulk + 4.0 * shear
    )
    return young, lame

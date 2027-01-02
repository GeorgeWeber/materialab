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

from materialite.get_ipf_colors import get_symmetry_operators
from materialite.slip_system import (
    convert_hexagonal_directions_to_cartesian,
    convert_hexagonal_planes_to_cartesian,
)
from materialite.tensor import Order2SymmetricTensor, Orientation, Vector


class Variants:
    """
    The variants of a lattice that a crystal can turn into under stress, such as its
    twins or the variants of martensite, in the crystal's axes. Used by
    ``materialite.models.small_strain_fft.Transformable``.

    Parameters
    ----------
    shape_strains : Order2SymmetricTensor
        For each variant (dimension "v"), the strain that the crystal takes on, free of
        stress, when it turns into that variant.
    rotations : Orientation, optional
        For each variant, how its lattice is turned from the crystal's axes, such as
        half a turn about the normal of a twin plane. By default not at all, as for a
        new phase whose axes don't matter.

    Examples
    --------
    The six extension twins of magnesium::

        twins = Variants.twin(
            plane=[1, 0, -1, 2],
            direction=[-1, 0, 1, 1],
            shear=0.129,
            symmetry="hexagonal",
            c_over_a=1.624,
        )

    The twelve twins of an fcc metal::

        twins = Variants.twin(plane=[1, 1, 1], direction=[1, 1, -2], shear=0.707)

    Martensite from the strain of one of its variants::

        martensite = Variants.from_symmetry(shape_strain, symmetry="cubic")
    """

    def __init__(self, shape_strains, rotations=None):
        if "v" not in shape_strains.dims_str:
            shape_strains = shape_strains.repeat(1, dims="v")
        if rotations is None:
            rotations = Orientation.identity()
        if not rotations.dims_str:
            rotations = rotations.repeat(len(shape_strains), dims="v")
        if shape_strains.dims_str != "v" or rotations.dims_str != "v":
            raise ValueError('shape_strains and rotations need the dimension "v" alone')
        if len(rotations) != len(shape_strains):
            raise ValueError("give one rotation for each shape strain")
        self.shape_strains = shape_strains
        self.rotations = rotations

    def __len__(self):
        return len(self.shape_strains)

    def __repr__(self):
        return (
            f"Variants({len(self)} of them, shape strains (Mandel): "
            f"{np.round(self.shape_strains.components, 4).tolist()})"
        )

    @classmethod
    def from_symmetry(cls, shape_strain, rotation=None, symmetry="cubic"):
        """
        All the variants that the symmetry of the crystal makes of one.

        Parameters
        ----------
        shape_strain : Order2SymmetricTensor
            The shape strain of one variant, in the crystal's axes.
        rotation : Orientation, optional
            How the lattice of that variant is turned.
        symmetry : str, default "cubic"
            "cubic" or "hexagonal", the symmetry of the crystal before it turns.
        """
        matrices = get_symmetry_operators(symmetry)
        operators = Orientation(matrices, "v")
        strains = shape_strain.rotate(operators).components
        turned = np.tile(np.eye(3), (len(matrices), 1, 1))
        if rotation is not None:
            turned = (operators @ rotation @ operators.inv).rotation_matrix
        distinct = [0]
        for i in range(1, len(strains)):
            strain_as = np.isclose(strains[distinct], strains[i], atol=1.0e-8).all(1)
            # two lattices are one if a symmetry of the crystal takes one to the other
            between = turned[distinct].transpose(0, 2, 1) @ turned[i]
            difference = np.abs(between[:, np.newaxis] - matrices).max(axis=(2, 3))
            lattice_as = (difference < 1.0e-6).any(axis=1)
            if not np.any(strain_as & lattice_as):
                distinct.append(i)
        rotations = None
        if rotation is not None:
            rotations = Orientation(turned[distinct], "v")
        return cls(Order2SymmetricTensor(strains[distinct], "v"), rotations)

    @classmethod
    def twin(cls, plane, direction, shear, symmetry="cubic", c_over_a=1.633):
        """
        All twins of one twinning system: the lattice is sheared along direction on
        plane, and stands as if turned half a circle about the normal of the plane. A
        twin forms under shear stress in the direction given, not against it.

        Parameters
        ----------
        plane, direction : array-like
            Miller indices, or Miller-Bravais indices (four) with hexagonal symmetry.
            The direction has to lie in the plane.
        shear : float
            The twinning shear, such as 0.129 for the extension twin of magnesium.
        symmetry : str, default "cubic"
            "cubic" or "hexagonal".
        c_over_a : float, default 1.633
            Of a hexagonal crystal.
        """
        hexagonal = symmetry.lower() in ["hexagonal", "hcp"]
        number = 4 if hexagonal else 3
        if len(plane) != number or len(direction) != number:
            raise ValueError(f"{symmetry} symmetry takes {number} indices")
        if hexagonal:
            plane = convert_hexagonal_planes_to_cartesian(plane, c_over_a)[0]
            direction = convert_hexagonal_directions_to_cartesian(direction, c_over_a)[
                0
            ]
        normal, direction = Vector(plane).unit, Vector(direction).unit
        if abs((normal * direction).components) > 1.0e-6:
            raise ValueError("the direction of a twin has to lie in its plane")
        shape_strain = shear * direction.outer(normal).sym
        rotation = Orientation.from_axis_angle(normal.components, np.pi)
        return cls.from_symmetry(shape_strain, rotation, symmetry)

    def concatenate(self, other):
        """These variants followed by those of other, such as twins and martensite."""
        return Variants(
            Order2SymmetricTensor(
                np.concatenate(
                    [self.shape_strains.components, other.shape_strains.components]
                ),
                "v",
            ),
            Orientation(
                np.concatenate(
                    [self.rotations.rotation_matrix, other.rotations.rotation_matrix]
                ),
                "v",
            ),
        )

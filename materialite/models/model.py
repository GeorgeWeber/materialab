# Copyright 2025 United States Government as represented by the Administrator of the
# National Aeronautics and Space Administration.  All Rights Reserved.
#
# The Materialite platform is licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

from abc import ABC, abstractmethod

import numpy as np


class Model(ABC):
    def __call__(self, material, **kwargs):
        return self.run(material, **kwargs)

    @abstractmethod
    def run(self, *args, **kwargs):
        raise NotImplementedError

    def verify_material(self, material, required_field_labels):
        field_labels = list(material.get_fields())
        if not all([l in field_labels for l in required_field_labels]):
            raise AttributeError(
                f"{type(self)} requires the Material to have fields with labels {required_field_labels}. The actual field labels are {field_labels}."
            )
        return material

    def get_solid(self, material):
        """
        Share of each point that is solid, from the field "solid".

        1 is solid, 0 is anything without strength (liquid, powder, a pore, or the
        space beyond a surface), and values in between are for points that a surface
        cuts through. Without the field, every point is solid.

        SmallStrainFFT returns the average stress over each point, so divide it by the
        share to get the stress in the metal. The strain of an empty point only fills
        the gap between its neighbors.
        """
        if "solid" not in material.get_fields():
            return np.ones(material.num_points)
        solid = material.extract("solid").astype(float)
        if not np.all((solid >= 0) & (solid <= 1)):
            raise ValueError('The field "solid" must have values from 0 to 1.')
        if not np.any(solid):
            raise ValueError(
                'The field "solid" is zero everywhere. Set it to 1 in the solid, such as with material.create_uniform_field("solid", 1), before adding pores.'
            )
        return solid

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
Heat conduction on the periodic grid of a Material: the FieldModel of temperature,

    c dT/dt = div(k grad T) + q

with the heat capacity per volume c, the conductivity k and the heat source q.
"""

import numpy as np
from materialite.models.field import FieldModel, field_values


class HeatConduction(FieldModel):
    """
    The temperature field, conducted and heated. A stress solver in the same Coupled
    strains with the change of the temperature from where it started, using the thermal
    expansion of its constitutive model.

    Each parameter can be what it can be in FieldModel: a number, the label of a field of
    the Material or a function of the fields. The conductivity can also be a tensor.

    Parameters
    ----------
    conductivity : float, Order2SymmetricTensor, str or function
        Heat flow per temperature gradient.
    capacity : float, str or function, default 1.0
        Heat to warm a unit volume by one degree.
    initial_temperature : float or str, optional
        Temperature at the start. By default the field "temperature" of the Material, as
        an earlier run leaves it, or 0.
    source : float, str or function, default 0.0
        Heat added per volume and time.
    tolerance : float, default 1.0e-3
        The temperature is settled when it changes by less than this from turn to turn.
    end_time, initial_time_increment : float
        Used when the model runs alone, as in FieldModel.

    Examples
    --------
    Let a hot spot spread, without stresses::

        material = material.run(
            HeatConduction(1.0, end_time=0.1, initial_time_increment=0.005)
        )
    """

    solver_tolerance = 1.0e-10

    def __init__(
        self,
        conductivity,
        capacity=1.0,
        initial_temperature=None,
        source=0.0,
        tolerance=1.0e-3,
        end_time=1.0,
        initial_time_increment=None,
    ):
        super().__init__(
            "temperature",
            conductivity,
            capacity=capacity,
            source=source,
            initial=initial_temperature,
            tolerance=tolerance,
            end_time=end_time,
            initial_time_increment=initial_time_increment,
        )

    def start(self, material):
        if not callable(self.capacity):
            if not np.all(field_values(material, self.capacity) > 0):
                raise ValueError("capacity must be positive")
        return super().start(material)

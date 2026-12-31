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
Heat conduction on the periodic grid of a Material, for Coupled.

Each load step is solved implicitly (backward Euler):

    c (T - T_before) / dt = div(k grad T) + q

with the heat capacity per volume c, the conductivity k and the heat source q.
"""

import numpy as np
from materialite.models.field import field_values, solve_field
from materialite.tensor import Scalar


class HeatConduction:
    """
    The temperature field, conducted and heated. Use it in Coupled. A stress solver
    in the same Coupled strains with the change of the temperature from where it
    started, using the thermal expansion of its constitutive model.

    Each parameter is a number or the label of a field of the Material.

    Parameters
    ----------
    conductivity : float or str
        Heat flow per temperature gradient.
    capacity : float or str, default 1.0
        Heat to warm a unit volume by one degree.
    initial_temperature : float or str, default 0.0
        Temperature at the start.
    source : float or str, default 0.0
        Heat added per volume and time.
    tolerance : float, default 1.0e-3
        The temperature is settled when it changes by less than this from turn to turn.
    """

    def __init__(
        self,
        conductivity,
        capacity=1.0,
        initial_temperature=0.0,
        source=0.0,
        tolerance=1.0e-3,
    ):
        self.conductivity = conductivity
        self.capacity = capacity
        self.initial_temperature = initial_temperature
        self.source = source
        self.tolerances = {"temperature": tolerance}

    def start(self, material):
        self._dimensions = material.dimensions
        self._spacing = material.spacing
        self._conductivity = field_values(material, self.conductivity)
        self._capacity = field_values(material, self.capacity)
        self._source = field_values(material, self.source)
        if not np.all(self._capacity > 0):
            raise ValueError("capacity must be positive")
        self._temperature = Scalar(
            field_values(material, self.initial_temperature).copy(), "p"
        )
        return {"temperature": self._temperature}

    def begin_step(self, time, time_increment, fields):
        self._kept = fields["temperature"]
        self._time_increment = time_increment

    def iterate(self, fields, settled):
        stored = self._capacity / self._time_increment
        temperature = solve_field(
            stored,
            self._conductivity,
            stored * self._kept.components + self._source,
            self._dimensions,
            self._spacing,
            guess=fields["temperature"].components,
            tolerance=1.0e-10,
        )
        self._temperature = Scalar(temperature, "p")
        return {"temperature": self._temperature}, True

    def accept(self):
        return np.inf

    def outputs(self, output_variables, final):
        return {"temperature": self._temperature}

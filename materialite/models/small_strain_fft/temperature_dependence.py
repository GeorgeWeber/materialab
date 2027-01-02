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
Properties of constitutive models that depend on temperature.

Wherever a constitutive model takes a number or a tensor as a property, it also takes
a function of the temperature. The function is called with one temperature, a float,
and returns what would be given otherwise. The solver tells the model the temperature
of every point, from its temperature_history or from the field "temperature", and the
model uses the value of the property at each point. This holds for the hardening
properties too: a function among them is taken to be a function of temperature.

The functions are asked at multiples of SPACING and interpolated linearly in between,
so they need no code for arrays. They are only asked about temperatures between the
lowest and the highest of the points, so a law need not hold elsewhere. Two things are also
asked at ROOM_TEMPERATURE: the stiffness, to scale the solver, and the hardening
properties, when a model recovers (see RecoveryModel).
"""

import numpy as np

from materialite.tensor import Scalar

SPACING = 5.0
# The temperature of the properties that are needed before the temperature is known,
# such as the stiffness that scales the first guess
ROOM_TEMPERATURE = 293.15


class PropertyTable:
    """A property given as a function of temperature, for many temperatures at once."""

    def __init__(self, function, name):
        self.function = function
        self.name = name
        self._values = dict()

    def __call__(self, temperatures):
        """The property at each temperature of a 1D array, with the dimension "p"."""
        if not np.all(np.isfinite(temperatures)):
            raise ValueError("the temperature is not finite at some points")
        below = np.floor(temperatures / SPACING)
        grid = np.concatenate([below, below + 1]) * SPACING
        nodes = np.unique(np.clip(grid, temperatures.min(), temperatures.max()))
        values = [self.at(node) for node in nodes.tolist()]
        tensor_type = type(values[0]) if hasattr(values[0], "dims_str") else Scalar
        dims = "p" + getattr(values[0], "dims_str", "")
        values = np.array([getattr(v, "components", v) for v in values], dtype=float)

        lower = np.searchsorted(nodes, temperatures, side="right") - 1
        lower = np.clip(lower, 0, max(len(nodes) - 2, 0))
        upper = np.minimum(lower + 1, len(nodes) - 1)
        width = nodes[upper] - nodes[lower]
        weight = (temperatures - nodes[lower]) / np.where(width > 0, width, 1.0)
        weight = weight.reshape(-1, *[1] * (values.ndim - 1))
        return tensor_type(
            (1.0 - weight) * values[lower] + weight * values[upper], dims
        )

    def at(self, temperature):
        """The property at one temperature, as the function gives it."""
        if temperature not in self._values:
            value = self.function(temperature)
            array = np.asarray(getattr(value, "components", value))
            if np.iscomplexobj(array) or not np.all(np.isfinite(array.astype(float))):
                raise ValueError(
                    f"{self.name} is not a finite real number at {temperature:.6g} K"
                )
            if array.ndim and not hasattr(value, "dims_str"):
                raise ValueError(
                    f"{self.name} must return a number or a tensor, such as "
                    'Scalar(values, "s") for one value for each slip system'
                )
            self._values[temperature] = value
        return self._values[temperature]


class TemperatureDependentModel:
    """
    What constitutive models share for properties given as functions of temperature.

    A model calls _find_functions in __init__ with the properties that may be
    functions, sets _orientations and calls _forget_temperature in initialize, and
    reads values with _property. _apply_temperature does what the model must do when
    the temperature changes.
    """

    def _find_functions(self, hardening_properties=None, **properties):
        if isinstance(hardening_properties, dict):
            for name, value in hardening_properties.items():
                properties[f"hardening_properties.{name}"] = value
        self._tables = {
            name: PropertyTable(value, name)
            for name, value in properties.items()
            if callable(value)
        }
        self._temperature = None

    @property
    def depends_on_temperature(self):
        return bool(self._tables)

    @property
    def has_thermal_expansion(self):
        return getattr(self, "thermal_expansion_coefficients", None) is not None

    def _forget_temperature(self):
        self._temperature = None

    def set_temperature(self, temperature):
        """
        Use the properties at these temperatures, a Scalar with one for each point or
        one for all. Returns whether any property of the model depends on temperature.
        """
        if not self._tables:
            return False
        self._keep_temperature(temperature)
        self._apply_temperature()
        return True

    def _keep_temperature(self, temperature):
        num_points = len(self._orientations)
        self._temperature = np.array(
            np.broadcast_to(temperature.components, num_points), dtype=float
        )

    def _apply_temperature(self):
        pass

    def _property(self, name):
        """A property at the temperature of each point, or as given if it is constant."""
        if name in self._tables:
            return self._tables[name](self._temperature)
        return getattr(self, name)

    def _at_start(self, name):
        """A property before the temperature is known."""
        if name in self._tables:
            return self._tables[name].at(ROOM_TEMPERATURE)
        return getattr(self, name)

    def _get_hardening_properties(self):
        """The hardening properties, with those that are functions at each point."""
        properties = self.hardening_properties
        if isinstance(properties, dict):
            properties = dict(properties)
        for name, table in self._tables.items():
            if name.startswith("hardening_properties."):
                properties[name.split(".", 1)[1]] = table(self._temperature)
        return properties

    def _get_hardening_at_room_temperature(self):
        """The hardening properties, with those that are functions at room temperature."""
        properties = self.hardening_properties
        if isinstance(properties, dict):
            properties = dict(properties)
        for name, table in self._tables.items():
            if name.startswith("hardening_properties."):
                properties[name.split(".", 1)[1]] = table.at(ROOM_TEMPERATURE)
        return properties

    def _require_temperature(self):
        if self._tables and self._temperature is None:
            names = ", ".join(self._tables)
            raise ValueError(
                f"{type(self).__name__} has properties that depend on temperature "
                f"({names}), but no temperature. Give the solver a temperature_history, "
                'or run it with a model that has a "temperature" field.'
            )

    def _integrate_thermal_expansion(self, temperature_increment):
        """
        Thermal strain over the last temperature_increment up to the present
        temperature: the integral of the instantaneous expansion coefficients, by
        Gauss's rule with two points.
        """
        self._require_temperature()
        increment = np.broadcast_to(
            temperature_increment.components, self._temperature.shape
        )
        coefficients = self._tables["thermal_expansion_coefficients"]
        middle = self._temperature - 0.5 * increment
        offset = 0.5 * increment / np.sqrt(3.0)
        return (coefficients(middle - offset) + coefficients(middle + offset)) * Scalar(
            0.5 * increment, "p"
        )

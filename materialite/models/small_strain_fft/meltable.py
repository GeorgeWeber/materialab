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
Metal that melts and freezes again, for any constitutive model.

Liquid has no shape of its own. A point at or above the melting temperature carries no
stress, and what freezes there is new metal: free of stress in the shape it then has, at
the melting temperature, and with the starting state of the model, such as its first
yield stress. This is the idea of the inactive and reactivated elements of welding and
additive manufacturing analysis, here for points of a grid.

The mechanics never sees a temperature above the melting temperature, so the metal
expands and shrinks only as a solid.
"""

from copy import deepcopy

import numpy as np
from materialite.models.memory import get_state, set_state
from materialite.tensor import Order2SymmetricTensor, Scalar


class Meltable:
    """
    A constitutive model that can melt: any other one, wrapped.

    Use it like any other constitutive model in SmallStrainFFT. The temperature comes
    from temperature_history, or in Coupled from the field "temperature", such as from
    RecordedTemperature. Residual stress comes from thermal expansion, so the wrapped
    model needs thermal_expansion_coefficients.

    The stress depends on when a point freezes, so the time steps have to be short
    enough to see it melt. They never pass over a time of temperature_history, or a
    sample of RecordedTemperature. Without the crystals of the metal before it melted,
    give the crystals that it ends up with, such as from SolidificationModel: what a
    point was before it melted leaves almost no trace.

    There is one melting temperature for all points. Wrap a Multiphase as a whole, not
    its phases. stress_error_tolerance doesn't work with Meltable yet. With
    remember=True, a later run must be Meltable too, and it counts temperatures from its
    own start, so begin it at the temperature where the last one ended.

    Parameters
    ----------
    model
        The constitutive model of the solid, such as Elastic, ElasticViscoplastic,
        IsotropicElasticPlastic, FlowModel or Multiphase. It must be one that can be
        remembered (see remember=True), because freezing gives a point the state that the
        model starts from.
    melting_temperature : float
        A point at or above this temperature is liquid. For an alloy, its solidus.

    Examples
    --------
    A bar between fixed ends that is melted and left to freeze::

        history = TemperatureHistory(
            Scalar(np.tile([300.0, 1800.0, 300.0], (material.num_points, 1)), "pt"),
            times=[0.0, 1.0, 2.0],
        )
        material = material.run(
            SmallStrainFFT(
                load_schedule,
                temperature_history=history,
                constitutive_model=Meltable(model, melting_temperature=1563.0),
                end_time=2.0,
                initial_time_increment=0.02,
            )
        )
    """

    # Hot soft metal beside liquid needs many local iterations however short the time
    # step is. Waiting for fewer would leave every step after a cut one short.
    easy_iterations = 40
    depends_on_temperature = True

    def __init__(self, model, melting_temperature):
        if hasattr(model, "receive"):
            raise NotImplementedError(
                f"Meltable doesn't work with {type(model).__name__} yet"
            )
        self.model = model
        self.melting_temperature = melting_temperature

    @property
    def wrapped(self):
        return self.model

    def set_material(self, material):
        if hasattr(self.model, "set_material"):
            self.model.set_material(material)

    def initialize(self, orientations):
        # A second model that is never strained holds the state that new metal starts from
        self._new = deepcopy(self.model)
        self._new.initialize(orientations)
        stiffness = self.model.initialize(orientations)
        self._num_points = len(orientations)
        self._temperature = None
        self._birth_strain = np.zeros((self._num_points, 6))
        return stiffness

    def set_temperature(self, temperature):
        self._temperature = np.array(
            np.broadcast_to(temperature.components, self._num_points), dtype=float
        )
        solid = Scalar(np.minimum(self._temperature, self.melting_temperature), "p")
        for model in (self.model, self._new):
            if hasattr(model, "set_temperature"):
                model.set_temperature(solid)
        return True

    def calculate_thermal_strain(self, temperature_increment):
        before = self._temperature - temperature_increment.components
        melting = self.melting_temperature
        return self.model.calculate_thermal_strain(
            Scalar(
                np.minimum(self._temperature, melting) - np.minimum(before, melting),
                "p",
            )
        )

    def calculate_stress_and_tangent(self, strain, guess_stress, time_increment):
        solid = Scalar(1.0 - self._get_liquid(), "p")
        self._strain = strain.components
        birth_strain = Order2SymmetricTensor(self._birth_strain, "p")
        # A trial strain far from the solution can overflow a model, which then reports
        # that it failed, and the solver tries another
        with np.errstate(over="ignore", invalid="ignore"):
            stress, tangent, iterations = self.model.calculate_stress_and_tangent(
                (strain - birth_strain) * solid, guess_stress * solid, time_increment
            )
        if not iterations:
            return stress, tangent, iterations
        return stress * solid, tangent * solid, iterations

    @property
    def softened(self):
        # Liquid beside solid is a contrast that the preconditioned solver is made for
        return self._temperature is not None and bool(np.any(self._get_liquid()))

    def begin_step(self):
        if hasattr(self.model, "begin_step"):
            self.model.begin_step()

    def update_state_variables(self):
        self.model.update_state_variables()
        liquid = self._get_liquid()
        if np.any(liquid):
            self._birth_strain[liquid] = np.broadcast_to(
                self._strain, self._birth_strain.shape
            )[liquid]
            state = get_state(self.model, self._num_points)
            state[liquid] = get_state(self._new, self._num_points)[liquid]
            set_state(self.model, state)

    def get_memory(self):
        """What a time step starts from, as arrays with a row for each point."""
        return [get_state(self.model, self._num_points), self._birth_strain]

    def set_memory(self, memory):
        """Start from the arrays of get_memory, side by side."""
        set_state(self.model, memory[:, :-6])
        self._birth_strain = memory[:, -6:].astype(float)

    def postprocess(self, output_variables=None):
        return self.model.postprocess(output_variables)

    def generate_outputs(self, output_variables=None):
        return self.model.generate_outputs(output_variables)

    def _get_liquid(self):
        if self._temperature is None:
            raise ValueError(
                "Meltable needs the temperature. Give the solver a temperature_history, "
                'or run it with a model that has a "temperature" field.'
            )
        return self._temperature >= self.melting_temperature

    def __repr__(self):
        return (
            f"Meltable({self.model!r}, melting_temperature={self.melting_temperature})"
        )

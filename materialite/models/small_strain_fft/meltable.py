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

Melting erases the past, cracks included: liquid fills them. So with Damageable, which
may be inside or outside Meltable, no crack is in the liquid or passes through it, and
what froze has no damage and has stored nothing.
"""

from copy import deepcopy

import numpy as np
from materialite.models.memory import get_state, set_state, unwrap
from materialite.tensor import Scalar

from .wrapper import Wrapper


class Meltable(Wrapper):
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

    It stacks with Damageable in either order. In Coupled it provides the field "liquid",
    which Damage takes.

    There is one melting temperature for all points. Wrap a Multiphase as a whole, not
    its phases. stress_error_tolerance doesn't work with Meltable yet. With
    remember=True, a later run can use the model with or without Meltable. Metal that
    was liquid at the end is remembered at the melting temperature, as if it had just
    frozen, which is how a run without Meltable takes it.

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
        super().__init__(model)
        self.melting_temperature = melting_temperature

    def initialize(self, orientations):
        # A second model that is never strained holds the state that new metal starts from
        self._new = deepcopy(unwrap(self.model))
        self._new.initialize(orientations)
        stiffness = self.model.initialize(orientations)
        self._num_points = len(orientations)
        self._temperature = None
        return stiffness

    def set_temperature(self, temperature):
        self._temperature = np.array(
            np.broadcast_to(temperature.components, self._num_points), dtype=float
        )
        solid = Scalar(np.minimum(self._temperature, self.melting_temperature), "p")
        dependent = False
        for model in (self._new, self.model):
            if hasattr(model, "set_temperature"):
                dependent = model.set_temperature(solid)
        return dependent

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
        # A trial strain far from the solution can overflow a model, which then reports
        # that it failed, and the solver tries another
        with np.errstate(over="ignore", invalid="ignore"):
            stress, tangent, iterations = self.model.calculate_stress_and_tangent(
                strain * solid, guess_stress * solid, time_increment
            )
        if not iterations:
            return stress, tangent, iterations
        return (*self.respond(stress, tangent), iterations)

    def respond(self, stress, tangent):
        """Liquid carries no stress."""
        solid = Scalar(1.0 - self._get_liquid(), "p")
        return stress * solid, tangent * solid

    @property
    def softened(self):
        # Liquid beside solid is a contrast that the preconditioned solver is made for
        liquid = self._temperature is not None and bool(np.any(self._get_liquid()))
        return liquid or getattr(self.model, "softened", False)

    def send(self):
        """Which points are liquid, for fields that can't be in a liquid, as damage."""
        liquid = np.zeros(self._num_points)
        if self._temperature is not None:
            liquid = 1.0 * self._get_liquid()
        inside = getattr(self.model, "send", dict)()
        return {**inside, "liquid": Scalar(liquid, "p")}

    def forget(self, points):
        """The innermost model starts again at points, and wrappers inside drop theirs."""
        model = unwrap(self.model)
        state = get_state(model, self._num_points)
        state[points] = get_state(self._new, self._num_points)[points]
        set_state(model, state)
        super().forget(points)

    def solid_temperature(self, temperature):
        """The temperature that the shape of the metal goes with: never above melting."""
        solid = np.minimum(temperature.components, self.melting_temperature)
        return Scalar(solid, temperature.dims_str)

    def new_material(self):
        """The points whose metal is new at the end of the step: those that are liquid.
        The solver takes the shape that they then have as free of stress."""
        inside = getattr(self.model, "new_material", None)
        return self._get_liquid() | (False if inside is None else inside())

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

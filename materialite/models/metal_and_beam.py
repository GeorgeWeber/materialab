# Copyright 2026 Brodan Richter
#
# Licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

"""The metal and the laser beam, described once for all heat sources of our own."""

import functools
import inspect
import warnings
from dataclasses import dataclass, fields
from numbers import Real

import numpy as np

from materialite.models.beam_shape import BeamShape, _check_size
from materialite.models.keyhole import check_column_share

# No metal has less per volume, and none has more per mass. In J/(m^3 K) and J/m^3 the
# lowest are about 5e5 and 3e7 (cesium). In J/(kg K) and J/kg the highest are about 4e3
# (lithium) and 2e6 (silicon, which is no metal but is melted as one).
_LEAST_HEAT_CAPACITY = 1e5
_LEAST_HEAT_OF_FUSION = 1e7

#: What the models that use all of a ``Beam`` call its properties
BEAM_ARGUMENTS = {
    "absorptivity": "absorptivity",
    "radius": "beam_radius",
    "depth": "beam_depth",
    "shape": "beam_shape",
    "column_share": "column_share",
}


@dataclass(frozen=True)
class Metal:
    """
    The thermal properties of a metal, one number for each, in the same units everywhere.

    ``RosenthalTemperature``, ``FiniteDifferenceTemperature`` and ``ThermalMap`` take one as
    their ``metal`` in place of their own arguments for these properties, which go by
    different names. Read one from a sheet with its ``metal`` method, or give the numbers
    here.

    Parameters
    ----------
    conductivity : float
        Thermal conductivity in W/(m K).
    volumetric_specific_heat : float
        In J/(m^3 K): the specific heat in J/(kg K) times the density in kg/m^3.
    liquidus_temperature : float
        In K.
    solidus_temperature : float, optional
        In K.
    heat_of_fusion : float, optional
        Latent heat in J/m^3: that in J/kg times the density in kg/m^3.

    Attributes
    ----------
    diffusivity : float
        In m^2/s: the conductivity over the volumetric specific heat.

    Notes
    -----
    A value that can only be per kg stops with an error. A model takes what it has a use
    for: ``RosenthalTemperature`` the conductivity and the diffusivity, and ``ThermalMap``
    those and the liquidus temperature. Neither has latent heat. A model that has it stops
    with an error if there is no ``heat_of_fusion``: 0 stands for none.

    To change a number, use ``dataclasses.replace(metal, conductivity=20.0)``.

    Examples
    --------
    >>> from materialite.models import Metal
    >>> metal = Metal(
    ...     conductivity=25.0,
    ...     volumetric_specific_heat=8190.0 * 635.0,
    ...     liquidus_temperature=1609.0,
    ... )
    >>> round(metal.diffusivity * 1e6, 2)
    4.81
    """

    conductivity: float
    volumetric_specific_heat: float
    liquidus_temperature: float
    solidus_temperature: float = None
    heat_of_fusion: float = None

    def __post_init__(self):
        _check_numbers(self)
        for name in ("conductivity", "volumetric_specific_heat", "liquidus_temperature"):
            _check_above_zero(name, getattr(self, name))
        if self.solidus_temperature is not None and not (
            0 < self.solidus_temperature < self.liquidus_temperature
        ):
            raise ValueError(
                "The solidus_temperature must be above zero and below the "
                "liquidus_temperature."
            )
        heat = self.heat_of_fusion
        if heat is not None and not 0 <= heat < np.inf:
            raise ValueError("heat_of_fusion must be a number of zero or above.")
        for problem in _find_heat_per_mass(self.volumetric_specific_heat, heat):
            raise ValueError(problem)

    @property
    def diffusivity(self):
        return self.conductivity / self.volumetric_specific_heat


@dataclass(frozen=True)
class Beam:
    """
    The laser beam: how wide it is, and how its heat gets into the metal.

    ``RosenthalTemperature``, ``FiniteDifferenceTemperature`` and ``ThermalMap`` take one as
    their ``beam`` in place of their own arguments. The power and the position come from the
    laser path.

    Parameters
    ----------
    absorptivity : float
        Fraction of the laser power that heats the metal. It depends on the metal and its
        surface too, and has to be found from measured melt pools.
    radius : float, optional
        Distance from the axis in m at which the intensity is 1/e^2 of that in the middle.
        Not all beams are given that way: a D4sigma diameter is twice this radius, and a
        full width at half maximum is 1.18 times this radius.
    depth : float, optional
        The same for the heat below the surface. By default, models take the radius.
    shape : BeamShape, optional
        A beam that is not a round Gaussian, in place of the ``radius``.
    column_share : float, default 0
        Share of the heat that goes down a column under the laser, as a keyhole takes it
        there. See the notes of ``ThermalMap`` in ``materialite.core_sample``.

    Notes
    -----
    The source of ``RosenthalTemperature`` is a point. It uses the absorptivity, leaves
    out the radius and the depth, and stops with an error if there is a ``shape`` or a
    ``column_share``.

    Examples
    --------
    >>> from materialite.models import Beam
    >>> beam = Beam(absorptivity=0.4, radius=40e-6)
    """

    absorptivity: float
    radius: float = None
    depth: float = None
    shape: BeamShape = None
    column_share: float = 0.0

    def __post_init__(self):
        _check_numbers(self)
        if not 0 < self.absorptivity <= 1:
            raise ValueError("The absorptivity is a fraction, above 0 and up to 1.")
        if self.radius is not None:
            _check_above_zero("radius", self.radius)
            _check_size(self.radius)
        if self.depth is not None and not 0 <= self.depth < np.inf:
            raise ValueError("depth must be a number of zero or above.")
        if self.shape is not None:
            if self.radius is not None:
                raise ValueError("Give either a radius or a shape, not both.")
            if not isinstance(self.shape, BeamShape):
                raise ValueError("The shape must be a BeamShape.")
        check_column_share(self.column_share)


def takes_metal_and_beam(metal, beam):
    """
    Let the constructor of a model take a ``metal`` and a ``beam`` too.

    ``metal`` and ``beam`` name the argument of the constructor for each property that the
    model uses. It then gets these arguments as if they had been given one by one. Without
    a ``metal`` and a ``beam`` it is called just as before. The warnings of a constructor
    need one more in their ``stacklevel``, for the call in between.
    """
    parts = {"metal": (Metal, metal), "beam": (Beam, beam)}

    def decorate(init):
        signature = inspect.signature(init)

        @functools.wraps(init)
        def __init__(self, *args, metal=None, beam=None, **kwargs):
            given = {"metal": metal, "beam": beam}
            if metal is not None or beam is not None:
                arguments = signature.bind_partial(self, *args, **kwargs).arguments
                for name, (kind, names) in parts.items():
                    if given[name] is not None:
                        values = read_part(type(self), given[name], kind, names)
                        both = [n for n in names.values() if n in arguments]
                        if both:
                            raise ValueError(
                                f"Give either a {name} or {', '.join(both)}, not both."
                            )
                        kwargs.update(values)
            init(self, *args, **kwargs)

        more = [
            inspect.Parameter(name, inspect.Parameter.KEYWORD_ONLY, default=None)
            for name in parts
        ]
        __init__.__signature__ = signature.replace(
            parameters=[*signature.parameters.values(), *more]
        )
        return __init__

    return decorate


def read_part(model, part, kind, names):
    """The arguments that a model gets from its ``Metal`` or ``Beam``, the kind."""
    name = kind.__name__.lower()
    if not isinstance(part, kind):
        raise ValueError(f"The {name} must be a {kind.__name__}.")
    for setting in ("shape", "column_share"):
        if setting not in names and getattr(part, setting, None):
            raise ValueError(f"{model.__name__} cannot use the {setting} of a {name}.")
    if "heat_of_fusion" in names and part.heat_of_fusion is None:
        raise ValueError(
            "The metal has no heat_of_fusion. For a simulation without latent heat, give "
            "it a heat_of_fusion of 0."
        )
    values = {argument: getattr(part, own) for own, argument in names.items()}
    return {argument: v for argument, v in values.items() if v is not None}


def warn_of_heat_per_mass(volumetric_specific_heat=None, heat_of_fusion=None, stacklevel=2):
    """Warn if a heat that a model takes per volume can only be one per mass."""
    for problem in _find_heat_per_mass(volumetric_specific_heat, heat_of_fusion):
        warnings.warn(problem, stacklevel=stacklevel + 1)


def _find_heat_per_mass(volumetric_specific_heat, heat_of_fusion):
    for value, least, what, units in (
        (volumetric_specific_heat, _LEAST_HEAT_CAPACITY, "heat capacity", "J/(m^3 K)"),
        (heat_of_fusion, _LEAST_HEAT_OF_FUSION, "heat of fusion", "J/m^3"),
    ):
        if value is not None and 0 < value < least:
            yield (
                f"The {what} is per volume, in {units}, and {value:g} is less than that "
                f"of any metal. It looks like one in {units.replace('m^3', 'kg')}. "
                "Multiply it by the density in kg/m^3."
            )


def _check_numbers(part):
    for field in fields(part):
        value = getattr(part, field.name)
        is_left_out = value is None and field.default is None
        if field.name != "shape" and not is_left_out and not isinstance(value, Real):
            raise TypeError(
                f"{field.name} must be one number, not a {type(value).__name__}. "
                "Properties that change with temperature are not possible here: take the "
                "value at one temperature, as the metal method of a sheet does."
            )


def _check_above_zero(name, value):
    if not 0 < value < np.inf:
        raise ValueError(f"{name} must be a number above zero.")

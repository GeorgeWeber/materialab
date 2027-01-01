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


"""The temperatures of a Hot Swap run, for a stress simulation that follows it."""

import numpy as np
from materialite.material import Material
from materialite.models.device import to_host
from materialite.tensor import Scalar


class TemperatureForStress:
    """
    The temperatures of a source, made ready for the stress that the same laser leaves.

    Run Hot Swap first, and then the stress on the Material that it returns, with the
    same source. ``RecordedTemperature`` plays the temperatures to the stress solver,
    and ``Meltable`` lets the metal melt and freeze. Both know only the metal that is
    there at the end, so to them powder is cold metal that holds its surroundings in
    place before the laser has reached it. Here, what the laser melts out of powder or a
    later layer is as hot as liquid until then, so that it carries no stress until it
    freezes.

    Parameters
    ----------
    source : object
        The temperature part of the Hot Swap run: anything with
        ``get_temperatures(material)``.
    before : Material
        The Material that Hot Swap started from. It says where there was metal.
    liquidus_temperature : float, optional
        That of the Hot Swap run, in K. By default that of the source, if it has one.
        The ``melting_temperature`` of ``Meltable`` must not be higher.
    largest_change : float, optional
        Leaves out temperatures of the source while no point has changed by more than
        this, in K, since the last one that was given. The stress solver stops at every
        temperature that it gets, so this saves steps, mostly while the metal cools. By
        default none are left out. See the notes.

    Notes
    -----
    Two kinds of points count as liquid up to the first temperature at or above the
    liquidus: those that were powder (a ``solid`` of 0) in ``before`` and are metal now,
    and metal for which the source starts without a temperature (NaN), as for a later
    layer. To know which of them melt, the source is run through once before the stress
    begins.

    Metal of a later layer that never melts is there from the start, as cold metal:
    nothing says in what shape it is free of stress. So is metal that an earlier run
    melted, by the ``capture_time`` in ``before``.

    The stress run has the grains of the end from its start. Metal is new when it
    freezes, so this matters little where it melts. Coarsening in the solid is not
    followed.

    **Leaving out temperatures.** Between two that are given, the stress solver takes
    the temperature as linear in time. Where a point only cools or only warms, it is
    then off by no more than ``largest_change``. Changes above the liquidus do not
    count, as liquid carries no stress. No temperature is left out at which metal is on
    the other side of the liquidus than at the last one given, nor of the solidus if the
    source has a ``solidus_temperature``. If it has none, or if ``Meltable`` melts at
    another temperature, a peak that goes above that by less than ``largest_change`` can
    be missed.

    What it did to the final stress along one or two tracks through powder, on 10 x 16 x
    12 points of 20 um with isotropic plasticity. In the metal that had melted, that
    stress was about 420 MPa on average. Mean is the root mean square over the metal
    that had not melted, which changed more, and largest is that of any normal stress at
    any point:

    ======================  ===============  ===============  ===============
    ``largest_change``      25 K             50 K             100 K
    ======================  ===============  ===============  ===============
    Steps, one track        103 to 83        103 to 70        103 to 62
    Mean, largest change    1.0, 4.2 MPa     2.7, 11.0 MPa    4.4, 17.5 MPa
    Steps, two layers       181 to 161       181 to 139       181 to 124
    Mean, largest change    0.4, 3.5 MPa     1.1, 9.7 MPa     2.4, 17.8 MPa
    ======================  ===============  ===============  ===============

    The steps that it saves are the easy ones, so the time falls by less than their
    number. With a longer cooling after one track, 50 K took 95 steps and not 328, and
    about a third less time. Where tracks follow each other closely, some metal is
    always melting or freezing, and less is left out: with four tracks 0.2 ms apart,
    100 K left out 10 % of the temperatures, and with one track and its cooling 40 %.

    Examples
    --------
    A track through a layer of powder, and the stress that it leaves. ``plate`` has a
    ``solid`` of 0 in the powder, ``model`` is a constitutive model with thermal
    expansion, and ``held`` is a load schedule::

        printed = plate.run(HotSwap(source, solidification=rule, melt_powder=True))
        stressed = printed.run(
            Coupled(
                [
                    RecordedTemperature(TemperatureForStress(source, before=plate)),
                    SmallStrainFFT(held, constitutive_model=Meltable(model, solidus)),
                ],
                end_time=end_time,
                initial_time_increment=1e-5,
                max_time_increment=1e-4,
            )
        )
    """

    def __init__(self, source, before, liquidus_temperature=None, largest_change=None):
        if not callable(getattr(source, "get_temperatures", None)):
            raise TypeError("The source needs a method get_temperatures(material).")
        if liquidus_temperature is None:
            liquidus_temperature = getattr(source, "liquidus_temperature", None)
        if liquidus_temperature is None:
            raise ValueError(
                f"Give a liquidus_temperature: this {type(source).__name__} has none."
            )
        if not isinstance(before, Material):
            raise TypeError(
                "before must be the Material that Hot Swap started from, not a "
                f"{type(before).__name__}."
            )
        if largest_change is not None and not largest_change > 0:
            raise ValueError("largest_change must be above zero, or None.")
        self.source = source
        self.before = before
        self.liquidus_temperature = float(liquidus_temperature)
        self.largest_change = largest_change
        solidus = getattr(source, "solidus_temperature", None)
        self._melting_temperatures = [self.liquidus_temperature]
        if solidus is not None:
            self._melting_temperatures.append(float(solidus))

    def get_temperatures(self, material):
        """Give each time and the temperature of every point at that time, in turn."""
        samples = self._get_with_metal_to_come(material)
        if self.largest_change is None:
            return samples
        return self._leave_out(samples, _get_solid(material) > 0)

    def _get_with_metal_to_come(self, material):
        to_come = self._find_metal_to_come(material)
        for time, temperature in self.source.get_temperatures(material):
            temperature = _to_array(temperature)
            to_come &= ~(temperature >= self.liquidus_temperature)
            # One degree more, which rounding between two of them does not undo
            temperature[to_come] = self.liquidus_temperature + 1.0
            yield time, temperature

    def _find_metal_to_come(self, material):
        """Points that are not metal yet and will melt."""
        self._check_material(material)
        was_metal = _get_solid(self.before) > 0
        was_powder = (_get_solid(material) > 0) & ~was_metal
        is_layer = melts = None
        for _, temperature in self.source.get_temperatures(material):
            temperature = _to_array(temperature)
            if melts is None:
                is_layer = was_metal & np.isnan(temperature)
                if "capture_time" in self.before.get_fields():
                    # Metal of an earlier run
                    is_layer &= ~np.isfinite(self.before.extract("capture_time"))
                melts = np.zeros(material.num_points, dtype=bool)
                if not np.any(was_powder | is_layer):
                    return melts
            melts |= temperature >= self.liquidus_temperature
        if melts is None:
            raise ValueError("The source gave no temperatures.")
        num_cold = np.count_nonzero(was_powder & ~melts)
        if num_cold:
            raise ValueError(
                f"{num_cold} points of powder became metal, but this source never brings "
                f"them to the liquidus of {self.liquidus_temperature} K. Give the source "
                "and the liquidus temperature of the Hot Swap run, and the Material that "
                "this run started from."
            )
        return melts & (was_powder | is_layer)

    def _check_material(self, material):
        if "capture_time" not in material.get_fields():
            raise ValueError(
                "This Material has no capture_time. Run Hot Swap first, and the stress on "
                "the Material that it returns."
            )
        old, new = (tuple(map(int, m.dimensions)) for m in (self.before, material))
        if old != new:
            raise ValueError(
                f"The Material before Hot Swap has {old} points along x, y and z, but "
                f"this one has {new}."
            )

    def _leave_out(self, samples, is_metal):
        given = next(samples)
        yield given
        skipped = None
        for sample in samples:
            if skipped is not None and self._is_far(given, sample, is_metal):
                # Where a change begins, so that it does not seem to begin earlier
                yield skipped
                given, skipped = skipped, None
            if self._is_far(given, sample, is_metal):
                yield sample
                given = sample
            else:
                skipped = sample
        if skipped is not None:
            yield skipped

    def _is_far(self, one, other, is_metal):
        """Whether a point changes by too much, melts, freezes, appears or goes away."""
        first, second = (temperature[is_metal] for _, temperature in (one, other))
        if np.any(np.isnan(first) != np.isnan(second)):
            return True
        for limit in self._melting_temperatures:
            if np.any((first >= limit) != (second >= limit)):
                return True
        first, second = (
            np.minimum(values, self.liquidus_temperature) for values in (first, second)
        )
        return bool(np.any(np.abs(second - first) > self.largest_change))


def _to_array(temperature):
    """A copy of the temperatures of a source, on the CPU."""
    if isinstance(temperature, Scalar):
        temperature = temperature.components
    return np.array(to_host(temperature), dtype=float).reshape(-1)


def _get_solid(material):
    if "solid" not in material.get_fields():
        return np.ones(material.num_points)
    return np.asarray(material.extract("solid"), dtype=float)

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
from materialite.models.device import to_host
from materialite.tensor import Scalar


class TemperatureForStress:
    """
    The temperatures of a source, made ready for the stress that the same laser leaves.

    Run Hot Swap first, and then the stress on the Material that it returns, with the same
    source. ``RecordedTemperature`` plays the temperatures to the stress solver, and
    ``Meltable`` lets the metal melt and freeze. Both know only the metal that is there at
    the end, so to them powder is cold metal that holds its surroundings in place before the
    laser has reached it. Here, powder and metal of later layers are as hot as liquid until
    they melt, so that they carry no stress until they freeze.

    Parameters
    ----------
    source : object
        The temperature part of the Hot Swap run: anything with
        ``get_temperatures(material)``.
    before : Material
        The Material that Hot Swap started from. It says where there was metal.
    liquidus_temperature : float, optional
        That of the Hot Swap run, in K. By default that of the source, if it has one. The
        ``melting_temperature`` of ``Meltable`` must not be higher.
    largest_change : float, optional
        Leaves out temperatures of the source while no point has changed by more than this,
        in K, since the last one that was given. The stress solver stops at every
        temperature that it gets, so this saves steps, mostly while the metal cools. By
        default none are left out. See the notes.

    Notes
    -----
    What counts as liquid is the metal that Hot Swap made, by its field ``capture_time``,
    where ``before`` has a ``solid`` of 0 or where the source starts without a temperature
    (NaN). It does so up to the first temperature at or above the liquidus. Metal that
    appears in a later layer and never melts is there from the start, as cold metal:
    nothing says in what shape it is free of stress.

    The stress run has the grains of the end from its start. Metal is new when it freezes,
    so this matters little where it melts. Coarsening in the solid is not followed.

    **Leaving out temperatures.** Between two that are given, the stress solver takes the
    temperature as linear in time. Where a point only cools or only warms, it is then off by
    no more than ``largest_change``. Changes above the liquidus do not count, as liquid
    carries no stress.

    What it did to the final stress along one or two tracks through powder, on 10 x 16 x 12
    points of 20 um with isotropic plasticity. In the metal that had melted, that stress was
    about 420 MPa on average. Mean is the root mean square over the metal that had not
    melted, which changed more, and largest is that of any normal stress at any point:

    ======================  ===============  ===============  ===============
    ``largest_change``      25 K             50 K             100 K
    ======================  ===============  ===============  ===============
    Steps, one track        103 to 83        103 to 70        103 to 62
    Mean, largest change    1.0, 4.2 MPa     2.7, 11.0 MPa    4.4, 17.5 MPa
    Steps, two layers       181 to 161       181 to 139       181 to 124
    Mean, largest change    0.4, 3.5 MPa     1.1, 9.7 MPa     2.4, 17.8 MPa
    ======================  ===============  ===============  ===============

    The steps that it saves are the easy ones, so the time falls by less than their number:
    with a longer cooling after one track, 50 K took 95 steps and not 328, and 9 s and not 13.

    Examples
    --------
    A track through a layer of powder, and the stress that it leaves. ``plate`` has a
    ``solid`` of 0 in the powder, ``model`` is a constitutive model with thermal expansion,
    and ``held`` is a load schedule::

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
        if largest_change is not None and not largest_change > 0:
            raise ValueError("largest_change must be above zero, or None.")
        self.source = source
        self.before = before
        self.liquidus_temperature = float(liquidus_temperature)
        self.largest_change = largest_change

    def get_temperatures(self, material):
        """Give each time and the temperature of every point at that time, in turn."""
        samples = self._get_with_metal_to_come(material)
        if self.largest_change is None:
            return samples
        return self._leave_out(samples, _get_solid(material) > 0)

    def _get_with_metal_to_come(self, material):
        to_come = None
        for time, temperature in self.source.get_temperatures(material):
            if isinstance(temperature, Scalar):
                temperature = temperature.components
            temperature = np.array(to_host(temperature), dtype=float).reshape(-1)
            if to_come is None:
                to_come = self._find_metal_to_come(material, np.isnan(temperature))
            to_come &= ~(temperature >= self.liquidus_temperature)
            # One degree more, which rounding between two of them does not undo
            temperature[to_come] = self.liquidus_temperature + 1.0
            yield time, temperature

    def _find_metal_to_come(self, material, is_absent):
        """Points that are not metal yet and will melt."""
        if "capture_time" not in material.get_fields():
            raise ValueError(
                "This Material has no capture_time. Run Hot Swap first, and the stress on "
                "the Material that it returns."
            )
        if self.before.num_points != material.num_points:
            raise ValueError(
                f"The Material before Hot Swap has {self.before.num_points} points, but "
                f"this one has {material.num_points}."
            )
        has_melted = np.isfinite(material.extract("capture_time"))
        was_metal = _get_solid(self.before) > 0
        if "capture_time" in self.before.get_fields():
            # Metal of an earlier run
            is_absent &= ~np.isfinite(self.before.extract("capture_time"))
        return has_melted & (~was_metal | is_absent)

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
        first, second = (
            np.minimum(temperature[is_metal], self.liquidus_temperature)
            for _, temperature in (one, other)
        )
        is_known = np.isfinite(first)
        if np.any(is_known != np.isfinite(second)):
            return True
        change = np.abs(second - first)[is_known]
        return change.size > 0 and change.max() > self.largest_change


def _get_solid(material):
    if "solid" not in material.get_fields():
        return np.ones(material.num_points)
    return np.asarray(material.extract("solid"), dtype=float)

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
from materialite.tensor import Scalar


class RecordedTemperature:
    """
    The temperatures of a source, as a model for Coupled, such as for the stress that a
    laser leaves behind.

    Where nothing acts back on the heat, the temperatures can be computed first, or as
    they are needed, and played to the other models. A time step never passes over a
    sample of the source, so that no peak of the temperature is missed. Only two samples
    are held at a time.

    Parameters
    ----------
    source
        Anything with get_temperatures(material), which yields pairs of a time and the
        temperature of each point, such as RosenthalTemperature or
        FiniteDifferenceTemperature. The first time has to be that at which Coupled
        starts, and after the last the temperature is held. Points without a
        temperature (NaN), such as gas, keep the lowest one of the first sample.

    Examples
    --------
    The stress that one laser track leaves::

        material = material.run(
            Coupled(
                [
                    RecordedTemperature(RosenthalTemperature(path, ...)),
                    SmallStrainFFT(
                        load_schedule,
                        constitutive_model=Meltable(model, melting_temperature=1563.0),
                    ),
                ],
                end_time=end_time,
                initial_time_increment=5.0e-6,
                max_time_increment=1.0e-4,
            )
        )
    """

    def __init__(self, source):
        self.source = source

    def start(self, material):
        self._samples = iter(self.source.get_temperatures(material))
        time, temperature = next(self._samples)
        self._absent = np.nanmin(temperature)
        self._before = self._after = (time, self._clean(temperature))
        self._temperature = self._after[1]
        return self._get_fields()

    def plan(self, time, time_increment):
        """The step, shortened to end at the next sample of the source."""
        self._advance(time + self._rounding(time))
        if self._after[0] > time:
            return min(time_increment, self._after[0] - time)
        return time_increment

    def begin_step(self, time, time_increment, fields):
        end = time + time_increment
        self._advance(end - self._rounding(end))
        (start, first), (stop, last) = self._before, self._after
        share = (
            1.0 if stop <= start else np.clip((end - start) / (stop - start), 0.0, 1.0)
        )
        self._temperature = (1.0 - share) * first + share * last

    def iterate(self, fields, settled):
        return self._get_fields(), True

    def accept(self):
        return np.inf

    def outputs(self, output_variables, final):
        return self._get_fields()

    def _advance(self, time):
        """Hold the two samples around a time."""
        while self._after[0] < time:
            sample = next(self._samples, None)
            if sample is None:
                break
            self._before, self._after = (
                self._after,
                (sample[0], self._clean(sample[1])),
            )

    def _clean(self, temperature):
        return np.where(np.isfinite(temperature), temperature, self._absent)

    def _get_fields(self):
        return {"temperature": Scalar(self._temperature, "p")}

    @staticmethod
    def _rounding(time):
        return 1.0e-9 * max(abs(time), 1.0e-12)

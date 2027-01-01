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

import numpy as np
from materialite.tensor import Scalar


class TemperatureHistory:
    """
    Temperatures over time, linear in between and held before the first and after the last.

    Parameters
    ----------
    temperatures : Scalar or array-like
        A Scalar with the dimensions "pt", one temperature for each point and time. Or, if
        all points are alike, as in a furnace, one number for each time.
    times : array-like
        The times, increasing.
    """

    def __init__(self, temperatures, times):
        if not hasattr(temperatures, "dims_str"):
            temperatures = np.asarray(temperatures, dtype=float)
            temperatures = Scalar(temperatures, "pt"[-temperatures.ndim :])
        if temperatures.components.shape[-1] != len(times):
            raise ValueError("give one temperature for each time")
        self.times = np.asarray(times)
        self.temperatures = temperatures

    def temperature_increment(self, time, time_increment):
        # Temperature is held constant outside the range of the history
        start, end = np.clip(
            [time, time + time_increment], self.times[0], self.times[-1]
        )
        if start == end:
            return Scalar(0.0)
        return self.interpolate(end) - self.interpolate(start)

    def temperature(self, time):
        """Temperature at a time. It is held constant outside the range of the history."""
        return self.interpolate(np.clip(time, self.times[0], self.times[-1]))

    def interpolate(self, time):
        idx = max(np.searchsorted(self.times, time), 1)
        t0 = self.times[idx - 1]
        t1 = self.times[idx]
        if self.temperatures.dims_str == "t":
            T0, T1 = (Scalar(self.temperatures.components[i]) for i in (idx - 1, idx))
        else:
            T0 = self.temperatures[:, idx - 1]
            T1 = self.temperatures[:, idx]
        slope = (T1 - T0) / (t1 - t0)
        return T0 + slope * (time - t0)

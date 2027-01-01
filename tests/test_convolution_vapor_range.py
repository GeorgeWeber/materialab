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

"""Boiling that would start below the melting temperature, in the convolution models."""

import numpy as np
import pytest
from laser_scans import MODELS, POINTS, SPACING, scan_block

MELT = 1923.0


def run(names, vapor_temperature, heat_of_vapor, vapor_range, heat_of_fusion=1.5e9):
    """One short scan along x on the top of a block, and the model that ran it."""
    time = np.arange(21) * 2.5e-6
    model, _ = scan_block(
        names,
        time,
        x=2e-5 + time,
        z=POINTS[2] * SPACING,
        power=120.0,
        thermophysical_props={
            "thermal_diffusivity": 12e-6,
            "melt_temperature": MELT,
            "volumetric_specific_heat": 678.6 * 4252,
            "power_absorptivity": 0.5,
        },
        enthalpy_props={
            "vapor_temperature": vapor_temperature,
            "heat_of_fusion": heat_of_fusion,
            "heat_of_vapor": heat_of_vapor,
            "melt_range": 25.0,
            "vapor_range": vapor_range,
        },
    )
    return model


def curve(model):
    temperatures = model.temp_interp
    return np.asarray(getattr(temperatures, "get", lambda: temperatures)())


@pytest.mark.parametrize("names", MODELS)
@pytest.mark.parametrize(
    "vapor_temperature, vapor_range, heat_of_fusion",
    [
        (MELT + 10.0, 30.0, 1.5e9),  # the range is wider than the gap to melting
        (MELT + 10.0, 10.5, 1.5e9),
        (MELT + 10.0, 30.0, 0.0),  # with a heat of boiling alone as well
        (MELT, 5.0, 1.5e9),  # boiling at melting, which used to be moved 0.1 K up
        (MELT - 400.0, 5.0, 1.5e9),  # boiling below melting
        (MELT, 0.0, 1.5e9),
        (MELT + 0.05, 0.0, 1.5e9),  # no range becomes one of 0.1 K
    ],
)
def test_heat_of_boiling_that_starts_below_melting_is_refused(
    names, vapor_temperature, vapor_range, heat_of_fusion
):
    with pytest.raises(ValueError, match="can't be below melt_temperature") as error:
        run(names, vapor_temperature, 4.0e10, vapor_range, heat_of_fusion)
    assert "heat_of_vapor" in str(error.value)
    assert "vapor_range" in str(error.value)


@pytest.mark.parametrize("names", MODELS)
@pytest.mark.parametrize(
    "vapor_temperature, vapor_range",
    [
        (3000.0, 10.0),
        (MELT + 10.0, 5.0),
        (MELT + 10.0, 10.0),  # boiling that starts at melting is a sound curve
        (MELT + 0.5, 0.0),
    ],
)
def test_heat_of_boiling_that_starts_at_or_above_melting_runs(
    names, vapor_temperature, vapor_range
):
    model = run(names, vapor_temperature, 4.0e10, vapor_range)
    assert np.all(np.diff(curve(model)) >= 0)


@pytest.mark.parametrize("names", MODELS)
@pytest.mark.parametrize(
    "vapor_temperature, vapor_range, expected",
    [
        (MELT + 10.0, 30.0, MELT + 10.0),
        # The default is a vapor temperature of 1500 K, which is moved to 0.1 K above
        # melting. The curve turns back, and the temperatures are right all the same
        (1500.0, 0.0, MELT + 0.1),
        (1500.0, 30.0, MELT + 0.1),
    ],
)
def test_without_a_heat_of_boiling_nothing_is_refused(
    names, vapor_temperature, vapor_range, expected
):
    model = run(names, vapor_temperature, 0.0, vapor_range)
    assert model.vapor_temperature == expected

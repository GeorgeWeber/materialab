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

import importlib

import numpy as np
import pandas as pd
import pytest
from materialite import Material
from materialite.tensor import Orientation

try:
    import cupy

    has_gpu = bool(cupy.is_available())
except Exception:  # CuPy is not there, or finds no driver
    has_gpu = False

needs_gpu = pytest.mark.skipif(not has_gpu, reason="needs CuPy and a GPU")
MODELS = [
    pytest.param(("convolution_model", "ConvolutionModel"), id="cpu"),
    pytest.param(
        ("convolution_gpu_model", "ConvolutionGPUModel"), id="gpu", marks=needs_gpu
    ),
    pytest.param(
        ("convolution_microstructure_model", "ConvolutionMicrostructureGPUModel"),
        id="microstructure",
        marks=needs_gpu,
    ),
]
SPACING = 5e-6
POINTS = [30, 21, 12]
NUM_SPINS = 50
MELT = 1923.0


def run(names, vapor_temperature, heat_of_vapor, vapor_range, heat_of_fusion=1.5e9):
    """One short scan along x on the top of a block, and the model that ran it."""
    module_name, class_name = names
    module = importlib.import_module("materialite.models." + module_name)
    orientations = Orientation.random(NUM_SPINS, rng=np.random.default_rng(1))
    spins = pd.DataFrame({"spin": np.arange(NUM_SPINS), "orientation": orientations})
    material = (
        Material(dimensions=POINTS, spacing=[SPACING] * 3)
        .create_uniform_field("temperature", 300.0)
        .create_random_integer_field("spin", low=1, high=NUM_SPINS)
        .create_regional_fields(region_label="spin", regional_fields=spins)
    )
    time = np.arange(21) * 2.5e-6
    x = 2e-5 + time
    y = np.full(time.size, 5e-5)
    z = np.full(time.size, POINTS[2] * SPACING)
    on = np.ones(time.size, dtype=int)
    laser = module.LaserBeam(material, 3e-5, 3e-5, 3e-5)
    laser.import_beam_path(x, y, z, time, np.full(time.size, 120.0), on, on)
    laser.dt_step = np.diff(time, prepend=0.0)
    options = dict(
        time_steps=time.size - 2,
        z_range=POINTS[2],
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
    labels = dict(temperature_label="temperature")
    if "microstructure" in module_name:
        options["orientations"] = orientations
        options["seed"] = 0
        labels["spin_label"] = "spin"
    model = getattr(module, class_name)(**options)
    material.run(model, laser=laser, **labels)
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

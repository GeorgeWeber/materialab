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

"""Short laser scans over one small block, for tests of the three convolution models."""

import importlib

import numpy as np
import pandas as pd
import pytest
from gpu_check import needs_gpu
from materialite import Material
from materialite.tensor import Orientation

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


def scan_block(names, time, x, z, power, is_late=1, watch=None, **options):
    """
    Scans along x over a block. names: one of MODELS. is_late: 1 in the second of two
    layers, 0 in the first. Returns the model that ran, and the block after it.
    """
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
    laser = module.LaserBeam(material, 3e-5, 3e-5, 3e-5)
    y, z, power, number = (np.full(time.size, a) for a in (5e-5, z, power, is_late))
    laser.import_beam_path(x, y, z, time, power, number, number)
    laser.dt_step = np.diff(time, prepend=0.0)
    labels = dict(temperature_label="temperature")
    if "microstructure" in module_name:
        options.update(orientations=orientations, seed=0)
        labels["spin_label"] = "spin"
    model = getattr(module, class_name)(
        time_steps=time.size - 2, z_range=POINTS[2], **options
    )
    if watch is not None:
        watch(model)
    return model, material.run(model, laser=laser, **labels)

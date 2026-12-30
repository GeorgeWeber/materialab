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


"""The heat of the beam against an exponential worked out at every point."""

import numpy as np
import pytest
from cupy_stand_in import load_gpu_model
from materialite.models import convolution_model

from materialite import Material

MODULES = [
    convolution_model,
    load_gpu_model("convolution_gpu_model"),
    load_gpu_model("convolution_microstructure_model"),
]


@pytest.fixture(params=MODULES, ids=["cpu", "gpu", "microstructure"])
def beam(request):
    module = request.param
    material = Material([16, 12, 10], origin=[1e-3, -2e-3, 5e-5], spacing=[5e-6] * 3)
    laser = module.LaserBeam(
        material,
        beam_x_radius=20e-6,
        beam_y_radius=13e-6,
        beam_z_radius=9e-6,
        laser_power=285,
    )
    laser.x_pos = np.array([1e-3 + 31e-6, 1.0])
    laser.y_pos = np.array([-2e-3 + 4e-6, 1.0])
    laser.z_pos = np.array([5e-5 + 50e-6, 1.0])
    laser.beam_power = np.array([285.0, 285.0])
    grid = [material.extract(a).reshape(material.dimensions) for a in "xyz"]
    return module, laser, grid


def heat_input(beam):
    module, laser, grid = beam
    if not hasattr(module, "cp"):
        return laser.heat_input(*grid)
    heat = laser.heat_input(*map(module.cp.asarray, grid))
    return module.cp.asnumpy(heat) if hasattr(heat, "shape") else heat


def test_heat_is_the_same_as_from_an_exponential_at_every_point(beam):
    _, laser, (x, y, z) = beam
    shape = np.exp(
        -2 * ((x - laser.x_pos[0]) / 20e-6) ** 2
        - 2 * ((y - laser.y_pos[0]) / 13e-6) ** 2
        - 2 * ((z - laser.z_pos[0]) / 9e-6) ** 2
    )
    expected = 285.0 * shape / (shape.sum() * laser.dx**3)
    np.testing.assert_allclose(heat_input(beam), expected, rtol=1e-12)


def test_grid_takes_up_the_whole_power(beam):
    _, laser, _ = beam
    assert heat_input(beam).sum() * laser.dx**3 == pytest.approx(285.0, rel=1e-13)


def test_beam_beside_the_grid_gives_finite_heat(beam):
    _, laser, (x, _, _) = beam
    # The profile along x is about 1e-304 at the nearest points
    laser.x_pos[0] = x.max() + 18.7 * laser.beam_x_radius
    heat = heat_input(beam)
    assert np.all(np.isfinite(heat))
    assert heat.sum() * laser.dx**3 == pytest.approx(285.0, rel=1e-12)


def test_beam_far_away_gives_no_heat(beam):
    beam[1].time_step = 1
    assert np.all(heat_input(beam) == 0)

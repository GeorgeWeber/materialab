# Copyright 2026 Brodan Richter
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The thermal gradient and the status of the points in the microstructure model."""

from types import SimpleNamespace

import numpy as np
import pytest

from materialite import Material, Orientation

try:
    import cupy

    from materialite.models.convolution_microstructure_model import (
        ConvolutionMicrostructureGPUModel,
        LaserBeam,
    )

    cupy_available = cupy.is_available()
except Exception:
    cupy_available = False

pytestmark = pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)


@pytest.fixture
def model():
    return ConvolutionMicrostructureGPUModel(
        orientations=Orientation.random(1000, rng=np.random.default_rng(1)),
        thermophysical_props={
            "thermal_diffusivity": 12e-6,
            "volumetric_specific_heat": 2.9e6,
            "power_absorptivity": 0.5,
            "melt_temperature": 1923.0,
        },
        z_range=8,
        adjust_xy_radii_multiple=0,
        adjust_xy_extra_voxels=0,
    )


def _set_window(model, temperature, z_range):
    model.dx = 5e-6
    model.domain = SimpleNamespace(z_sub_adjustment=list(z_range))
    model._temperature = SimpleNamespace(
        super_set=temperature, sub_set=temperature[:, :, z_range[0] : z_range[1]]
    )


@pytest.mark.parametrize(
    "shape, z_range",
    [
        ((9, 8, 7), (0, 7)),
        ((9, 8, 12), (3, 9)),
        ((3, 3, 3), (0, 3)),
        ((3, 5, 9), (6, 9)),
    ],
)
def test_gradient_at_sites_is_that_of_the_whole_window(model, shape, z_range):
    field = np.random.default_rng(0).uniform(300.0, 3000.0, size=shape)
    _set_window(model, cupy.asarray(field), z_range)
    window = field[:, :, z_range[0] : z_range[1]]
    # Every site, so also those on the faces, edges and corners, in a mixed order
    sites = np.random.default_rng(1).permutation(window.size)
    places, temperature, gradient = model._get_temperature_and_gradient(sites)

    assert np.array_equal(field.ravel()[cupy.asnumpy(places)], window.ravel()[sites])
    assert np.array_equal(temperature, window.ravel()[sites])
    for slope, expected in zip(gradient, np.gradient(window, 5e-6, edge_order=2)):
        # The slopes reach 1e8 K/m, so this is 1e-14 of them
        np.testing.assert_allclose(slope, expected.ravel()[sites], rtol=1e-12, atol=1e-6)


def test_gradient_needs_three_points_each_way(model):
    _set_window(model, cupy.full((5, 5, 6), 300.0), (4, 6))
    with pytest.raises(ValueError, match="at least 3 along each"):
        model._get_temperature_and_gradient(np.array([0]))


def _start(model):
    """Bring the model to where it can update the points that freeze."""
    material = Material([12, 10, 8], spacing=[5e-6] * 3)
    material = material.create_fields(
        {"temperature": np.full(960, 300.0), "spin": np.arange(1, 961)}
    )
    laser = LaserBeam(material, z_start=7, laser_step_voxel_fraction=0.09)
    laser.create_build_path(material)
    model._initiate_temperature_simulation(material, laser, "temperature")
    model._initiate_microstructure_simulation(material, "spin")
    model._update_z_domain(laser)


def test_status_follows_the_temperature(model):
    _start(model)
    # No growth here, so only the temperature decides
    model._determine_solidifying_sites = lambda sites, *args: (
        np.ones(len(sites), dtype=int),
        np.zeros(len(sites)),
        np.ones(len(sites), dtype=int),
        np.zeros(len(sites), dtype=bool),
    )
    melt = model.melt_temperature
    temperature, status = model._temperature.sub_set, model._solidification.sub_set
    temperature[:] = melt - 100.0
    status[:] = 0
    temperature[0, 0, :3] = cupy.asarray([melt, melt + 1.0, melt + 1.0])
    status[0, 0, :5] = cupy.asarray([0, 1, 2, 2, 1])
    model._update_liquid_and_mushy_sites()
    result = cupy.asnumpy(status)
    model._clear_gpu_fields()

    # Liquid from the melting point up; liquid that cooled is mushy; mushy stays mushy
    assert result[0, 0, :5].tolist() == [2, 2, 2, 1, 1]
    assert result.sum() == 8


def test_a_window_below_the_top_gets_its_own_slopes_and_status(model):
    # The window has four of the eight planes and does not start at the lowest one
    model.z_range = 4
    _start(model)
    lowest = model.domain.z_sub_adjustment[0]
    assert lowest > 0
    slopes = (1.0e6, -2.0e6, 3.0e6)
    x, y, z = np.indices((12, 10, 8)) * 5e-6
    model._temperature.super_set[:] = cupy.asarray(
        1700.0 + slopes[0] * x + slopes[1] * y + slopes[2] * z
    )
    model._solidification.super_set[:] = 3
    model._solidification.sub_set[4:6, 5, 1:3] = 1  # The only mushy points
    given = {}

    def freeze_all(sites, *args):
        given["sites"], given["slopes"] = sites, args[7:10]
        number = len(sites)
        return (
            np.ones(number, dtype=int),
            np.zeros(number),
            np.zeros(number, dtype=int),
            np.zeros(number, dtype=bool),
        )

    model._determine_solidifying_sites = freeze_all
    model._update_liquid_and_mushy_sites()
    status = cupy.asnumpy(model._solidification.super_set)
    model._clear_gpu_fields()

    assert len(given["sites"]) == 4
    for found, slope in zip(given["slopes"], slopes):
        np.testing.assert_allclose(found, slope, rtol=1e-6)
    # They froze where they are in the whole domain, and nothing else changed
    expected = np.full((12, 10, 8), 3)
    expected[4:6, 5, lowest + 1 : lowest + 3] = 0
    assert np.array_equal(status, expected)

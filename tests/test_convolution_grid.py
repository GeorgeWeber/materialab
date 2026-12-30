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


"""The grid of the convolution models: coordinates against interpolation of every point
in 3D, and the temperature of the nearest point outside of the Material."""

import numpy as np
import pytest
from materialite.models.convolution_grid import extend_sideways
from scipy.interpolate import RegularGridInterpolator

from materialite import Material


def interpolate_every_point(material, label, x_margins, y_margins):
    ids = [np.unique(material.extract(f"{axis}_id")) for axis in "xyz"]
    values = material.extract(label).reshape(material.dimensions)
    get_values = RegularGridInterpolator(
        ids, values, method="linear", bounds_error=False, fill_value=None
    )
    new_ids = [
        np.arange(old[0] - before, old[-1] + after + 1)
        for old, (before, after) in zip(ids, (x_margins, y_margins, (0, 0)))
    ]
    return get_values(np.stack(np.meshgrid(*new_ids, indexing="ij"), axis=-1))


@pytest.mark.parametrize("dimensions", [[6, 5, 4], [6, 5, 1], [2, 2, 2]])
@pytest.mark.parametrize("margins", [((0, 0), (0, 0)), ((3, 0), (1, 7))])
def test_grid_is_the_same_as_interpolating_every_point(dimensions, margins):
    material = Material(dimensions, origin=[1e-3, -2e-3, 5e-5], spacing=[5e-6] * 3)
    temperature = np.random.default_rng(0).uniform(300, 2000, material.num_points)
    material = material.create_fields({"temperature": temperature})

    x, y, z, temperature = extend_sideways(material, "temperature", *margins)

    values = material.extract("temperature").reshape(material.dimensions)
    assert np.array_equal(temperature, np.pad(values, (*margins, (0, 0)), mode="edge"))
    for label, values in {"x": x, "y": y, "z": z}.items():
        expected = interpolate_every_point(material, label, *margins)
        np.testing.assert_allclose(
            np.broadcast_to(values, expected.shape), expected, rtol=1e-12, atol=1e-18
        )


def test_grid_is_a_copy_of_the_temperature():
    material = Material([4, 4, 4], spacing=[5e-6] * 3)
    material = material.create_uniform_field("temperature", 300.0)
    *_, temperature = extend_sideways(material, "temperature", (0, 0), (0, 0))
    temperature[:] = 1000.0
    assert np.all(material.extract("temperature") == 300.0)

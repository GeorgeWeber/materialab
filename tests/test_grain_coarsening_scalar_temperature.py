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


"""GrainCoarseningModel on a temperature field that holds a Scalar."""

import numpy as np
import pytest
from materialite import Material
from materialite.models import GrainCoarseningModel, RosenthalSolidificationModel
from materialite.models.laser_path import LaserPath
from materialite.tensor import Scalar
from numpy.testing import assert_array_equal


@pytest.fixture
def material():
    material = Material(dimensions=[2, 2, 2], spacing=[3, 3, 3])
    spin_field = np.ones(8)
    spin_field[3] = 0
    return material.create_fields({"grain": spin_field})


def test_temperature_field_can_be_a_scalar(material):
    # RosenthalSolidificationModel leaves its temperature as a Scalar
    temperature = np.linspace(300.0, 1000.0, 8)
    as_array = material.create_fields({"temperature": temperature})
    as_scalar = material.create_fields({"temperature": Scalar(temperature)})

    model = GrainCoarseningModel(max_grain_id=1, num_flip_attempts=300, seed=12345)
    expected = model(as_array)
    new_material = model(as_scalar)

    assert_array_equal(new_material.extract("grain"), expected.extract("grain"))
    assert_array_equal(
        new_material.extract("temperature"), temperature.astype(np.float32)
    )


def test_temperature_scalar_reaches_the_mobility_relationship(material):
    temperature = np.linspace(300.0, 1000.0, 8)
    material = material.create_fields({"temperature": Scalar(temperature)})
    model = GrainCoarseningModel(
        num_flip_attempts=10,
        seed=1,
        temperature_mobility_relationship=lambda t: (t / 1000.0).astype(np.float32),
    )

    new_material = model(material)

    assert_array_equal(
        new_material.extract("mobility"), (temperature / 1000.0).astype(np.float32)
    )


def test_coarsening_runs_after_the_rosenthal_model():
    material = Material(dimensions=[20, 12, 8], spacing=[10e-6] * 3)
    grains = np.random.default_rng(0).integers(0, 50, material.num_points)
    material = material.create_fields({"grain": grains})
    path = LaserPath.single_line_scan(
        start=[25e-6, 60e-6, 70e-6],
        end=[175e-6, 60e-6, 70e-6],
        velocity=1.0,
        power=150.0,
    )
    after = material.run(RosenthalSolidificationModel(path, time_step_duration=1e-5))
    assert isinstance(after.extract("temperature"), Scalar)

    coarsened = after.run(GrainCoarseningModel(num_flip_attempts=1000, seed=0))

    assert coarsened.extract("grain").shape == (material.num_points,)
    assert_array_equal(
        coarsened.extract("temperature"),
        after.extract("temperature").components.astype(np.float32),
    )


def test_temperature_history_is_refused_with_a_reason(material):
    history = Scalar(np.ones((8, 3)), dims="pt")
    material = material.create_fields({"temperature": history})

    with pytest.raises(ValueError, match="one value per point"):
        GrainCoarseningModel(num_flip_attempts=10)(material)

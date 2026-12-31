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

import numpy as np
from materialite import Material
from materialite.hot_swap import HotSwap, RodgersSolidification
from materialite.models import (
    LaserPath,
    RosenthalTemperature,
    SolidificationConditions,
    SolidificationModel,
)
from materialite.models.shared_elements import share_elements
from materialite.models.solidification_conditions import ConditionsRecorder
from materialite.tensor import Orientation, Scalar, Vector
from numpy.testing import assert_array_equal


def growth_law(undercooling):
    return 1.09e-10 * np.maximum(undercooling, 0) ** 5.23


def make_track():
    material = Material(dimensions=[20, 16, 8], spacing=[5e-6] * 3)
    material = material.create_voronoi(
        num_regions=30, label="grain", rng=np.random.default_rng(0)
    )
    material = material.assign_random_orientations(
        region_label="grain", rng=np.random.default_rng(1)
    )
    path = LaserPath.single_line_scan(
        start=[-1e-4, 4e-5, 3.5e-5], end=[5e-4, 4e-5, 3.5e-5], velocity=0.5, power=20
    )
    return material, RosenthalTemperature(path, time_step=4e-6)


def count_objects(material, label):
    return len({id(element) for element in material.get_fields()[label]})


def test_points_get_the_elements_of_a_tensor():
    rng = np.random.default_rng(0)
    rows = np.array([2, 0, 2, 2, 1, 0])
    material = Material(dimensions=[6, 1, 1])
    tensors = [
        Scalar(rng.random(3), "p"),
        Scalar(rng.random((3, 4)), "pe"),
        Vector(rng.random((3, 3)), "p"),
        Orientation.random(3, rng),
    ]
    for tensor in tensors:
        shared = material.create_fields({"a": share_elements(tensor, rows)})
        own = material.create_fields({"a": tensor[rows]})
        assert count_objects(shared, "a") == 3 and count_objects(own, "a") == 6
        found, expected = shared.extract("a"), own.extract("a")
        assert type(found) is type(expected) and found.dims_str == expected.dims_str
        name = "rotation_matrix" if isinstance(tensor, Orientation) else "components"
        assert_array_equal(getattr(found, name), getattr(expected, name))
    assert share_elements(tensors[0], rows[:0]).shape == (0,)


def test_points_that_never_freeze_share_their_conditions():
    material, source = make_track()
    material = SolidificationConditions(source, liquidus_temperature=1609.0)(material)
    num_frozen = np.sum(np.isfinite(material.extract("front_speed")))
    assert 100 < num_frozen < material.num_points - 100
    for label in ("liquidus_time", "cooling_rate", "thermal_gradient"):
        assert count_objects(material, label) == num_frozen + 1


def test_points_of_a_grain_share_their_orientation():
    material, source = make_track()
    conditions = SolidificationConditions(source, liquidus_temperature=1609.0)(material)
    model = SolidificationModel(
        growth_law, site_density=1e16, nucleation_undercooling=5.0
    )
    grown = model(conditions)
    num_new = np.max(grown.extract("grain")) - np.max(material.extract("grain"))
    assert num_new > 5
    assert count_objects(grown, "orientation") <= count_objects(
        material, "orientation"
    ) + len(np.unique(grown.extract("grain")))
    swapped = HotSwap(source, 1609.0, RodgersSolidification(growth_law))(material)
    num_grains = len(np.unique(swapped.extract("grain")))
    assert count_objects(swapped, "orientation") == num_grains


def test_recorder_keeps_its_own_temperatures():
    # A source may write each temperature over the last one, and give any kind of array
    rng = np.random.default_rng(0)
    material = Material(dimensions=[6, 5, 4])
    history = 1609.0 + rng.normal(0, 100, (12, material.num_points))
    is_metal = rng.random(material.num_points) > 0.2
    results = []
    for kind in ("own", "same array", "every other value", "read-only"):
        recorder = ConditionsRecorder(material, 1609, is_metal)
        array = np.empty(2 * material.num_points)
        for step, temperature in enumerate(history):
            given = temperature.copy()
            if kind == "same array":
                given = array[: material.num_points]
                given[:] = temperature
            elif kind == "every other value":
                array[::2] = temperature
                given = array[::2]
            given.flags.writeable = kind != "read-only"
            recorder.follow(1e-3 * step, given)
        results.append(material.create_fields(recorder.get_fields()))
    assert np.max(results[0].extract("melt_count")) > 3
    assert np.all(results[0].extract("melt_count")[~is_metal] == 0)
    for label in ConditionsRecorder.FIELDS:
        first, *others = (material.extract(label) for material in results)
        for other in others:
            assert_array_equal(
                np.asarray(getattr(other, "components", other)),
                np.asarray(getattr(first, "components", first)),
            )

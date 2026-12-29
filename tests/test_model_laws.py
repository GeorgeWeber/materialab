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

"""check_model, on models that obey each law and on ones built to break it."""

import numpy as np
import pytest
from materialite.model_laws import TURN, check_model
from materialite.models import (
    DecoupledCrystalElasticity,
    GrainCoarseningModel,
    TaylorModel,
)

from materialite import (
    Material,
    Order2SymmetricTensor,
    Order4SymmetricTensor,
    Orientation,
)

SMALL = Material([8, 8, 8], spacing=[2.0, 2.0, 2.0])


def example():
    values = np.random.default_rng(1).random(SMALL.num_points)
    return SMALL.create_fields({"value": values})


def grid_of(material, name):
    return material.extract(name).reshape(material.dimensions)


def doubled(material):
    return material.create_fields({"twice": 2 * material.extract("value")})


def noisy(material):
    noise = np.random.default_rng().random(material.num_points)
    return material.create_fields({"twice": 2 * material.extract("value") + noise})


def forgets_other_fields(material):
    bare = Material(material.dimensions, material.origin, material.spacing)
    return bare.create_fields({"twice": 2 * material.extract("value")})


def uses_position(material):
    product = material.extract("x") * material.extract("value")
    return material.create_fields({"twice": product})


def only_looks_along_x(material):
    values = grid_of(material, "value")
    step = np.roll(values, 1, axis=0) - values
    return material.create_fields({"twice": step.ravel()})


def divides_a_total(material):
    share = material.extract("value") / material.num_points
    return material.create_fields({"twice": share})


def smooths_one_point(material):
    values = grid_of(material, "value")
    for axis in (0, 1, 2):
        values = (values + np.roll(values, 1, axis) + np.roll(values, -1, axis)) / 3
    return material.create_fields({"twice": values.ravel()})


@pytest.mark.parametrize(
    "model, law",
    [
        (noisy, "repeat"),
        (forgets_other_fields, "keeps_inputs"),
        (uses_position, "shift"),
        (only_looks_along_x, "turn"),
        (divides_a_total, "size"),
        (smooths_one_point, "grid"),
    ],
)
def test_broken_model_is_caught(model, law):
    report = check_model(model, example())
    assert law in report.failures, "\n" + str(report)


def test_good_model_passes_every_law():
    report = check_model(doubled, example(), models={"time": doubled})
    assert not report.failures, "\n" + str(report)
    assert not report.note
    report.assert_ok()


@pytest.mark.parametrize("per_step, passes", [(False, True), (True, False)])
def test_time_step(per_step, passes):
    def relax(steps):
        def run(material):
            values = material.extract("value")
            for _ in range(steps):
                # The broken one takes the same share each step, however long
                share = 0.1 if per_step else 1.0 / steps
                values = values * (1 - share)
            return material.create_fields({"value": values})

        return run

    report = check_model(
        relax(1000), example(), models={"time": relax(2000)}, skip=["grid"]
    )
    assert ("time" not in report.failures) == passes, "\n" + str(report)


def test_time_is_skipped_without_a_finer_model():
    assert check_model(doubled, example())["time"].status == "skipped"


def test_failure_names_a_smaller_example():
    report = check_model(uses_position, example(), skip=["turn", "size", "grid"])
    assert "4 x 4 x 4" in report["shift"].example
    with pytest.raises(AssertionError, match="shift"):
        report.assert_ok()


def test_your_own_law():
    def keeps_old_marks(material):
        hot = material.extract("value") > 0.5
        mark = np.where(hot, material.extract("mark"), 0)
        return material.create_fields({"mark": mark})

    def other_marks_where_hot(material):
        hot = material.extract("value") > 0.5
        return material.create_fields({"mark": material.extract("mark") + 7 * hot})

    material = example().create_uniform_field("mark", 3)
    report = check_model(
        keeps_old_marks, material, laws={"forgets": other_marks_where_hot}
    )
    assert report.failures == {"forgets"}, "\n" + str(report)


def test_model_that_breaks_on_a_change_has_failed():
    def built_for_one_size(material):
        if material.num_points != SMALL.num_points:
            raise IndexError("built for another material")
        return doubled(material)

    report = check_model(built_for_one_size, example())
    assert report.failures == {"size", "grid"}, "\n" + str(report)
    assert "IndexError" in report["size"].detail


def test_example_with_nothing_to_do_is_reported():
    report = check_model(lambda material: material, example())
    assert report.note.startswith("Warning")


def test_wrong_requests_are_refused():
    with pytest.raises(ValueError, match="unknown"):
        check_model(doubled, example(), skip=["speed"])
    with pytest.raises(ValueError, match="points it was given"):
        check_model(lambda m: m.crop_by_id(x=(0, 3)), example())


def grains():
    rng = np.random.default_rng(1)
    material = Material([12, 12, 12]).create_voronoi(
        num_regions=30, rng=rng, label="grain"
    )
    angles = rng.random((30, 3)) * [2 * np.pi, np.pi, 2 * np.pi]
    orientations = Orientation.from_euler_angles(angles)
    return material.create_fields(
        {"orientation": orientations[material.extract("grain")]}
    )


def test_random_model_is_compared_on_average():
    def flips(material):
        # Random numbers drawn in the order of the points, seeded from the material
        rng = np.random.default_rng(int(material.extract("seed")[0]))
        flipped = rng.random(material.num_points) < 0.3
        grain = material.extract("grain")
        return material.create_fields({"grain": np.where(flipped, grain + 1, grain)})

    report = check_model(flips, grains(), skip=["grid"])  # one point is one flip
    assert not report.failures, "\n" + str(report)
    assert report["size"].detail.startswith("on average")


def test_total_number_of_flips_is_caught():
    model = GrainCoarseningModel(num_flip_attempts=10000)
    report = check_model(model, grains(), skip=["grid", "shift", "turn"])
    assert {"repeat", "size"} <= report.failures, "\n" + str(report)


STRAIN = Order2SymmetricTensor([-0.005, -0.005, 0.01, 0, 0, 0])
HEXAGONAL = Order4SymmetricTensor.from_transverse_isotropic_constants(
    162e3, 92e3, 69e3, 181e3, 47e3
)


@pytest.mark.parametrize("model", [TaylorModel, DecoupledCrystalElasticity])
def test_stress_models_turn_when_their_load_does(model):
    material = grains().create_uniform_field("stiffness", HEXAGONAL)
    report = check_model(
        model(STRAIN), material, models={"turn": model(STRAIN.rotate(TURN))}
    )
    assert not report.failures, "\n" + str(report)
    assert check_model(model(STRAIN), material)["turn"].status == "FAIL"


def test_input_with_nan_is_seen_as_kept():
    values = example().extract("value")
    event = np.where(values > 0.5, values, np.nan)
    material = example().create_fields({"event": event})

    def doubles(material):
        return material.create_fields({"twice": 2 * material.extract("value")})

    report = check_model(doubles, material)
    assert report["keeps_inputs"].status == "pass"


def test_changed_input_is_seen_with_nan_or_other_types():
    from materialite.model_laws import _unchanged

    event = np.array([1.0, np.nan, 3.0])
    assert _unchanged(event, event.copy())
    assert not _unchanged(event, np.array([1.0, 0.0, 3.0]))
    assert not _unchanged(event, np.array([1.0, np.nan, 4.0]))
    assert _unchanged(np.array([1, 2]), np.array([1, 2]))
    assert _unchanged(np.array([1.0, 2.0]), np.array([1.0, 2.0], dtype=object))
    assert not _unchanged(np.array(["a", "b"]), np.array(["a", "c"]))


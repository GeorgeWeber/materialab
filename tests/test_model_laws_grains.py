"""check_model on grain models whose random numbers belong to a place."""

import numpy as np
from materialite.model_laws import check_model
from materialite.models import GrainCoarseningModel

from materialite import Material, reroll


def with_luck(material):
    # Each run of check_model has another seed
    luck = material.extract("seed") / 1000
    for axis in ("x_id", "y_id", "z_id"):
        luck = reroll(luck, material.extract(axis))
    return material.create_fields({"luck": luck})


def make_grains(material):
    material = with_luck(material).create_voronoi(material.num_points / 64)
    return material.remove_field("luck")


def grow_grains(material):
    model = GrainCoarseningModel(num_flip_attempts=5 * material.num_points)
    return with_luck(material).run(model).remove_field("luck")


def test_grain_size_in_points_breaks_only_the_grid_law():
    report = check_model(make_grains, Material([12, 12, 12]))
    assert report.failures == {"grid"}, "\n" + str(report)


def test_grain_growth_from_luck_is_compared_on_average():
    rng = np.random.default_rng(1)
    material = Material([12, 12, 12]).create_voronoi(
        num_regions=30, rng=rng, label="grain"
    )
    report = check_model(grow_grains, material, skip=["grid"])  # a sweep is per point
    assert not report.failures, "\n" + str(report)
    assert report["size"].detail.startswith("on average")

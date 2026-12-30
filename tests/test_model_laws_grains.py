"""check_model on grain models whose random numbers come from a seed."""

import numpy as np
from materialite.model_laws import check_model
from materialite.models import GrainCoarseningModel

from materialite import Material


def make_grains(material):
    rng = np.random.default_rng(0)
    return material.create_voronoi(material.num_points // 64, rng=rng)


def grow_grains(material):
    # Each run of check_model has another seed
    model = GrainCoarseningModel(
        num_flip_attempts=5 * material.num_points,
        seed=int(material.extract("seed")[0]),
    )
    return material.run(model)


def test_voronoi_grains_from_a_seed_break_the_turn_size_and_grid_laws():
    report = check_model(make_grains, Material([12, 12, 12]))
    assert report.failures == {"turn", "size", "grid"}, "\n" + str(report)


def test_grain_growth_is_compared_on_average():
    rng = np.random.default_rng(1)
    material = Material([12, 12, 12]).create_voronoi(
        num_regions=30, rng=rng, label="grain"
    )
    report = check_model(grow_grains, material, skip=["grid"])  # a sweep is per point
    assert not report.failures, "\n" + str(report)
    assert report["size"].detail.startswith("on average")

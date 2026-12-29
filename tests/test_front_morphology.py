"""FrontMorphology against fronts whose speed and gradient are set by hand."""

import warnings

import numpy as np
import pytest
from materialite import Material
from materialite.alloy import ALLOYS, constitutional_limit, growth_law
from materialite.model_laws import check_model
from materialite.models.front_morphology import (
    DENDRITIC,
    FAST,
    NOT_MELTED,
    SLOW,
    UNKNOWN,
    FrontMorphology,
    get_shares,
)
from materialite.tensor import Scalar, Vector
from numpy.testing import assert_allclose, assert_array_equal


def make_material(speeds, gradients, liquidus_times=None):
    """A row of points with the fields of SolidificationConditions set by hand."""
    speeds = np.asarray(speeds, dtype=float)
    gradients = np.asarray(gradients, dtype=float)
    material = Material(dimensions=[len(speeds), 1, 1])
    if liquidus_times is None:
        liquidus_times = np.where(np.isfinite(speeds), 1.0, np.nan)
    along_z = np.column_stack([np.zeros((len(speeds), 2)), gradients])
    return material.create_fields(
        {
            "front_speed": speeds,
            "thermal_gradient": Vector(along_z, "p"),
            "liquidus_time": Scalar(np.asarray(liquidus_times)[:, np.newaxis], "pe"),
        }
    )


def test_points_are_labeled_by_their_speed_against_the_two_limits():
    # The slow limit is 1e-10 m^2/(K s) times 1e6 K/m, or 1e-4 m/s. The fast one 0.2
    speeds = [np.nan, 5.0e-5, 1.0e-4, 0.01, 0.2, 0.21]
    material = make_material(speeds, np.full(6, 1.0e6))
    result = FrontMorphology(1.0e-10, 0.2)(material)
    expected = [NOT_MELTED, SLOW, DENDRITIC, DENDRITIC, DENDRITIC, FAST]
    assert_array_equal(result.extract("front_kind"), expected)


def test_slow_limit_rises_with_the_size_of_the_gradient():
    # The same speed, 1e-3 m/s, in gradients along other axes too
    gradients = np.array([[1.0e6, 0, 0], [0, -2.0e7, 0], [6.0e6, 0, 8.0e6]])
    material = make_material([1.0e-3] * 3, np.zeros(3)).create_fields(
        {"thermal_gradient": Vector(gradients, "p")}
    )
    result = FrontMorphology(1.0e-10, np.inf)(material)
    # Limits of 1e-4, 2e-3 and 1e-3 m/s. A speed at the limit is dendritic
    assert_array_equal(result.extract("front_kind"), [DENDRITIC, SLOW, DENDRITIC])


def test_melted_point_without_a_known_speed_is_unknown():
    material = make_material(
        [np.nan, np.nan, 0.01], [np.nan, np.nan, 1.0e6], [np.nan, 2.0, 1.0]
    )
    result = FrontMorphology(1.0e-10, 0.2)(material)
    assert_array_equal(result.extract("front_kind"), [NOT_MELTED, UNKNOWN, DENDRITIC])

    # Also a point that was liquid and never froze with known conditions
    counted = material.create_fields({"melt_count": [1, 1, 1]})
    result = FrontMorphology(1.0e-10, 0.2)(counted)
    assert_array_equal(result.extract("front_kind"), [UNKNOWN, UNKNOWN, DENDRITIC])


def test_shares_are_of_the_melted_points_and_add_up_to_one():
    speeds = [np.nan, np.nan, 5.0e-5, 0.01, 0.02, 0.03, 0.3, 0.4]
    material = make_material(speeds, np.full(8, 1.0e6))
    shares = get_shares(FrontMorphology(1.0e-10, 0.2)(material))
    assert shares == {
        "dendritic": 0.5,
        "slow": 1 / 6,
        "fast": 1 / 3,
        "unknown": 0.0,
        "num_melted": 6,
    }


def test_shares_of_a_material_that_did_not_melt_are_not_numbers():
    material = make_material([np.nan] * 3, [np.nan] * 3)
    shares = get_shares(FrontMorphology(1.0e-10, 0.2)(material))
    assert shares["num_melted"] == 0
    assert np.isnan(shares["fast"])


def test_grains_and_other_fields_are_left_as_they_were():
    material = make_material([0.01, 0.3], [1.0e6, 1.0e6]).create_fields(
        {"grain": [4, 7]}
    )
    result = FrontMorphology(1.0e-10, 0.2, label="kind")(material)
    assert set(result.get_fields()) == set(material.get_fields()) | {"kind"}
    assert_array_equal(result.extract("grain"), [4, 7])
    assert_allclose(result.extract("front_speed"), [0.01, 0.3])


def test_limits_of_an_alloy_are_those_of_its_module():
    alloy = ALLOYS["Ni-5Nb"]
    model = FrontMorphology.from_alloy(alloy, gradient=2.0e6)
    law = growth_law(alloy, 2.0e6)
    assert law.complete
    assert_allclose(model.fast_limit, law.top[1])
    # The constitutional limit is in proportion to the gradient
    for gradient in (1.0e5, 2.0e6, 1.0e7):
        assert_allclose(
            model.slow_limit_per_gradient * gradient,
            constitutional_limit(alloy, gradient),
            rtol=1e-12,
        )
    # G D k / (m (k - 1) c) for one solute
    expected = 3.0e-9 * 0.48 / (-10.5 * (0.48 - 1.0) * 5.0)
    assert_allclose(model.slow_limit_per_gradient, expected, rtol=1e-6)


def test_law_that_ends_with_its_table_gives_no_fast_limit():
    with pytest.warns(UserWarning, match="No point is labeled fast"):
        model = FrontMorphology.from_alloy(
            ALLOYS["Ni-5Nb"], gradient=2.0e6, speeds=(1.0e-6, 0.05)
        )
    assert model.fast_limit == np.inf


@pytest.mark.parametrize("limits", [(-1.0, 0.2), (1.0e-10, 0.0), (np.nan, 0.2)])
def test_limits_that_make_no_sense_are_refused(limits):
    with pytest.raises(ValueError, match="slow limit"):
        FrontMorphology(*limits)


def test_obeys_the_laws_of_a_model():
    rng = np.random.default_rng(0)
    material = Material(dimensions=[8, 8, 8])
    num_points = material.num_points
    # All points melted: on this branch the law "keeps_inputs" takes a NaN in an
    # input for a change of it
    speeds = rng.random(num_points)
    gradients = rng.normal(size=(num_points, 3)) * 1.0e9
    material = material.create_fields(
        {"front_speed": speeds, "thermal_gradient": Vector(gradients, "p")}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        report = check_model(FrontMorphology(1.0e-10, 0.5), material)
    report.assert_ok()

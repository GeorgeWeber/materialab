"""FrontMorphology against fronts whose speed and gradient are set by hand."""

import dataclasses
import warnings

import numpy as np
import pytest
from materialite import Material
from materialite.alloy import (
    ALLOYS,
    absolute_stability,
    constitutional_limit,
    growth_law,
)
from materialite.model_laws import check_model
from materialite.models import (
    LaserPath,
    RosenthalTemperature,
    SolidificationConditions,
)
from materialite.models.front_morphology import (
    BANDED,
    DENDRITIC,
    NOT_MELTED,
    PAST_LAW,
    PLANAR,
    SLOW,
    UNKNOWN,
    FrontMorphology,
    get_planar_front_temperature,
    get_planar_limit,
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
    # the growth law ends, above 0.3 dendrites end and above 1.5 m/s a planar front
    # is steady
    speeds = [np.nan, 5.0e-5, 1.0e-4, 0.01, 0.2, 0.21, 0.3, 0.31, 1.5, 1.6]
    material = make_material(speeds, np.full(10, 1.0e6))
    result = FrontMorphology(1.0e-10, 0.2, 0.3, 1.5)(material)
    expected = [NOT_MELTED, SLOW, DENDRITIC, DENDRITIC, DENDRITIC, PAST_LAW, PAST_LAW]
    assert_array_equal(result.extract("front_kind"), expected + [BANDED] * 2 + [PLANAR])


def test_without_the_upper_limits_every_fast_point_is_past_the_growth_law():
    material = make_material([0.01, 0.3, 50.0], np.full(3, 1.0e6))
    result = FrontMorphology(1.0e-10, 0.2)(material)
    assert_array_equal(result.extract("front_kind"), [DENDRITIC, PAST_LAW, PAST_LAW])
    result = FrontMorphology(1.0e-10, 0.2, 0.25)(material)
    assert_array_equal(result.extract("front_kind"), [DENDRITIC, BANDED, BANDED])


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


def test_point_is_melted_if_any_of_its_events_has_a_liquidus_time():
    # Two events for each point. The second point has only a second one, the third
    # only a first one, and the last was never liquid
    times = np.array([[1.0, 2.0], [np.nan, 2.0], [1.0, np.nan], [np.nan, np.nan]])
    material = make_material([np.nan] * 4, [np.nan] * 4).create_fields(
        {"liquidus_time": Scalar(times, "pe")}
    )
    result = FrontMorphology(1.0e-10, 0.2)(material)
    assert_array_equal(result.extract("front_kind"), [UNKNOWN] * 3 + [NOT_MELTED])


def test_point_that_was_liquid_again_after_its_last_known_event_is_unknown():
    # Both points froze fast once. The second melted again and has no event for it:
    # its speed is that of the earlier solidification
    times = np.array([[1.0, 2.0], [1.0, np.nan]])
    material = make_material([0.3, 0.3], [1.0e6, 1.0e6]).create_fields(
        {"liquidus_time": Scalar(times, "pe"), "melt_count": [2, 2]}
    )
    result = FrontMorphology(1.0e-10, 0.2)(material)
    assert_array_equal(result.extract("front_kind"), [PAST_LAW, UNKNOWN])


def test_point_whose_earlier_freeze_was_a_jump_keeps_the_label_of_its_last_one():
    # Liquid twice. The first point froze in a jump first, which leaves no liquidus
    # time, and then with known conditions. The second froze in a jump the last
    # time. The third was liquid a third time, with no event for it at all
    times = np.array([[np.nan, 2.0], [1.0, np.nan], [1.0, 2.0]])
    material = make_material([0.3] * 3, [1.0e6] * 3).create_fields(
        {"liquidus_time": Scalar(times, "pe"), "melt_count": [2, 2, 3]}
    )
    result = FrontMorphology(1.0e-10, 0.2)(material)
    assert_array_equal(result.extract("front_kind"), [PAST_LAW, UNKNOWN, UNKNOWN])


def test_labels_of_a_track_that_ends_and_is_scanned_again_are_those_of_its_speeds():
    # The first track ends inside the Material, so that points freeze in a jump.
    # The second runs back over it and on. Every point with a speed for its last
    # solidification has a label
    spacing = 10.0e-6
    material = Material(dimensions=[30, 13, 8], spacing=[spacing] * 3)
    top = 7 * spacing
    segments = [
        {"start": [-1.0e-3, 60.0e-6, top], "end": [0.2e-3, 60.0e-6, top]},
        {"start": [1.5e-3, 60.0e-6, top], "end": [-1.0e-3, 60.0e-6, top]},
    ]
    for segment in segments:
        segment |= {"velocity": 0.5, "power": 150.0, "time_delay": 1.0e-3}
    source = RosenthalTemperature(LaserPath.from_segments(segments), 5.0e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        conditions = SolidificationConditions(source, liquidus_temperature=1609.0)(
            material
        )
    kind = np.asarray(FrontMorphology(1.0e-10, 0.3)(conditions).extract("front_kind"))
    times = np.asarray(conditions.extract("liquidus_time").components)
    twice = np.asarray(conditions.extract("melt_count")) == 2
    jumped_first = twice & np.isnan(times[:, 0]) & np.isfinite(times[:, -1])
    assert np.sum(jumped_first) > 20
    speed = np.asarray(conditions.extract("front_speed"))
    assert np.all(np.isfinite(speed[jumped_first]))
    assert np.all(np.isin(kind[jumped_first], [DENDRITIC, PAST_LAW]))


def test_label_is_that_of_the_last_solidification():
    # A fast track, and then a slow one along the same line that melts deeper
    spacing = 10.0e-6
    material = Material(dimensions=[24, 13, 8], spacing=[spacing] * 3)
    top = 7 * spacing

    def track(velocity, delay=0.0):
        return {
            "start": [-1.0e-3, 60.0e-6, top],
            "end": [1.5e-3, 60.0e-6, top],
            "velocity": velocity,
            "power": 150.0,
            "time_delay": delay,
        }

    def get_kinds(segments):
        source = RosenthalTemperature(LaserPath.from_segments(segments), 5.0e-6)
        conditions = SolidificationConditions(source, liquidus_temperature=1609.0)
        result = FrontMorphology(1.0e-10, 0.3)(conditions(material))
        return np.asarray(result.extract("front_kind"))

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        first = get_kinds([track(1.0)])
        both = get_kinds([track(1.0), track(0.25, delay=1.0e-3)])
    assert np.sum(first == PAST_LAW) > 20
    # No front of the second track is faster than its 0.25 m/s
    assert np.all(both[first != NOT_MELTED] == DENDRITIC)


def test_shares_are_of_the_points_with_a_known_label_and_add_up_to_one():
    speeds = [np.nan, np.nan, 5.0e-5, 0.01, 0.02, 0.03, 0.3, 2.0]
    material = make_material(speeds, np.full(8, 1.0e6))
    shares = get_shares(FrontMorphology(1.0e-10, 0.2, 0.2, 1.0)(material))
    assert shares == {
        "dendritic": 0.5,
        "slow": 1 / 6,
        "past the growth law": 0.0,
        "banding possible": 1 / 6,
        "fast planar": 1 / 6,
        "unknown": 0.0,
        "num_melted": 6,
        "num_known": 6,
    }


def test_unknown_points_are_left_out_of_the_shares_with_a_warning():
    speeds = [0.01, 0.3, 0.3, np.nan, np.nan]
    material = make_material(speeds, np.full(5, 1.0e6), np.ones(5))
    result = FrontMorphology(1.0e-10, 0.2)(material)
    with pytest.warns(UserWarning, match="40% of the melted points"):
        shares = get_shares(result)
    assert_allclose(shares["past the growth law"], 2 / 3)
    assert_allclose(shares["unknown"], 0.4)
    assert (shares["num_melted"], shares["num_known"]) == (5, 3)


def test_few_unknown_points_give_no_warning():
    speeds = [0.01] * 19 + [np.nan]
    material = make_material(speeds, np.full(20, 1.0e6), np.ones(20))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        shares = get_shares(FrontMorphology(1.0e-10, 0.2)(material))
    assert_allclose(shares["unknown"], 0.05)


def test_shares_of_a_material_that_did_not_melt_are_not_numbers():
    material = make_material([np.nan] * 3, [np.nan] * 3)
    shares = get_shares(FrontMorphology(1.0e-10, 0.2)(material))
    assert shares["num_melted"] == 0
    assert np.isnan(shares["dendritic"]) and np.isnan(shares["unknown"])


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
    assert_allclose(model.banding_limit, absolute_stability(alloy))
    assert_allclose(model.planar_limit, get_planar_limit(alloy))
    assert model.fast_limit < model.banding_limit < model.planar_limit
    assert model.label == "front_kind"


def test_limits_of_an_alloy_use_its_gradient_label_and_options():
    # The end of the growth law of this alloy depends on the gradient
    alloy = ALLOYS["Ni-22.2Mo-2.8Al"]
    low = FrontMorphology.from_alloy(alloy, gradient=1.0e6, label="kind")
    high = FrontMorphology.from_alloy(alloy, gradient=3.0e7)
    assert low.label == "kind"
    assert_allclose(low.fast_limit, growth_law(alloy, 1.0e6).top[1])
    assert_allclose(high.fast_limit, growth_law(alloy, 3.0e7).top[1])
    assert high.fast_limit < 0.8 * low.fast_limit
    without_drag = FrontMorphology.from_alloy(alloy, gradient=1.0e6, drag=0.0)
    assert_allclose(without_drag.fast_limit, growth_law(alloy, 1.0e6, drag=0.0).top[1])
    assert_allclose(without_drag.banding_limit, absolute_stability(alloy, drag=0.0))
    assert without_drag.banding_limit != low.banding_limit
    assert_allclose(without_drag.planar_limit, get_planar_limit(alloy, drag=0.0))
    assert without_drag.planar_limit < 0.7 * low.planar_limit


def test_limits_of_an_alloy_without_trapping_have_no_range_of_banding():
    alloy = ALLOYS["Ni-5Nb"]
    model = FrontMorphology.from_alloy(alloy, gradient=1.0e7, trapping=False)
    assert_allclose(model.fast_limit, growth_law(alloy, 1.0e7, trapping=False).top[1])
    assert_allclose(model.banding_limit, absolute_stability(alloy, trapping=False))
    assert_allclose(model.banding_limit, 0.974, rtol=0.01)
    assert model.banding_limit > 2 * absolute_stability(alloy)
    assert model.planar_limit == model.banding_limit


def test_planar_front_is_at_the_solidus_when_slow_and_hottest_at_the_planar_limit():
    alloy = ALLOYS["Ni-5Nb"]
    solute = alloy.solutes[0]
    # At rest: the liquid at the front has the content of the alloy divided by k
    solidus = alloy.solvent_melting + solute.slope * solute.content / solute.k
    assert_allclose(get_planar_front_temperature(alloy, 1.0e-9), solidus, atol=1e-3)

    limit = get_planar_limit(alloy)
    assert_allclose(limit, 2.96, rtol=0.01)
    at_limit = get_planar_front_temperature(alloy, limit)
    assert solidus < at_limit < alloy.liquidus
    for speed in (0.5 * limit, 0.95 * limit, 1.05 * limit, 2.0 * limit):
        assert get_planar_front_temperature(alloy, speed) < at_limit
    # Above absolute stability, and above the end of dendrite tips
    assert limit > absolute_stability(alloy) > growth_law(alloy, 1.0e7).top[1]


def test_planar_limit_falls_with_the_trapping_speed_and_needs_attachment_kinetics():
    alloy = ALLOYS["Ni-5Nb"]
    slow = dataclasses.replace(alloy.solutes[0], trapping_speed=0.23)
    assert_allclose(
        get_planar_limit(dataclasses.replace(alloy, solutes=(slow,))), 1.91, rtol=0.01
    )
    # Without undercooling of attachment the front only gets hotter with speed
    ideal = dataclasses.replace(alloy, kinetic_coefficient=np.inf)
    assert get_planar_limit(ideal) == np.inf
    speeds = np.logspace(-3, 2, 30)
    assert np.all(np.diff(get_planar_front_temperature(ideal, speeds)) > 0)


def test_law_that_ends_with_its_table_gives_no_fast_limit():
    with pytest.warns(UserWarning, match="No point is labeled as above it"):
        model = FrontMorphology.from_alloy(
            ALLOYS["Ni-5Nb"], gradient=2.0e6, speeds=(1.0e-6, 0.05)
        )
    assert model.fast_limit == np.inf


@pytest.mark.parametrize("limits", [(-1.0, 0.2), (1.0e-10, 0.0), (np.nan, 0.2)])
def test_limits_that_make_no_sense_are_refused(limits):
    with pytest.raises(ValueError, match="slow limit"):
        FrontMorphology(*limits)


@pytest.mark.parametrize(
    "limits", [(0.1, 1.0), (np.nan, 1.0), (0.3, 0.25), (0.3, np.nan)]
)
def test_upper_limits_out_of_order_are_refused(limits):
    with pytest.raises(ValueError, match="banding limit"):
        FrontMorphology(1.0e-10, 0.2, *limits)


def test_planar_limit_is_found_more_finely_than_its_first_grid():
    # The first grid has steps of 0.6 % in speed
    alloy = ALLOYS["Ni-5Nb"]
    for drag in (None, 0.0, 0.3):
        limit = get_planar_limit(alloy, drag)
        at_limit = get_planar_front_temperature(alloy, limit, drag)
        for factor in (0.9995, 1.0005):
            assert get_planar_front_temperature(alloy, factor * limit, drag) < at_limit


def test_planar_limit_moves_with_the_kinetic_coefficient():
    alloy = ALLOYS["Ni-5Nb"]
    half = dataclasses.replace(alloy, kinetic_coefficient=0.35)
    double = dataclasses.replace(alloy, kinetic_coefficient=1.4)
    assert_allclose(get_planar_limit(half), 1.97, rtol=0.01)
    assert_allclose(get_planar_limit(double), 4.37, rtol=0.01)


def test_planar_front_temperature_agrees_with_the_diffusivity_at_that_temperature():
    # With an activation energy, the diffusivity, and with it the trapping, depends
    # on the temperature of the front, which depends on the trapping
    alloy = ALLOYS["Ni-5Nb"]
    solute = dataclasses.replace(
        alloy.solutes[0], activation=2.0e5, trapping_speed=None
    )
    alloy = dataclasses.replace(alloy, solutes=(solute,))
    speed = 0.5
    temperature = float(get_planar_front_temperature(alloy, speed))
    diffusivity = solute.get_diffusivity(temperature)
    limit = 0.207 * np.log(1.0 / solute.k) / (1.0 - solute.k)
    limit = limit * diffusivity / alloy.interface_width
    k = (solute.k + speed / limit) / (1.0 + speed / limit)
    drag = 24.0 / 35.0
    change = 1.0 - k + (k + (1.0 - k) * drag) * np.log(k / solute.k)
    slope = solute.slope * change / (1.0 - solute.k)
    expected = alloy.solvent_melting + slope * solute.content / k
    expected -= speed / alloy.kinetic_coefficient
    assert_allclose(temperature, expected, atol=1.0e-6)
    # And it is not the temperature with the diffusivity at the liquidus
    at_liquidus = solute.get_diffusivity(alloy.liquidus)
    assert abs(diffusivity / at_liquidus - 1.0) > 0.05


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
        report = check_model(FrontMorphology(1.0e-10, 0.5, 0.7, 0.9), material)
    report.assert_ok()

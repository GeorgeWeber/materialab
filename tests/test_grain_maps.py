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

import time
import warnings
from functools import partial

import numba
import numpy as np
import pandas as pd
import pytest
from test_grain_boxes import freeze_upwards, growth_law, make_box

from materialite import Material
from materialite.core_sample import (
    GrainBox,
    GrainMaps,
    get_conditions,
    measure_grains,
    pick_spots,
)
from materialite.core_sample.boxes import CONDITIONS
from materialite.core_sample.grain_maps import FORMS, QUANTITIES
from materialite.models import SolidificationModel
from materialite.tensor import Vector

SPACING = np.array([50e-6, 50e-6, 40e-6])
DENSITIES = 1e14, 3e14, 1e15
LOW = np.array([6.6, -1.5, 10.0, 500.0])
HIGH = np.array([7.1, -1.0, 40.0, 1200.0])
LINEAR = dict.fromkeys(QUANTITIES, "linear")
DENSITY_ONLY = dict.fromkeys(QUANTITIES, "density")


def get_truth(conditions, density, curved=False):
    """Made-up rules: a power law for the width, and all inputs for the others."""
    gradient, speed, tilt, preheat = np.asarray(conditions, dtype=float).T
    width = 1e-5 * (density / 3e14) ** -0.25 * 10 ** (-0.6 * (gradient - 6.85))
    elongation = np.exp(0.3 + 0.02 * (tilt - 25) + 1e-3 * (preheat - 850))
    texture = 0.4 - 0.015 * (tilt - 25) + 5e-4 * (preheat - 850)
    if curved:
        texture = 0.3 * np.sin((tilt - 10) / 30 * 2 * np.pi)
    return width, elongation, texture


def make_table(
    builds=4,
    boxes=6,
    box_error=0.02,
    row_error=0.01,
    seed=0,
    curved=False,
    build_error=0.0,
):
    random = np.random.default_rng(seed)
    rows = []
    for build in range(builds):
        of_build = build_error * random.normal(size=3)
        for box in range(boxes):
            conditions = LOW + random.random(4) * (HIGH - LOW)
            shift = of_build + box_error * random.normal(size=3)
            for density in DENSITIES:
                truth = np.array(get_truth(conditions, density, curved))
                errors = shift + row_error * random.normal(size=3)
                truth = np.append(truth[:2] * np.exp(errors[:2]), truth[2] + errors[2])
                values = dict(zip(QUANTITIES, truth))
                rows.append(
                    {
                        "build": str(build),
                        "box": box,
                        "site_density": density,
                        **dict(zip(CONDITIONS, conditions)),
                        **values,
                        "is_settled": True,
                    }
                )
    return pd.DataFrame(rows)


def make_part(dimensions=(12, 12, 10), low=LOW, high=HIGH, seed=1):
    """Conditions that change slowly over a part."""
    part = Material(dimensions=dimensions, spacing=SPACING, origin=SPACING / 2)
    x, y, z = np.asarray(part.extract(["x", "y", "z"]), dtype=float).T
    x, y, z = [(each - each.min()) / np.ptp(each) for each in (x, y, z)]
    shares = np.column_stack([x, y, z, (x + y) / 2])
    gradient, speed, tilt, preheat = (low + shares * (high - low)).T
    tilt = np.radians(tilt)
    vectors = np.column_stack([np.sin(tilt), 0 * tilt, np.cos(tilt)])
    return part.create_fields(
        {
            "thermal_gradient": Vector(10 ** gradient[:, None] * vectors, "p"),
            "front_speed": 10**speed,
            "preheat": preheat,
        }
    )


def read_conditions(part):
    conditions = get_conditions(part)
    return np.column_stack([conditions[label] for label in CONDITIONS])


@pytest.fixture(scope="module")
def maps():
    return GrainMaps(make_table(), 3e14)


def test_maps_give_the_rule_behind_the_boxes(maps):
    part = make_part()
    result = maps.run(part)

    width, elongation, texture = get_truth(read_conditions(part), 3e14)
    np.testing.assert_allclose(result.extract("grain_width"), width, rtol=0.05)
    np.testing.assert_allclose(
        result.extract("grain_elongation"), elongation, rtol=0.05
    )
    np.testing.assert_allclose(result.extract("grain_texture"), texture, atol=0.05)
    np.testing.assert_array_equal(result.extract("grain_site_density"), 3e14)
    # All but some corners
    assert result.extract("is_like_boxes").mean() > 0.95


def test_the_simplest_form_that_is_good_enough_is_used(maps):
    assert maps.forms == {
        "width": "power law",
        "elongation": "linear",
        "texture": "linear",
    }
    assert list(maps.scores.columns) == list(FORMS)
    scores = maps.scores.loc["texture"]
    assert scores["linear"] < 0.3 * scores["power law"]
    # No better than the error that each box has
    assert 0.015 < scores["linear"] < 0.035


def test_a_curved_rule_needs_the_smooth_form():
    table = make_table(builds=5, boxes=12, curved=True)
    maps = GrainMaps(table, 3e14)
    assert maps.forms["texture"] == "smooth"
    assert (
        maps.scores.loc["texture", "smooth"]
        < 0.4 * maps.scores.loc["texture", "linear"]
    )


def test_forms_can_be_chosen():
    maps = GrainMaps(make_table(), 3e14, forms={"width": "density"})
    assert maps.forms["width"] == "density"
    width = maps.run(make_part()).extract("grain_width")
    np.testing.assert_allclose(width, width[0])
    with pytest.raises(ValueError, match="forms must give"):
        GrainMaps(make_table(), 3e14, forms={"width": "cubic"})


def test_errors_say_how_far_new_boxes_are_off():
    ratios = []
    for seed in range(6):
        maps = GrainMaps(make_table(seed=seed), 3e14)
        new = make_table(builds=10, seed=100 + seed)
        new = new[new["site_density"] == 3e14]
        values = new[list(CONDITIONS)].to_numpy()
        for name in ("elongation", "texture"):
            guess, error = maps._predict(name, values, 3e14)
            truth = new[name] if name == "texture" else np.log(new[name])
            ratios.append((guess - truth) / error)
    assert 0.75 < np.sqrt(np.mean(np.square(ratios))) < 1.25


@pytest.mark.parametrize("builds", [2, 5])
def test_errors_are_larger_where_builds_differ(builds):
    """In a way that the conditions do not show. Boxes of the same build look alike, so only
    a test on builds left out finds it."""
    factors, ratios = [], []
    for seed in range(6):
        table = make_table(builds, boxes=8, seed=seed, build_error=0.15)
        maps = GrainMaps(table, 3e14, LINEAR)
        new = make_table(20, boxes=2, seed=50 + seed, build_error=0.15)
        new = new[new["site_density"] == 3e14]
        values = new[list(CONDITIONS)].to_numpy()
        guess, error = maps._predict("texture", values, 3e14)
        ratios.append((guess - new["texture"]) / error)
        fit = maps._fits["texture"]
        factors.append(fit.factor)
        np.testing.assert_allclose(
            error, fit.factor * fit.predict(maps._fill("linear", values))[1]
        )
    assert np.median(factors) > 1.3
    size = np.sqrt(np.mean(np.square(ratios)))
    without = np.sqrt(np.mean(np.square(ratios) * np.square(factors)[:, None]))
    assert size < 0.8 * without
    if builds == 5:
        assert 0.6 < size < 1.4


def test_boxes_with_the_same_number_are_refused():
    table, more = make_table(), make_table(seed=9)
    with pytest.raises(ValueError, match="Box 0 of build '0' has more than one set"):
        GrainMaps(pd.concat([table, more]), 3e14)
    # The same boxes with another density are fine, and so are other numbers
    more["box"] += 6
    maps = GrainMaps(pd.concat([table, more]), 3e14, LINEAR)
    assert len(np.unique(maps._boxes)) == 48


@pytest.mark.parametrize("boxes", [4, 5, 6, 12, 20])
@pytest.mark.parametrize("scatter", [0, 1e-4, 1e-2])
def test_combinations_that_no_box_has_are_marked(boxes, scatter):
    """Tilt and preheat only rise together in the boxes, some with no scatter at all."""
    table = make_table(builds=1, boxes=boxes, seed=boxes)
    share = (table["tilt"] - LOW[2]) / (HIGH[2] - LOW[2])
    share += scatter * np.random.default_rng(0).normal(size=boxes)[table["box"]]
    table["preheat"] = LOW[3] + share * (HIGH[3] - LOW[3])
    maps = GrainMaps(table, 3e14, DENSITY_ONLY)
    low, high = maps._range
    middle = table[list(CONDITIONS)].mean().to_numpy()
    corner = middle.copy()
    corner[2:] = low[2], high[3]

    # One spot of the same conditions everywhere
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        marks = [
            maps.run(make_part((3, 3, 3), low=each, high=each)).extract("is_like_boxes")
            for each in (middle, corner)
        ]
    assert marks[0].all()
    assert not marks[1].any()


@pytest.mark.parametrize("boxes", [5, 6, 12, 20])
def test_few_boxes_do_not_mark_everything(boxes):
    """How much more is marked than by the range of each condition alone, in a part whose
    boxes are where pick_spots puts them."""
    part = make_part((16, 16, 10))
    spots = pick_spots(part, boxes, layers=(0, 4, 0))
    values = read_conditions(part)
    positions = np.asarray(part.extract(["x", "y", "z"]), dtype=float)
    points = [np.argmin(np.sum((positions - spot) ** 2, axis=1)) for spot in spots]
    table = make_table(1, boxes)
    table[list(CONDITIONS)] = values[points][table["box"]]
    maps = GrainMaps(table, 3e14, DENSITY_ONLY)

    margin = 0.1 * (maps._range[1] - maps._range[0])
    is_in_range = np.all(
        (values >= maps._range[0] - margin) & (values <= maps._range[1] + margin),
        axis=1,
    )
    is_like = maps.run(part).extract("is_like_boxes").astype(bool)
    assert np.all(is_in_range[is_like])
    assert np.mean(is_in_range & ~is_like) < 0.1


def test_the_conditions_are_over_the_measured_layers():
    part = make_part()
    table = make_table().assign(measured_layers=2)
    maps = GrainMaps(table, 3e14)
    conditions = get_conditions(part, layers=2)
    np.testing.assert_array_equal(maps._read(part)[0][:, 2], conditions["tilt"])
    table.loc[0, "measured_layers"] = 4
    with pytest.raises(ValueError, match="same number of measured layers"):
        GrainMaps(table, 3e14)


def test_a_width_that_two_densities_give_is_refused(maps, monkeypatch):
    def turn(name, values, density):
        width = 1e-5 * (1 + np.log10(density / 3e14) ** 2)
        return np.full(len(values), np.log(width)), None

    monkeypatch.setattr(maps, "_predict", turn)
    with pytest.raises(ValueError, match="more than one density"):
        maps.find_site_density(make_part(), 1.1e-5)


class FakeBox:
    """A box whose grains have the measures that are given, one after the other."""

    measured_layers = 4

    def __init__(self, *measures):
        self.conditions = dict(zip(CONDITIONS, LOW))
        self.measures = list(measures)

    def grow(self, model, seed, start_width):
        return None

    def measure(self, grown, **labels):
        width, elongation = self.measures.pop(0)
        return {"width": width, "elongation": elongation, "texture": 0.0}


@pytest.mark.parametrize(
    "pairs, expected",
    [
        ([[(1, 2), (1.05, 2.1)], [(1, 2), (0.95, 1.9)]], [True, True]),
        # Opposite differences do not cancel
        ([[(1, 2), (1.3, 2)], [(1.3, 2), (1, 2)]], [False, False]),
        # One box alone among many
        ([[(1, 2), (1.6, 2)]] + [[(1, 2), (1, 2)]] * 9, [False] + [True] * 9),
        # Grains that go all the way through the box
        ([[(1, np.inf), (1, np.inf)]], [False]),
        # One such box does not count against the others
        ([[(1, 2), (1, 2)], [(1, np.inf), (1, 2)]], [True, False]),
    ],
)
def test_grains_have_settled_when_both_starts_agree(pairs, expected):
    model = SolidificationModel(
        lambda undercooling: undercooling, 0.5, site_density=1e15,
        nucleation_undercooling=5.0,
    )  # fmt: skip
    boxes = [FakeBox(*pair) for pair in pairs]
    table = measure_grains(boxes, model, first_number=3)
    np.testing.assert_array_equal(table["is_settled"], np.repeat(expected, 2))
    np.testing.assert_array_equal(table["box"], 3 + np.repeat(range(len(pairs)), 2))


def test_errors_grow_away_from_the_boxes(maps):
    part = make_part(low=LOW, high=HIGH + 2 * (HIGH - LOW))
    with pytest.warns(UserWarning, match="outside those of the boxes"):
        result = maps.run(part)
    is_like = result.extract("is_like_boxes").astype(bool)
    error = result.extract("grain_texture_error")
    assert 0 < is_like.mean() < 0.5
    assert error[~is_like].mean() > 1.3 * error[is_like].mean()


def test_powder_has_no_grains(maps):
    part = make_part()
    speed = part.extract("front_speed").copy()
    speed[:300] = np.nan
    result = maps.run(part.create_fields({"front_speed": speed}))
    for name in ("width", "elongation", "texture", "width_error", "site_density"):
        np.testing.assert_array_equal(
            np.isnan(result.extract(f"grain_{name}")), np.isnan(speed)
        )
    assert not result.extract("is_like_boxes")[:300].any()


def test_site_density_changes_the_width():
    table, part = make_table(), make_part()
    few, many = [GrainMaps(table, density).run(part) for density in (1e14, 1e15)]
    ratio = few.extract("grain_width") / many.extract("grain_width")
    np.testing.assert_allclose(ratio, 10**0.25, rtol=0.03)


def test_site_density_from_a_measured_width(maps):
    part = make_part()
    width, *_ = get_truth(read_conditions(part), 5e14)
    where = part.extract("x") < 2e-4
    measured = 1 / np.mean(1 / width[where])
    density = maps.find_site_density(part, measured, where)
    np.testing.assert_allclose(density, 5e14, rtol=0.15)
    with pytest.raises(ValueError, match="only have widths"):
        maps.find_site_density(part, 1e-3)


def test_a_single_site_density_is_enough():
    table = make_table()
    table = table[table["site_density"] == 3e14]
    result = GrainMaps(table, 3e14).run(make_part())
    truth = get_truth(read_conditions(make_part()), 3e14)[2]
    np.testing.assert_allclose(result.extract("grain_texture"), truth, atol=0.07)
    with pytest.raises(ValueError, match="must be from 3e\\+14 to 3e\\+14"):
        GrainMaps(table, 1e14)


def test_boxes_that_have_not_settled_are_left_out():
    table = make_table()
    is_lowest = table["site_density"] == 1e14
    table.loc[is_lowest, "is_settled"] = False
    table.loc[is_lowest, "width"] = 1.0
    with pytest.warns(UserWarning, match="24 of 72 rows are left out.*1e\\+14 per"):
        maps = GrainMaps(table, 3e14)
    assert np.nanmax(maps.run(make_part()).extract("grain_width")) < 3e-5
    with pytest.raises(ValueError, match="must be from 3e\\+14 to 1e\\+15"):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            GrainMaps(table, 1e14)


def test_next_spots_are_where_boxes_are_missing():
    table = make_table(builds=4, boxes=6)
    # No box where the gradient, and so x, is in the upper half
    middle = (LOW + HIGH) / 2
    table = table[table["log_gradient"] < middle[0]]
    maps = GrainMaps(table, 3e14)
    part = make_part()
    first = maps.next_spots(part, 1, 2e-4, (2, 2, 2))
    spots = maps.next_spots(part, 3, 2e-4, (2, 2, 2))
    np.testing.assert_array_equal(first[0], spots[0])
    assert spots[0, 0] > 4e-4
    for a, b in ((0, 1), (0, 2), (1, 2)):
        apart = np.abs(spots[a] - spots[b])
        assert np.any(apart > 0.999 * np.array([2e-4, 2e-4, 2.4e-4]))
    with pytest.raises(ValueError, match="only room for"):
        maps.next_spots(part, 20, 5e-4, (2, 2, 2))
    layer = np.rint(spots[:, 2] / SPACING[2] - 0.5)
    assert np.all((layer >= 2) & (layer <= 6))


def test_a_box_at_the_next_spot_helps_more_than_most():
    table = make_table(builds=3, boxes=3)
    part = make_part()
    maps = GrainMaps(table, 3e14, LINEAR)
    conditions, positions = read_conditions(part), part.extract(["x", "y", "z"])

    def get_error(spot):
        """Mean variance over the part with one more box."""
        point = np.argmin(np.sum((np.asarray(positions) - spot) ** 2, axis=1))
        total = 0
        for name, fit in maps._fits.items():
            row = [*conditions[point], np.log10(3e14)]
            more = type(fit).__new__(type(fit))
            more.__dict__.update(fit.__dict__)
            more._x = np.vstack([fit._x, fit._scale(np.array([row]))])
            more.boxes = np.append(fit.boxes, 99)
            more._factor = np.linalg.inv(more._get_matrix(fit._settings))
            x = fit._scale(maps._fill("linear", conditions))
            shared = fit._get_shared(x, more._x, fit._settings)
            total += np.mean(
                100 * (1 + np.sum(x**2, axis=1))
                - np.sum(shared @ more._factor * shared, axis=1)
            )
        return total

    layers = 0, 1, 0
    best = get_error(maps.next_spots(part, 1, layers=layers)[0])
    random = np.random.default_rng(3)
    others = [
        get_error(np.asarray(positions)[n]) for n in random.integers(1440, size=40)
    ]
    assert best < np.percentile(others, 10)


def test_tables_are_checked():
    table = make_table()
    with pytest.raises(ValueError, match="has no tilt"):
        GrainMaps(table.drop(columns="tilt"), 3e14)
    with pytest.raises(ValueError, match="four or more spots"):
        GrainMaps(table[(table["build"] == "0") & (table["box"] < 3)], 3e14)
    with pytest.raises(ValueError, match="above zero"):
        GrainMaps(table, 0.0)
    with pytest.raises(ValueError, match="not finite"):
        GrainMaps(table.assign(elongation=np.inf), 3e14)
    table["is_settled"] = False
    with pytest.raises(ValueError, match="In no box"):
        GrainMaps(table, 3e14)


class Recorder:
    """In place of a box: gives what it was asked for, or fails for one of the seeds."""

    conditions, measured_layers = dict(zip(CONDITIONS, [8.0, 0.0, 0.1, 400.0])), 4

    def __init__(self, folder=None, bad_seed=None):
        self.folder, self.bad_seed = folder, bad_seed

    def grow(self, model, seed, start_width):
        if self.folder is not None:
            (self.folder / f"{model.site_density:.0f}_{seed}").touch()
            time.sleep(1.5 if seed == self.bad_seed else 0.3)
        if seed == self.bad_seed:
            raise ArithmeticError("a bad seed")
        warnings.warn(f"seed {seed} is done")
        return seed, start_width

    def measure(self, grown, **labels):
        found = {"seed": grown[0], "start_width": grown[1]}
        found.update(num_threads=numba.get_num_threads())
        return {"width": 1.0, "elongation": 1.0, **found}


@pytest.mark.parametrize("num_processes", [1, 2, 1000])
def test_each_simulation_has_its_seed_and_width_and_share_of_the_threads(num_processes):
    model = SolidificationModel(growth_law, nucleation_undercooling=5.0)
    boxes, densities = [Recorder()] * 2, [2.65e14, 16 * 2.65e14]
    with pytest.warns(UserWarning, match="seed [56] is done") as caught:
        table = measure_grains(
            boxes, model, densities, seed=5, num_processes=num_processes
        )
    assert len(caught) == 8
    np.testing.assert_array_equal(table["seed"], [5, 6] * 4)
    widths = 14e-6 * np.array([0.6, 1.7, 0.3, 0.85] * 2)
    np.testing.assert_allclose(table["start_width"], widths)
    share = max(numba.get_num_threads() // min(num_processes, 8), 1)
    np.testing.assert_array_equal(table["num_threads"], share)


def test_an_error_stops_the_other_simulations(tmp_path):
    model = SolidificationModel(growth_law, nucleation_undercooling=5.0)
    boxes, densities = [Recorder(tmp_path, bad_seed=1)], np.arange(1, 21) * 1e14
    # What was said by those that were done before is not lost
    with pytest.warns(UserWarning, match="seed 0 is done"):
        with pytest.raises(ArithmeticError, match="a bad seed"):
            measure_grains(boxes, model, densities, num_processes=2)
    # Of the 40, some were done before the error. None goes on behind the back of the user
    num_started = len(list(tmp_path.iterdir()))
    assert 2 <= num_started < 20
    time.sleep(2)
    assert len(list(tmp_path.iterdir())) == num_started


def test_measure_grains_makes_the_table():
    box = make_box((16, 16, 24))
    box.measured = 24e-6, 48e-6
    freeze_upwards(box, 0, 8, 24)
    box.conditions = dict(zip(CONDITIONS, LOW))
    model = SolidificationModel(
        growth_law,
        site_density=1e15,
        nucleation_undercooling=5.0,
        nucleation_spread=1.0,
    )
    box.measure = partial(GrainBox.measure, box, edge=4e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        table = measure_grains([box, box], model, [1e15, 1e16], build="block")
        own = measure_grains([box], model)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        threads = numba.get_num_threads()
        same = measure_grains(
            [box, box], model, [1e15, 1e16], build="block", num_processes=2
        )
        assert numba.get_num_threads() == threads
    pd.testing.assert_frame_equal(same, table, check_exact=True)
    # The warnings of the other processes come from here
    assert any("trails an aligned one" in str(each.message) for each in caught)

    assert len(table) == 8 and len(own) == 2
    assert set(table["build"]) == {"block"}
    np.testing.assert_array_equal(table["box"], [0, 0, 0, 0, 1, 1, 1, 1])
    np.testing.assert_array_equal(table["site_density"][:4], [1e15, 1e15, 1e16, 1e16])
    np.testing.assert_array_equal(own["width"], table["width"][:2])
    np.testing.assert_allclose(table[list(CONDITIONS)].iloc[3], LOW)
    for name, limit in (("width", 1.15), ("elongation", 1.2)):
        for density in (1e15, 1e16):
            rows = table[table["site_density"] == density]
            values = rows[name].to_numpy()
            if not 1 / limit < values[1] / values[0] < limit:
                assert not rows["is_settled"].any()
    # A thin box still remembers where it started if few new grains form
    assert not table["is_settled"][:2].any()
    assert table["is_settled"].dtype == bool
    assert model.site_density == 1e15
    with pytest.raises(ValueError, match="above zero"):
        measure_grains([box], model, [0.0])
    with pytest.raises(ValueError, match="needs a nucleation_undercooling"):
        measure_grains([box], SolidificationModel(model.tip_speed), [1e15])
    for wrong in (0, 2.0, True):
        with pytest.raises(ValueError, match="a whole number of 1 or more"):
            measure_grains([box], model, num_processes=wrong)
    for boxes, densities in (([], [1e15]), ([box], [])):
        with pytest.raises(ValueError, match="at least one box"):
            measure_grains(boxes, model, densities, num_processes=2)
    model.tip_speed = lambda undercooling: growth_law(undercooling)
    with pytest.raises(ValueError, match="cannot be sent to other processes"):
        measure_grains([box], model, num_processes=2)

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

import copy
import re
import warnings
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.interpolate import RegularGridInterpolator

from materialite import Material
from materialite.core_sample import (
    GrainBox,
    ThermalMap,
    get_conditions,
    pick_spots,
    scan_layers,
    simulate_heat,
)
from materialite.core_sample.boxes import (
    _HOT,
    _MOST_BETWEEN_TIMES,
    CONDITIONS,
    _find_hot,
    _get_curves,
    _look_up,
    _Watcher,
)
from materialite.core_sample.thermal_map import _get_curve
from materialite.models import SolidificationModel
from materialite.tensor import Orientation, Vector

SPACING = np.array([50e-6, 50e-6, 40e-6])
SPOT = [2.75e-4, 2.25e-4, 6e-5]
LAYERS = 1, 1, 1


def growth_law(undercooling):
    return 2e-6 * np.maximum(undercooling, 0) ** 2


@pytest.fixture(scope="module")
def build():
    """A block with a slot, its thermal model, its map, and a box in it."""
    part = Material(dimensions=[14, 9, 3], spacing=SPACING, origin=SPACING / 2)
    solid = np.ones([14, 9, 3], dtype=int)
    solid[9:11] = 0
    part = part.create_fields({"solid": solid.ravel()})
    # The short turns leave some metal liquid until the next pass has started
    path = scan_layers(part, power=200.0, speed=1.0, hatch_spacing=1e-4, turn_time=1e-4)
    model = ThermalMap(
        path,
        liquidus_temperature=1609.0,
        conductivity=26.0,
        heat_capacity=5.6e6,
        absorptivity=0.4,
        beam_radius=50e-6,
        beam_depth=60e-6,
        plate_margin=0.0,
        plate_thickness=1e-3,
        end_time=0.02,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = model.run(part)
        spots = [SPOT, [4.25e-4, 2.25e-4, 6e-5]]
        boxes = simulate_heat(part, model, spots, 1.5e-4, LAYERS, 5e-6)
    return part, model, result, boxes


def make_box(shape=(20, 20, 24), spacing=2e-6, bottom=8):
    """A box above ``bottom`` layers of points, without any pass."""
    start = bottom * spacing
    return GrainBox(
        np.zeros(3), spacing, np.full(3, spacing / 2), np.ones(shape, dtype=bool),
        (start, shape[2] * spacing), start,
    )  # fmt: skip


def freeze_upwards(box, layer, low, high, speed=0.1, rate=1e6, liquid=()):
    """A pass that melts the points from low to high, and freezes from the bottom."""
    is_there = np.zeros(box.metal.shape, dtype=bool)
    is_there[:, :, low:high] = True
    is_there.ravel()[np.asarray(liquid, dtype=int)] = False
    points = np.flatnonzero(is_there)
    heights = np.unravel_index(points, box.metal.shape)[2] - low
    times = heights * box.spacing / speed
    rates = np.full(len(points), rate)
    box.passes.append((layer, points, times, rates, np.asarray(liquid, dtype=int)))


def make_grown(grains, rotations, spacing=2e-6):
    material = Material(dimensions=grains.shape, spacing=[spacing] * 3)
    return material.create_fields(
        {"grain": grains.ravel(), "solid": np.ones(grains.size, dtype=int)}
    ).create_regional_fields(
        "grain",
        {
            "grain": np.arange(len(rotations)),
            "orientation": Orientation(np.array(rotations), "p"),
        },
    )


def run_quietly(box, model, **settings):
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        return box.grow(model, **settings)


def test_conditions_are_means_over_the_metal_around():
    dimensions = 7, 6, 6
    random = np.random.default_rng(1)
    count = np.prod(dimensions)
    gradient = random.normal(size=(count, 3)) * 1e6
    speed = random.random(count) + 0.1
    speed[random.random(count) < 0.2] = np.nan
    preheat = 500 + 300 * random.random(count)
    part = Material(dimensions=dimensions, spacing=SPACING).create_fields(
        {
            "thermal_gradient": Vector(gradient, "p"),
            "front_speed": speed,
            "preheat": preheat,
        }
    )

    conditions = get_conditions(part, width=1.5e-4, layers=4)

    size = np.linalg.norm(gradient, axis=1)
    fields = {
        "log_gradient": np.log10(size),
        "log_speed": np.log10(speed),
        "tilt": np.degrees(np.arccos(gradient[:, 2] / size)),
        "preheat": preheat,
    }
    assert tuple(conditions) == CONDITIONS
    for label, values in fields.items():
        values = np.where(np.isfinite(speed), values, np.nan).reshape(dimensions)
        expected = np.full(dimensions, np.nan)
        for i, j, k in np.argwhere(np.isfinite(values)):
            # One layer below, the one of the point, and two above
            window = values[
                max(i - 1, 0) : i + 2, max(j - 1, 0) : j + 2, max(k - 1, 0) : k + 3
            ]
            expected[i, j, k] = np.nanmean(window)
        np.testing.assert_allclose(conditions[label], expected.ravel())


def test_spots_cover_the_conditions_and_leave_room():
    dimensions = np.array([20, 10, 8])
    part = Material(dimensions=dimensions, spacing=SPACING, origin=SPACING / 2)
    x = part.extract("x")
    part = part.create_fields(
        {
            "thermal_gradient": Vector(np.tile([0, 0, 1e6], (part.num_points, 1)), "p"),
            "front_speed": 10 ** (-1 - 1e3 * x),
            "preheat": np.full(part.num_points, 400.0),
        }
    )

    spots = pick_spots(part, 3, layers=(2, 2, 1))
    fourth = pick_spots(part, 1, layers=(2, 2, 1), taken=spots)

    layer = np.rint(spots[:, 2] / SPACING[2] - 0.5)
    assert np.all((layer >= 2) & (layer <= 5))
    # Only x changes the conditions: first the middle, and then the two ends
    assert abs(spots[0, 0] - 5e-4) < 1.01e-4
    assert np.ptp(spots[:, 0]) > 7e-4
    assert np.min(np.abs(spots[:, 0] - fourth[0, 0])) > 1e-4


def test_spots_need_room():
    part = Material(dimensions=[5, 5, 4], spacing=SPACING).create_fields(
        {
            "thermal_gradient": Vector(np.ones((100, 3)), "p"),
            "front_speed": np.ones(100),
            "preheat": np.ones(100),
        }
    )
    with pytest.raises(ValueError, match="have known conditions"):
        pick_spots(part, 1)


def test_following_boxes_does_not_change_the_map(build, monkeypatch):
    part, model, result, _ = build
    results = []
    run = ThermalMap.run

    def keep(self, material):
        results.append(run(self, material))
        return results[-1]

    monkeypatch.setattr(ThermalMap, "run", keep)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        simulate_heat(part, model, [SPOT], 1.5e-4, LAYERS, 1e-5)

    assert model._watchers == ()
    for label in ("front_speed", "preheat", "time_hot", "melt_count", "reheat_count"):
        np.testing.assert_array_equal(results[0].extract(label), result.extract(label))
    np.testing.assert_array_equal(
        results[0].extract("thermal_gradient").components,
        result.extract("thermal_gradient").components,
    )


def test_what_a_pass_leaves_liquid_freezes_later(build):
    num_left = 0
    for box in build[3]:
        for number, (layer, points, _, _, liquid) in enumerate(box.passes):
            assert not np.isin(liquid, points).any()
            num_left += len(liquid)
            # In the passes of the same layer that follow
            later = [each[1] for each in box.passes[number + 1 :] if each[0] == layer]
            assert np.isin(liquid, np.concatenate([[-1], *later])).all()
    assert num_left > 1000


def test_boxes_freeze_as_the_map_does(build):
    part, _, result, boxes = build
    for box in boxes:
        rate, gradient = np.full((2, *box.metal.shape), np.nan)
        for _, points, times, rates, _ in box.passes:
            time = np.full(box.metal.shape, np.nan)
            time.ravel()[points] = times
            slopes = np.linalg.norm(np.gradient(time, box.spacing), axis=0)
            rate.ravel()[points] = rates
            gradient.ravel()[points] = slopes.ravel()[points] * rates
        positions = np.asarray(part.extract(["x", "y", "z"]), dtype=float)
        ids = np.rint((positions - box.origin) / box.spacing).astype(int)
        is_inside = np.all((ids >= 2) & (ids < np.array(rate.shape) - 2), axis=1)
        size = np.linalg.norm(result.extract("thermal_gradient").components, axis=1)
        expected = size * result.extract("front_speed")
        places = tuple(ids[is_inside].T)
        rates = rate[places] / expected[is_inside]
        sizes = gradient[places] / size[is_inside]

        assert np.sum(np.isfinite(sizes)) >= 5
        np.testing.assert_allclose(np.nanmedian(rates), 1, atol=0.05)
        np.testing.assert_allclose(np.nanmedian(sizes), 1, atol=0.1)


def test_boxes_freeze_when_the_map_does(build):
    part, model, result, boxes = build
    positions = np.asarray(part.extract(["x", "y", "z"]), dtype=float)
    expected = np.asarray(result.extract("solidification_time"), dtype=float)
    layers = np.rint(positions[:, 2] / SPACING[2] - 0.5)
    path = model.laser_path
    heights = np.unique(path.start_positions[:, 2])
    for box in boxes:
        late = []
        for layer, points, times, _, _ in box.passes:
            time = np.full(box.metal.shape, np.nan)
            time.ravel()[points] = times
            get_time = RegularGridInterpolator(box.axes, time, bounds_error=False)
            # The times of a box count from the first scan of the layer
            is_first = path.start_positions[:, 2] == heights[layer]
            start = path.start_times[is_first].min()
            late.append((start + get_time(positions) - expected)[layers == layer])
        late = np.concatenate(late)
        # Those that melted again in a later pass are far off
        late = late[np.abs(late) < 3e-5]
        assert len(late) >= 10
        # The shortest time step is 6 us, so this sees heat or times that are one step off
        assert np.abs(np.median(late)) < 2e-6
        assert np.percentile(np.abs(late), 75) < 3e-6


def test_a_box_has_the_walls_and_conditions_of_its_place(build):
    _, _, result, boxes = build
    middle, wall = boxes
    assert middle.metal.all()
    # The slot starts at 0.45 mm, and there is the plate below it
    x, _, z = np.meshgrid(*wall.axes, indexing="ij")
    np.testing.assert_array_equal(wall.metal, (x < 4.5e-4) | (z < 0))
    assert {number for number, *_ in middle.passes} == {0, 1, 2}
    np.testing.assert_allclose(middle.measured, (4e-5, 8e-5))
    # As many points in each layer
    np.testing.assert_allclose(SPACING[2] / middle.spacing % 1, 0, atol=1e-9)
    conditions = get_conditions(result, layers=LAYERS[1])
    point = np.ravel_multi_index((5, 4, 1), (14, 9, 3))
    for label in CONDITIONS:
        np.testing.assert_allclose(middle.conditions[label], conditions[label][point])


def test_simulate_heat_checks_its_settings(build):
    part, model, *_ = build
    with pytest.raises(ValueError, match="needs 5 layers below"):
        simulate_heat(part, model, [SPOT])
    with pytest.raises(ValueError, match="three whole numbers"):
        simulate_heat(part, model, [SPOT], layers=(1, 0, 1))
    with pytest.raises(ValueError, match="tenth of the width"):
        simulate_heat(part, model, [SPOT], 1e-4, LAYERS, 2e-5)


def test_grains_grow_on_from_one_pass_to_the_next():
    box = make_box()
    freeze_upwards(box, 3, 6, 16)
    freeze_upwards(box, 4, 12, 24)

    grown = run_quietly(box, SolidificationModel(growth_law), start_width=8e-6)

    shape = box.metal.shape
    grains = grown.extract("grain").reshape(shape)
    # Without nucleation all grains come from below
    assert set(np.unique(grains[:, :, 8:])) <= set(np.unique(grains[:, :, :6]))
    assert np.all(grown.extract("solid") == 1)
    layer = grown.extract("layer").reshape(shape)
    assert np.all(layer[:, :, :6] == -1)
    assert np.all(layer[:, :, 6:12] == 3)
    assert np.all(layer[:, :, 12:] == 4)
    gradient = grown.extract("thermal_gradient").components.reshape(*shape, 3)
    np.testing.assert_allclose(gradient[:, :, 13:23, 2], 1e6 / 0.1)
    np.testing.assert_allclose(gradient[:, :, 13:23, :2], 0, atol=1e-3)
    speed = grown.extract("front_speed").reshape(shape)
    np.testing.assert_allclose(speed[:, :, 13:23], 0.1)


def test_grains_do_not_start_from_what_is_still_liquid():
    # The right half stays liquid in the first pass, and freezes in the second one
    box = make_box()
    is_right = np.zeros(box.metal.shape, dtype=bool)
    is_right[10:, :, 8:16] = True
    freeze_upwards(box, 0, 8, 16, liquid=np.flatnonzero(is_right))
    points = np.flatnonzero(is_right)
    times = (np.unravel_index(points, box.metal.shape)[2] - 8) * box.spacing / 0.1
    empty = np.zeros(0, dtype=int)
    box.passes.append((0, points, times, np.full(len(points), 1e6), empty))

    grown = run_quietly(box, SolidificationModel(growth_law), start_width=8e-6)

    solid = grown.extract("solid").reshape(box.metal.shape)
    assert solid[:, :, :16].all() and not solid[:, :, 16:].any()
    grains = grown.extract("grain").reshape(box.metal.shape)
    assert set(np.unique(grains[:, :, 8:16])) <= set(np.unique(grains[:, :, :8]))


def test_seeds_give_other_grains_and_leave_the_model_alone():
    box = make_box()
    freeze_upwards(box, 0, 6, 24)
    model = SolidificationModel(
        growth_law,
        site_density=1e16,
        nucleation_undercooling=5.0,
        nucleation_spread=1.0,
        seed=4,
    )
    before = copy.copy(model.__dict__)

    first, again, other = [run_quietly(box, model, seed=seed) for seed in (0, 0, 1)]

    np.testing.assert_array_equal(first.extract("grain"), again.extract("grain"))
    assert np.any(first.extract("grain") != other.extract("grain"))
    assert model.__dict__ == before
    # New grains have started
    upper = first.extract("grain").reshape(box.metal.shape)[:, :, 8:]
    lower = first.extract("grain").reshape(box.metal.shape)[:, :, :6]
    assert set(np.unique(upper)) - set(np.unique(lower))


def test_warnings_of_many_passes_become_one():
    box = make_box()
    for layer in range(3):
        freeze_upwards(box, layer, 6, 24)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        box.grow(SolidificationModel(growth_law))
    texts = [str(warning.message) for warning in caught]
    # Each kind once, whatever its numbers are
    assert len(texts) == len({re.sub(r"[\d.e+-]+", "", text) for text in texts}) > 0
    assert all("The model said this 3 times" in text for text in texts)


def test_measures_of_grains_with_known_shape():
    # Bricks of 5 by 5 by 8 points
    box = make_box(shape=(40, 40, 32), bottom=0)
    i, j, k = np.indices(box.metal.shape)
    grains = i // 5 + 8 * (j // 5) + 64 * (k // 8)
    grown = make_grown(grains, np.tile(np.eye(3), (256, 1, 1)))

    result = box.measure(grown, edge=0)

    # The sides of the box are no boundaries
    np.testing.assert_allclose(result["width"], 2e-6 * 39 / 7)
    np.testing.assert_allclose(result["length"], 2e-6 * 31 / 3)
    np.testing.assert_allclose(result["elongation"], result["length"] / result["width"])
    np.testing.assert_allclose(result["trend"], 0, atol=1e-12)
    assert result["num_grains"] == 256
    # All cubes are along the axes
    np.testing.assert_allclose(result["texture"], 1)
    np.testing.assert_allclose(result["near_z"], 1 / (3 * (1 - np.cos(np.radians(15)))))


def test_texture_of_random_and_of_turned_grains():
    box = make_box(shape=(30, 30, 30), bottom=0)
    grains = np.arange(27000).reshape(30, 30, 30)
    rotations = Orientation.random(27000, np.random.default_rng(2)).rotation_matrix
    result = box.measure(make_grown(grains, rotations), edge=0)
    np.testing.assert_allclose(result["texture"], 0, atol=0.02)
    np.testing.assert_allclose(result["near_z"], 1, atol=0.05)

    # <111> along z is as far from <100> as can be
    z = np.ones(3) / np.sqrt(3)
    x = np.array([1, -1, 0]) / np.sqrt(2)
    turned = np.array([x, np.cross(z, x), z])
    result = box.measure(make_grown(np.zeros((30, 30, 30), int), [turned]), edge=0)
    np.testing.assert_allclose(result["texture"], (1 / 3 - 0.6) / 0.4)
    assert result["near_z"] == 0


def test_measure_leaves_out_the_sides():
    box = make_box(shape=(40, 40, 32), bottom=0)
    i, j, _ = np.indices(box.metal.shape)
    is_inner = (i >= 10) & (i < 30) & (j >= 10) & (j < 30)
    # Fine grains only at the sides
    grains = np.where(is_inner, i // 20, 2 + i + 40 * j)
    grown = make_grown(grains, np.tile(np.eye(3), (grains.max() + 1, 1, 1)))
    result = box.measure(grown, edge=20e-6)
    assert result["num_grains"] == 2
    np.testing.assert_allclose(result["width"], 2e-6 * 2 * 19 / 1)
    with pytest.raises(ValueError, match="too narrow"):
        box.measure(grown, edge=40e-6)


def test_nothing_stays_liquid_at_the_side_of_a_part():
    # Beside a side, points of the box can be over the liquidus while none of the points
    # of the heat is. Once the part is cold, all that melted has to be solid again
    part = Material(dimensions=[8, 8, 2], spacing=SPACING, origin=SPACING / 2)
    solid = np.ones([8, 8, 2], dtype=int)
    solid[5:] = 0
    part = part.create_fields({"solid": solid.ravel()})
    path = scan_layers(part, power=160.0, speed=1.0, hatch_spacing=1.3e-4)
    model = ThermalMap(
        path,
        liquidus_temperature=1609.0,
        conductivity=26.0,
        heat_capacity=5.6e6,
        absorptivity=0.4,
        beam_radius=50e-6,
        beam_depth=60e-6,
        plate_margin=0.0,
        plate_thickness=1e-3,
        end_time=0.02,
        initial_temperature=700.0,
    )
    spots = [[2.25e-4, 2.25e-4, 6e-5], [1.25e-4, 1.75e-4, 6e-5]]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        boxes = simulate_heat(part, model, spots, 1e-4, (1, 1, 0), 5e-6)
    for box in boxes:
        layers = [each[0] for each in box.passes]
        assert set(layers) == {0, 1}
        for layer in (0, 1):
            last = len(layers) - 1 - layers[::-1].index(layer)
            assert len(box.passes[last][4]) == 0


def test_nothing_between_points_that_are_not_hot_can_be_liquid():
    # The most that the curves make of values from 0 to 1, along three axes and in time
    _, between = _get_curves(np.linspace(1, 2, 21), 4)
    products = np.einsum("ai,bj,ck->abcijk", between, between, between)
    most = np.maximum(products, 0).sum(axis=(3, 4, 5)).max()
    np.testing.assert_allclose(most, 1.125**3 + 3 * 1.125 * 0.125**2)
    assert _HOT * most < 1
    for number in (4, 7):
        _, in_time = _get_curve(number, 200)
        assert np.maximum(in_time, 0).sum(axis=1).max() < _MOST_BETWEEN_TIMES


@pytest.mark.parametrize("num_x", [1, 2, 3, 4, 5])
def test_heat_of_a_narrow_part_is_taken_from_its_own_points(num_x):
    # The heat rises along x by 100 K a point, and the curves between the points need four
    part = Material(dimensions=[num_x, 9, 5], spacing=SPACING, origin=SPACING / 2)
    spot = [num_x * 25e-6, 2.25e-4, 1e-4]
    watcher = _Watcher(part, spot, 1e-4, (1, 1, 1), 5e-6)
    parts = np.array([3, 3, 3])
    grid = SimpleNamespace(
        spacing=SPACING, offset=np.zeros(3, dtype=int), top=3,
        solid=np.ones([num_x, 9, 5], dtype=bool),
        rise=np.tile(100.0 * np.arange(1, num_x + 1)[:, None, None], (1, 9, 5)),
    )  # fmt: skip
    assert watcher.start_layer(grid, parts, np.zeros(1))
    watcher.add_old(grid)

    # The points of the grids that are three times as fine
    x = (watcher._places[:, 0] + 0.5) / 3 - 0.5
    inside = watcher._is_metal.ravel()
    x, rise = x[inside], watcher._old[0][inside]
    places = np.unique(x)
    found = np.array([rise[x == place].mean() for place in places])
    for place, value in zip(places, found):
        np.testing.assert_allclose(rise[x == place], value, atol=1e-9)
    assert len(places) >= 3
    straight = 100 * (places + 1) if num_x > 1 else np.full(len(places), 100)
    np.testing.assert_allclose(found, straight, atol=18)
    is_point = np.isclose(places, np.rint(places))
    np.testing.assert_allclose(found[is_point], straight[is_point], atol=1e-9)
    # From the other side the heat falls in the same way
    if num_x < 4:
        np.testing.assert_allclose(found + found[::-1], 100 * (num_x + 1), atol=1e-9)


@pytest.mark.parametrize("number", [7, 12])
@pytest.mark.parametrize("number_type", [np.float32, np.float64])
def test_heat_between_known_times_is_added_at_its_places(number, number_type):
    rng = np.random.default_rng(0)
    values = rng.uniform(0, 2000, (8, 50)).astype(number_type)
    places, before = rng.permutation(80)[:50], rng.uniform(0, 2000, 80)
    first, weights = _get_curve(len(values) - 1, number)
    for m in range(number + 1):
        # With 7 steps the times are those that are known
        new = values[m] if number == 7 else weights[m] @ values[first[m] : first[m] + 4]
        expected = before.copy()
        expected[places] += new
        found = before.copy()
        _look_up(values, first, weights, m, places, found)
        np.testing.assert_allclose(found, expected, rtol=1e-14)
    # On a straight line in time it gives the line
    line = np.arange(8.0)[:, None] * np.ones(50)
    found = np.zeros(80)
    _look_up(line, first, weights, 3, places, found)
    np.testing.assert_allclose(found[places], 3 * 7 / number)


@pytest.mark.parametrize("share", [0.0, 0.004, 0.5])
def test_hot_metal_is_found_as_numpy_finds_it(share):
    rng = np.random.default_rng(1)
    rise = np.where(rng.random((9, 7, 11)) < share, 1500.0, 100.0)
    is_metal = rng.random(rise.shape) < 0.7
    if share:
        # Exactly at the liquidus counts, and what is hot without metal does not
        rise[4, 3, 8], is_metal[4, 3, 8] = 1309.0, True
        rise[0], is_metal[0] = 1500.0, False
    low, high = _find_hot(rise, is_metal, 1309.0)
    hot = np.nonzero((rise >= 1309.0) & is_metal)
    if share == 0:
        assert low[0] > high[0]
    else:
        np.testing.assert_array_equal(low, [ids.min() for ids in hot])
        np.testing.assert_array_equal(high, [ids.max() for ids in hot])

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

import warnings

import numpy as np
import pytest
import pyvista as pv
from process_theory import moving_gaussian_rise

from materialite import Box, Material
from materialite.core_sample import ThermalMap, read_shape, scan_layers
from materialite.core_sample.heat import FREE, HeatGrid, recent_rise
from materialite.models import FrontMorphology, LaserPath

LIQUIDUS = 1609.0
CONDUCTIVITY = 26.0
HEAT_CAPACITY = 5.6e6
DIFFUSIVITY = CONDUCTIVITY / HEAT_CAPACITY
ABSORPTIVITY = 0.4
SPACING = [50e-6, 50e-6, 40e-6]


def make_part(dimensions, spacing=SPACING):
    """A block whose lowest corner is at the origin."""
    spacing = np.array(spacing)
    return Material(dimensions=dimensions, spacing=spacing, origin=spacing / 2)


def make_map(path, **changes):
    settings = dict(
        liquidus_temperature=LIQUIDUS,
        conductivity=CONDUCTIVITY,
        heat_capacity=HEAT_CAPACITY,
        absorptivity=ABSORPTIVITY,
        beam_radius=80e-6,
        beam_depth=60e-6,
        plate_margin=0.0,
        plate_thickness=3e-3,
        end_time=0.02,
    )
    return ThermalMap(path, **{**settings, **changes})


def get_length(vectors):
    return np.linalg.norm(vectors.components, axis=1)


# The heat -------------------------------------------------------------------------


@pytest.mark.parametrize("place", [(2.9e-3, 0.0, 0.0), (2.6e-3, 4e-5, -5e-5)])
def test_recent_heat_is_the_moving_gaussian(place):
    width, speed, time = 40e-6, 1.0, 3e-3

    def get_expected(x, y, z):
        return moving_gaussian_rise(
            x - speed * time, y, -z, 50.0, speed, DIFFUSIVITY, HEAT_CAPACITY,
            width, time, num_points=20000,
        )  # fmt: skip

    scans = np.array([[0.0, time, 0.0, 0.0, speed, 0.0, 100.0]])
    box = FREE.copy()
    box[10] = -place[2]
    laser = (width**2, width**2, DIFFUSIVITY, 0.5 / HEAT_CAPACITY)
    rise, *gradient = recent_rise(
        np.array(place), box, scans, 0, 0, 0.0, time, time, laser
    )
    np.testing.assert_allclose(rise, get_expected(*place), rtol=1e-4)
    expected = []
    for axis in range(3):
        ends = [np.array(place), np.array(place)]
        ends[0][axis] += 1e-7
        ends[1][axis] -= 1e-7
        expected.append((get_expected(*ends[0]) - get_expected(*ends[1])) / 2e-7)
    np.testing.assert_allclose(gradient, expected, rtol=1e-3, atol=1.0)


def test_walls_act_as_mirrors():
    """Two walls, turned by 30 degrees, against the sum over many images of the laser."""
    laser = (40e-6**2, 40e-6**2, DIFFUSIVITY, 0.5 / HEAT_CAPACITY)
    ahead, behind, turn = 70e-6, 130e-6, np.pi / 6
    normal = np.array([np.cos(turn), np.sin(turn)])
    along = np.array([-normal[1], normal[0]])

    def get_rise(across, box):
        start = across * normal - 1e-3 * along
        scans = np.array([[0.0, 1e-3, *start, *(1.0 * along), 100.0]])
        return recent_rise(np.zeros(3), box, scans, 0, 0, 0.0, 1e-3, 1.5e-3, laser)[0]

    beam = 20e-6
    box = FREE.copy()
    box[:4] = *normal, ahead, behind
    period = 2 * (ahead + behind)
    images = [beam + n * period for n in range(-9, 10)]
    images += [2 * ahead - beam + n * period for n in range(-9, 10)]
    expected = sum(get_rise(place, FREE) for place in images)
    np.testing.assert_allclose(get_rise(beam, box), expected, rtol=1e-6)


def test_heat_grid_follows_exact_decay():
    grid = HeatGrid(
        np.ones((12, 10, 8), dtype=bool), np.array(SPACING), DIFFUSIVITY, 0.0, 1e-3, 1.0
    )
    grid.add_layers(8)
    lengths = 12 * SPACING[0], 10 * SPACING[1]
    x, y, z = np.meshgrid(*grid.centers, indexing="ij")
    a, b = np.pi / lengths[0], np.pi / lengths[1]
    c = 1.5 * np.pi / (1e-3 + 8 * SPACING[2])
    shape = np.cos(a * x) * np.cos(b * y) * np.sin(c * (z + 1e-3))
    grid.rise[:] = shape
    for _ in range(10):
        grid.spread(3e-4)
    decay = np.exp(-DIFFUSIVITY * (a**2 + b**2 + c**2) * 3e-3)
    np.testing.assert_allclose(grid.rise, shape * decay, atol=1e-3 * decay)


def test_heat_grid_keeps_heat_inside_of_the_metal():
    solid = np.random.default_rng(1).random((9, 8, 6)) < 0.6
    grid = HeatGrid(solid, np.array(SPACING), DIFFUSIVITY, 3e-4, 1e3, 1e-4)
    grid.add_layers(6)
    grid.rise[grid.solid] = 100 * np.random.default_rng(2).random(grid.solid.sum())
    before = grid.heat
    for _ in range(5):
        grid.spread(1e-3)
    np.testing.assert_allclose(grid.heat, before, rtol=1e-9)
    assert np.all(grid.rise[~grid.solid] == 0)


# The map --------------------------------------------------------------------------


@pytest.mark.parametrize("rows", [6, 14])
def test_map_of_a_wall_matches_the_exact_temperature(rows):
    """Tracks along a wall 0.3 or 0.7 mm thick. The exact temperature is the whole past
    of the laser between the mirrors."""
    part = make_part([20, rows, 1])
    path = scan_layers(part, 200.0, 1.0, 1e-4)
    result = part.run(make_map(path))
    time = result.extract("solidification_time")
    froze = np.flatnonzero(np.isfinite(time))
    assert len(froze) > part.num_points / 2

    duration = path.end_times - path.start_times
    velocity = (path.end_positions - path.start_positions)[:, :2] / duration[:, None]
    scans = np.column_stack(
        [path.start_times, path.end_times, path.start_positions[:, :2], velocity, path.powers]
    )  # fmt: skip
    laser = (40e-6**2, 30e-6**2, DIFFUSIVITY, ABSORPTIVITY / HEAT_CAPACITY)
    gradient = result.extract("thermal_gradient").components
    rate = result.extract("last_cooling_rate")
    for n in np.random.default_rng(0).choice(froze, 25, replace=False):
        x, y, z = part.extract(["x", "y", "z"])[n]
        box = FREE.copy()
        box[2:6] = 1e-3 - x, x, rows * SPACING[1] - y, y
        box[10] = 20e-6

        def get_exact(time):
            return np.array(
                recent_rise(
                    np.array([x, y, z]), box, scans, 0, len(scans) - 1,
                    -1.0, time, time, laser,
                )
            )  # fmt: skip

        exact = get_exact(time[n])
        assert abs(300 + exact[0] - LIQUIDUS) < 3.0
        size = np.linalg.norm(exact[1:])
        np.testing.assert_allclose(gradient[n], exact[1:], atol=0.05 * size)
        slope = (get_exact(time[n] - 1e-7)[0] - get_exact(time[n] + 1e-7)[0]) / 2e-7
        np.testing.assert_allclose(rate[n], slope, rtol=0.03)


class _Recorder(HeatGrid):
    """Keeps the rise at the top of the part as each layer begins."""

    tops = []

    def add_layers(self, number):
        if number > 1:
            self.tops.append(self.rise[:, :, self.top - 1].mean())
        super().add_layers(number)


def test_heat_builds_up_from_layer_to_layer(monkeypatch):
    """The mean temperature of a block follows the heat equation along z alone, solved
    here on a finer grid with the heat of each layer spread over its scan time."""
    monkeypatch.setattr("materialite.core_sample.thermal_map.HeatGrid", _Recorder)
    _Recorder.tops = []
    height, thickness, num_layers = 40e-6, 2e-3, 6
    part = make_part([8, 8, num_layers], [1e-4, 1e-4, height])
    path = scan_layers(part, 200.0, 1.0, 1e-4, layer_pause=0.05)
    part.run(make_map(path, plate_thickness=thickness))

    layer = np.rint(path.start_positions[:, 2] / height).astype(int)
    rise = np.zeros(int(round(thickness / height)) + num_layers)
    step = 0.2 * height**2 / DIFFUSIVITY
    for number in range(1, num_layers):
        scans = layer == number
        start, stop = path.start_times[scans][0], path.end_times[scans][-1]
        on = np.sum((path.end_times - path.start_times)[scans]) * 200.0
        heat = on * ABSORPTIVITY / HEAT_CAPACITY / (8e-4) ** 2 / height
        time, following = start, path.start_times[layer == number + 1][0]
        metal = rise[: len(rise) - num_layers + number]
        while time < following - 1e-12:
            length = min(step, following - time)
            flow = DIFFUSIVITY * length / height**2 * np.diff(metal, prepend=-metal[0])
            metal -= flow
            metal[:-1] += flow[1:]
            metal[-1] += heat * max(min(length, stop - time), 0) / (stop - start)
            time += length
        np.testing.assert_allclose(_Recorder.tops[number - 1], metal[-1], rtol=0.01)
    assert _Recorder.tops[-1] > 2 * _Recorder.tops[0]


def test_thin_wall_and_overhang_run_hotter_than_a_block():
    """Same tracks in each layer, over a block, on a wall, and over powder."""
    block = make_part([14, 14, 4])
    wall = Material([14, 14, 4], SPACING_ORIGIN, SPACING).create_uniform_field(
        "solid", 0
    )
    wall = wall.insert_feature(
        Box([None, 2e-4, None], [None, 5e-4, None]), {"solid": 1}
    )
    shelf = block.create_uniform_field("solid", 1)
    shelf = shelf.insert_feature(
        Box([3e-4, None, None], [None, None, 8e-5]), {"solid": 0}
    )
    path = scan_layers(wall, 120.0, 1.0, 1e-4, rotation=0.0, layer_pause=0.02)
    results = {}
    for name, part in (("block", block), ("wall", wall), ("shelf", shelf)):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            results[name] = part.run(make_map(path, plate_margin=5e-4))
    chosen = np.zeros((14, 14, 4), dtype=bool)
    chosen[8:12, 6:8, 2] = True
    preheat = {n: r.extract("preheat")[chosen.ravel()] for n, r in results.items()}
    assert np.nanmedian(preheat["wall"]) > np.nanmedian(preheat["block"]) + 20
    assert np.nanmedian(preheat["shelf"]) > np.nanmedian(preheat["block"]) + 20


def test_shelf_loses_heat_to_the_wall_that_holds_it():
    """
    Preheat in the first two layers of a shelf, 0.7 mm wide on a wall of 0.3 mm. The
    numbers come from finite differences with explicit steps on a grid four times finer.
    """
    solid = np.zeros((14, 14, 4), dtype=int)
    solid[4:10] = 1
    solid[:, :, 2:] = 1
    scanned = np.zeros_like(solid)
    scanned[6:8, 2:12, :2] = 1
    scanned[2:12, 2:12, 2:] = 1
    part, inner = [
        Material([14, 14, 4], SPACING_ORIGIN, SPACING).create_fields(
            {"solid": s.ravel()}
        )
        for s in (solid, scanned)
    ]
    path = scan_layers(inner, 220.0, 1.0, 1e-4, layer_pause=0.008, angle=20)
    model = ThermalMap(
        path, 1609.0, 26.0, 5.6e6, 0.4, 80e-6, 60e-6, plate_margin=3e-4,
        plate_thickness=4e-4, end_time=0.008,
    )  # fmt: skip
    preheat = part.run(model).extract("preheat").reshape(solid.shape)
    expected = {
        (2, 7, 2): 1381, (10, 7, 2): 1352, (11, 7, 2): 1203,
        (4, 7, 3): 1042, (9, 7, 3): 1454, (10, 7, 3): 1402, (11, 7, 3): 1219,
    }  # fmt: skip
    for place, value in expected.items():
        assert abs(preheat[place] - value) < 45, place


SPACING_ORIGIN = np.array(SPACING) / 2


def test_mirrored_part_has_a_mirrored_map():
    part = make_part([12, 8, 2]).create_uniform_field("solid", 1)
    part = part.insert_feature(Box([4e-4, 2.5e-4, None]), {"solid": 0})
    path = scan_layers(part, 150.0, 1.0, 1e-4, angle=20.0, layer_pause=0.02)
    turn = np.array([-1, 1, 1])
    shift = np.array([12 * SPACING[0], 0, 0])
    mirrored_path = LaserPath(
        shift + turn * path.start_positions, shift + turn * path.end_positions,
        path.start_times, path.end_times, path.powers,
    )  # fmt: skip

    def flip(values):
        return values.reshape(12, 8, 2, -1)[::-1].reshape(12 * 8 * 2, -1)

    mirrored = part.create_fields({"solid": flip(part.extract("solid")).ravel()})
    first = part.run(make_map(path, plate_margin=5e-4))
    second = mirrored.run(make_map(mirrored_path, plate_margin=5e-4))
    for label in ("front_speed", "preheat", "melt_count", "time_hot"):
        np.testing.assert_allclose(
            flip(second.extract(label)).ravel(), first.extract(label), rtol=1e-3
        )
    np.testing.assert_allclose(
        flip(second.extract("thermal_gradient").components) * turn,
        first.extract("thermal_gradient").components,
        rtol=1e-2,
        atol=1e4,
    )


def test_fields_of_the_map():
    part = make_part([12, 12, 3]).create_uniform_field("solid", 1)
    part = part.insert_feature(Box([4e-4, None, None]), {"solid": 0})
    path = scan_layers(part, 150.0, 1.0, 1e-4, layer_pause=0.02)
    result = part.run(make_map(path, plate_margin=5e-4))
    empty = part.extract("solid") == 0
    speed, melts = result.extract("front_speed"), result.extract("melt_count")
    assert np.all(np.isnan(speed[empty])) and np.all(melts[empty] == 0)
    froze = np.isfinite(speed)
    assert np.array_equal(froze, melts > 0)
    np.testing.assert_allclose(
        result.extract("last_cooling_rate")[froze],
        (speed * get_length(result.extract("thermal_gradient")))[froze],
    )
    preheat = result.extract("preheat")[froze]
    assert np.all((preheat >= 300 - 1) & (preheat < LIQUIDUS))
    # The lowest layer gets hot again under the next, and the top one does not
    hot = result.extract("time_hot").reshape(12, 12, 3)
    assert np.nanmedian(hot[..., 0]) > np.nanmedian(hot[..., 2]) > 0
    kinds = result.run(FrontMorphology(slow_limit_per_gradient=1e-12, fast_limit=0.3))
    assert np.array_equal(kinds.extract("front_kind") > 0, froze)


def test_height_of_the_scans_can_be_that_of_the_points_or_of_the_layers():
    part = make_part([8, 8, 1])
    path = scan_layers(part, 150.0, 1.0, 1e-4)
    lower = path.start_positions - [0, 0, 20e-6], path.end_positions - [0, 0, 20e-6]
    other = LaserPath(*lower, path.start_times, path.end_times, path.powers)
    np.testing.assert_array_equal(
        part.run(make_map(path)).extract("front_speed"),
        part.run(make_map(other)).extract("front_speed"),
    )


def test_map_rejects_what_it_cannot_do():
    part = make_part([8, 8, 2])
    with pytest.raises(ValueError, match="between two layers"):
        part.run(make_map(scan_layers(part, 100.0, 1.0, 1e-4, layer_pause=1e-5)))
    too_high = LaserPath.single_line_scan([0, 0, 1e-3], [1e-4, 0, 1e-3], 1.0, 100.0)
    with pytest.raises(ValueError, match="above or below"):
        part.run(make_map(too_high))
    slope = LaserPath.single_line_scan([0, 0, 4e-5], [1e-4, 0, 6e-5], 1.0, 100.0)
    with pytest.raises(ValueError, match="one height"):
        part.run(make_map(slope))
    with pytest.raises(ValueError, match="below the liquidus"):
        make_map(too_high, initial_temperature=2000.0)


def test_layers_without_a_scan_give_a_warning():
    part = make_part([8, 8, 3])
    path = LaserPath.single_line_scan(
        [0, 2e-4, 1.2e-4], [4e-4, 2e-4, 1.2e-4], 1.0, 150.0
    )
    with pytest.warns(UserWarning, match="2 of 3 layers have metal but no scan"):
        part.run(make_map(path))


# Shape and scan path --------------------------------------------------------------


def test_read_shape(tmp_path):
    file = tmp_path / "tube.stl"
    pv.Cylinder(center=(5, -3, 2), direction=(0, 0, 1), radius=1.0, height=0.8).triangulate().save(file)  # fmt: skip
    part = read_shape(str(file), [5e-5, 5e-5, 4e-5], scale=1e-3)
    assert tuple(part.dimensions) == (40, 40, 20)
    np.testing.assert_allclose(part.origin, [2.5e-5, 2.5e-5, 2e-5])
    solid = part.extract("solid").reshape(40, 40, 20)
    assert np.all(solid == solid[:, :, :1])
    x, y = np.meshgrid(*[(np.arange(40) + 0.5) * 0.05 - 1] * 2, indexing="ij")
    distance = np.hypot(x, y)
    # The circle of the file is a polygon
    assert np.all(solid[distance < 0.99] == 1) and np.all(solid[distance > 1.0] == 0)


def test_read_shape_needs_a_closed_surface_and_a_sensible_scale():
    with pytest.raises(ValueError, match="closed"):
        read_shape(pv.Plane(), 0.1)
    with pytest.raises(ValueError, match="spacing and the scale"):
        read_shape(pv.Cube(), 1e-5)


def test_scan_lines_fill_the_metal():
    part = make_part([40, 30, 3]).create_uniform_field("solid", 1)
    part = part.insert_feature(
        Box([5e-4, 5e-4, None], [9e-4, 9e-4, None]), {"solid": 0}
    )
    hatch = 9e-5
    path = scan_layers(part, 200.0, 0.8, hatch, angle=15.0)
    solid = part.extract("solid").reshape(40, 30, 3) > 0
    lengths = np.linalg.norm(path.end_positions - path.start_positions, axis=1)
    np.testing.assert_allclose(path.end_times - path.start_times, lengths / 0.8)
    for layer in range(3):
        scans = np.isclose(path.start_positions[:, 2], (layer + 1) * SPACING[2])
        area = np.sum(lengths[scans]) * hatch
        expected = solid[..., layer].sum() * SPACING[0] * SPACING[1]
        np.testing.assert_allclose(area, expected, rtol=0.03)
        direction = (path.end_positions - path.start_positions)[scans, :2]
        angle = np.rad2deg(np.arctan2(direction[:, 1], direction[:, 0]))
        np.testing.assert_allclose(np.mod(angle - 15 - 67 * layer + 1, 180), 1.0)
    parts = np.linspace(0.001, 0.999, 200)[:, None, None]
    places = path.start_positions + parts * (path.end_positions - path.start_positions)
    x, y = (places[..., :2] / SPACING[:2]).astype(int).reshape(-1, 2).T
    assert np.mean(solid[x, y, 0]) > 0.995


def test_scan_lines_turn_back_and_stop_short():
    part = make_part([20, 20, 2])
    path = scan_layers(
        part,
        200.0,
        1.0,
        1e-4,
        rotation=0.0,
        inset=5e-5,
        turn_time=1e-3,
        layer_pause=2.0,
    )
    assert path.n_scans == 20
    np.testing.assert_allclose(
        np.sort([path.start_positions[:, 0], path.end_positions[:, 0]], axis=0),
        [np.full(20, 5e-5), np.full(20, 9.5e-4)],
    )
    ways = np.sign(path.end_positions[:, 0] - path.start_positions[:, 0])
    np.testing.assert_array_equal(ways, np.tile([1, -1], 10))
    pauses = path.start_times[1:] - path.end_times[:-1]
    np.testing.assert_allclose(np.delete(pauses, 9), 1e-3)
    np.testing.assert_allclose(pauses[9], 2.0)


def test_scan_layers_rejects_a_part_without_metal():
    part = make_part([4, 4, 1]).create_uniform_field("solid", 0)
    with pytest.raises(ValueError, match="zero everywhere"):
        scan_layers(part, 200.0, 1.0, 1e-4)

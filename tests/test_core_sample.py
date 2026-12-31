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

import numba
import numpy as np
import pytest
import pyvista as pv
from process_theory import moving_gaussian_rise

from materialite import Box, Material
from materialite.core_sample import ThermalMap, heat, read_shape, scan_layers
from materialite.core_sample.heat import HeatGrid, Patch
from materialite.models import FrontMorphology, LaserPath

LIQUIDUS = 1609.0
CONDUCTIVITY = 26.0
HEAT_CAPACITY = 5.6e6
DIFFUSIVITY = CONDUCTIVITY / HEAT_CAPACITY
ABSORPTIVITY = 0.4
SPACING = [50e-6, 50e-6, 40e-6]
# For integrals
ROOTS, WEIGHTS = np.polynomial.legendre.leggauss(150)


def make_part(dimensions, spacing=SPACING):
    """A block whose lowest corner is at the origin."""
    spacing = np.array(spacing)
    return Material(dimensions=dimensions, spacing=spacing, origin=spacing / 2)


def make_solid(solid):
    """A part from an array."""
    return make_part(solid.shape).create_fields({"solid": solid.astype(int).ravel()})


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


def get_exact(place, path, time, walls, last=None, depths=30e-6):
    """
    Rise and its gradient in a block without a bottom whose sides are walls: the sum over
    all heat that the laser has given off, each bit of it a Gaussian that gets wider, with
    its mirror images in the walls. walls has the two ends of the block along x and y.
    depths has the standard deviation in depth of the heat of all scans, or of each.
    """
    values = np.zeros(4)
    depths = np.broadcast_to(depths, path.n_scans)
    for n in range(path.n_scans if last is None else last):
        start, stop = path.start_times[n], min(path.end_times[n], time)
        widths = 40e-6, 40e-6, depths[n]
        if stop <= start:
            continue
        # Closer together where the heat is young
        ends = np.sqrt([time - stop + 1e-9, time - start + 1e-9])
        root = ends[0] + (ROOTS + 1) / 2 * (ends[1] - ends[0])
        ages = root**2 - 1e-9
        weights = WEIGHTS * (ends[1] - ends[0]) * root
        part = (time - ages - start) / (path.end_times[n] - start)
        sources = path.start_positions[n] + part[:, None] * (
            path.end_positions[n] - path.start_positions[n]
        )
        factors, slopes = [], []
        for axis in range(3):
            variance = widths[axis] ** 2 + 2 * DIFFUSIVITY * ages
            source = sources[:, axis]
            if axis == 2:
                images = [source, source]
            else:
                low, high = walls[axis]
                shifts = 2 * (high - low) * np.arange(-6, 7)
                images = [source + shift for shift in shifts]
                images += [2 * low - source + shift for shift in shifts]
            away = place[axis] - np.array(images)
            each = np.exp(-(away**2) / 2 / variance) / np.sqrt(2 * np.pi * variance)
            factors.append(each.sum(axis=0))
            slopes.append(np.sum(-away / variance * each, axis=0))
        heat = weights * path.powers[n] * ABSORPTIVITY / HEAT_CAPACITY
        x, y, z = factors
        values += [
            np.sum(heat * x * y * z),
            np.sum(heat * slopes[0] * y * z),
            np.sum(heat * x * slopes[1] * z),
            np.sum(heat * x * y * slopes[2]),
        ]
    return values


# The heat -------------------------------------------------------------------------


def make_grid(solid):
    grid = HeatGrid(solid, np.array(SPACING), DIFFUSIVITY, 4e-4, 6e-4, 1.0)
    grid.add_layers(solid.shape[2])
    return grid


def test_heat_of_a_patch_is_the_moving_gaussian():
    width, speed, step, steps = 40e-6, 1.0, 1e-5, 45
    grid = make_grid(np.ones((20, 12, 4), dtype=bool))
    top = 4 * SPACING[2]
    start = np.array([2.75e-4, 2.75e-4])
    scans = np.array([[0.0, step * steps, *start, speed, 0.0, 100.0]])
    patch = Patch(
        grid, scans, (width, width), 0.5 / HEAT_CAPACITY, 6e-4, np.array([3, 3, 3])
    )
    for n in range(steps):
        patch.spread(n * step, step)
    # In the track, beside it and below it
    ids = np.array([[14, 5, 3], [12, 5, 3], [9, 6, 2], [13, 4, 1], [15, 5, 2]])
    values = patch.sample(ids + grid.offset)
    places = (ids + 0.5) * SPACING - [*start, top]

    def get_expected(x, y, z):
        return moving_gaussian_rise(
            x - speed * step * steps, y, -z, 50.0, speed, DIFFUSIVITY, HEAT_CAPACITY,
            width, step * steps, num_points=20000,
        )  # fmt: skip

    np.testing.assert_allclose(values[:, 0], get_expected(*places.T), rtol=0.01)
    expected = []
    for axis in range(3):
        shift = 1e-7 * np.eye(3)[axis]
        ends = get_expected(*(places + shift).T), get_expected(*(places - shift).T)
        expected.append((ends[0] - ends[1]) / 2e-7)
    expected = np.transpose(expected)
    size = np.linalg.norm(expected, axis=1)[:, None]
    np.testing.assert_allclose(values[:, 1:] / size, expected / size, atol=0.02)


def test_heat_beside_an_edge_goes_to_its_mirror_image():
    """A spot on the edge of a wall, against one far from the edge and its mirror image."""
    solid = np.ones((24, 12, 4), dtype=bool)
    widths, parts = (40e-6, 30e-6), np.array([3, 3, 3])

    def get_rise(solid, x):
        grid = make_grid(solid)
        scans = np.array([[0.0, 1e-5, x, 2.75e-4, 0.0, 0.0, 100.0]])
        patch = Patch(grid, scans, widths, 1.0, 2.5e-4, parts)
        patch.spread(0.0, 1e-5)
        full = np.zeros((*np.array(grid.shape) * 3,))
        window = [slice(a * 3, a * 3 + n) for a, n in zip(patch.corner, patch.rise.shape)]  # fmt: skip
        full[tuple(window)] = patch.rise
        a, b, c = grid.offset * 3
        return full[a : a + 72, b : b + 36, c + 9 :]

    edge = 6e-4
    cut = solid.copy()
    cut[12:] = False
    # The wall goes only as deep as the layers here, so look at the top
    beside = get_rise(cut, edge - 2e-5)[:36]
    whole = get_rise(solid, edge - 2e-5)
    expected = whole[:36] + whole[71:35:-1]
    np.testing.assert_allclose(beside, expected, atol=1e-3 * expected.max())


def test_patch_keeps_all_heat_in_the_metal():
    """In an odd shape, on the fine grid and on its way to that of the part."""
    solid = np.random.default_rng(4).random((16, 14, 6)) < 0.7
    solid[8, 7, 5] = True
    grid = make_grid(solid)
    scans = np.array([[0.0, 4e-4, 4.1e-4, 3.6e-4, 0.4, 0.2, 80.0]])
    patch = Patch(grid, scans, (40e-6, 30e-6), 2.0, 2.5e-4, np.array([3, 3, 3]))
    for n in range(20):
        patch.spread(n * 4e-5, 4e-5)
    heat = 80.0 * 4e-4 * 2.0
    volume = np.prod(SPACING) / 27
    np.testing.assert_allclose(patch.rise.sum(dtype=float) * volume, heat, rtol=1e-5)
    assert np.all(patch.rise[~patch.solid] == 0)
    patch.give_to(grid)
    np.testing.assert_allclose(grid.heat, heat, rtol=1e-5)
    assert np.all(grid.rise[~grid.solid] == 0)


def test_patch_takes_many_steps_at_once_or_one_by_one():
    solid = np.random.default_rng(4).random((16, 14, 6)) < 0.8
    solid[8, 7, 5] = True
    grid = make_grid(solid)
    # Two lines, with the laser off between them and at the end
    step = 2.0**-15
    scans = np.array(
        [
            [0.5 * step, 3 * step, 4.1e-4, 3.6e-4, 0.8, 0.2, 80.0],
            [4.2 * step, 6 * step, 4.5e-4, 3.2e-4, -0.8, 0.0, 60.0],
        ]
    )
    settings = (40e-6, 30e-6), 2.0, 2.5e-4, np.array([3, 3, 3])
    first, second = [Patch(grid, scans, *settings) for _ in range(2)]
    ids = np.argwhere(solid)[::7] + grid.offset
    ends = first.corner + np.array(first.rise.shape) // 3
    ids = ids[np.all((ids >= first.corner) & (ids < ends), axis=1)]
    values = first.follow(0.0, 8 * step, 8, ids)
    assert len(ids) > 20 and values[-1, :, 0].max() > 0
    np.testing.assert_array_equal(values[0], 0)
    for n in range(8):
        second.spread(n * step, step)
        np.testing.assert_array_equal(values[n + 1], second.sample(ids))
    np.testing.assert_array_equal(first.rise, second.rise)
    heat = 2.0 * (80.0 * 2.5 + 60.0 * 1.8) * step
    volume = np.prod(SPACING) / 27
    np.testing.assert_allclose(first.rise.sum(dtype=float) * volume, heat, rtol=1e-5)


def test_laser_does_not_heat_through_a_gap():
    solid = np.ones((16, 14, 3), dtype=bool)
    solid[:, :, 1] = False
    grid = make_grid(solid)
    scans = np.array([[0.0, 1e-7, 4.1e-4, 3.6e-4, 0.0, 0.0, 80.0]])
    patch = Patch(grid, scans, (40e-6, 90e-6), 2.0, 2.5e-4, np.array([3, 3, 3]))
    patch.spread(0.0, 1e-7)
    assert patch.rise[:, :, -3:].max() > 0
    assert np.all(patch.rise[:, :, :-3] == 0)


def test_heat_goes_to_the_grid_as_it_was_in_the_middle_of_each_point():
    grid = make_grid(np.ones((16, 14, 6), dtype=bool))
    scans = np.array([[0.0, 1e-5, 4.1e-4, 3.6e-4, 0.0, 0.0, 80.0]])
    patch = Patch(grid, scans, (1e-4, 1e-4), 2.0, 6e-4, np.array([3, 3, 3]))
    patch.spread(0.0, 1e-5)
    ids = np.argwhere(np.ones((16, 14, 6))) + grid.offset
    before = patch.sample(ids)[:, 0]
    patch.give_to(grid)
    after = grid.sample(ids)[:, 0]
    np.testing.assert_allclose(after, before, atol=2e-3 * before.max())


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


def make_walls():
    """Walls, a hole and a step: some blocks of points are alike and others are not."""
    solid = np.ones((40, 36, 20), dtype=bool)
    solid[:, 9:12] = solid[25:28, 20:] = solid[:12, 12:, 8:] = False
    solid[33, 5, 4:15] = False
    return solid


def test_blocks_with_the_same_metal_share_their_factors(monkeypatch):
    scans = np.array([[0.0, 1.2e-3, 3e-4, 4e-4, 1.0, 0.2, 150.0]])
    shared, results = [], []
    find = heat._find_same_blocks

    def find_same_blocks(metal, starts):
        shared.append((len(starts) - 1, len(set(find(metal, starts)))))
        return find(metal, starts)

    for each in (find_same_blocks, lambda metal, starts: np.array(starts[:-1])):
        monkeypatch.setattr(heat, "_find_same_blocks", each)
        grid = make_grid(make_walls())
        rng = np.random.default_rng(2)
        grid.rise = np.where(grid.solid, rng.uniform(0, 1e3, grid.solid.shape), 0.0)
        patch = Patch(grid, scans, (4e-5, 3e-5), 2.0, 2.5e-4, np.array([3, 3, 3]))
        patch.follow(0.0, 5e-4, 6, np.zeros((0, 3), dtype=int))
        for duration in (1e-4, 3e-4):
            grid.spread(duration)
        results.append((grid.rise, patch.rise))
    # Four points of metal in each block, but only the last is like the first
    metal = np.array([[1, 1, 0, 0, 1, 1, 1, 1, 0], [1, 1, 0, 1, 1, 0, 1, 1, 0]]) > 0
    np.testing.assert_array_equal(find(metal, [0, 3, 6, 9]), [0, 3, 0])
    # Of the blocks of each grid, some are like another one and some are not
    assert any(1 < few < number for number, few in shared)
    for found, expected in zip(*results):
        np.testing.assert_array_equal(found, expected)


def test_number_of_threads_can_change_between_two_steps():
    before = numba.get_num_threads()
    results = []
    try:
        for first, second in ((1, 1), (1, before), (before, 1)):
            numba.set_num_threads(first)
            grid = make_grid(make_walls())
            grid.rise[grid.solid] = np.random.default_rng(2).random(grid.solid.sum())
            grid.spread(1e-4)
            numba.set_num_threads(second)
            grid.spread(1e-4)
            grid.spread(3e-4)
            results.append(grid.rise)
    finally:
        numba.set_num_threads(before)
    for other in results[1:]:
        np.testing.assert_array_equal(other, results[0])


def test_heat_grid_goes_back_to_an_earlier_time_step():
    """The grid keeps the factors of its last time steps, and writes new ones over old."""
    solid = np.random.default_rng(1).random((9, 8, 6)) < 0.6
    rise = 100 * np.random.default_rng(2).random(make_grid(solid).shape)
    grid = make_grid(solid)
    for duration in (1e-3, 2e-3, 4e-3, 1e-3, 4e-3, 2e-3):
        fresh = make_grid(solid)
        grid.rise[:] = fresh.rise[:] = rise * grid.solid
        grid.spread(duration)
        fresh.spread(duration)
        np.testing.assert_array_equal(grid.rise, fresh.rise)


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

    gradient = result.extract("thermal_gradient").components
    rate = result.extract("last_cooling_rate")
    walls = (0, 1e-3), (0, rows * SPACING[1])
    for n in np.random.default_rng(0).choice(froze, 25, replace=False):
        place = part.extract(["x", "y", "z"])[n]
        exact = get_exact(place, path, time[n], walls)
        assert abs(300 + exact[0] - LIQUIDUS) < 2
        size = np.linalg.norm(exact[1:])
        np.testing.assert_allclose(gradient[n], exact[1:], atol=0.015 * size)
        ends = [get_exact(place, path, time[n] + t, walls)[0] for t in (-1e-7, 1e-7)]
        np.testing.assert_allclose(rate[n], (ends[0] - ends[1]) / 2e-7, rtol=0.01)


def test_history_of_a_wall_matches_the_exact_temperature():
    """Meltings, reheats, time above the reheat temperature and preheat, against the
    whole temperature curve of some points of a wall."""
    part = make_part([16, 6, 1])
    path = scan_layers(part, 200.0, 1.0, 1e-4)
    result = part.run(make_map(path, reheat_temperature=1100.0))
    times = np.arange(0, path.end_times[-1] + 0.01, 1e-5)
    walls = (0, 8e-4), (0, 3e-4)
    seen = []
    for n in (12, 20, 33, 50, 55, 74, 81):
        place = part.extract(["x", "y", "z"])[n]
        exact = np.array([300 + get_exact(place, path, t, walls)[0] for t in times])
        melts = np.flatnonzero((exact[:-1] < LIQUIDUS) & (exact[1:] >= LIQUIDUS))
        assert result.extract("melt_count")[n] == len(melts)
        froze = np.flatnonzero((exact[:-1] >= LIQUIDUS) & (exact[1:] < LIQUIDUS))[-1]
        after = exact[froze + 1 :] >= 1100.0
        reheats = np.sum(~after[:-1] & after[1:])
        assert result.extract("reheat_count")[n] == reheats
        hot = np.sum(after) * 1e-5
        np.testing.assert_allclose(result.extract("time_hot")[n], hot, rtol=0.04)
        own = np.searchsorted(path.start_times, times[melts[-1]], side="right") - 1
        passing = (times >= path.start_times[own] - 1e-5) & (times <= times[melts[-1]])
        lowest = exact[passing].min()
        assert abs(result.extract("preheat")[n] - lowest) < 10
        seen.append((len(melts), reheats))
    assert len({melts for melts, _ in seen}) > 1
    assert len({reheats for _, reheats in seen}) > 1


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
    wall = block.create_uniform_field("solid", 0)
    wall = wall.insert_feature(
        Box([None, 2e-4, None], [None, 5e-4, None]), {"solid": 1}
    )
    shelf = block.create_uniform_field("solid", 1)
    shelf = shelf.insert_feature(
        Box([3e-4, None, None], [None, None, 8e-5]), {"solid": 0}
    )
    path = scan_layers(wall, 150.0, 1.0, 1e-4, rotation=0.0, layer_pause=0.02)
    results = {}
    for name, part in (("block", block), ("wall", wall), ("shelf", shelf)):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore" if name == "shelf" else "error")
            results[name] = part.run(make_map(path, plate_margin=5e-4))
    chosen = np.zeros((14, 14, 4), dtype=bool)
    chosen[8:12, 6:8, 2] = True
    preheat = {n: r.extract("preheat")[chosen.ravel()] for n, r in results.items()}
    assert np.nanmedian(preheat["wall"]) > np.nanmedian(preheat["block"]) + 20
    assert np.nanmedian(preheat["shelf"]) > np.nanmedian(preheat["block"]) + 20


# Preheat in K, and gradient in K/um, of points of an overhang. From finite differences with
# explicit steps, on a grid four times finer. None of these points has a peak or a low that
# just reaches the liquidus, where the last digits decide which pass melts it last.
SHELF = {
    (5, 6, 1): (556, 10.52, 1.98, 9.90),
    (4, 9, 1): (892, -2.61, -1.19, 4.02),
    (8, 4, 1): (756, -6.39, -2.81, 8.25),
    (1, 3, 2): (1538, -0.95, -1.51, 0.01),
    (8, 0, 2): (924, 0.18, -1.73, 14.53),
    (4, 6, 2): (819, -7.73, 0.73, 4.88),
    (0, 6, 2): (1287, -0.45, -0.59, 0.00),
    (2, 3, 3): (1431, -1.13, -2.07, 0.14),
    (9, 7, 3): (954, 1.59, -1.65, 3.49),
    (10, 3, 3): (1161, 2.97, -0.29, 0.75),
    (3, 8, 3): (1249, -1.67, -1.87, 1.09),
}
SLOPE = {
    (0, 11, 1): (932, -2.20, -0.79, 4.50),
    (1, 6, 1): (596, 9.95, 1.99, 8.86),
    (5, 6, 1): (1525, 6.57, 0.70, 0.47),
    (0, 9, 2): (571, -0.48, 9.33, 7.92),
    (5, 1, 2): (1072, 4.39, -1.54, 0.72),
    (3, 1, 2): (1225, -3.05, -7.39, 4.64),
    (1, 10, 3): (300, -4.40, -0.48, 8.62),
    (7, 3, 3): (1228, 3.75, -0.91, 0.26),
    (4, 5, 4): (878, -4.31, -3.31, 4.45),
    (5, 10, 4): (1278, 3.75, 0.48, 2.77),
    (9, 8, 4): (1092, 2.39, 0.23, 0.16),
}


@pytest.mark.parametrize("kind", ["shelf", "slope"])
def test_overhangs_match_finite_differences(kind):
    """A shelf on a wall 0.3 mm thick, and an underside that goes out by two points with
    each layer."""
    if kind == "shelf":
        expected = SHELF
        solid = np.zeros((14, 12, 4))
        solid[4:10] = 1
        solid[:, :, 2:] = 1
    else:
        expected = SLOPE
        layer = np.arange(5)
        solid = np.zeros((14, 12, 5))
        solid[:] = np.arange(14)[:, None, None] < 5 + 2 * layer
    part = make_solid(solid)
    path = scan_layers(part, 150.0, 1.0, 1e-4, layer_pause=0.008, angle=20)
    result = part.run(
        make_map(path, plate_margin=3e-4, plate_thickness=4e-4, end_time=0.008)
    )
    preheat = result.extract("preheat").reshape(solid.shape)
    gradient = result.extract("thermal_gradient").components.reshape(*solid.shape, 3)
    errors = []
    for place, (lowest, *slope) in expected.items():
        assert abs(preheat[place] - lowest) < 25, place
        slope = np.array(slope) * 1e6
        errors.append(np.linalg.norm(gradient[place] - slope) / np.linalg.norm(slope))
    assert np.median(errors) < 0.06 and np.max(errors) < 0.17


def test_heat_beside_the_part_is_left_out():
    part = make_part([16, 8, 1])
    across = LaserPath.single_line_scan([4e-4, -5e-4, 4e-5], [4e-4, 9e-4, 4e-5], 1.0, 150.0)  # fmt: skip
    with pytest.warns(UserWarning, match="64.3% of the heat"):
        result = part.run(make_map(across))
    inside = LaserPath(
        [[4e-4, -5e-5, 4e-5]], [[4e-4, 4.5e-4, 4e-5]], [4.5e-4], [9.5e-4], [150.0]
    )
    for label in ("front_speed", "preheat", "solidification_time"):
        np.testing.assert_allclose(
            result.extract(label), part.run(make_map(inside)).extract(label), rtol=0.03
        )
    outside = LaserPath.single_line_scan([0, 1.2e-3, 4e-5], [8e-4, 1.2e-3, 4e-5], 1.0, 150.0)  # fmt: skip
    with pytest.warns(UserWarning, match="100.0% of the heat"):
        result = part.run(make_map(outside))
    assert np.all(result.extract("melt_count") == 0)


def test_narrow_beam_next_to_the_part_heats_its_edge():
    part = make_part([10, 8, 1])
    path = LaserPath.single_line_scan([5e-4 + 4.5e-5, 0, 4e-5], [5e-4 + 4.5e-5, 4e-4, 4e-5], 1.0, 150.0)  # fmt: skip
    result = part.run(make_map(path, beam_radius=2.4e-5, beam_depth=2.4e-5))
    hot = result.extract("melt_count").reshape(10, 8) > 0
    assert hot[8:].all() and not hot[:7].any()


def test_laser_that_stands_still():
    part = make_part([9, 9, 1])
    middle = [2.25e-4, 2.25e-4, 4e-5]
    path = LaserPath([middle], [middle], [0.0], [1e-3], [100.0])
    result = part.run(make_map(path))
    n = 4 * 9 + 4
    time = result.extract("solidification_time")[n]
    place = np.array([*middle[:2], 2e-5])
    walls = (0, 4.5e-4), (0, 4.5e-4)
    assert time > 1e-3
    assert abs(300 + get_exact(place, path, time, walls)[0] - LIQUIDUS) < 5
    assert result.extract("preheat")[n] == pytest.approx(300, abs=1)


def test_preheat_leaves_out_the_whole_pass_that_melts():
    """One pass in one piece or in four, and a second pass beside it."""
    part = make_part([20, 6, 1])
    z = 4e-5
    whole = LaserPath(
        [[0, 1e-4, z], [1e-3, 2e-4, z]], [[1e-3, 1e-4, z], [0, 2e-4, z]],
        [0.0, 1.5e-3], [1e-3, 2.5e-3], [150.0] * 2,
    )  # fmt: skip
    x = np.linspace(0, 1e-3, 5)
    cut = LaserPath(
        [*[[a, 1e-4, z] for a in x[:-1]], *[[a, 2e-4, z] for a in x[:0:-1]]],
        [*[[a, 1e-4, z] for a in x[1:]], *[[a, 2e-4, z] for a in x[-2::-1]]],
        [*x[:-1], *(1.5e-3 + x[:-1])], [*x[1:], *(1.5e-3 + x[1:])], [150.0] * 8,
    )  # fmt: skip
    first, second = [
        part.run(make_map(path)).extract("preheat") for path in (whole, cut)
    ]
    np.testing.assert_allclose(first, second, atol=1.0)
    assert np.nanmin(first) < 301 and np.nanmax(first) > 400


def test_number_of_threads_does_not_change_the_map():
    part = make_solid(np.random.default_rng(5).random((14, 10, 3)) < 0.9)
    model = make_map(scan_layers(part, 200.0, 1.0, 1e-4, layer_pause=0.05))
    before = numba.get_num_threads()
    results = []
    try:
        for number in (1, min(3, before), before):
            numba.set_num_threads(number)
            results.append(part.run(model))
    finally:
        numba.set_num_threads(before)
    assert results[0].extract("melt_count").max() > 1
    for label in ("front_speed", "preheat", "time_hot", "melt_count"):
        for other in results[1:]:
            np.testing.assert_array_equal(
                other.extract(label), results[0].extract(label)
            )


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
    assert np.all(result.extract("time_hot")[froze] > 0)
    kinds = result.run(FrontMorphology(slow_limit_per_gradient=1e-12, fast_limit=0.3))
    assert np.array_equal(kinds.extract("front_kind") > 0, froze)


@pytest.mark.parametrize("change", [dict(beam_radius=3e-4), dict(beam_depth=2.4e-4)])
def test_wide_and_deep_beams(change):
    """Where the points of the part are close enough for new heat too, and where the heat
    goes much deeper than wide: a line across a block, against the same on finer points.
    """
    parts = [make_part([12, 10, 3]), make_part([36, 30, 9], np.array(SPACING) / 3)]
    line = [0, 2.5e-4, 1.2e-4], [6e-4, 2.5e-4, 1.2e-4]
    path = LaserPath.single_line_scan(*line, 0.5, 600.0)
    coarse, fine = [
        part.run(make_map(path, plate_margin=2e-4, plate_thickness=6e-4, **change))
        for part in parts
    ]
    middle = np.s_[1::3, 1::3, 1::3]
    for label in ("solidification_time", "front_speed"):
        values = coarse.extract(label).reshape(12, 10, 3)
        others = fine.extract(label).reshape(36, 30, 9)[middle]
        both = np.isfinite(values) & np.isfinite(others)
        assert both.sum() > 20
        error = np.abs(values / others - 1)[both]
        assert np.median(error) < 0.03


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
    for value in (0.0, -1e-5, np.nan, np.inf):
        for label in ("beam_depth", "beam_radius", "conductivity", "absorptivity"):
            with pytest.raises(ValueError, match="must be above zero, and finite"):
                make_map(too_high, **{label: value})
    for label in ("plate_margin", "plate_thickness", "end_time", "reheat_temperature"):
        with pytest.raises(ValueError):
            make_map(too_high, **{label: np.nan})
    with pytest.raises(ValueError, match="must not be above 1"):
        make_map(too_high, absorptivity=1.1)
    with pytest.raises(ValueError, match="finite and not negative"):
        make_map(too_high, layers_above=np.inf)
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


def test_bodies_of_a_shape_add_up():
    cube = pv.Cube().triangulate()
    apart = cube.translate((0.5, 0.25, 0), inplace=False)
    touching = cube.translate((1, 0, 0), inplace=False)
    assert read_shape(cube + apart, 0.05).extract("solid").sum() == 13000
    assert read_shape(cube + touching, 0.05).extract("solid").sum() == 16000
    hole = pv.Cube(x_length=0.5, y_length=0.5, z_length=0.5).triangulate()
    assert read_shape(cube + hole, 0.05).extract("solid").sum() == 8000
    hollow = cube + hole.flip_faces(inplace=False)
    assert read_shape(hollow, 0.05).extract("solid").sum() == 7000
    inverse = hollow.flip_faces(inplace=False)
    assert read_shape(inverse, 0.05).extract("solid").sum() == 7000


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

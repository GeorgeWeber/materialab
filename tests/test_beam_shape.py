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

"""Beams that are not round Gaussians, in both programs that take them."""

import warnings

import matplotlib.image
import numpy as np
import pytest
from process_theory import (
    moving_beam_rise,
    spread_disc,
    spread_ellipse,
    spread_ring,
)
from scipy.special import erfc
from test_core_sample import get_length, make_grid, make_map, make_part
from test_hot_swap import needs_gpu
from test_hot_swap_finite_difference import LATENT_HEAT, get_all, watch_body

from materialite import Material
from materialite.core_sample import scan_layers
from materialite.core_sample.heat import Patch
from materialite.hot_swap import FiniteDifferenceTemperature
from materialite.models import BeamShape, LaserPath

CONDUCTIVITY, HEAT_CAPACITY = 26.0, 5.6e6
DIFFUSIVITY = CONDUCTIVITY / HEAT_CAPACITY
RADIUS = 40e-6
SPACING = 8e-6

# Each beam with its exact intensity after it has spread for a while
BEAMS = {
    "flat top": (BeamShape.flat_top(RADIUS), spread_disc(RADIUS)),
    "ring": (BeamShape.ring(0.6 * RADIUS, RADIUS), spread_ring(0.6 * RADIUS, RADIUS)),
    "ellipse": (
        BeamShape.elliptical(RADIUS, RADIUS / 2, 30.0),
        spread_ellipse(RADIUS, RADIUS / 2, 30.0),
    ),
}
all_beams = pytest.mark.parametrize("name", BEAMS)


def get_source(path, shape, time_step=1e-5, **changes):
    settings = dict(
        beam_depth=RADIUS,
        conductivity=CONDUCTIVITY,
        volumetric_specific_heat=HEAT_CAPACITY,
        beam_shape=shape,
    )
    return FiniteDifferenceTemperature(path, time_step, **{**settings, **changes})


def track(start, end, power=100.0, **changes):
    return LaserPath.single_line_scan(start, end, 1.0, power, **changes)


def make_block(dimensions):
    """With its surface at a height of zero."""
    height = (dimensions[2] - 1) * SPACING
    return Material(dimensions, origin=[0, 0, -height], spacing=[SPACING] * 3)


def draw_gaussian(radius, pixel, number=101):
    x = (np.arange(number) - number // 2) * pixel
    return np.exp(-2 * (x**2 + x[:, None] ** 2) / radius**2)


# The shapes -----------------------------------------------------------------------


def test_sizes_of_the_shapes():
    flat, ring = BeamShape.flat_top(50e-6), BeamShape.ring(30e-6, 40e-6)
    assert flat.radius == pytest.approx(50e-6, rel=1e-3)
    assert flat.width == pytest.approx(25e-6, rel=1e-3)
    assert flat.extent == pytest.approx(50e-6, rel=1e-2)
    # Half of the mean of the squared radii along each direction
    assert ring.radius == pytest.approx(50e-6, rel=1e-3)
    ellipse = BeamShape.elliptical(90e-6, 40e-6, 20.0)
    assert ellipse.radius == pytest.approx(60e-6, rel=2e-3)
    assert ellipse.width == pytest.approx(45e-6, rel=2e-3)
    assert ellipse.detail == pytest.approx(20e-6, rel=0.05)
    # Of a flat top and of the walls of a ring, a little less than half
    assert 0.35 < flat.detail / 50e-6 < 0.5
    assert 0.35 < ring.detail / 10e-6 <= 0.51
    assert BeamShape.ring(99e-6, 100e-6).detail == pytest.approx(14.1e-6, rel=0.01)


def test_shares_are_the_heat_on_each_box():
    edges = np.linspace(-60e-6, 60e-6, 25)
    flat = BeamShape.flat_top(50e-6).get_shares(edges, edges)
    assert flat.sum() == pytest.approx(1, abs=1e-12)
    assert flat[12, 12] == pytest.approx(5e-6**2 / (np.pi * 50e-6**2), rel=1e-3)
    assert flat[0, 12] == 0
    ring = BeamShape.ring(30e-6, 50e-6).get_shares(edges, edges)
    assert ring.sum() == pytest.approx(1, abs=1e-12) and ring[12, 12] == 0
    # Boxes of any width, some of them inside one pixel, and several grids at once
    uneven = np.sort(np.random.default_rng(0).uniform(-5e-5, 5e-5, (3, 400)))
    uneven[:, [0, -1]] = -6e-5, 6e-5
    shares = BeamShape.flat_top(50e-6).get_shares(uneven, uneven[::-1])
    np.testing.assert_allclose(shares.sum(axis=(1, 2)), 1, atol=1e-12)
    assert shares.min() >= 0


def test_a_picture_lies_on_the_metal_as_on_a_screen():
    """The bright pixel is at the upper right: high x and high y."""
    picture = np.zeros((5, 7))
    picture[1, 5], picture[3, 1] = 3, 1
    shape = BeamShape(picture, 1e-6)
    # The center of the heat is in the middle
    ends = np.array([-1e-5, 0, 1e-5])
    np.testing.assert_allclose(shape.get_shares(ends, ends), [[0.25, 0], [0, 0.75]])
    assert shape.extent == pytest.approx(3.5e-6)


def test_the_angle_turns_the_ellipse_counterclockwise():
    ends = np.array([-1e-3, 0, 1e-3])
    shares = BeamShape.elliptical(90e-6, 30e-6, 45.0).get_shares(ends, ends)
    assert shares[0, 0] + shares[1, 1] > 0.75
    along = BeamShape.elliptical(90e-6, 30e-6, 90.0).get_shares(ends * 0.02, ends)
    across = BeamShape.elliptical(30e-6, 90e-6).get_shares(ends * 0.02, ends)
    np.testing.assert_allclose(along, across, atol=1e-6)


def test_measured_beams_from_files(tmp_path):
    picture = np.round(200 * draw_gaussian(RADIUS, 2e-6)) + 10
    picture[20:30, 60:70] += 40
    np.save(tmp_path / "beam.npy", picture)
    np.savetxt(tmp_path / "beam.csv", picture, delimiter=",")
    np.savetxt(tmp_path / "beam.txt", picture, delimiter="; ", fmt="%d")
    gray = np.repeat(picture[:, :, None].astype(np.uint8), 3, axis=2)
    matplotlib.image.imsave(tmp_path / "beam.png", gray)
    ends = np.linspace(-1e-4, 1e-4, 9)
    expected = BeamShape(picture, 2e-6, background=10).get_shares(ends, ends)
    for name in ("beam.npy", "beam.csv", "beam.txt", "beam.png"):
        background = 10 / 255 if name == "beam.png" else 10
        shape = BeamShape.from_file(tmp_path / name, 2e-6, background)
        np.testing.assert_allclose(shape.get_shares(ends, ends), expected, atol=1e-6)
    gray[50, 50] = 200, 0, 0
    matplotlib.image.imsave(tmp_path / "color.png", gray)
    with pytest.raises(ValueError, match="has colors"):
        BeamShape.from_file(tmp_path / "color.png", 2e-6)


def test_warns_when_the_border_of_a_picture_is_bright():
    picture = draw_gaussian(RADIUS, 2e-6)
    with pytest.warns(UserWarning, match="subtract it with background"):
        BeamShape(picture + 0.1, 2e-6)
    with pytest.warns(UserWarning, match="cuts off the beam"):
        BeamShape(picture[:, 45:], 2e-6)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        BeamShape(picture + 0.1, 2e-6, background=0.1)
        BeamShape.flat_top(RADIUS)


def test_refuses_shapes_that_make_no_sense():
    picture = draw_gaussian(RADIUS, 2e-6)
    for wrong, match in (
        ((picture[0], 1e-6), "rows and columns"),
        ((np.full((3, 3), np.nan), 1e-6), "must be numbers"),
        ((picture, 0.0), "pixel size"),
        ((picture - 0.1, 1e-6), "below zero"),
        ((np.zeros((3, 3)), 1e-6), "no intensity"),
    ):
        with pytest.raises(ValueError, match=match):
            BeamShape(*wrong)
    for radii in ((-1e-6, 1e-5), (2e-5, 1e-5), (0, np.inf)):
        with pytest.raises(ValueError, match="outer radius"):
            BeamShape.ring(*radii)
    with pytest.raises(ValueError, match="radii must be"):
        BeamShape.elliptical(1e-5, 0)
    path = track([0, 0, 0], [1e-4, 0, 0])
    flat = BeamShape.flat_top(RADIUS)
    for settings in (
        dict(beam_radius=None, beam_shape=None),
        dict(beam_radius=RADIUS, beam_shape=flat),
        dict(beam_radius=None, beam_shape="flat top"),
    ):
        with pytest.raises(ValueError, match="beam_shape"):
            FiniteDifferenceTemperature(path, 1e-5, **settings)
        with pytest.raises(ValueError, match="beam_shape"):
            make_map(path, **settings)


def test_warns_about_the_depth_of_a_keyhole_under_another_shape():
    path = track([0, 0, 0], [1e-4, 0, 0])
    flat = BeamShape.flat_top(RADIUS)
    settings = dict(beam_shape=flat, column_share=0.6)
    with pytest.warns(UserWarning, match="round Gaussian with a radius of 40 um"):
        get_source(path, flat, column_share=0.6, liquidus_temperature=1609.0)
    with pytest.warns(UserWarning, match="round Gaussian with a radius of 40 um"):
        make_map(path, beam_radius=None, **settings)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert get_source(path, flat).beam_radius == flat.radius
        assert make_map(path, beam_radius=None, beam_shape=flat).column_share == 0
        make_map(path, column_share=0.6)


# Finite differences ---------------------------------------------------------------


@all_beams
def test_finite_differences_match_the_exact_moving_beam(name):
    shape, spread = BEAMS[name]
    end = 3e-4
    material = make_block([50, 21, 9])
    y = 10 * SPACING
    source = get_source(track([0, y, 0], [end, y, 0]), shape, 1e-4)
    times, temperatures = get_all(source, material)
    places = [material.extract(axis) for axis in "xyz"]
    exact = moving_beam_rise(
        spread, places[0] - end, places[1] - y, -places[2], 50.0, 1.0, DIFFUSIVITY,
        HEAT_CAPACITY, RADIUS / 2, times[-1],
    )  # fmt: skip
    rise = temperatures[-1] - 300
    np.testing.assert_allclose(rise, exact, atol=0.03 * exact.max())
    # The round Gaussian of the same size is another beam
    gaussian = get_source(track([0, y, 0], [end, y, 0]), None, 1e-4, beam_radius=shape.radius)  # fmt: skip
    other = get_all(gaussian, material)[1][-1] - 300
    assert np.abs(other - exact).max() > 0.08 * exact.max()


@pytest.mark.parametrize("inner", [0.0, 0.5])
def test_middle_of_a_standing_flat_top_or_ring_on_the_surface(inner):
    """Carslaw and Jaeger, for a disc that heats a surface evenly. A ring is a disc less
    a smaller one."""
    spacing, radius, time = 4e-6, 40e-6, 2e-4
    material = Material([21, 21, 10], origin=[0, 0, -9 * spacing], spacing=[spacing] * 3)
    middle = [10 * spacing, 10 * spacing, 0]
    path = LaserPath([middle], [middle], [0.0], [time], [10.0])
    shape = BeamShape.ring(inner * radius, radius)
    source = get_source(path, shape, 5e-5, beam_depth=0.0, absorptivity=1.0)
    times, temperatures = get_all(source, material)

    def get_rise(radius, times):
        length = np.sqrt(DIFFUSIVITY * times)
        x = radius / (2 * length)
        integral = np.exp(-(x**2)) / np.sqrt(np.pi) - x * erfc(x)
        return 2 * length / CONDUCTIVITY * (1 / np.sqrt(np.pi) - integral)

    flux = 10.0 / (np.pi * radius**2 * (1 - inner**2))
    exact = flux * get_rise(radius, times[1:])
    if inner > 0:
        exact -= flux * get_rise(inner * radius, times[1:])
    rise = temperatures[1:].reshape(-1, 21, 21, 10)[:, 10, 10, -1] - 300
    np.testing.assert_allclose(rise, exact, rtol=0.03)


@all_beams
def test_all_the_heat_of_a_shape_is_in_the_metal(monkeypatch, name):
    """Over two layers, melting and freezing."""
    material = make_block([20, 14, 8])
    path = LaserPath.from_list(
        [
            track([2e-5, 5e-5, -2.4e-5], [1.2e-4, 5e-5, -2.4e-5]),
            track([1.2e-4, 6e-5, 0], [2e-5, 7e-5, 0], 50.0, start_time=2e-4),
        ]
    )
    source = get_source(path, BEAMS[name][0], cooling_time=1e-4, **LATENT_HEAT)
    bodies = watch_body(monkeypatch, source)
    heat, times = [], []
    for time, _ in source.get_temperatures(material):
        heat.append(bodies[0].get_total_heat())
        times.append(time)
    ends = path.end_times
    times = np.array(times)
    given = np.minimum(times, ends[0]) * 100
    given += np.clip(times - 2e-4, 0, ends[1] - 2e-4) * 50
    # The depth of the beam goes down to the edge of the body
    np.testing.assert_allclose(heat, 0.5 * given, rtol=1e-6, atol=1e-12)


def test_a_beam_beside_the_body_heats_nothing():
    material = make_block([10, 10, 5])
    shape = BEAMS["flat top"][0]
    for start in ([1e-3, 0, 0], [-1e-3, 0, 0]):
        path = LaserPath([start], [start], [0.0], [1e-5], [100.0])
        source = get_source(path, shape, margin=0.0)
        np.testing.assert_array_equal(get_all(source, material)[1], 300)


def test_a_measured_round_gaussian_gives_the_default_beam():
    """Also from a noisy camera picture with a background."""
    material = make_block([30, 15, 6])
    path = track([4e-5, 5.6e-5, 0], [1.6e-4, 5.6e-5, 0])
    default = get_all(get_source(path, None, beam_radius=RADIUS), material)[1][-1]
    pixel = 2e-6
    clean = draw_gaussian(RADIUS, pixel)
    noise = np.random.default_rng(0).normal(0, 0.005, clean.shape)
    for picture, background, limit in ((clean, 0, 2e-3), (clean + noise + 0.1, 0.105, 0.02)):  # fmt: skip
        shape = BeamShape(picture, pixel, background)
        found = get_all(get_source(path, shape), material)[1][-1]
        np.testing.assert_allclose(found, default, atol=limit * np.ptp(default))
    assert shape.radius == pytest.approx(RADIUS, rel=0.05)


@needs_gpu
def test_gpu_gives_the_shape_of_the_cpu():
    material = make_block([20, 12, 8])
    path = track([0, 4e-5, 0], [1.2e-4, 4e-5, 0])
    shape = BEAMS["ellipse"][0]
    on_cpu = get_all(get_source(path, shape, **LATENT_HEAT), material)[1][-1]
    source = get_source(path, shape, device="gpu", **LATENT_HEAT)
    for _, last in source.get_temperatures(material):
        pass
    np.testing.assert_allclose(last.get(), on_cpu, rtol=1e-9)


# Core Sample ----------------------------------------------------------------------


@all_beams
@pytest.mark.parametrize("column", [None, (0.6, 5e-4)])
def test_patch_keeps_the_heat_of_a_shape_in_the_metal(name, column):
    """Over gaps and beside edges, on the fine grid and on its way to that of the part."""
    solid = np.random.default_rng(4).random((16, 14, 6)) < 0.8
    solid[8, 7, 5] = True
    grid = make_grid(solid)
    shape = BEAMS[name][0]
    scans = np.array([[0.0, 2e-4, 4.1e-4, 3.6e-4, 0.4, 0.2, 80.0]])
    if column is not None:
        scans = np.column_stack([scans, [90e-6]])
    widths, parts = (shape.detail, 30e-6), np.array([5, 5, 3])
    patch = Patch(grid, scans, widths, 2.0, 2.5e-4, parts, column, shape)
    patch.follow(0.0, 2e-4, 20, np.argwhere(solid)[:1] + grid.offset)
    heat = 80.0 * 2e-4 * 2.0
    volume = np.prod(patch.spacing)
    np.testing.assert_allclose(patch.rise.sum(dtype=float) * volume, heat, rtol=1e-5)
    assert np.all(patch.rise[~patch.solid] == 0)
    patch.give_to(grid)
    np.testing.assert_allclose(grid.heat, heat, rtol=1e-5)


@pytest.mark.parametrize(
    "shape, spread",
    [
        (BeamShape.flat_top(80e-6), spread_disc(80e-6)),
        (BeamShape.ring(48e-6, 80e-6), spread_ring(48e-6, 80e-6)),
        (BeamShape.elliptical(80e-6, 40e-6, 30), spread_ellipse(80e-6, 40e-6, 30)),
    ],
    ids=BEAMS,
)
def test_map_of_a_track_matches_the_exact_temperature(shape, spread):
    part = make_part([22, 20, 1])
    top = part.spacing[2]
    start, end = np.array([2.5e-4, 5e-4, top]), np.array([8.5e-4, 5e-4, top])
    path = track(start, end, 250.0)
    model = make_map(
        path, beam_radius=None, beam_shape=shape, absorptivity=0.5, end_time=0.01
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        result = part.run(model)
    time = result.extract("solidification_time")
    froze = np.flatnonzero(np.isfinite(time))
    assert len(froze) >= 20
    gradient = result.extract("thermal_gradient").components[froze]
    places = part.extract(["x", "y", "z"])[froze]
    for place, now, found in zip(places, time[froze], gradient):
        on = min(now, path.end_times[-1])

        def get_rise(place):
            ahead, across, _ = place - start - [on, 0, 0]
            return moving_beam_rise(
                spread, ahead, across, top - place[2], 125.0, 1.0, DIFFUSIVITY,
                HEAT_CAPACITY, 30e-6, on, now - on,
            )  # fmt: skip

        assert abs(300 + get_rise(place) - 1609) < 1.5
        shifts = 1e-7 * np.eye(3)
        exact = [(get_rise(place + d) - get_rise(place - d)) / 2e-7 for d in shifts]
        np.testing.assert_allclose(found, exact, atol=0.01 * np.linalg.norm(exact))


def test_map_of_a_part_with_an_elliptical_beam_that_is_round():
    """Several tracks in two layers beside a step, against the default beam."""
    solid = np.ones((14, 10, 2), dtype=int)
    solid[8:, :, 1] = 0
    part = make_part([14, 10, 2]).create_fields({"solid": solid.ravel()})
    path = scan_layers(part, 200.0, 1.0, 1e-4)
    round_beam = BeamShape.elliptical(80e-6, 80e-6)
    default = part.run(make_map(path))
    found = part.run(make_map(path, beam_radius=None, beam_shape=round_beam))
    np.testing.assert_array_equal(found.extract("melt_count"), default.extract("melt_count"))  # fmt: skip
    for label in ("front_speed", "preheat"):
        first, second = found.extract(label), default.extract(label)
        np.testing.assert_allclose(first, second, atol=0.01 * np.nanmax(second))
    # Where a point barely melts the front almost stands still, and its place and gradient
    # hang on much less than 1 K
    melts = default.extract("front_speed") > 0.02
    assert melts.sum() > 100
    first, second = [
        get_length(each.extract("thermal_gradient"))[melts] for each in (found, default)
    ]
    np.testing.assert_allclose(first, second, rtol=0.01)

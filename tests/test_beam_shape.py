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
from gpu_check import needs_gpu
from process_theory import (
    moving_beam_rise,
    spread_disc,
    spread_ellipse,
    spread_ring,
)
from scipy.special import erfc
from test_core_sample import get_length, make_grid, make_map, make_part
from test_hot_swap_finite_difference import LATENT_HEAT, get_all, watch_body

from materialite import Material
from materialite.core_sample import scan_layers, thermal_map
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


def draw_cross():
    """A picture with most of the heat in a line along y, and the rest in one along x."""
    pixels = np.arange(-280, 281) * 1e-6
    along_y, along_x = [
        spread_ellipse(15e-6, 110e-6, turn)(pixels, pixels[:, None], 0.0)
        for turn in (0, 90)
    ]
    return BeamShape(0.9 * along_y + 0.1 * along_x, 1e-6)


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
    assert 0.35 < ring.finest / 10e-6 < 0.5
    # No finer than a sixth of the radius
    assert ring.detail == pytest.approx(50e-6 / 6, rel=1e-3)
    # Heat is even within a pixel, so one pixel alone is as wide as a square
    square = np.pad([[1.0]], 1)
    assert BeamShape(square, 6e-6).radius == pytest.approx(12e-6 / np.sqrt(12))
    assert BeamShape(square, 6e-6).width == pytest.approx(6e-6 / np.sqrt(12))


@pytest.mark.parametrize("inner", [99.6e-6, 99.99e-6])
def test_a_very_thin_ring_is_quick_to_draw_and_keeps_its_heat(inner):
    ring = BeamShape.ring(inner, 100e-6)
    assert len(ring._below) < 600
    assert ring.radius == pytest.approx(np.hypot(inner, 100e-6), rel=1e-3)
    edges = np.array([-101e-6, -70e-6, 70e-6, 101e-6])
    # A quarter of the ring is beyond each side of the square inside of it
    share = 2 * np.arccos(0.7) / (2 * np.pi)
    shares = ring.get_shares(edges, edges)
    assert shares[0].sum() == pytest.approx(share, rel=0.01) and shares[1, 1] < 1e-6


def test_detail_along_each_axis():
    """That of a Gaussian is one over the root of a diagonal number of the inverse of its
    covariance."""
    for angle in (0.0, 20.0, 45.0, 90.0):
        ellipse = BeamShape.elliptical(120e-6, 40e-6, angle)
        cos, sin = np.cos(np.deg2rad(angle)), np.sin(np.deg2rad(angle))
        across_x = np.sqrt((cos / 60e-6) ** 2 + (sin / 20e-6) ** 2)
        across_y = np.sqrt((sin / 60e-6) ** 2 + (cos / 20e-6) ** 2)
        expected = 1 / np.array([across_x, across_y])
        assert ellipse.details == pytest.approx(expected, rel=1e-4)
        assert min(ellipse.details) >= ellipse.detail
    # In the cross only the weak line is fine along y
    for beam in (BeamShape.flat_top(50e-6), BeamShape.ring(45e-6, 50e-6), draw_cross()):
        assert beam.details == (beam.detail, beam.detail)


def test_a_narrow_ellipse_is_quick_to_draw_and_has_its_size():
    ellipse = BeamShape.elliptical(100e-6, 5e-6, 45.0)
    assert max(ellipse._below.shape) < 2100
    assert ellipse.width == pytest.approx(50e-6, rel=1e-3)
    assert ellipse.radius == pytest.approx(np.sqrt(100 * 5) * 1e-6, rel=1e-3)


def test_shares_are_the_heat_on_each_box():
    edges = np.linspace(-60e-6, 60e-6, 25)
    flat = BeamShape.flat_top(50e-6).get_shares(edges, edges)
    assert flat.sum() == pytest.approx(1, abs=1e-12)
    assert flat[12, 12] == pytest.approx(5e-6**2 / (np.pi * 50e-6**2), rel=1e-3)
    # To rounding, which is not the same on every machine
    assert flat[0, 12] == pytest.approx(0, abs=1e-15)
    ring = BeamShape.ring(30e-6, 50e-6).get_shares(edges, edges)
    assert ring.sum() == pytest.approx(1, abs=1e-12)
    assert ring[12, 12] == pytest.approx(0, abs=1e-15)
    # Boxes of any width, some of them inside one pixel, and several grids at once
    uneven = np.sort(np.random.default_rng(0).uniform(-5e-5, 5e-5, (3, 400)))
    uneven[:, [0, -1]] = -6e-5, 6e-5
    shares = BeamShape.flat_top(50e-6).get_shares(uneven, uneven[::-1])
    np.testing.assert_allclose(shares.sum(axis=(1, 2)), 1, atol=1e-12)
    # Rounding below zero is cut off
    assert shares.min() >= 0


def test_a_picture_lies_on_the_metal_as_on_a_screen():
    """The brightest pixel is at the upper right: high x and high y. The next one is at the
    lower right."""
    picture = np.zeros((5, 7))
    picture[1, 5], picture[3, 5], picture[3, 1] = 4, 3, 1
    shape = BeamShape(picture, 1e-6)
    # The center of the heat is in the middle
    ends = np.array([-1e-5, 0, 1e-5])
    expected = [[0.125, 0], [0.375, 0.5]]
    np.testing.assert_allclose(shape.get_shares(ends, ends), expected, atol=1e-12)
    # Its middle is at an x of 5 and a y of 2 from the lower left pixel
    assert shape.extent == pytest.approx(4e-6)


def test_the_angle_turns_the_ellipse_counterclockwise():
    ends = np.array([-1e-3, 0, 1e-3])
    shares = BeamShape.elliptical(90e-6, 30e-6, 45.0).get_shares(ends, ends)
    assert shares[0, 0] + shares[1, 1] > 0.75
    # At 30 degrees more of the heat ahead is at high y, but it is still wider along x
    turned = BeamShape.elliptical(90e-6, 30e-6, 30.0)
    x = np.linspace(-3e-4, 3e-4, 301)
    shares, x = turned.get_shares(x, x), (x[1:] + x[:-1]) / 2
    a, b, half = 45e-6**2, 15e-6**2, np.sqrt(0.75) / 2
    assert x @ shares @ x == pytest.approx((a - b) * half, rel=0.01)
    assert shares.sum(axis=1) @ x**2 == pytest.approx(0.75 * a + 0.25 * b, rel=0.01)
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


def test_tables_that_can_be_read_wrongly_are_refused(tmp_path):
    path = tmp_path / "beam.csv"
    for text, match in (
        ("1,5;2,3\n4,5;1,0\n", "decimal commas"),
        ("1,5\t2,3\n4,5\t1,0\n", "decimal commas"),
        ("1,5 2,3\n4,5 1,0\n", "decimal commas"),
        ("a,b\n1,2\n", "Row 1 .* not a number.*headers"),
        ("# x (um), y (um)\n1,2\n", "Row 1 .* not a number.*headers"),
        ("1,2\n3,?\n", "Row 2 .* not a number"),
        ("1,,2\n1,,2\n", "Row 1 .* nothing in column 2"),
        ("1,2,\n1,2,\n", "Row 1 .* nothing in column 3"),
        ("1,2\n1,2,3\n", "Row 2 .* has 3 numbers, and the first has 2"),
        ("", "rows and columns"),
    ):
        path.write_text(text)
        with pytest.raises(ValueError, match=match):
            BeamShape.from_file(path, 2e-6)
    rows = "0, 0, 0e-3,0\n0, 1, 1e0,0\n\n0,0,0,0\n"
    for table in (rows, rows.replace(", ", ";").replace(",", ";"), rows.replace(",", " ")):
        path.write_text(table)
        assert BeamShape.from_file(path, 3e-6).extent == pytest.approx(3e-6)


def test_warns_when_the_noise_of_a_camera_holds_heat():
    """Too faint at the border to see, but there are many pixels."""
    pixel, radius = 2e-6, 50e-6
    picture = draw_gaussian(radius, pixel, 501)
    picture += np.random.default_rng(0).normal(0, 0.005, picture.shape) + 0.1
    with pytest.warns(UserWarning, match="Crop the picture.*higher background"):
        shape = BeamShape(picture, pixel, background=0.1)
    assert shape.radius > 1.5 * radius
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # As the warning says
        shape = BeamShape(picture[188:313, 188:313], pixel, background=0.105)
    assert shape.radius == pytest.approx(radius, rel=0.02)


def test_warns_when_the_border_of_a_picture_is_bright():
    picture = draw_gaussian(RADIUS, 2e-6)
    with pytest.warns(UserWarning, match="slightly higher background"):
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
        ((np.ma.masked_less(picture, 0.1), 1e-6), "masked"),
        ((picture, (1e-6, 2e-6)), "pixels are square"),
        ((picture, 2.0), "in m"),
    ):
        with pytest.raises(ValueError, match=match):
            BeamShape(*wrong)
    for radii in ((-1e-6, 1e-5), (2e-5, 1e-5), (0, np.inf)):
        with pytest.raises(ValueError, match="outer radius"):
            BeamShape.ring(*radii)
    with pytest.raises(ValueError, match="radii must be"):
        BeamShape.elliptical(1e-5, 0)
    with pytest.raises(ValueError, match="100 times"):
        BeamShape.elliptical(1e-3, 1e-6)
    for wrong in (lambda: BeamShape.flat_top(50), lambda: BeamShape.elliptical(50, 40)):
        with pytest.raises(ValueError, match="radius is in m"):
            wrong()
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


def test_advice_about_keyholes_does_not_go_in_circles():
    """With a shape neither warning sends to the other setting of column_share."""
    path = track([0, 0, 0], [1e-4, 0, 0], 300.0)
    flat, material = BeamShape.flat_top(RADIUS), make_block([4, 4, 4])
    for shape, size, advice in ((flat, None, False), (None, RADIUS, True)):
        source = get_source(path, shape, beam_radius=size, liquidus_temperature=1609.0)
        with pytest.warns(UserWarning, match="digs a keyhole") as caught:
            next(source.get_temperatures(material))
        said = str(caught[0].message)
        assert ("Set column_share" in said) == advice
        assert ("Set beam_depth from a measurement" in said) != advice
    with pytest.warns(UserWarning, match="Set beam_depth from a measurement"):
        part = make_part([8, 8, 1])
        lines = scan_layers(part, 300.0, 1.0, 1e-4)
        part.run(make_map(lines, beam_radius=None, beam_shape=flat))


# Finite differences ---------------------------------------------------------------


def test_the_laser_moves_no_further_in_a_step_than_the_beam_is_fine(monkeypatch):
    """Along the narrow side of an ellipse, in metal in which heat hardly moves."""
    path = track([0, 4e-5, 0], [2e-4, 4e-5, 0])
    shape = BeamShape.elliptical(10e-6, 60e-6)
    assert shape.detail == pytest.approx(5e-6, rel=0.01)
    source = get_source(path, shape, 1.0, conductivity=0.1)
    bodies = watch_body(monkeypatch, source)
    steps = []
    temperatures = source.get_temperatures(make_block([20, 10, 4]))
    next(temperatures)
    take_step = bodies[0].take_step
    monkeypatch.setattr(
        bodies[0], "take_step", lambda *each: (steps.append(each), take_step(*each))
    )
    list(temperatures)
    assert 40 <= len(steps) < 45


def test_the_default_margin_holds_a_beam_wider_than_its_radius(monkeypatch):
    """A beam that is on for a moment, so its heat has not spread."""
    shape = BeamShape.elliptical(100e-6, 20e-6)
    assert shape.extent > 2 * shape.radius
    middle = [2e-5, 2e-5, 0]
    path = LaserPath([middle], [middle], [0.0], [1e-7], [100.0])
    source = get_source(path, shape, beam_depth=0.0)
    bodies = watch_body(monkeypatch, source)
    get_all(source, make_block([6, 6, 4]))
    np.testing.assert_allclose(bodies[0].get_total_heat(), 0.5 * 100 * 1e-7, rtol=1e-6)


def test_warns_when_the_points_are_too_far_apart_for_a_ring():
    path = track([0, 0, 0], [1e-5, 0, 0], 1.0)
    material = make_block([4, 4, 4])
    with pytest.warns(UserWarning, match="walls of a ring.*spacing of 4.* um or less"):
        next(get_source(path, BeamShape.ring(36e-6, 40e-6)).get_temperatures(material))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        next(get_source(path, BEAMS["ring"][0]).get_temperatures(material))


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
    "shape, spread, limit",
    [
        (BeamShape.flat_top(80e-6), spread_disc(80e-6), 0.01),
        (BeamShape.ring(48e-6, 80e-6), spread_ring(48e-6, 80e-6), 0.01),
        (BeamShape.elliptical(80e-6, 40e-6, 30), spread_ellipse(80e-6, 40e-6, 30), 0.01),
        # With one point of the fine grid for each of the part along the wide side, the
        # errors would be above these
        (BeamShape.elliptical(30e-6, 200e-6), spread_ellipse(30e-6, 200e-6, 0), 0.0042),
        (BeamShape.elliptical(200e-6, 30e-6), spread_ellipse(200e-6, 30e-6, 0), 0.002),
    ],
    ids=[*BEAMS, "wide across the track", "wide along the track"],
)
def test_map_of_a_track_matches_the_exact_temperature(shape, spread, limit):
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
        np.testing.assert_allclose(found, exact, atol=limit * np.linalg.norm(exact))


def test_fine_grids_are_only_fine_where_the_beam_is(monkeypatch):
    # Without this the results are as good, and only the time tells
    found = []

    class Noting(Patch):
        def __init__(self, *args):
            super().__init__(*args)
            found.append(tuple(self.parts))

    monkeypatch.setattr(thermal_map, "Patch", Noting)
    even, uneven = make_part([6, 6, 1]), make_part([15, 5, 1], [20e-6, 60e-6, 40e-6])
    middle = [1.5e-4, 1.5e-4, 4e-5]
    path = LaserPath([middle], [middle], [0.0], [1e-6], [100.0])
    settings = dict(beam_radius=None, beam_depth=60e-6)
    for part, shape, parts in [
        (even, BeamShape.elliptical(80e-6, 80e-6), (3, 3, 3)),
        (even, BeamShape.elliptical(44e-6, 80e-6), (5, 3, 3)),
        (even, BeamShape.elliptical(220e-6, 44e-6), (3, 5, 3)),
        (even, BeamShape.elliptical(220e-6, 220e-6), (1, 1, 3)),
        (even, BeamShape.elliptical(200e-6, 44e-6, 45), (5, 5, 3)),
        (even, draw_cross(), (11, 11, 3)),
        # With other spacings along x and y a round beam has other parts there too
        (uneven, BeamShape.elliptical(80e-6, 80e-6), (1, 3, 3)),
        (uneven, BeamShape.flat_top(160e-6), (1, 3, 3)),
        (uneven, BeamShape.elliptical(220e-6, 44e-6), (3, 7, 3)),
    ]:
        found.clear()
        part.run(make_map(path, beam_shape=shape, **settings))
        assert set(found) == {parts}


def test_map_warns_when_a_beam_takes_much_longer():
    part = make_part([6, 6, 1])
    middle = [1.5e-4, 1.5e-4, 4e-5]
    path = LaserPath([middle], [middle], [0.0], [1e-6], [100.0])
    settings = dict(beam_radius=None, beam_depth=RADIUS)
    with pytest.warns(UserWarning, match="roughly .* times as long"):
        part.run(make_map(path, beam_shape=BEAMS["ring"][0], **settings))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        part.run(make_map(path, beam_shape=BEAMS["flat top"][0], **settings))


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


@pytest.mark.parametrize("narrow", [1e-6, 3e-6, 7e-6, 1e-5])
def test_radii_exactly_100_times_apart_are_allowed(narrow):
    # 100 * 1e-6 is 9.999999999999999e-05 in floating point, below 100e-6
    for radii in [(narrow, 100 * narrow), (narrow, float(f"{narrow * 100:.3g}"))]:
        BeamShape.elliptical(*radii)
        BeamShape.elliptical(*radii[::-1])
    with pytest.raises(ValueError, match="100 times"):
        BeamShape.elliptical(narrow, 100.001 * narrow)

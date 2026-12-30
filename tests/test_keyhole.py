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

"""The column of heat under a laser that makes a keyhole, in both programs with it."""

import warnings

import numpy as np
import pytest
from process_theory import moving_gaussian_rise
from test_core_sample import get_exact, make_grid, make_map, make_part
from test_hot_swap import needs_gpu
from test_hot_swap_finite_difference import LATENT_HEAT, get_all, watch_body

from materialite import Material
from materialite.core_sample import scan_layers
from materialite.core_sample.heat import Patch
from materialite.hot_swap import FiniteDifferenceTemperature
from materialite.models import LaserPath
from materialite.models.keyhole import (
    get_column_depths,
    get_keyhole_depth,
    get_keyhole_number,
)

# In718 near its liquidus, and the rise to that
CONDUCTIVITY, HEAT_CAPACITY, LIQUIDUS = 25.0, 5.2e6, 1609.0
METAL = CONDUCTIVITY, HEAT_CAPACITY, LIQUIDUS - 300.0
RADIUS = 30e-6
SPACING = 7.5e-6


def track(start, end, power=100.0, start_time=0.0, speed=1.0):
    return LaserPath.single_line_scan(start, end, speed, power, start_time=start_time)


def get_source(path, share=0.6, time_step=1e-5, **changes):
    settings = dict(
        conductivity=CONDUCTIVITY,
        volumetric_specific_heat=HEAT_CAPACITY,
        absorptivity=0.7,
        liquidus_temperature=LIQUIDUS,
        column_share=share,
    )
    return FiniteDifferenceTemperature(
        path, time_step, RADIUS, **{**settings, **changes}
    )


# The law --------------------------------------------------------------------------


def test_the_law_gives_numbers_worked_out_by_hand():
    # 200 W, 1 m/s, 50 um, diffusivity 5e-6 m^2/s, heat capacity 5e6 J/(m^3 K), 1000 K:
    # sqrt(5e-6 * 1.25e-13) = 7.90569e-10, times pi * 5e9 is 12.4182 W
    metal = 50e-6, 25.0, 5e6, 1000.0
    number = get_keyhole_number(200.0, 1.0, *metal)
    assert number == pytest.approx(16.1054, rel=1e-5)
    depth = get_keyhole_depth(200.0, 1.0, *metal)
    assert depth == pytest.approx(0.4 * (16.1054 - 1.4) * 50e-6, rel=1e-5)


def test_the_law_for_several_scans_and_at_its_ends():
    metal = 50e-6, 25.0, 5e6, 1000.0
    powers, speeds = [0.0, 10.0, 200.0, 200.0, 0.0], [1.0, 1.0, 1.0, 4.0, 0.0]
    numbers = get_keyhole_number(powers, speeds, *metal)
    assert numbers[0] == numbers[4] == 0
    assert numbers[3] == pytest.approx(numbers[2] / 2)
    depths = get_keyhole_depth(powers, speeds, *metal)
    assert list(depths[[0, 1, 4]]) == [0, 0, 0]
    assert np.isinf(get_keyhole_number(1.0, 0.0, *metal))
    assert np.isnan(get_keyhole_depth(np.nan, 1.0, *metal))


def test_the_column_starts_from_the_depth_of_the_rest_without_a_jump():
    powers = np.linspace(1, 100, 400)
    depths = get_column_depths(powers, np.ones(400), 0.5, 40e-6, RADIUS, *METAL)
    assert depths[0] == 40e-6 and depths[-1] > 80e-6
    assert np.all(np.diff(depths) >= 0) and np.diff(depths).max() < 0.5e-6


def test_warns_only_when_the_heat_does_not_go_as_deep_as_the_keyhole():
    path = track([0, 0, 0], [1e-4, 0, 0])
    material = Material([4, 4, 4], origin=[0, 0, -3 * SPACING], spacing=[SPACING] * 3)
    part = make_part([8, 8, 1])
    lines = scan_layers(part, 300.0, 1.0, 1e-4)
    with pytest.warns(UserWarning, match="1 of 1 scans.*do not trust its depth"):
        next(get_source(path, 0.0).get_temperatures(material))
    with pytest.warns(UserWarning, match="Set column_share"):
        part.run(make_map(lines, beam_radius=40e-6))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        # With a column, a shallow pool, enough depth already, or an unknown liquidus
        next(get_source(path).get_temperatures(material))
        for changes in (
            dict(absorptivity=0.1),
            dict(beam_depth=2e-4),
            dict(liquidus_temperature=None),
        ):
            next(get_source(path, 0.0, **changes).get_temperatures(material))
        part.run(make_map(lines, beam_radius=40e-6, column_share=0.6))
        part.run(make_map(lines))


def test_warns_where_the_law_does_not_hold():
    """Scans with keyhole numbers of 2.3, 9 and 55, and one with the laser off."""
    powers, speeds = np.array([18.0, 70.0, 70.0, 0.0]), np.array([1.0, 1.0, 0.027, 1.0])
    numbers = get_keyhole_number(powers, speeds, RADIUS, *METAL)
    assert 2 < numbers[0] < 6 < numbers[1] < 38 < numbers[2]

    def get_messages(which, share=0.6):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            get_column_depths(
                powers[which], speeds[which], share, 1e-3, RADIUS, *METAL
            )
        return [str(each.message) for each in caught]

    low, high = get_messages(slice(None))
    assert "In 1 of 3 scans the keyhole number is below 6 (down to 2." in low
    assert "absorbs less" in low
    assert "In 1 of 3 scans the keyhole number is above 38 (up to" in high
    assert get_messages([1, 3]) == [] and get_messages(slice(None), 0.0) == []
    # Both programs say it
    path = scan_layers(make_part([8, 8, 1]), 100.0, 1.0, 1e-4)
    with pytest.warns(UserWarning, match="no full keyhole"):
        make_part([8, 8, 1]).run(make_map(path, column_share=0.5))
    material = Material([4, 4, 4], origin=[0, 0, -3 * SPACING], spacing=[SPACING] * 3)
    slow = track([0, 0, 0], [1e-6, 0, 0], speed=0.02)
    with pytest.warns(UserWarning, match="not measured that far"):
        next(get_source(slow).get_temperatures(material))


@pytest.mark.parametrize("share, margin", [(1.0, 0.0), (0.5, 0.0), (1.0, 1e-4)])
def test_warns_when_a_thin_margin_loses_the_heat_of_the_column(
    monkeypatch, share, margin
):
    material = Material([30, 20, 11], spacing=[SPACING] * 3)
    top = 10 * SPACING
    path = track([8e-5, 7e-5, top], [1.4e-4, 7e-5, top], 300.0)
    source = get_source(path, share, margin=margin)
    bodies = watch_body(monkeypatch, source)
    with pytest.warns(UserWarning, match="goes in below the body and is lost") as caught:
        times, _ = get_all(source, material)
    said = float(str(caught[0].message).split("%")[0]) / 100
    # Beside the body some more of it is lost
    lost = 1 - bodies[0].get_total_heat() / (210.0 * times[-1])
    assert said > 0.01 and lost == pytest.approx(said, abs=0.02)


def test_the_default_margin_holds_a_column_deeper_than_the_heat_spreads(monkeypatch):
    material = Material([12, 10, 6], origin=[0, 0, -5 * SPACING], spacing=[SPACING] * 3)
    source = get_source(track([0, 0, 0], [6e-5, 0, 0], 300.0, speed=2.0), 1.0)
    bodies = watch_body(monkeypatch, source)
    times, _ = get_all(source, material)
    given = 0.7 * 300.0 * times[-1]
    np.testing.assert_allclose(bodies[0].get_total_heat(), given, rtol=1e-3)


@pytest.mark.parametrize("radius", [25e-6, 30e-6, 34e-6, 37e-6])
def test_the_depth_that_the_warning_names_ends_it(radius):
    scan = [70.0], [1.0], 0.0
    with pytest.warns(UserWarning) as caught:
        get_column_depths(*scan, 1e-5, radius, *METAL)
    named = float(str(caught[0].message).split("a depth of ")[1].split(" um")[0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        get_column_depths(*scan, named * 1e-6, radius, *METAL)


def test_refuses_a_column_that_makes_no_sense():
    path = track([0, 0, 0], [1e-4, 0, 0])
    for power in (-1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="power of each scan"):
            get_column_depths([100.0, power], [1.0, 1.0], 0.5, 1e-5, RADIUS, *METAL)
    for share in (-0.1, 1.1, np.nan):
        with pytest.raises(ValueError, match="column_share is a fraction"):
            get_source(path, share)
        with pytest.raises(ValueError, match="column_share is a fraction"):
            make_map(path, column_share=share)
    for liquidus in (None, 200.0, np.nan):
        with pytest.raises(ValueError, match="needs a liquidus temperature"):
            get_source(path, liquidus_temperature=liquidus)
    middle = [2.25e-4, 2.25e-4, 4e-5]
    still = LaserPath([middle], [middle], [0.0], [1e-3], [100.0])
    part = make_part([9, 9, 1])
    with pytest.raises(ValueError, match="only for a laser that moves"):
        part.run(make_map(still, column_share=0.5))
    with pytest.raises(ValueError, match="only for a laser that moves"):
        next(get_source(still).get_temperatures(part))


# Finite differences ---------------------------------------------------------------


@pytest.mark.parametrize("share", [0.6, 1.0])
def test_finite_differences_match_the_exact_two_part_beam(share):
    end = 3e-4
    material = Material(
        [44, 12, 24], origin=[0, 0, -23 * SPACING], spacing=[SPACING] * 3
    )
    source = get_source(track([0, 0, 0], [end, 0, 0]), share)
    times, temperatures = get_all(source, material)
    column = get_keyhole_depth(70.0, 1.0, RADIUS, *METAL)
    assert column > 2 * RADIUS
    x, y, z = (material.extract(axis) for axis in "xyz")
    exact = 0
    for part, depth in ((1 - share, RADIUS), (share, column)):
        exact = exact + part * moving_gaussian_rise(
            x - end, y, -z, 70.0, 1.0, CONDUCTIVITY / HEAT_CAPACITY, HEAT_CAPACITY,
            RADIUS / 2, times[-1], source_depth=depth / 2,
        )  # fmt: skip
    rise = temperatures[-1] - 300
    np.testing.assert_allclose(rise, exact, atol=0.015 * exact.max())
    # Below, where the heat of the column is
    low = z < -column / 2
    np.testing.assert_allclose(rise[low], exact[low], atol=0.02 * exact[low].max())


def test_all_the_heat_of_a_column_is_in_the_metal(monkeypatch):
    """Two layers, with a column of another depth in each, melting and freezing."""
    material = Material([20, 14, 8], spacing=[SPACING] * 3)
    path = LaserPath.from_list(
        [
            track([2e-5, 5e-5, 3e-5], [1.2e-4, 5e-5, 3e-5]),
            track([1.2e-4, 6e-5, 5.25e-5], [2e-5, 6e-5, 5.25e-5], 50.0, 2e-4, 0.5),
        ]
    )
    source = get_source(path, cooling_time=1e-4, **LATENT_HEAT)
    bodies = watch_body(monkeypatch, source)
    heat, times = [], []
    for time, _ in source.get_temperatures(material):
        heat.append(bodies[0].get_total_heat())
        times.append(time)
    first, second = bodies[0].columns
    assert first > second > RADIUS
    times = np.array(times)
    given = np.minimum(times, 1e-4) * 100 + np.clip(times - 2e-4, 0, 2e-4) * 50
    np.testing.assert_allclose(heat, 0.7 * given, rtol=2e-3, atol=1e-12)


def test_finite_differences_without_a_keyhole_are_those_without_a_column():
    material = Material([16, 8, 8], origin=[0, 0, -7 * SPACING], spacing=[SPACING] * 3)
    path = track([0, 0, 0], [1e-4, 0, 0], 20.0)
    settings = dict(margin=2e-4)
    ends = [
        get_all(get_source(path, share, **settings), material)[1] for share in (0, 0.6)
    ]
    np.testing.assert_array_equal(*ends)


def test_each_scan_has_its_own_column():
    """Two scans far apart give what each of them gives alone."""
    material = Material(
        [12, 60, 10], origin=[0, 0, -9 * SPACING], spacing=[SPACING] * 3
    )
    far = 59 * SPACING
    pieces = [
        track([0, 0, 0], [8e-5, 0, 0]),
        track([0, far, 0], [8e-5, far, 0], 60.0, 8e-5),
    ]
    settings = dict(margin=3e-4, time_step=4e-6)
    both = get_all(get_source(LaserPath.from_list(pieces), **settings), material)[1][-1]
    second = get_all(get_source(pieces[1], **settings), material)[1][-1]
    near = material.extract("y") > 40 * SPACING
    np.testing.assert_allclose(both[near], second[near], rtol=1e-3)


@needs_gpu
def test_gpu_gives_the_column_of_the_cpu():
    material = Material(
        [20, 12, 10], origin=[0, 0, -9 * SPACING], spacing=[SPACING] * 3
    )
    path = track([0, 3e-5, 0], [1.2e-4, 3e-5, 0])
    on_cpu = get_all(get_source(path, **LATENT_HEAT), material)[1][-1]
    for _, last in get_source(path, device="gpu", **LATENT_HEAT).get_temperatures(
        material
    ):
        pass
    np.testing.assert_allclose(last.get(), on_cpu, rtol=1e-9)


@pytest.mark.parametrize(
    "power, speed, diameter, depth, width",
    [
        (285.0, 0.96, 67e-6, 139.7e-6, 136.3e-6),
        (285.0, 0.96, 49e-6, 227.2e-6, 106.2e-6),
        (285.0, 0.96, 82e-6, 102.4e-6, 141.7e-6),
        (285.0, 1.2, 67e-6, 109.7e-6, 112.9e-6),
        (285.0, 0.8, 67e-6, 176.5e-6, 156.1e-6),
        (325.0, 0.96, 67e-6, 166.1e-6, 134.3e-6),
        (245.0, 0.96, 67e-6, 116.9e-6, 129.4e-6),
    ],
)
def test_melt_pools_of_measured_tracks(power, speed, diameter, depth, width):
    """Single tracks on bare In718 of NIST's AM Bench 2022, AMB2022-03: the melt pools
    are off by no more than the notes of the source say, and one point's rounding."""
    spacing = 10e-6
    material = Material(
        [3, 9, 24], origin=[0, 0, -23 * spacing], spacing=[spacing] * 3
    )
    path = track([-8e-4, 0, 0], [4e-4, 0, 0], power, speed=speed)
    source = FiniteDifferenceTemperature(
        path, 8e-6, diameter / 2, conductivity=25.0, absorptivity=0.7,
        volumetric_specific_heat=8190.0 * 635.0, initial_temperature=298.0,
        liquidus_temperature=LIQUIDUS, column_share=0.6,
    )  # fmt: skip
    hottest = get_all(source, material)[1].max(axis=0).reshape(3, 9, 24)[1]

    def find_edge(values):
        last = np.flatnonzero(values >= LIQUIDUS)[-1]
        over = (values[last] - LIQUIDUS) / (values[last] - values[last + 1])
        return (last + over) * spacing

    assert -0.24 < find_edge(hottest[0, ::-1]) / depth - 1 < 0.2
    assert -0.12 < 2 * find_edge(hottest[:, -1]) / width - 1 < 0.2


# Core Sample ----------------------------------------------------------------------


def test_patch_keeps_the_heat_of_all_columns_in_the_metal():
    """Two scans with columns of different depth and one without, over gaps."""
    solid = np.random.default_rng(4).random((16, 14, 6)) < 0.8
    solid[8, 7, 5] = True
    grid = make_grid(solid)
    step = 2.0**-15
    scans = np.array(
        [
            [0.0, 2 * step, 4.1e-4, 3.6e-4, 0.8, 0.2, 80.0, 90e-6],
            [2 * step, 4 * step, 4.5e-4, 3.2e-4, -0.8, 0.0, 60.0, 60e-6],
            [4 * step, 6 * step, 4.5e-4, 3.6e-4, -0.8, 0.0, 40.0, 30e-6],
        ]
    )
    patch = Patch(
        grid, scans, (40e-6, 30e-6), 2.0, 2.5e-4, np.array([3, 3, 3]), (0.6, 5e-4)
    )
    patch.follow(0.0, 6 * step, 6, np.argwhere(solid)[:1] + grid.offset)
    heat = 2.0 * (80.0 + 60.0 + 40.0) * 2 * step
    volume = np.prod(patch.spacing)
    np.testing.assert_allclose(patch.rise.sum(dtype=float) * volume, heat, rtol=1e-5)
    assert np.all(patch.rise[~patch.solid] == 0)


@pytest.mark.parametrize("share, num_scans", [(0.6, 4), (1.0, 1)])
def test_map_with_a_column_matches_the_exact_temperature(share, num_scans):
    """Tracks along a wall, two of them stronger. The power of each decides how deep its
    column goes. Or one track, whose column goes much deeper than its heat spreads."""
    part = make_part([16, 8, 1])
    path = scan_layers(part, 200.0, 1.0, 1e-4)
    powers = [900.0] if num_scans == 1 else [300.0, 200.0, 300.0, 200.0]
    arrays = path.start_positions, path.end_positions, path.start_times, path.end_times
    path = LaserPath(*[each[:num_scans] for each in arrays], powers)
    powers = np.array(powers)
    model = make_map(path, column_share=share, absorptivity=0.8, beam_depth=30e-6)
    result = part.run(model)
    columns = get_keyhole_depth(
        0.8 * powers, 1.0, 80e-6, model.conductivity, model.heat_capacity, 1309.0
    )
    assert len(np.unique(columns)) == min(num_scans, 2) and columns.min() > 30e-6
    walls = (0, 8e-4), (0, 4e-4)
    time = result.extract("solidification_time")
    froze = np.flatnonzero(np.isfinite(time))
    assert len(froze) >= part.num_points / 4
    gradient = result.extract("thermal_gradient").components
    for n in np.random.default_rng(0).choice(froze, 12, replace=False):
        place = part.extract(["x", "y", "z"])[n]
        exact = (1 - share) * get_exact(place, path, time[n], walls, depths=15e-6)
        exact += share * get_exact(place, path, time[n], walls, depths=columns / 2)
        # That has an absorptivity of 0.4
        exact *= 2
        assert abs(300 + exact[0] - LIQUIDUS) < 3
        size = np.linalg.norm(exact[1:])
        np.testing.assert_allclose(gradient[n], exact[1:], atol=0.02 * size)


def test_map_without_a_keyhole_is_that_without_a_column():
    part = make_part([10, 8, 2])
    path = scan_layers(part, 200.0, 1.0, 1e-4)
    maps = [part.run(make_map(path, column_share=share)) for share in (0, 0.6)]
    for label in ("solidification_time", "front_speed", "preheat", "melt_count"):
        np.testing.assert_array_equal(*[each.extract(label) for each in maps])


def test_a_column_melts_deeper_layers_of_the_map():
    part = make_part([14, 8, 5])
    path = track([1e-4, 2.25e-4, 2e-4], [6e-4, 2.25e-4, 2e-4], 285.0)
    settings = dict(beam_radius=35e-6, beam_depth=35e-6, absorptivity=0.7)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        depths = [
            part.run(make_map(path, column_share=share, **settings))
            .extract("melt_count")
            .reshape(14, 8, 5)
            .max(axis=(0, 1))
            .sum()
            for share in (0, 0.6)
        ]
    assert depths[1] > depths[0]

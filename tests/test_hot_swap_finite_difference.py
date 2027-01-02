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

import numba as nb
import numpy as np
import pytest
from gpu_check import needs_gpu
from materialite.hot_swap import (
    FiniteDifferenceTemperature,
    HotSwap,
    PottsCoarsening,
    RodgersSolidification,
)
from materialite.hot_swap import finite_difference
from materialite.models import LaserPath, convolution_steps
from materialite.models.device import to_host
from process_theory import moving_gaussian_rise
from scipy.optimize import brentq
from scipy.special import erf, erfc
from test_hot_swap import LIQUIDUS, SPACING, grains, tip_speed

from materialite import Material

CONDUCTIVITY, HEAT_CAPACITY = 10.0, 2.0e6
LATENT_HEAT = {
    "heat_of_fusion": 1.5e9,
    "solidus_temperature": 1533.0,
    "liquidus_temperature": LIQUIDUS,
}


def line(start, end, power=40.0, start_time=0.0):
    return LaserPath.single_line_scan(
        start=start, end=end, velocity=0.5, power=power, start_time=start_time
    )


def get_all(source, material):
    times, temperatures = zip(*source.get_temperatures(material))
    return np.array(times), np.array(temperatures)


def watch_body(monkeypatch, source):
    """The body that the source makes, once it has made it."""
    bodies = []
    make_body = source._make_body

    def make_and_keep(material):
        bodies.append(make_body(material))
        return bodies[-1]

    monkeypatch.setattr(source, "_make_body", make_and_keep)
    return bodies


@pytest.mark.parametrize("start_x", [0.0, -1e-4])
def test_temperature_is_that_of_the_exact_moving_beam(start_x):
    """Also if the laser comes from outside of the Material, where the gaps are wide."""
    spacing, radius, end_x = 7.5e-6, 30e-6, 2.5e-4
    material = Material(dimensions=[46, 27, 14], spacing=[spacing] * 3)
    x, y, z = (material.extract(axis) for axis in "xyz")
    middle, top = 13 * spacing, 13 * spacing
    path = line([start_x, middle, top], [end_x, middle, top])
    source = FiniteDifferenceTemperature(
        path,
        1e-5,
        radius,
        conductivity=CONDUCTIVITY,
        volumetric_specific_heat=HEAT_CAPACITY,
    )
    times, temperatures = get_all(source, material)
    exact = moving_gaussian_rise(
        x - end_x,
        y - middle,
        top - z,
        power=0.5 * 40.0,
        velocity=0.5,
        diffusivity=CONDUCTIVITY / HEAT_CAPACITY,
        heat_capacity=HEAT_CAPACITY,
        source_width=radius / 2,
        time=times[-1],
    )
    rise = temperatures[-1] - 300.0
    assert times[-1] == pytest.approx((end_x - start_x) / 0.5)
    assert rise.max() == pytest.approx(exact.max(), rel=0.01)
    np.testing.assert_allclose(rise, exact, rtol=0.01, atol=15.0)
    # The metal is the same on both sides of the track
    grid = rise.reshape(46, 27, 14)
    np.testing.assert_allclose(grid, grid[:, ::-1], rtol=1e-9)


def test_a_fast_beam_does_not_skip_metal():
    """In a slow conductor, the heat alone would let the beam jump by three radii."""
    spacing, radius, end_x, conductivity = 7.5e-6, 30e-6, 3e-4, 1.0
    material = Material(dimensions=[50, 21, 8], spacing=[spacing] * 3)
    x, y, z = (material.extract(axis) for axis in "xyz")
    middle, top = 10 * spacing, 7 * spacing
    path = LaserPath.single_line_scan(
        start=[0, middle, top], end=[end_x, middle, top], velocity=5.0, power=40.0
    )
    source = FiniteDifferenceTemperature(path, 1.0, radius, conductivity=conductivity)
    times, temperatures = get_all(source, material)
    exact = moving_gaussian_rise(
        x - end_x,
        y - middle,
        top - z,
        power=0.5 * 40.0,
        velocity=5.0,
        diffusivity=conductivity / HEAT_CAPACITY,
        heat_capacity=HEAT_CAPACITY,
        source_width=radius / 2,
        time=times[-1],
    )
    rise = temperatures[-1] - 300.0
    np.testing.assert_allclose(rise, exact, atol=0.02 * exact.max())


@pytest.mark.parametrize("thin", ["y", "z"])
def test_metal_one_point_thick_gets_as_hot_as_thicker_metal(thin):
    """The beam is much wider and deeper than the metal, and no heat gets out."""

    def get_last(number):
        dimensions = [20, number, 3] if thin == "y" else [20, 3, number]
        material = Material(dimensions=dimensions, spacing=[SPACING] * 3)
        y, top = SPACING * (dimensions[1] // 2), SPACING * (dimensions[2] - 1)
        source = FiniteDifferenceTemperature(
            line([2e-5, y, top], [8e-5, y, top]), 1e-5, 50e-6, margin=0.0
        )
        rise = get_all(source, material)[1][-1] - 300.0
        return rise.reshape(dimensions).mean(axis=(1, 2))

    thin_metal = get_last(1)
    assert thin_metal.max() > 1000.0
    np.testing.assert_allclose(thin_metal, get_last(3), rtol=0.1)


def test_a_second_layer_does_not_change_the_heat_of_the_first():
    material = Material(dimensions=[20, 10, 2], spacing=[SPACING] * 3)
    path = line([5e-5, 2e-5, 0], [6e-5, 2e-5, 0])
    body = FiniteDifferenceTemperature(path, 1.0, 25e-6, margin=0.0)._make_body(
        material
    )
    body.add_layers_up_to(0.0)
    body.take_step(1e-6, np.array([5e-5, 2e-5, 0]), 40.0)
    heat, first = body.get_total_heat(), body.get_temperature()[::2]
    assert first.max() > 350.0
    body.add_layers_up_to(SPACING)
    assert body.get_total_heat() == pytest.approx(heat, rel=1e-9)
    np.testing.assert_allclose(body.get_temperature()[::2], first)
    np.testing.assert_allclose(body.get_temperature()[1::2], 300.0)


def test_all_the_heat_of_the_laser_is_in_the_metal(monkeypatch):
    """Over two scans, a pause, a new layer, melting and freezing."""
    material = Material(dimensions=[30, 20, 12], spacing=[SPACING] * 3)
    path = LaserPath.from_list(
        [
            line([2e-5, 5e-5, 3e-5], [1.2e-4, 5e-5, 3e-5]),
            line([1.2e-4, 6e-5, 5.5e-5], [2e-5, 6e-5, 5.5e-5], 60.0, start_time=3e-4),
        ]
    )
    source = FiniteDifferenceTemperature(
        path, 1.3e-5, 25e-6, cooling_time=3e-4, **LATENT_HEAT
    )
    bodies = watch_body(monkeypatch, source)
    heat, times, num_absent = [], [], []
    for time, temperature in source.get_temperatures(material):
        heat.append(bodies[0].get_total_heat())
        times.append(time)
        num_absent.append(np.isnan(temperature).sum())
    on_time = (
        np.minimum(times, 2e-4) * 40 + np.clip(np.array(times) - 3e-4, 0, 2e-4) * 60
    )
    np.testing.assert_allclose(heat, 0.5 * on_time, rtol=1e-6, atol=1e-12)
    # The start and the end of each scan are among the times
    for time in (0.0, 2e-4, 3e-4, 5e-4, 8e-4):
        assert np.min(np.abs(np.array(times) - time)) < 1e-15
    assert np.all(np.diff(times) > 0) and np.max(np.diff(times)) < 1.3e-5 * (1 + 1e-9)
    # Five layers appear with the second scan
    before = np.array(times) < 3e-4 + 1e-15
    assert set(np.array(num_absent)[before]) == {30 * 20 * 5}
    assert set(np.array(num_absent)[~before]) == {0}


def test_freezing_front_follows_the_exact_solution():
    """Neumann's solution: warm liquid beside cold solid, with latent heat."""
    melting, cold, warm, heat_of_fusion = 1600.0, 300.0, 1800.0, 2.0e9
    number, spacing, time = 200, 1e-5, 2e-3
    material = Material(dimensions=[number, 1, 1], spacing=[spacing] * 3)
    source = FiniteDifferenceTemperature(
        line([0, 0, 0], [1, 0, 0], power=0.0),
        time_step=1.0,
        beam_radius=1e-5,
        conductivity=CONDUCTIVITY,
        volumetric_specific_heat=HEAT_CAPACITY,
        heat_of_fusion=heat_of_fusion,
        solidus_temperature=melting - 0.5,
        liquidus_temperature=melting + 0.5,
        margin=0.0,
    )
    body = source._make_body(material)
    body.add_layers_up_to(0.0)
    x = (np.arange(number) - (number - 1) / 2) * spacing
    body.heat[:, 0, 0] = np.where(x < 0, body._get_heat(cold), body._get_heat(warm))
    num_steps = int(np.ceil(time / body.longest_step))
    for _ in range(num_steps):
        body.take_step(time / num_steps)
    temperature = body.get_temperature()

    def get_factors(front):
        return (melting - cold) / (1 + erf(front)), (warm - melting) / erfc(front)

    def imbalance(front):
        in_solid, in_liquid = get_factors(front)
        flow = (in_solid - in_liquid) * np.exp(-(front**2)) / np.sqrt(np.pi)
        return HEAT_CAPACITY * flow - heat_of_fusion * front

    front = brentq(imbalance, -3, 3)
    in_solid, in_liquid = get_factors(front)
    spread = 2 * np.sqrt(CONDUCTIVITY / HEAT_CAPACITY * time)
    exact = np.where(
        x < front * spread,
        cold + in_solid * (1 + erf(x / spread)),
        warm - in_liquid * erfc(x / spread),
    )
    assert abs(np.interp(melting, temperature, x) - front * spread) < spacing
    # Without the latent heat, the front would be nine points further
    np.testing.assert_allclose(temperature, exact, atol=10.0)


def test_a_wider_margin_changes_nothing_and_none_keeps_the_heat_in():
    material = Material(dimensions=[16, 12, 8], spacing=[SPACING] * 3)
    path = line([1e-5, 3e-5, 3.5e-5], [6e-5, 3e-5, 3.5e-5])

    def get_last(margin):
        source = FiniteDifferenceTemperature(
            path, 1e-5, 25e-6, cooling_time=2e-4, margin=margin
        )
        return get_all(source, material)[1][-1]

    default = get_last(None)
    np.testing.assert_allclose(get_last(5e-3), default, rtol=2e-4)
    assert get_last(0.0).min() > 2 * default.max()


def test_metal_freezes_again_in_hot_swap(recwarn):
    material = grains([24, 20, 12], 30)
    path = line([3e-5, 5e-5, 5.5e-5], [9e-5, 5e-5, 5.5e-5], power=25.0)
    source = FiniteDifferenceTemperature(
        path, 4e-6, 25e-6, cooling_time=4e-4, **LATENT_HEAT
    )
    rules = RodgersSolidification(tip_speed), PottsCoarsening(285e3, 0.2994, 0.27695)
    new = HotSwap(source, LIQUIDUS, *rules)(material)
    froze = np.isfinite(new.extract("capture_time"))
    assert 300 < froze.sum() < material.num_points / 2
    assert not [w for w in recwarn if "before they melted" in str(w.message)]
    with pytest.raises(ValueError, match="1609.0 K"):
        HotSwap(source, 1700.0, *rules)


def test_refuses_what_makes_no_sense():
    path = line([0, 0, 0], [1e-4, 0, 0])
    with pytest.raises(ValueError, match="beam_radius must be a number above zero"):
        FiniteDifferenceTemperature(path, 1e-5, 0.0)
    with pytest.raises(ValueError, match="cooling_time must be a number of zero"):
        FiniteDifferenceTemperature(path, 1e-5, 1e-5, cooling_time=-1.0)
    with pytest.raises(ValueError, match="needs a solidus temperature"):
        FiniteDifferenceTemperature(path, 1e-5, 1e-5, heat_of_fusion=1e9)
    for name, value in [
        ("liquidus_temperature", np.inf),
        ("solidus_temperature", -np.inf),
        ("solidus_temperature", np.nan),
    ]:
        with pytest.raises(ValueError, match="both must be finite"):
            FiniteDifferenceTemperature(
                path, 1e-5, 1e-5, **{**LATENT_HEAT, name: value}
            )
    down = LaserPath.from_list(
        [line([0, 0, 1e-5], [1e-4, 0, 1e-5]), line([0, 0, 0], [1e-4, 0, 0], 40.0, 1.0)]
    )
    with pytest.raises(ValueError, match="must not move down"):
        FiniteDifferenceTemperature(down, 1e-5, 1e-5)
    with pytest.raises(ValueError, match="stay at one height"):
        FiniteDifferenceTemperature(line([0, 0, 0], [1e-4, 0, 1e-5]), 1e-5, 1e-5)


@pytest.mark.parametrize("margin", [0.0, None])
def test_a_scan_below_the_material_is_an_error(margin):
    """Also where there is metal below the Material, that the scan would heat unseen."""
    material = Material([4, 4, 4], spacing=[1e-5] * 3, origin=[0, 0, 3e-5])
    # The laser at the lowest points is not below, also if it is off by rounding
    for height in (3e-5, 3e-5 * (1 - 1e-15)):
        source = FiniteDifferenceTemperature(
            line([0, 0, height], [3e-5, 0, height]), 1e-5, 1e-5, margin=margin
        )
        temperatures = get_all(source, material)[1].reshape(-1, 4, 4, 4)
        assert np.all(np.isfinite(temperatures).any(axis=(0, 1, 2)) == [1, 0, 0, 0])
    below = [line([0, 0, 2.5e-5], [3e-5, 0, 2.5e-5])]
    for scans in (below, [*below, line([0, 0, 5e-5], [3e-5, 0, 5e-5], start_time=1.0)]):
        source = FiniteDifferenceTemperature(
            LaserPath.from_list(scans), 1e-5, 1e-5, margin=margin
        )
        with pytest.raises(ValueError, match="below the Material"):
            next(source.get_temperatures(material))


@needs_gpu
def test_gpu_gives_the_temperature_of_the_cpu():
    material = Material(dimensions=[24, 20, 12], spacing=[SPACING] * 3)
    path = LaserPath.from_list(
        [
            line([2e-5, 5e-5, 3e-5], [9e-5, 5e-5, 3e-5]),
            line([9e-5, 6e-5, 5.5e-5], [2e-5, 6e-5, 5.5e-5], start_time=2e-4),
        ]
    )

    def get_source(device):
        return FiniteDifferenceTemperature(
            path, 1e-5, 25e-6, cooling_time=1e-4, device=device, **LATENT_HEAT
        )

    pairs = zip(
        get_source("cpu").get_temperatures(material),
        get_source("gpu").get_temperatures(material),
    )
    for (time, on_cpu), (time_on_gpu, on_gpu) in pairs:
        assert time == time_on_gpu
        np.testing.assert_allclose(on_gpu.get(), on_cpu, rtol=1e-9)


def let_heat_flow_in_arrays(body, heat, duration):
    """What a step without a laser does, in whole arrays of NumPy."""
    source, across = body.source, [slice(None)] * 3
    top = body.num_layers
    conductances = [to_host(each) for each in body._conductances]
    per_width = [to_host(each) for each in body._per_width]
    temperature, heat = get_temperature_in_arrays(source, heat[:, :, :top]), heat.copy()
    metal = heat[:, :, :top]
    for axis in range(3):
        before, after = list(across), list(across)
        before[axis], after[axis] = slice(None, -1), slice(1, None)
        before, after = tuple(before), tuple(after)
        flow = temperature[after] - temperature[before]
        flow *= duration * conductances[axis]
        metal[before] += flow * per_width[axis][before]
        metal[after] -= flow * per_width[axis][after]
    return heat


def get_temperature_in_arrays(source, heat):
    """The temperature for a heat content, with the heat of fusion, in NumPy."""
    capacity, latent = source.volumetric_specific_heat, source.heat_of_fusion
    if latent == 0:
        return heat / capacity
    at_solidus = float(capacity * source.solidus_temperature)
    at_liquidus = float(capacity * source.liquidus_temperature + latent)
    taken_up = np.clip(
        (heat - at_solidus) * (latent / (at_liquidus - at_solidus)), 0, latent
    )
    return (heat - taken_up) / capacity


DEVICES = ["cpu", pytest.param("gpu", marks=needs_gpu)]


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("latent", [{}, LATENT_HEAT])
@pytest.mark.parametrize("num_layers", [1, 2, 6])
@pytest.mark.parametrize(
    "dimensions, margin",
    [([7, 6, 6], 2e-5), ([7, 6, 6], 0.0), ([2, 1, 6], 0.0), ([1, 5, 6], 0.0)],
)
def test_the_compiled_step_gives_the_numbers_of_the_array_step(
    dimensions, margin, num_layers, latent, device
):
    # The CPU and the GPU let heat flow with different code, which has to stay the same
    # to the last digit. The margin makes the gaps unequal
    material = Material(dimensions, spacing=[5e-6, 4e-6, 3e-6])
    path = line([0, 0, 0], [3e-5, 0, 0])
    source = FiniteDifferenceTemperature(
        path, 1e-6, 2e-5, margin=margin, device=device, **latent
    )
    body = source._make_body(material)
    body.add_layers_up_to(body._nodes[2][-dimensions[2] :][num_layers - 1])
    rng = np.random.default_rng(0)
    heat = source.volumetric_specific_heat * rng.uniform(300, 2500, body.heat.shape)
    body.heat[:] = body.xp.asarray(heat)
    duration, expected = 0.7 * body.longest_step, heat
    for _ in range(3):
        body.take_step(duration)
        expected = let_heat_flow_in_arrays(body, expected, duration)
    np.testing.assert_array_equal(to_host(body.heat), expected)
    assert not np.array_equal(expected, heat)


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("num_layers", [2, 6])
def test_the_compiled_temperature_gives_the_numbers_of_the_array_one(
    num_layers, device
):
    material = Material([7, 6, 6], spacing=[5e-6] * 3)
    source = FiniteDifferenceTemperature(
        line([0, 0, 0], [3e-5, 0, 0]),
        1e-6,
        2e-5,
        margin=0.0,
        device=device,
        **LATENT_HEAT,
    )
    body = source._make_body(material)
    body.add_layers_up_to((num_layers - 1) * 5e-6)
    # Solid, partly liquid and liquid points
    heat = np.random.default_rng(0).uniform(2.8e9, 5.2e9, body.heat.shape)
    body.heat[:] = body.xp.asarray(heat)
    expected = get_temperature_in_arrays(source, heat)
    temperature = to_host(body.get_temperature()).reshape(7, 6, 6)
    np.testing.assert_allclose(
        temperature[:, :, :num_layers], expected[:, :, :num_layers], rtol=1e-14
    )
    assert np.all(np.isnan(temperature[:, :, num_layers:]))
    solidus = LATENT_HEAT["solidus_temperature"]
    assert np.all(np.histogram(expected, [0, solidus, LIQUIDUS, np.inf])[0] > 0)


@pytest.mark.parametrize("device", DEVICES)
def test_latent_heat_that_is_not_a_number_shows_in_the_temperature(device):
    # The source refuses an infinite liquidus, so this one comes in afterwards
    source = FiniteDifferenceTemperature(
        line([0, 0, 0], [3e-5, 0, 0]), 1e-6, 2e-5, device=device, **LATENT_HEAT
    )
    body = source._make_body(Material([4, 3, 2], spacing=[5e-6] * 3))
    body.add_layers_up_to(5e-6)
    source.solidus_temperature = -np.inf
    assert np.all(np.isnan(to_host(body.get_temperature())))


@pytest.mark.parametrize("num_x", [1, 2, 7, 12])
def test_cutting_the_body_into_parts_does_not_change_the_heat(num_x, monkeypatch):
    """Parts of 1 to 12 slices, with some that have no slice in between their ends."""
    source = FiniteDifferenceTemperature(
        line([0, 0, 0], [3e-5, 0, 0]), 1e-6, 2e-5, margin=0.0, **LATENT_HEAT
    )
    body = source._make_body(Material([num_x, 5, 6], spacing=[5e-6, 4e-6, 3e-6]))
    body.add_layers_up_to(9e-6)
    heat = np.random.default_rng(0).uniform(1e9, 5.2e9, body.heat.shape)
    duration = 0.7 * body.longest_step
    expected = let_heat_flow_in_arrays(body, heat, duration)
    for num_parts in range(1, num_x + 3):
        monkeypatch.setattr(nb, "get_num_threads", lambda number=num_parts: number)
        body.heat[:] = heat
        # What is left from the last step must not matter
        body._temperature[:] = np.nan
        body.take_step(duration)
        np.testing.assert_array_equal(body.heat, expected)


def test_threads_that_take_turns_in_any_order_do_not_change_the_heat(monkeypatch):
    """Without compiling, so that the parts run one by one, forward and backward."""
    source = FiniteDifferenceTemperature(
        line([0, 0, 0], [3e-5, 0, 0]), 1e-6, 2e-5, margin=0.0, **LATENT_HEAT
    )
    body = source._make_body(Material([9, 3, 4], spacing=[5e-6, 4e-6, 3e-6]))
    body.add_layers_up_to(9e-6)
    heat = np.random.default_rng(0).uniform(1e9, 5.2e9, body.heat.shape)
    duration = 0.7 * body.longest_step
    expected = let_heat_flow_in_arrays(body, heat, duration)
    loop = finite_difference._let_heat_flow.py_func
    monkeypatch.setattr(finite_difference, "_let_heat_flow", loop)
    for num_parts in range(1, 10):
        monkeypatch.setattr(nb, "get_num_threads", lambda number=num_parts: number)
        for step in (1, -1):
            monkeypatch.setattr(nb, "prange", lambda n, step=step: range(n)[::step])
            body.heat[:] = heat
            body._temperature[:] = np.nan
            body.take_step(duration)
            np.testing.assert_array_equal(body.heat, expected)


@pytest.mark.parametrize("num_layers", [1, 4, 6])
def test_the_material_gets_its_own_part_of_the_body(num_layers):
    source = FiniteDifferenceTemperature(
        line([0, 0, 0], [3e-5, 0, 0]), 1e-6, 2e-5, margin=3e-5, **LATENT_HEAT
    )
    body = source._make_body(Material([5, 4, 6], spacing=[5e-6, 4e-6, 3e-6]))
    body.add_layers_up_to(body._nodes[2][-6:][num_layers - 1])
    body.heat[:] = np.random.default_rng(0).uniform(1e9, 5.2e9, body.heat.shape)
    x, y, z = body._inside
    assert min(x.start, y.start, z.start) > 0
    expected = get_temperature_in_arrays(source, body.heat[x, y, z])
    expected[:, :, num_layers:] = np.nan
    temperature = body.get_temperature().reshape(5, 4, 6)
    np.testing.assert_allclose(temperature, expected, rtol=1e-14)


@pytest.mark.parametrize("latent", [{}, LATENT_HEAT])
def test_threads_do_not_change_the_heat(latent, monkeypatch):
    material = Material([30, 20, 6], spacing=[5e-6] * 3)
    source = FiniteDifferenceTemperature(
        line([0, 0, 0], [3e-5, 0, 0]), 1e-6, 2e-5, margin=0.0, **latent
    )
    used, set_threads = [], nb.set_num_threads
    monkeypatch.setattr(
        convolution_steps,
        "set_num_threads",
        lambda number: used.append(number) or set_threads(number),
    )
    # Bodies of earlier tests are small, and could have left Numba on one thread
    most, heats = nb.config.NUMBA_NUM_THREADS, []
    set_threads(most)
    for points_per_thread in (10**9, 1):
        monkeypatch.setattr(convolution_steps, "_POINTS_PER_THREAD", points_per_thread)
        body = source._make_body(material)
        body.add_layers_up_to(25e-6)
        rng = np.random.default_rng(0)
        body.heat[:] = rng.uniform(1e9, 5.2e9, body.heat.shape)
        temperature = body.get_temperature().reshape(body.heat.shape)
        expected = get_temperature_in_arrays(source, body.heat)
        np.testing.assert_allclose(temperature, expected, rtol=1e-14)
        for _ in range(3):
            body.take_step(0.7 * body.longest_step)
        heats.append(body.heat)
        assert used[0] == (1 if points_per_thread == 10**9 else most)
        assert nb.get_num_threads() == most
        used.clear()
    np.testing.assert_array_equal(*heats)

"""SolidificationConditions against the Rosenthal solution and cases with known answers."""

import sys
import threading
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
from gpu_check import needs_gpu
from materialite import Material
from materialite.hot_swap import (
    DirectionalTemperature,
    FiniteDifferenceTemperature,
    HotSwap,
)
from materialite.model_laws import check_model
from materialite.models import (
    LaserPath,
    SolidificationModel,
    convolution_steps,
    solidification_conditions,
)
from materialite.models.solidification_conditions import (
    ConditionsRecorder,
    FieldTemperature,
    RosenthalTemperature,
    SolidificationConditions,
    _get_gradient,
)
from materialite.tensor import Scalar
from numba import get_num_threads, set_num_threads
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import brentq

# Round numbers, not the properties of an alloy
CONDUCTIVITY = 10.0
DIFFUSIVITY = 5.0e-6
ABSORPTIVITY = 0.5
POWER = 100.0
SPEED = 1.0
INITIAL = 300.0
LIQUIDUS = 1609.0  # In718 (Special Metals data sheet: 1336 C)
SPACING = 5.0e-6
SURFACE = 11 * SPACING
TRACK_Y = 4 * SPACING


def slab(spacing=SPACING):
    # A slice across the track, with the laser passing over its top at one edge
    num_points = np.round(np.array([40.0e-6, 125.0e-6, 60.0e-6]) / spacing).astype(int)
    return Material(dimensions=num_points, spacing=[spacing] * 3)


def source_along(path, time_step, **options):
    return RosenthalTemperature(
        path, time_step, CONDUCTIVITY, DIFFUSIVITY, ABSORPTIVITY, INITIAL, **options
    )


def rosenthal(time_step, spacing=SPACING, **options):
    surface = (slab(spacing).dimensions[2] - 1) * spacing
    path = LaserPath.single_line_scan(
        start=[-2.0e-4, TRACK_Y, surface],
        end=[1.2e-3, TRACK_Y, surface],
        velocity=SPEED,
        power=POWER,
    )
    return source_along(path, time_step, **options)


def exact_conditions(points, surface=SURFACE):
    """Differentiate the Rosenthal solution where each point cools to the liquidus."""
    strength = ABSORPTIVITY * POWER / (2 * np.pi * CONDUCTIVITY)
    decay = SPEED / (2 * DIFFUSIVITY)
    answers = np.full((len(points), 6), np.nan)
    for i, (x, y, z) in enumerate(points):
        side, depth = y - TRACK_Y, z - surface

        def rise(ahead):
            distance = np.sqrt(ahead**2 + side**2 + depth**2)
            return strength / distance * np.exp(-decay * (ahead + distance))

        behind = -np.geomspace(1.0e-9, 5.0e-3, 4000)
        rises = rise(behind)
        hottest = np.argmax(rises)
        if rises[hottest] <= LIQUIDUS - INITIAL:
            continue  # never melts
        ahead = brentq(
            lambda a: rise(a) - (LIQUIDUS - INITIAL), behind[-1], behind[hottest]
        )
        distance = np.sqrt(ahead**2 + side**2 + depth**2)
        common = rise(ahead) * (1 / distance**2 + decay / distance)
        gradient = -common * np.array([ahead, side, depth])
        gradient[0] -= rise(ahead) * decay
        time = (x + 2.0e-4 - ahead) / SPEED
        answers[i] = [time, SPEED * gradient[0], *gradient, 0.0]
    answers[:, 5] = answers[:, 1] / np.linalg.norm(answers[:, 2:5], axis=1)
    return answers


def run_rosenthal(time_step, spacing=SPACING):
    material = slab(spacing)
    model = SolidificationConditions(rosenthal(time_step, spacing), LIQUIDUS)
    return model(material)


def relative_errors(material, surface=SURFACE):
    points = material.extract(["x", "y", "z"])
    exact = exact_conditions(points, surface)
    melted = material.extract("melt_count") > 0
    # Finite differences are poor next to the line the source moves on
    far = np.hypot(points[:, 1] - TRACK_Y, points[:, 2] - surface) > 2.5 * SPACING
    check = melted & far
    assert check.sum() > 100
    assert_array_equal(melted, ~np.isnan(exact[:, 0]))
    time = material.extract("liquidus_time").components[check, 0]
    rate = material.extract("cooling_rate").components[check, 0]
    gradient = material.extract("thermal_gradient").components[check]
    speed = material.extract("front_speed")[check]
    exact = exact[check]
    gradient_size = np.linalg.norm(exact[:, 2:5], axis=1)
    return {
        "time": np.max(np.abs(time - exact[:, 0])),
        "rate": np.max(np.abs(rate / exact[:, 1] - 1)),
        "gradient": np.max(
            np.linalg.norm(gradient - exact[:, 2:5], axis=1) / gradient_size
        ),
        "speed": np.max(np.abs(speed / exact[:, 5] - 1)),
    }


def test_conditions_match_rosenthal_solution():
    errors = relative_errors(run_rosenthal(time_step=0.5e-6))
    assert errors["time"] < 0.05e-6
    assert errors["rate"] < 0.02
    assert errors["gradient"] < 0.05
    assert errors["speed"] < 0.05


def test_error_shrinks_with_time_step():
    coarse = relative_errors(run_rosenthal(time_step=2.0e-6))
    fine = relative_errors(run_rosenthal(time_step=0.5e-6))
    assert fine["time"] < 0.5 * coarse["time"]
    assert fine["rate"] < 0.5 * coarse["rate"]


def test_gradient_error_shrinks_with_spacing():
    coarse = relative_errors(run_rosenthal(time_step=0.25e-6))
    fine_material = run_rosenthal(time_step=0.25e-6, spacing=SPACING / 2)
    fine_surface = (fine_material.dimensions[2] - 1) * SPACING / 2
    fine = relative_errors(fine_material, fine_surface)
    assert fine["gradient"] < 0.5 * coarse["gradient"]


def test_front_speed_is_scan_speed_along_the_front_normal():
    # The liquidus isotherm moves at the scan speed times the cosine of the angle
    # between its normal and the scan direction
    material = run_rosenthal(time_step=0.5e-6)
    speed = material.extract("front_speed")
    gradient = material.extract("thermal_gradient").components
    melted = material.extract("melt_count") > 0
    cosine = gradient[melted, 0] / np.linalg.norm(gradient[melted], axis=1)
    assert np.all(speed[melted] < SPEED * 1.05)
    points = material.extract(["x", "y", "z"])[melted]
    far = np.hypot(points[:, 1] - TRACK_Y, points[:, 2] - SURFACE) > 2.5 * SPACING
    assert_allclose(speed[melted][far], SPEED * cosine[far], rtol=0.05)


def cooling_bar(rate=1.0e4, gradient=2.0e5, num_times=41):
    # A bar that is hotter toward +x and cools everywhere at the same rate
    material = Material(dimensions=[12, 4, 4], spacing=[1.0e-5] * 3)
    times = np.linspace(0.0, 4.0e-3, num_times)
    x = material.extract("x")
    start = 1600.0 + gradient * x
    temperatures = start[:, np.newaxis] - rate * times[np.newaxis, :]
    return material.create_fields({"temperature": Scalar(temperatures, "pt")}), times


def solidify(material, times, temperatures):
    """The conditions from a temperature for each point and time, with 1600 K."""
    material = material.create_fields({"temperature": Scalar(temperatures, "pt")})
    return SolidificationConditions(FieldTemperature(times), 1600.0)(material)


def test_uniform_cooling_of_a_field():
    material, times = cooling_bar()
    result = SolidificationConditions(FieldTemperature(times), 1590.0)(material)
    x = material.extract("x")
    assert_allclose(
        result.extract("liquidus_time").components[:, 0],
        (10.0 + 2.0e5 * x) / 1.0e4,
        rtol=1e-9,
    )
    assert_allclose(result.extract("cooling_rate").components[:, 0], 1.0e4)
    assert_allclose(
        result.extract("thermal_gradient").components,
        np.tile([2.0e5, 0.0, 0.0], (material.num_points, 1)),
        atol=1e-3,
    )
    assert_allclose(result.extract("front_speed"), 0.05)
    assert_array_equal(result.extract("melt_count"), 1)


def test_each_remelting_is_its_own_event():
    material = Material(dimensions=[3, 3, 3], spacing=[1.0e-5] * 3)
    times = np.arange(9.0)
    twice = np.array([300, 1700, 1500, 1300, 1800, 1700, 1400, 1300, 300.0])
    once = np.array([300, 1700, 1500, 1300, 1300, 1300, 1300, 1300, 300.0])
    never = np.full(9, 300.0)
    liquid = np.array([300, 1700, 1700, 1700, 1700, 1700, 1700, 1700, 1700.0])
    temperatures = np.tile(never, (27, 1))
    temperatures[0], temperatures[1], temperatures[2] = twice, once, liquid
    result = solidify(material, times, temperatures)

    assert_array_equal(result.extract("melt_count")[:4], [2, 1, 1, 0])
    time = result.extract("liquidus_time").components
    rate = result.extract("cooling_rate").components
    assert time.shape == (27, 2)
    assert_allclose(time[0], [1.5, 5 + 1 / 3])
    assert_allclose(rate[0], [200.0, 300.0])
    assert_allclose(time[1, 0], 1.5)
    assert np.isnan(time[1, 1])
    assert np.all(np.isnan(time[2:]))
    assert np.all(np.isnan(result.extract("front_speed")[2:]))


def test_wrong_number_of_times_is_refused():
    material, times = cooling_bar()
    with pytest.raises(ValueError, match="times"):
        SolidificationConditions(FieldTemperature(times[:-1]), 1590.0)(material)


def test_spacing_may_differ_along_each_axis():
    material = Material(dimensions=[6, 5, 4], spacing=[1.0e-5, 2.0e-5, 4.0e-5])
    slope = np.array([2.0e5, -1.0e5, 0.5e5])
    times = np.linspace(0.0, 4.0e-3, 9)
    start = 1650.0 + material.extract(["x", "y", "z"]) @ slope
    temperatures = start[:, np.newaxis] - 2.0e4 * times[np.newaxis, :]
    result = solidify(material, times, temperatures)
    frozen = ~np.isnan(result.extract("front_speed"))
    assert frozen.sum() > 50
    gradient = result.extract("thermal_gradient").components[frozen]
    assert_allclose(gradient, np.tile(slope, (frozen.sum(), 1)), rtol=1e-9)
    assert_allclose(
        result.extract("front_speed")[frozen], 2.0e4 / np.linalg.norm(slope)
    )


def test_gradient_is_the_one_at_the_time_of_freezing():
    # The slope along x grows in time, and the temperature of each point is linear in
    # time, so linear interpolation is exact
    material = Material(dimensions=[8, 3, 3], spacing=[1.0e-5] * 3)
    x = material.extract("x")
    times = np.linspace(0.0, 1.0e-2, 6)
    slope = 1.0e5 + 4.0e7 * times
    temperatures = 1700.0 - 2.0e4 * times[np.newaxis, :] + np.outer(x, slope)
    result = solidify(material, times, temperatures)
    time = result.extract("liquidus_time").components[:, 0]
    assert_allclose(time, (100.0 + 1.0e5 * x) / (2.0e4 - 4.0e7 * x), rtol=1e-9)
    assert_allclose(
        result.extract("thermal_gradient").components[:, 0],
        1.0e5 + 4.0e7 * time,
        rtol=1e-9,
    )


def test_gradient_and_speed_are_those_of_the_last_freezing():
    material = Material(dimensions=[6, 3, 3], spacing=[1.0e-5] * 3)
    x = material.extract("x")
    times = np.arange(5.0)
    hot, cold = 1700.0 + 1.0e6 * x, 1500.0 + 1.0e6 * x
    cold_again = 1400.0 - 3.0e6 * x
    temperatures = np.column_stack([hot, cold, hot, hot, cold_again])
    result = solidify(material, times, temperatures)
    assert_array_equal(result.extract("melt_count"), 2)
    part = (100.0 + 1.0e6 * x) / (300.0 + 4.0e6 * x)
    assert_allclose(result.extract("liquidus_time").components[:, 1], 3 + part)
    gradient = result.extract("thermal_gradient").components
    assert_allclose(gradient[:, 0], 1.0e6 - 4.0e6 * part, rtol=1e-9)
    assert_allclose(
        result.extract("front_speed"),
        (300.0 + 4.0e6 * x) / np.abs(1.0e6 - 4.0e6 * part),
    )


def test_a_jump_in_temperature_is_not_a_solidification():
    material = Material(dimensions=[3, 3, 3], spacing=[1.0e-5] * 3)
    times = np.array([0.0, 1.0, 1.0, 2.0, 3.0, 4.0])
    jumps = np.array([1700, 1650, 300, 300, 300, 300.0])
    cools = np.array([1700, 1650, 1650, 1500, 300, 300.0])
    twice = np.array([1700, 1650, 300, 1700, 1500, 300.0])
    temperatures = np.tile(np.full(6, 300.0), (27, 1))
    temperatures[0], temperatures[1], temperatures[2] = jumps, cools, twice
    result = solidify(material, times, temperatures)
    time = result.extract("liquidus_time").components
    assert_array_equal(result.extract("melt_count")[:3], [1, 1, 2])
    assert np.all(np.isnan(time[0]))
    assert np.isnan(result.extract("front_speed")[0])
    assert_allclose(time[1, 0], 1 + 1 / 3)
    assert np.isnan(time[2, 0])
    assert_allclose(time[2, 1], 2.5)


def ending_track(time_step, extra_height=0):
    # The scan ends in the middle of the material, with part of the pool still liquid
    material = Material(dimensions=[60, 21, 10 + extra_height], spacing=[SPACING] * 3)
    surface, middle = 9 * SPACING, 10 * SPACING
    path = LaserPath.single_line_scan(
        start=[-1.0e-4, middle, surface],
        end=[2.0e-4, middle, surface],
        velocity=SPEED,
        power=POWER / 4,  # a pool short enough to freeze behind the laser
    )
    return SolidificationConditions(source_along(path, time_step), LIQUIDUS)(material)


def test_end_of_a_scan_is_not_a_solidification():
    speeds = {}
    for time_step in (2.0e-6, 1.0e-6):
        result = ending_track(time_step)
        melted = result.extract("melt_count") > 0
        speed = result.extract("front_speed")
        unknown = melted & np.isnan(speed)
        # Liquid when the laser turned off: the pool at the end of the scan
        x = result.extract("x")
        assert unknown.sum() > 20
        assert (melted & ~unknown).sum() > 20
        assert x[unknown].max() <= 2.0e-4 + 5 * SPACING
        assert x[melted & ~unknown].max() < x[unknown].max()
        assert np.nanmax(speed) < 1.05 * SPEED
        speeds[time_step] = speed
    both = ~np.isnan(speeds[2.0e-6]) & ~np.isnan(speeds[1.0e-6])
    assert both.sum() > 0.95 * np.sum(~np.isnan(speeds[1.0e-6]))
    assert_allclose(speeds[2.0e-6][both], speeds[1.0e-6][both], rtol=0.1)


def two_scans(split, delay, second_y=TRACK_Y, time_step=2.0e-6):
    # The track of rosenthal(), as two scans one after the other
    surface = (slab().dimensions[2] - 1) * SPACING
    path = LaserPath.from_segments(
        [
            {
                "start": [-2.0e-4, TRACK_Y, surface],
                "end": [split, TRACK_Y, surface],
                "velocity": SPEED,
                "power": POWER,
            },
            {
                "start": [split, second_y, surface],
                "end": [1.2e-3, second_y, surface],
                "velocity": SPEED,
                "power": POWER,
                "delay": delay,
            },
        ]
    )
    return source_along(path, time_step)


def test_scan_that_goes_on_at_once_keeps_the_melt_pool():
    material = slab()
    one = SolidificationConditions(rosenthal(2.0e-6), LIQUIDUS)(material)
    # The laser is just past the slab, whose track is liquid, when the scans change
    source = two_scans(split=1.0e-4, delay=0.0)
    two = SolidificationConditions(source, LIQUIDUS)(material)

    assert np.max(one.extract("melt_count")) == 1
    assert_array_equal(two.extract("melt_count"), one.extract("melt_count"))
    assert two.extract("liquidus_time").components.shape[1] == 1
    for name in ("liquidus_time", "cooling_rate", "front_speed"):
        values, expected = two.extract(name), one.extract(name)
        values = np.asarray(getattr(values, "components", values))
        expected = np.asarray(getattr(expected, "components", expected))
        assert_array_equal(np.isnan(values), np.isnan(expected))
        assert_allclose(values, expected, rtol=0.02, equal_nan=True)


def test_scan_that_ends_before_a_delay_leaves_its_melt_pool_unknown():
    material = slab()
    source = two_scans(split=1.0e-4, delay=1.0e-3, second_y=TRACK_Y + 1.0)
    result = SolidificationConditions(source, LIQUIDUS)(material)
    melt_count = np.asarray(result.extract("melt_count"))
    liquidus_time = result.extract("liquidus_time").components

    # The second scan is a metre away: the slab only sees the first one end
    assert np.any(melt_count == 1)
    assert liquidus_time.shape[1] == 1
    assert np.all(np.isnan(liquidus_time[melt_count == 1]))
    assert np.all(np.isnan(result.extract("front_speed")))


def test_jump_clears_the_gradient_of_an_earlier_freezing():
    material = Material(dimensions=[6, 3, 3], spacing=[1.0e-5] * 3)
    times = np.array([0.0, 1.0, 2.0, 3.0, 3.0])
    over_time = np.array([1700.0, 1500.0, 1700.0, 1700.0, 300.0])
    slope = 2.0e5 * np.asarray(material.extract("x"))
    temperatures = over_time[np.newaxis, :] + slope[:, np.newaxis]
    temperatures[:, -1] = 300.0
    result = solidify(material, times, temperatures)

    liquidus_time = result.extract("liquidus_time").components
    assert np.all(np.isfinite(liquidus_time[:, 0]))
    assert np.all(np.isnan(liquidus_time[:, 1]))
    assert_array_equal(result.extract("melt_count"), 2)
    # What is known of the first freezing is not the state the point was left in
    assert np.all(np.isnan(result.extract("thermal_gradient").components))
    assert np.all(np.isnan(result.extract("front_speed")))


def test_times_that_decrease_are_refused():
    material, times = cooling_bar()
    times = times.copy()
    times[5] = times[3]
    with pytest.raises(ValueError, match="must not decrease"):
        SolidificationConditions(FieldTemperature(times), 1590.0)(material)


class OnDevice:
    """Temperatures as a GPU array gives them: NumPy may not take them as they are."""

    def __init__(self, values):
        self.values = values

    def get(self):
        return self.values

    def __array__(self, *args, **kwargs):
        raise TypeError("Implicit conversion to a NumPy array is not allowed.")


class DeviceSource:
    def __init__(self, source):
        self.source = source

    def get_temperatures(self, material):
        for time, temperature in self.source.get_temperatures(material):
            yield time, OnDevice(np.asarray(temperature))


def test_source_that_gives_gpu_arrays_gives_the_same_conditions():
    material, times = cooling_bar()
    source = FieldTemperature(times)
    expected = SolidificationConditions(source, 1590.0)(material)
    found = SolidificationConditions(DeviceSource(source), 1590.0)(material)
    assert np.sum(np.asarray(expected.extract("melt_count")) > 0) > 0
    for label in ["liquidus_time", "cooling_rate", "thermal_gradient"]:
        values = found.extract(label).components
        assert type(values) is np.ndarray
        assert_array_equal(values, expected.extract(label).components)
    for label in ["front_speed", "melt_count"]:
        assert_array_equal(found.extract(label), expected.extract(label))


def test_docstring_example_gives_conditions_for_its_track():
    material = Material(dimensions=[80, 40, 20], spacing=[5e-6, 5e-6, 5e-6])
    path = LaserPath.single_line_scan(
        start=[0, 1e-4, 95e-6], end=[1.2e-3, 1e-4, 95e-6], velocity=0.5, power=100
    )
    source = RosenthalTemperature(path, time_step=2e-6)
    result = SolidificationConditions(source, liquidus_temperature=1609.0)(material)
    melted = np.asarray(result.extract("melt_count")) > 0
    assert np.sum(melted) > 1000
    assert np.all(np.isfinite(np.asarray(result.extract("front_speed"))[melted]))


def test_material_above_the_laser_does_not_change_the_answer():
    below = ending_track(1.0e-6)
    with_more = ending_track(1.0e-6, extra_height=4)
    deposited = with_more.extract("z") <= 9 * SPACING + 1.0e-12
    assert_array_equal(with_more.extract("melt_count")[~deposited], 0)
    for name in ("front_speed", "melt_count"):
        assert_allclose(
            with_more.extract(name)[deposited], below.extract(name), equal_nan=True
        )
    assert_allclose(
        with_more.extract("thermal_gradient").components[deposited],
        below.extract("thermal_gradient").components,
        equal_nan=True,
    )


def test_scan_direction_does_not_matter():
    # The same track along -y on a material with x and y exchanged
    along_x = run_rosenthal(time_step=1.0e-6)
    dimensions = slab().dimensions[[1, 0, 2]]
    material = Material(dimensions=dimensions, spacing=[SPACING] * 3)
    far = (dimensions[1] - 1) * SPACING
    path = LaserPath.single_line_scan(
        start=[TRACK_Y, far + 2.0e-4, SURFACE],
        end=[TRACK_Y, far - 1.2e-3, SURFACE],
        velocity=SPEED,
        power=POWER,
    )
    along_y = SolidificationConditions(source_along(path, 1.0e-6), LIQUIDUS)(material)

    def on_grid(result, name):
        return np.asarray(result.extract(name)).reshape(*result.dimensions)

    speed = on_grid(along_y, "front_speed").transpose(1, 0, 2)[::-1]
    assert_allclose(speed, on_grid(along_x, "front_speed"), rtol=1e-6, equal_nan=True)
    gradient = along_y.extract("thermal_gradient").components
    gradient = gradient.reshape(*along_y.dimensions, 3).transpose(1, 0, 2, 3)[::-1]
    expected = along_x.extract("thermal_gradient").components
    expected = expected.reshape(*along_x.dimensions, 3)
    assert_allclose(gradient[..., 1], -expected[..., 0], rtol=1e-6, equal_nan=True)
    assert_allclose(gradient[..., 0], expected[..., 1], rtol=1e-6, equal_nan=True)


def test_obeys_the_laws_of_a_model():
    material, times = cooling_bar(num_times=21)
    finer = np.linspace(times[0], times[-1], 41)

    def refine_time(material):
        coarse = material.extract("temperature").components
        fine = np.array([np.interp(finer, times, row) for row in coarse])
        return material.create_fields({"temperature": Scalar(fine, "pt")})

    model = SolidificationConditions(FieldTemperature(times), 1590.0)
    fine_model = SolidificationConditions(FieldTemperature(finer), 1590.0)

    def run_finer(material):
        result = fine_model(refine_time(material))
        return result.create_fields({"temperature": material.extract("temperature")})

    report = check_model(
        model,
        material,
        models={"time": run_finer},
        # A refined grid has steps in temperature in place of a slope
        skip=["grid"],
    )
    report.assert_ok()


def test_gradient_at_chosen_points_is_exact_for_a_plane_with_points_missing():
    material = Material(dimensions=[6, 6, 6], spacing=[1.0e-6, 2.0e-6, 3.0e-6])
    positions = material.extract(["x", "y", "z"]).astype(float)
    slope = np.array([2.0e6, -3.0e6, 5.0e6])
    temperature = 1000.0 + positions @ slope
    # Points that are not there, beside which the slope is taken from one side. None
    # is next to the edge, where it would leave a point with no neighbor
    temperature[[86, 87, 128]] = np.nan
    points = np.nonzero(np.isfinite(temperature))[0][::3]
    gradient = _get_gradient(material, temperature, points)
    assert gradient.shape == (len(points), 3)
    assert_allclose(gradient, np.tile(slope, (len(points), 1)), rtol=1.0e-9)


def test_gradient_of_no_points_is_empty():
    material = Material(dimensions=[3, 3, 3], spacing=[1.0e-6] * 3)
    gradient = _get_gradient(material, np.ones(27), np.empty(0, dtype=int))
    assert gradient.shape == (0, 3)


def gradient_on_whole_grid(material, temperature):
    """The gradient as it was found before it was found at chosen points only."""
    dimensions = np.asarray(material.dimensions).astype(int)
    grid = temperature.reshape(dimensions)
    gradient = np.zeros((*dimensions, 3))
    for axis in range(3):
        values = np.moveaxis(grid, axis, 0)
        missing = np.full((2, *values.shape[1:]), np.nan)
        padded = np.concatenate([missing, values, missing])
        here, after, after2 = padded[2:-2], padded[3:-1], padded[4:]
        before, before2 = padded[1:-3], padded[:-4]
        has_after, has_after2 = np.isfinite(after), np.isfinite(after2)
        has_before, has_before2 = np.isfinite(before), np.isfinite(before2)
        with np.errstate(invalid="ignore"):
            choices = [
                (has_after & has_before, (after - before) / 2),
                (has_after & has_after2, (-3 * here + 4 * after - after2) / 2),
                (has_before & has_before2, (3 * here - 4 * before + before2) / 2),
                (has_after, after - here),
                (has_before, here - before),
            ]
        conditions, slopes = zip(*choices)
        slope = np.select(conditions, slopes, default=0.0) / material.spacing[axis]
        gradient[..., axis] = np.moveaxis(slope, 0, axis)
    return gradient.reshape(-1, 3)


def test_gradient_at_chosen_points_is_that_of_the_whole_grid_to_the_last_digit():
    material = Material(dimensions=[7, 6, 5], spacing=[1.0e-6, 2.0e-6, 3.0e-6])
    rng = np.random.default_rng(0)
    temperature = 300.0 + 1500.0 * rng.random(material.num_points)
    temperature[rng.choice(material.num_points, 40, replace=False)] = np.nan
    points = rng.permutation(material.num_points)[:150]
    expected = gradient_on_whole_grid(material, temperature)[points]
    assert_array_equal(_get_gradient(material, temperature, points), expected)


def test_cpu_temperature_is_the_rosenthal_sum_to_the_last_digit():
    # The same operations in the same order, so that a change that only rounds
    # differently is seen: it would change single points of the grains downstream
    material = slab()
    source = rosenthal(5.0e-6)
    path = source.laser_path
    start, end = path.start_positions[0], path.end_positions[0]
    points = material.extract(["x", "y", "z"]).astype(float)
    time, temperature = list(source.get_temperatures(material))[45]
    part = (time - path.start_times[0]) / (path.end_times[0] - path.start_times[0])
    offset = points - (start + part * (end - start))
    ahead = offset @ ((end - start) / np.linalg.norm(end - start))
    distance = np.maximum(np.linalg.norm(offset, axis=1), 1.0e-12)
    rise = (
        ABSORPTIVITY
        * POWER
        / (2 * np.pi * CONDUCTIVITY * distance)
        * np.exp(-SPEED * (ahead + distance) / (2 * DIFFUSIVITY))
    )
    assert np.max(rise) > LIQUIDUS
    assert_array_equal(temperature, INITIAL + rise)


def test_the_device_has_two_names_that_agree():
    path, model = rosenthal(5.0e-6).laser_path, RosenthalTemperature
    old, new = model(path, 1e-5, use_gpu=True), model(path, 1e-5, device="gpu")
    assert vars(old) == vars(new) and old.use_gpu is True
    new.use_gpu = False
    assert new.device == "cpu"
    for make in (
        lambda: model(path, 1e-5, device="cuda"),
        lambda: SolidificationModel(lambda undercooling: undercooling, device="GPU"),
        lambda: FiniteDifferenceTemperature(path, 1e-5, 4e-5, device="tpu"),
        lambda: HotSwap(new, LIQUIDUS, device=None),
    ):
        with pytest.raises(ValueError, match="must be 'cpu' or 'gpu'"):
            make()


def test_a_device_that_is_set_later_is_checked_at_the_run():
    source = rosenthal(5.0e-6)
    model = SolidificationModel(lambda undercooling: undercooling)
    source.device = model.device = "cuda"
    with pytest.raises(ValueError, match="must be 'cpu' or 'gpu'"):
        next(source.get_temperatures(slab()))
    with pytest.raises(ValueError, match="must be 'cpu' or 'gpu'"):
        model(slab())


def test_hot_swap_on_a_gpu_needs_cupy(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", None)
    material = slab()
    material = material.create_uniform_field("grain", 1)
    simulate = HotSwap(rosenthal(5.0e-6), LIQUIDUS, device="gpu")
    with pytest.raises(ImportError, match="needs CuPy, which is not installed"):
        simulate(material)


def test_gpu_is_not_used_unless_asked_for(monkeypatch):
    # With CuPy out of reach, the default must still run
    monkeypatch.setitem(sys.modules, "cupy", None)
    source = rosenthal(5.0e-6)
    assert source.use_gpu is False
    _, temperature = next(source.get_temperatures(slab()))
    assert isinstance(temperature, np.ndarray)


@pytest.mark.parametrize("setting", [{"use_gpu": True}, {"device": "gpu"}])
def test_gpu_is_used_when_asked_for(monkeypatch, setting):
    asked = []

    def record(device):
        asked.append(device)
        return np

    monkeypatch.setattr(solidification_conditions, "get_array_module", record)
    source = rosenthal(5.0e-6, **setting)
    assert source.use_gpu is True and source.device == "gpu"
    with pytest.raises(AttributeError):
        # NumPy arrays stand in for those of the GPU and have no get()
        next(source.get_temperatures(slab()))
    assert asked and set(asked) == {"gpu"}


@needs_gpu
def test_temperatures_on_the_gpu_are_those_of_the_cpu():
    material = slab()
    on_cpu = list(rosenthal(5.0e-6).get_temperatures(material))
    source = rosenthal(5.0e-6)
    source.use_gpu = True
    on_gpu = list(source.get_temperatures(material))
    assert len(on_gpu) == len(on_cpu)
    for (time, expected), (gpu_time, temperature) in zip(on_cpu, on_gpu):
        assert gpu_time == time
        assert isinstance(temperature, np.ndarray)
        assert_allclose(temperature, expected, rtol=1.0e-12, atol=0.0)


@needs_gpu
def test_conditions_from_the_gpu_are_those_of_the_cpu():
    material = slab()
    source = rosenthal(5.0e-6)
    on_cpu = SolidificationConditions(source, LIQUIDUS)(material)
    source.use_gpu = True
    on_gpu = SolidificationConditions(source, LIQUIDUS)(material)
    assert_array_equal(on_gpu.extract("melt_count"), on_cpu.extract("melt_count"))
    for label in ["liquidus_time", "cooling_rate", "thermal_gradient", "front_speed"]:
        expected, found = on_cpu.extract(label), on_gpu.extract(label)
        expected = np.asarray(getattr(expected, "components", expected), dtype=float)
        found = np.asarray(getattr(found, "components", found), dtype=float)
        assert np.isfinite(expected).any()
        scale = np.nanmax(np.abs(expected))
        assert_allclose(found, expected, rtol=1.0e-8, atol=1.0e-8 * scale)


def test_gpu_without_cupy_says_what_is_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "cupy", None)
    source = rosenthal(5.0e-6)
    source.use_gpu = True
    with pytest.raises(ImportError, match="needs CuPy"):
        next(source.get_temperatures(slab()))


class EveryPoint:
    """A source with the temperature of every point, also of those that stay cold."""

    def __init__(self, source):
        self.source = source

    def get_temperatures(self, material):
        return self.source.get_temperatures(material)


END = 3.0e-4
# The start and the end of each scan along x and y, and the wait after it
SCANS = {
    "along x": [([-1.0e-4, 1.0e-4], [9.0e-4, 1.0e-4], 0.0)],
    "slanted": [([-1.0e-4, 0.0], [7.0e-4, 4.0e-4], 0.0)],
    "starts and ends inside": [([1.0e-4, 1.0e-4], [2.0e-4, 1.2e-4], 0.0)],
    "still liquid from the scan before": [
        ([-1.0e-4, 0.8e-4], [END, 0.8e-4], 0.0),
        ([END, 1.2e-4], [-1.0e-4, 1.2e-4], 0.0),
        ([-1.0e-4, 1.2e-4], [9.0e-4, 1.2e-4], 0.0),
    ],
    "pause": [
        ([-1.0e-4, 0.8e-4], [9.0e-4, 0.8e-4], 2.0e-4),
        ([-1.0e-4, 1.6e-4], [9.0e-4, 1.6e-4], 0.0),
    ],
}


BLOCK = (40, 60, 24)


def block():
    return Material(dimensions=BLOCK, spacing=[5.0e-6, 6.0e-6, 4.0e-6])


def scan_block(scans, initial=INITIAL, use_gpu=False):
    surface, time, segments = 20 * 4.0e-6, 0.0, []
    for start, end, wait in SCANS[scans]:
        stop = time + np.hypot(end[0] - start[0], end[1] - start[1]) / SPEED
        segments.append(([*start, surface], [*end, surface], time, stop, 60.0))
        time = stop + wait
    path = LaserPath(*(np.array(each) for each in zip(*segments)))
    return RosenthalTemperature(
        path, 8.0e-6, CONDUCTIVITY, DIFFUSIVITY, ABSORPTIVITY, initial, use_gpu
    )


@pytest.mark.parametrize("initial", [INITIAL, 1200.0])
@pytest.mark.parametrize("scans", SCANS)
def test_points_that_cannot_melt_are_left_out_and_no_others(scans, initial):
    material, source = block(), scan_block(scans, initial)
    every, some = (
        list(source.get_temperatures(material, *liquidus))
        for liquidus in ((), (LIQUIDUS,))
    )
    assert len(every) == len(some)
    num_left_out = 0
    for (time, full), (same_time, found) in zip(every, some):
        assert time == same_time
        assert_array_equal(np.isnan(found), np.isnan(full))
        is_same = (found == full) | np.isnan(full)
        assert np.all(found[~is_same] == initial)
        num_left_out += np.sum(~is_same)
        # A point that is liquid, and those that a gradient there reads
        hot = np.argwhere(full.reshape(BLOCK) >= LIQUIDUS)
        for axis in range(3):
            for step in range(-2, 3):
                beside = hot + step * np.eye(3, dtype=int)[axis]
                inside = np.all((beside >= 0) & (beside < BLOCK), axis=1)
                assert is_same.reshape(BLOCK)[tuple(beside[inside].T)].all()
    assert initial > INITIAL or num_left_out > 0


@pytest.mark.parametrize("use_gpu", [False, pytest.param(True, marks=needs_gpu)])
@pytest.mark.parametrize("scans", SCANS)
def test_conditions_are_the_same_without_the_points_that_stay_cold(scans, use_gpu):
    material, source = block(), scan_block(scans, use_gpu=use_gpu)
    expected = SolidificationConditions(EveryPoint(source), LIQUIDUS)(material)
    found = SolidificationConditions(source, LIQUIDUS)(material)
    assert 0 < np.sum(expected.extract("melt_count") > 0) < material.num_points
    for label in expected.get_fields():
        a, b = (each.extract(label) for each in (expected, found))
        assert_array_equal(getattr(a, "components", a), getattr(b, "components", b))


def test_temperature_in_blocks_is_that_of_all_points_at_once(monkeypatch):
    material, source = block(), scan_block("slanted")
    found = list(source.get_temperatures(material))
    # Blocks of another size, and one block for all
    for size in (1000, material.num_points):
        monkeypatch.setattr(solidification_conditions, "_BLOCK", size)
        for (time, a), (same_time, b) in zip(found, source.get_temperatures(material)):
            assert time == same_time
            assert_array_equal(a, b)


def random_scans(seed):
    """A small Material and a source with a few scans in any direction."""
    rng = np.random.default_rng(seed)
    spacing = rng.uniform(3.0e-6, 9.0e-6, 3)
    dimensions = rng.integers([1, 5, 3], [30, 30, 14])
    material = Material(dimensions=dimensions, spacing=spacing)
    size, time, segments = dimensions * spacing, 0.0, []
    stop = [*(rng.uniform(-0.5, 1.5, 2) * size[:2]), size[2] - spacing[2]]
    for _ in range(4):
        start, stop = stop, [*(rng.uniform(-1.0, 2.0, 2) * size[:2]), stop[2]]
        duration = np.linalg.norm(np.subtract(stop, start)) / rng.uniform(0.1, 2.0)
        segments.append((start, stop, time, time + duration, rng.uniform(20.0, 90.0)))
        # Half of the scans go on at once from the one before
        time += duration + rng.choice([0.0, 1.0e-4])
    path = LaserPath(*(np.array(each) for each in zip(*segments)))
    time_step = rng.choice([1.0e-6, 4.0e-6, 2.0e-5])
    return material, RosenthalTemperature(
        path, time_step, CONDUCTIVITY, DIFFUSIVITY, ABSORPTIVITY, INITIAL
    )


def assert_same_conditions(material, source):
    """Every time for every point against the search. Returns the number of events."""
    expected = SolidificationConditions(EveryPoint(source), LIQUIDUS)(material)
    found = SolidificationConditions(source, LIQUIDUS)(material)
    for label in expected.get_fields():
        a, b = (each.extract(label) for each in (expected, found))
        assert_array_equal(getattr(a, "components", a), getattr(b, "components", b))
    return np.sum(np.isfinite(expected.extract("cooling_rate").components))


def test_search_for_the_freezing_finds_what_following_every_time_finds():
    assert sum(assert_same_conditions(*random_scans(seed)) for seed in range(25)) > 1000


def test_search_in_many_blocks_finds_what_following_every_time_finds(monkeypatch):
    monkeypatch.setattr(solidification_conditions, "_BLOCK", 700)
    material, source = block(), scan_block("pause")
    assert assert_same_conditions(material, source) > 3 * 700


@pytest.mark.parametrize("shift", [-1.0e-9, 0.0, 1.0e-9])
def test_point_that_just_reaches_the_liquidus_is_found(shift):
    # Such a point is liquid at one time only, so the search must be at the right one
    material = Material(dimensions=[12, 12, 8], spacing=[4.0e-6, 5.0e-6, 6.0e-6])
    start, end = [-2.0e-5, 2.2e-5, 4.2e-5], [9.0e-5, 3.1e-5, 4.2e-5]
    path = LaserPath.single_line_scan(start, end, velocity=0.4, power=60.0)
    source = RosenthalTemperature(
        path, 5.0e-7, CONDUCTIVITY, DIFFUSIVITY, ABSORPTIVITY, INITIAL
    )
    every = np.array([values for _, values in source.get_temperatures(material)])
    highest = np.max(every, axis=0)
    # Not those that are hottest at the end of the scan
    inside = np.argmax(every, axis=0) < len(every) - 3
    points = np.flatnonzero(inside & (highest > 700.0) & (highest < 5000.0))
    assert len(points) > 100
    for point in np.random.default_rng(1).choice(points, 40, replace=False):
        liquidus = highest[point] + shift
        expected = SolidificationConditions(EveryPoint(source), liquidus)(material)
        found = SolidificationConditions(source, liquidus)(material)
        assert expected.extract("melt_count")[point] == (shift <= 0)
        for label in expected.get_fields():
            a, b = (each.extract(label) for each in (expected, found))
            assert_array_equal(getattr(a, "components", a), getattr(b, "components", b))


@pytest.mark.parametrize("change", ["stands still", "goes down", "starts hot"])
def test_scans_that_cannot_be_searched_are_followed(change):
    material, source = block(), scan_block("still liquid from the scan before")
    path = source.laser_path
    if change == "stands still":
        path.end_positions[1] = path.start_positions[1]
    elif change == "goes down":
        path.end_positions[1, 2] -= 8.0e-6
    else:
        source.initial_temperature = LIQUIDUS + 1.0
    assert not source._rises_once(LIQUIDUS)
    with np.errstate(invalid="ignore"):
        num_events = assert_same_conditions(material, source)
    assert num_events > 0 or change == "starts hot"


def test_search_asks_for_few_temperatures(monkeypatch):
    # Without this the results are the same, and only the time tells
    numbers = []
    get_temperature = RosenthalTemperature._get_temperature

    def count(self, points, *args):
        numbers.append(points.shape[1])
        return get_temperature(self, points, *args)

    monkeypatch.setattr(RosenthalTemperature, "_get_temperature", count)
    material, source = block(), scan_block("along x")
    SolidificationConditions(source, LIQUIDUS)(material)
    num_searched = sum(numbers)
    numbers.clear()
    list(source.get_temperatures(material, LIQUIDUS))
    assert 0 < num_searched < sum(numbers) / 3


@pytest.mark.parametrize("initial", [LIQUIDUS - 1.0, LIQUIDUS, LIQUIDUS + 50.0])
def test_a_preheat_close_to_the_liquidus_keeps_every_point(initial):
    material, source = block(), scan_block("along x", initial)
    for (_, full), (_, found) in zip(
        source.get_temperatures(material), source.get_temperatures(material, LIQUIDUS)
    ):
        assert_array_equal(full, found)


def test_the_conditions_leave_out_the_points_that_stay_cold(monkeypatch):
    # Without this the results are the same, and only the time tells
    numbers = []
    get_temperature = RosenthalTemperature._get_temperature

    def count(self, points, *args):
        numbers.append(points.shape[1])
        return get_temperature(self, points, *args)

    monkeypatch.setattr(RosenthalTemperature, "_get_temperature", count)
    material, source = block(), scan_block("along x")
    SolidificationConditions(source, LIQUIDUS)(material)
    assert 0 < max(numbers) < material.num_points / 2
    numbers.clear()
    SolidificationConditions(EveryPoint(source), LIQUIDUS)(material)
    assert min(numbers) == material.num_points


@pytest.mark.parametrize("num_threads", [None, 1, 3])
def test_temperatures_at_one_time_are_those_of_the_formula(monkeypatch, num_threads):
    # Compiled and in blocks, but not a bit different
    monkeypatch.setattr(solidification_conditions, "_BLOCK_PER_THREAD", 700)
    rng = np.random.default_rng(0)
    points = rng.uniform(-3e-4, 3e-4, (3, 5000))
    for speed, power in [(0.01, 20), (0.8, 150.0), (20.0, 500.0)]:
        start, end = rng.uniform(-3e-4, 3e-4, (2, 3))
        end[2] = start[2]
        path = LaserPath.single_line_scan(start, end, velocity=speed, power=power)
        source = RosenthalTemperature(path, 1e-6, 26.7, 5.4e-6, 0.37, 353)
        for part in (0.0, 0.3, 1.0):
            time = part * path.end_times[0]
            expected = source._work_out_temperature(points, 0, time, 1e-12)
            assert np.any(np.isnan(expected)) and np.nanmax(expected) > 354
            if num_threads is None:
                found = source._get_temperature(points, 0, time, 1e-12)
            else:
                with ThreadPoolExecutor(num_threads) as pool:
                    found = source._get_temperature(points, 0, time, 1e-12, pool)
            assert_array_equal(found, expected)


def test_temperatures_come_from_several_threads(monkeypatch):
    # Without this the results are the same, and only the time tells
    monkeypatch.setattr(solidification_conditions, "_BLOCK_PER_THREAD", 50)
    names = set()
    finish = solidification_conditions._finish_temperature

    def note_thread(*args):
        names.add(threading.current_thread().name)
        finish(*args)

    monkeypatch.setattr(solidification_conditions, "_finish_temperature", note_thread)
    list(scan_block("along x").get_temperatures(block()))
    assert names and threading.current_thread().name not in names


def test_no_conductivity_gives_no_error():
    source = scan_block("along x")
    points = np.random.default_rng(0).uniform(0, 1e-4, (3, 100))
    source.conductivity = 0.0
    with np.errstate(divide="ignore", invalid="ignore"):
        expected = source._work_out_temperature(points, 0, 1e-5, 1e-12)
    assert_array_equal(source._get_temperature(points, 0, 1e-5, 1e-12), expected)


POINTS = solidification_conditions._BLOCK  # of one piece for a thread


# Without threads, and with blocks of points on one thread and on up to three
@pytest.mark.parametrize("threads", [None, 1, 3])
@pytest.mark.parametrize("num", [0, 5000, 2 * POINTS, 2 * POINTS + 9])
def test_points_that_melt_or_freeze_are_those_that_numpy_finds(
    num, threads, monkeypatch
):
    most = get_num_threads()
    if threads is not None:
        monkeypatch.setattr(solidification_conditions, "_FEWEST_FOR_THREADS", 0)
        monkeypatch.setattr(convolution_steps, "_POINTS_PER_THREAD", 1)
        set_num_threads(min(threads, most))
    rng = np.random.default_rng(0)
    can_melt, liquid = rng.random(num) < 0.9, np.zeros(num, dtype=bool)
    copy, changed = np.empty(num), np.empty(num, dtype=np.intp)
    given = rng.uniform(1000.0, 1600.0, num)
    try:
        # Few points, all points, no points, and points in one block only
        for share in (0.01, 1.0, 0.0, None):
            new = given.copy()
            if share is None:
                new[POINTS : POINTS + 7] = LIQUIDUS
            else:
                moves = rng.random(num) < share
                new[moves] = rng.uniform(1400.0, 1800.0, moves.sum())
                new[moves & (rng.random(num) < 0.1)] = np.nan
            expected = (new >= LIQUIDUS) & can_melt
            places = np.flatnonzero(expected != liquid)
            num_changed = solidification_conditions._copy_and_find_changes(
                new, copy, LIQUIDUS, can_melt, liquid, changed
            )
            assert_array_equal(changed[:num_changed], places)
            assert_array_equal(liquid, expected)
            assert_array_equal(copy, new)
            given = new
    finally:
        set_num_threads(most)


@pytest.mark.parametrize("more", [-1, 0])
def test_threads_start_at_the_number_of_points_that_pays(more, monkeypatch):
    num = solidification_conditions._FEWEST_FOR_THREADS + more
    loop, calls = solidification_conditions._copy_and_find_on_threads, []
    monkeypatch.setattr(
        solidification_conditions,
        "_copy_and_find_on_threads",
        lambda *args: calls.append(len(args[0])) or loop(*args),
    )
    recorder = ConditionsRecorder(Material([num, 1, 1], spacing=[1e-6] * 3), LIQUIDUS)
    recorder.follow(0.0, np.full(num, 300.0))
    assert calls == ([] if more < 0 else [num])


def test_a_source_may_write_its_temperatures_into_one_array():
    class Refilling:
        def __init__(self, source):
            self.source = source

        def get_temperatures(self, material):
            array = np.empty(material.num_points)
            for time, temperature in self.source.get_temperatures(material):
                array[:] = temperature
                yield time, array

    material = Material([4, 3, 5], spacing=[5e-6] * 3)
    source = DirectionalTemperature(1e6, 0.1, 1600.0)
    expected = SolidificationConditions(source, 1600.0)(material)
    conditions = SolidificationConditions(Refilling(source), 1600.0)(material)
    assert np.isfinite(expected.extract("front_speed")).any()
    for name in ConditionsRecorder.FIELDS:
        values = [m.extract(name) for m in (conditions, expected)]
        np.testing.assert_array_equal(*[getattr(v, "components", v) for v in values])

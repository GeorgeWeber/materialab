"""SolidificationConditions against the Rosenthal solution and cases with known answers."""

import numpy as np
import pytest
from materialite import Material
from materialite.model_laws import check_model
from materialite.models import LaserPath
from materialite.models.solidification_conditions import (
    FieldTemperature,
    RosenthalTemperature,
    SolidificationConditions,
)
from materialite.tensor import Scalar
from numpy.testing import assert_allclose, assert_array_equal
from scipy.optimize import brentq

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


def rosenthal(time_step, spacing=SPACING):
    surface = (slab(spacing).dimensions[2] - 1) * spacing
    path = LaserPath.single_line_scan(
        start=[-2.0e-4, TRACK_Y, surface],
        end=[1.2e-3, TRACK_Y, surface],
        velocity=SPEED,
        power=POWER,
    )
    return RosenthalTemperature(
        path, time_step, CONDUCTIVITY, DIFFUSIVITY, ABSORPTIVITY, INITIAL
    )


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
    material = material.create_fields({"temperature": Scalar(temperatures, "pt")})
    result = SolidificationConditions(FieldTemperature(times), 1600.0)(material)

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


def test_laser_off_is_initial_temperature():
    source = rosenthal(time_step=1.0e-6)
    material = slab()
    last = len(source.get_times(material)) + 5
    assert_allclose(source.get_temperature(material, last), INITIAL)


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
        # A repeated box has a jump in temperature where the copies meet, and a
        # refined one has steps in place of a slope
        skip=["size", "grid"],
    )
    report.assert_ok()

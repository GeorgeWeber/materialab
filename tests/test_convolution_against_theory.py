"""The temperature under one straight laser track, against known solutions.

The laser moves at constant speed along the top of a block with constant
properties and no latent heat. Far from a small beam that is the Rosenthal
solution, and everywhere it is the solution for a moving source of the same size
as the beam (see process_theory). The comparisons stay away from the sides and
the bottom of the block, where the theory has no boundary.
"""

import numpy as np
import pytest
from materialite.models.convolution_model import ConvolutionModel, LaserBeam
from process_theory import moving_gaussian_rise, rosenthal_rise

from materialite import Material

DIFFUSIVITY = 12e-6  # m^2/s
HEAT_CAPACITY = 678.6 * 4252  # J/m^3/K
ABSORPTIVITY = 0.5
POWER = 100.0  # W
VELOCITY = 1.0  # m/s
SPACING = 5e-6  # m
THEORY = dict(
    power=ABSORPTIVITY * POWER,
    velocity=VELOCITY,
    diffusivity=DIFFUSIVITY,
    heat_capacity=HEAT_CAPACITY,
)


class Track:
    """The temperature rise at the end of one track, seen from the laser."""

    def __init__(self, radius, step_fraction=0.9):
        dimensions = [84, 60, 30]
        material = Material(dimensions, spacing=[SPACING] * 3)
        material = material.create_uniform_field("temperature", 300.0)
        laser = LaserBeam(
            material,
            beam_x_radius=radius,
            beam_y_radius=radius,
            beam_z_radius=radius,
            laser_power=POWER,
            laser_velocity=VELOCITY,
            z_start=dimensions[2],
        )
        time_step = step_fraction * SPACING / VELOCITY
        num_points = int(round(300e-6 / (VELOCITY * time_step))) + 2
        ones = np.ones(num_points)
        y = dimensions[1] // 2 * SPACING
        laser.import_beam_path(
            60e-6 + VELOCITY * time_step * np.arange(num_points),
            y * ones,
            dimensions[2] * SPACING * ones,
            time_step * np.arange(num_points),
            POWER * ones,
            0 * ones,
            0 * ones,
        )
        model = ConvolutionModel(
            time_steps=num_points - 2,
            z_range=dimensions[2],
            save_history=False,
            progress_bar=False,
            thermophysical_props={
                "thermal_diffusivity": DIFFUSIVITY,
                "melt_temperature": 1900.0,
                "volumetric_specific_heat": HEAT_CAPACITY,
                "power_absorptivity": ABSORPTIVITY,
            },
        )
        result = model.run(material, laser, "temperature")

        # The last place where the laser put heat in. The top of the block is
        # half a point above the top points, where the model mirrors the heat
        last = num_points - 3
        self.radius = radius
        self.time = time_step * last
        self.ahead = result.extract("x") - laser.x_pos[last]
        self.across = result.extract("y") - y
        self.depth = (dimensions[2] - 0.5) * SPACING - result.extract("z")
        self.distance = np.sqrt(self.ahead**2 + self.across**2 + self.depth**2)
        self.rise = result.extract("temperature") - 300.0
        self.away_from_the_sides = (
            (self.ahead > -120e-6)
            & (self.ahead < 60e-6)
            & (np.abs(self.across) < 80e-6)
            & (self.depth < 60e-6)
        )

    def error(self, theory, where, **kwargs):
        """Relative error at the points in `where` that the heat has reached."""
        where = where & self.away_from_the_sides
        expected = theory(
            self.ahead[where], self.across[where], self.depth[where], **THEORY, **kwargs
        )
        warm = expected > 50.0
        return (self.rise[where][warm] - expected[warm]) / expected[warm]

    def gaussian_error(self, where):
        return self.error(
            moving_gaussian_rise, where, source_width=self.radius / 2, time=self.time
        )

    def peak_over_theory(self):
        where = self.distance < 2 * self.radius
        expected = moving_gaussian_rise(
            self.ahead[where],
            self.across[where],
            self.depth[where],
            **THEORY,
            source_width=self.radius / 2,
            time=self.time,
        )
        return self.rise.max() / expected.max()

    def wake(self):
        """Rise times distance on the surface behind the laser, which the
        Rosenthal solution says is absorbed power / (2 pi conductivity)."""
        line = (
            (np.abs(self.across) < 1e-9)
            & (self.depth < SPACING)
            & (self.ahead < -60e-6)
            & (self.ahead > -120e-6)
        )
        conductivity = DIFFUSIVITY * HEAT_CAPACITY
        expected = ABSORPTIVITY * POWER / (2 * np.pi * conductivity)
        return self.rise[line] * -self.ahead[line] / expected


def rms(x):
    return np.sqrt(np.mean(x**2))


@pytest.fixture(scope="module")
def small_beam():
    return Track(radius=10e-6)


@pytest.fixture(scope="module")
def resolved_beam():
    # The time step is short enough that the heat of one step does not spread
    # further than the beam, and long enough that it spreads over a grid point
    return Track(radius=20e-6, step_fraction=0.25)


def test_far_from_a_small_beam_is_the_rosenthal_solution(small_beam):
    error = small_beam.error(rosenthal_rise, small_beam.distance > 3 * 10e-6)
    assert error.size > 10000
    assert rms(error) < 0.05  # 0.033
    assert np.abs(error).max() < 0.2  # 0.14, nearest the beam


def test_the_wake_cools_as_one_over_distance(small_beam):
    np.testing.assert_allclose(small_beam.wake(), 1.0, atol=0.03)  # 0.983 to 0.986


def test_away_from_the_beam_is_the_moving_source_solution(small_beam, resolved_beam):
    for track in (small_beam, resolved_beam):
        error = track.gaussian_error(track.distance > 3 * track.radius)
        assert rms(error) < 0.02  # 0.006 and 0.010
        # the largest is ahead of the beam, where the temperature falls fastest
        assert np.abs(error).max() < 0.2  # 0.07 and 0.14


def test_under_a_resolved_beam_is_the_moving_source_solution(resolved_beam):
    error = resolved_beam.gaussian_error(resolved_beam.distance < 3 * 20e-6)
    assert rms(error) < 0.06  # 0.037
    assert 1.0 < resolved_beam.peak_over_theory() < 1.25  # 1.18


@pytest.mark.xfail(
    reason="All the heat of a time step is put in at its end and has not spread "
    "when the temperature is read. With the default time step and a beam radius "
    "of two points the peak is 3.1 times the theory.",
    strict=False,
)
def test_the_peak_under_a_small_beam(small_beam):
    assert small_beam.peak_over_theory() < 1.25


@pytest.mark.xfail(
    reason="When a time step spreads heat by less than about a grid point, the "
    "smoothing spreads it too little. At half a point the wake is 14 % hotter "
    "than the Rosenthal solution, and the error away from the beam is 18 %.",
    strict=False,
)
def test_a_short_time_step_conducts_as_much_heat():
    track = Track(radius=20e-6, step_fraction=0.05)
    error = track.gaussian_error(track.distance > 3 * track.radius)
    assert rms(error) < 0.02

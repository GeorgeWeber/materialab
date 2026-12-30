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

"""
What the three convolution models and their lasers have in common.

Each test runs on the CPU model, the GPU model and the microstructure model. On a
machine without a GPU, NumPy stands in for CuPy (see cupy_stand_in.py).
"""

import warnings

import numpy as np
import pandas as pd
import pytest
from cupy_stand_in import load_gpu_model
from materialite.models import convolution_model
from materialite.models.convolution_checks import (
    get_scan_speed,
    warn_if_time_step_is_long,
    warn_if_z_range_is_shallow,
)

from materialite import Material

SPACING = 5e-6
CLASSES = {
    "convolution_model": "ConvolutionModel",
    "convolution_gpu_model": "ConvolutionGPUModel",
    "convolution_microstructure_model": "ConvolutionMicrostructureGPUModel",
}
on_the_gpu = pytest.mark.parametrize("module", list(CLASSES)[1:], indirect=True)


@pytest.fixture(scope="module", params=CLASSES)
def module(request):
    """The module of one of the models, which has its own LaserBeam."""
    if request.param == "convolution_model":
        return convolution_model
    return load_gpu_model(request.param)


@pytest.fixture
def LaserBeam(module):
    return module.LaserBeam


@pytest.fixture
def model(module):
    model_class = next(filter(None, (getattr(module, c, 0) for c in CLASSES.values())))
    return model_class(
        thermophysical_props={
            "thermal_diffusivity": 12e-6,
            "volumetric_specific_heat": 678.6 * 4252,
            "power_absorptivity": 0.5,
            "melt_temperature": 1923.0,
        },
        adjust_xy_radii_multiple=3,
        z_range=35,
    )


def block(dimensions=(50, 50, 30), origin=(0, 0, 0), z_spacing=SPACING):
    spacing = [SPACING, SPACING, z_spacing]
    material = Material(list(dimensions), origin=list(origin), spacing=spacing)
    return material.create_uniform_field("temperature", 300.0)


@pytest.fixture
def material():
    return block()


@pytest.fixture
def wide_laser(LaserBeam):
    """Make a laser with a beam 50 um in radius and its layer at z_start, in voxels.

    It gets a path of its own, or one to import.
    """

    def make(material, z_start, path=None, **settings):
        laser = LaserBeam(
            material,
            beam_x_radius=50.0e-6,
            beam_y_radius=50.0e-6,
            beam_z_radius=30.0e-6,
            z_start=z_start,
            **settings,
        )
        if path is None:
            laser.create_build_path(material, adjust_domain=True, domain_epsilon=5e-6)
        else:
            laser.import_beam_path(*path)
        return laser

    return make


@pytest.fixture
def laser(material, wide_laser):
    return wide_laser(
        material,
        30,
        laser_power=100,
        hatch_spacing=20,
        scan_offset_start=0,
        hatch_offset_start=0,
        hatch_offset_end=0,
        time_between_scans=0.0,
    )


def path_of(laser):
    """The arrays that import_beam_path takes."""
    names = "x_pos y_pos z_pos time beam_power scan_number layer_number"
    return [getattr(laser, name) for name in names.split()]


def warnings_about(words, function, *arguments):
    """The warnings with these words that a call gives."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        function(*arguments)
    return [str(w.message) for w in caught if words in str(w.message)]


def check_z_range(model, material, laser):
    diffusivity = model.thermal_diffusivity
    warn_if_z_range_is_shallow(material, laser, model.z_range, diffusivity)


def check_time_step(model, laser):
    warn_if_time_step_is_long(laser, model.thermal_diffusivity)


def z_range_warnings(model, material, laser):
    start = model._initiate_temperature_simulation
    return warnings_about("z_range", start, material, laser, "temperature")


# The depth of the thermal window


def test_shallow_z_range_warns(model, material, laser):
    model.z_range = 5
    assert z_range_warnings(model, material, laser)


@pytest.mark.parametrize("z_range", [28, 35])
def test_adequate_z_range_does_not_warn(model, material, laser, z_range):
    model.z_range = z_range
    assert not z_range_warnings(model, material, laser)


def test_z_range_one_voxel_short_of_the_needed_depth_warns(model, material, laser):
    # Heat penetrates 2 * sqrt(4 * 12e-6 m2/s * 100 um / 1 m/s) = 139 um while the
    # beam passes, which is 27.7 voxels: 28 are enough (tested above), 27 are not
    model.z_range = 27
    with pytest.warns(UserWarning, match="135 um deep.*about 139 um.*z_range >= 28"):
        model._initiate_temperature_simulation(material, laser, "temperature")


@pytest.mark.parametrize("smaller", ["beam_x_radius", "beam_y_radius"])
def test_z_range_warning_goes_by_the_larger_radius(model, material, laser, smaller):
    # The other radius is still 50 um. With 25 um the depth would be 98 um
    setattr(laser, smaller, 25e-6)
    model.z_range = 27
    messages = z_range_warnings(model, material, laser)
    assert len(messages) == 1 and "about 139 um" in messages[0]


@pytest.mark.parametrize("z_range, warns", [(19, True), (20, False), (25, False)])
def test_z_range_warning_stops_exactly_at_the_bottom(
    model, material, wide_laser, z_range, warns
):
    model.z_range = z_range  # the layer has 20 voxels below it
    assert bool(z_range_warnings(model, material, wide_laser(material, 20))) == warns


@pytest.mark.parametrize("z_range, warns", [(5, True), (25, False)])
def test_z_range_warning_follows_the_origin_of_the_material(
    model, wide_laser, z_range, warns
):
    # The layer is 20 voxels above the bottom of the material, wherever that is
    material = block(origin=[200e-6, -100e-6, 500e-6])
    model.z_range = z_range
    assert bool(z_range_warnings(model, material, wide_laser(material, 20))) == warns


@pytest.mark.parametrize("z_range, warns", [(30, True), (32, True), (33, False)])
def test_a_window_that_starts_above_the_material_warns(
    model, material, wide_laser, z_range, warns
):
    # The layer is 5 voxels above the 30 voxel material, so those 5 voxels of the
    # window are not in it: z_range=30 leaves 25 voxels, 125 um, of the 139 needed
    model.z_range = z_range
    messages = z_range_warnings(model, material, wide_laser(material, 35))
    assert bool(messages) == warns
    if warns:
        assert f"{(z_range - 5) * 5} um deep" in messages[0]
        assert "z_range >= 33" in messages[0]


@pytest.mark.parametrize("z_range, warns", [(8, True), (9, False)])
def test_z_range_warning_uses_the_speed_of_an_imported_path(
    model, material, laser, wide_laser, z_range, warns
):
    # The same path ten times faster than the laser_velocity the beam was made
    # with: heat penetrates 2 * sqrt(4 * 12e-6 * 100 um / 10 m/s) = 44 um, 8.8 voxels
    path = path_of(laser)
    path[3] = path[3] / 10
    imported = wide_laser(material, 30, path)
    np.testing.assert_allclose(
        imported.dt_step, np.diff(laser.time / 10, prepend=0.0), rtol=1e-12
    )
    model.z_range = z_range
    assert bool(z_range_warnings(model, material, imported)) == warns


def test_z_range_warning_reads_a_path_given_as_pandas_series(
    model, material, laser, wide_laser
):
    path = [pd.Series(values) for values in path_of(laser)]
    imported = wide_laser(material, 30, path)
    model.z_range = 5
    with pytest.warns(UserWarning, match="z_range=5.*about 139 um"):
        check_z_range(model, material, imported)


@on_the_gpu
def test_z_range_warning_reads_a_path_held_on_the_gpu(
    module, model, material, laser, wide_laser
):
    path = [module.cp.asarray(values) for values in path_of(laser)]
    imported = wide_laser(material, 30, path)
    model.z_range = 5
    with pytest.warns(UserWarning, match="z_range=5.*about 139 um"):
        check_z_range(model, material, imported)


# The length of the time step


@pytest.mark.parametrize("radius_in_spreads, warns", [(2.9, True), (3.1, False)])
def test_a_time_step_that_is_long_for_the_beam_warns(
    model, material, LaserBeam, radius_in_spreads, warns
):
    # Heat spreads this far in one time step of 0.9 voxels at 1 m/s
    spread = np.sqrt(2 * model.thermal_diffusivity * 4.5e-6)
    laser = LaserBeam(
        material,
        beam_x_radius=10 * spread,
        beam_y_radius=radius_in_spreads * spread,
        z_start=30,
    )
    laser.create_build_path(material)
    messages = warnings_about("time step", check_time_step, model, laser)
    assert len(messages) == warns
    if warns:
        # The time step it names, 4.5 us * (2.9 / 3)**2 rounded down, does not warn
        assert "4.2 us or less" in messages[0]


def test_a_path_with_the_beam_off_has_no_time_step_to_warn_about(
    model, material, LaserBeam
):
    laser = LaserBeam(material, beam_x_radius=5e-6, beam_y_radius=5e-6, z_start=30)
    steps, zeros = np.arange(4), np.zeros(4)
    laser.import_beam_path(steps * 5e-6, zeros, zeros, steps * 4.5e-6, *[zeros] * 3)
    assert not warnings_about("", check_time_step, model, laser)


def test_starting_a_run_warns_of_a_long_time_step(model, material, LaserBeam):
    # The LaserBeam as it comes: 10 um radius, and 10.4 um of spread in a step
    laser = LaserBeam(material, z_start=30)
    laser.create_build_path(material)
    message = "Heat spreads 10.4 um .* more than a third of the beam radius"
    with pytest.warns(UserWarning, match=message):
        model._initiate_temperature_simulation(material, laser, "temperature")


@pytest.mark.parametrize("long_steps, warns", [(8, True), (2, False)])
def test_the_time_step_warning_goes_by_nine_steps_in_ten(
    model, material, LaserBeam, long_steps, warns
):
    # 40 steps of 1 us, some of them 1000 us. Two long ones are a wait, which
    # the mean would take for the time step; eight are a fifth of the path,
    # which the median would not see
    duration = np.full(40, 1e-6)
    duration[5 : 5 + long_steps] = 1000e-6
    time = np.concatenate([[0.0], np.cumsum(duration)])
    zeros = np.zeros(41)
    laser = LaserBeam(material, beam_x_radius=50e-6, beam_y_radius=50e-6, z_start=30)
    laser.import_beam_path(
        np.arange(41) * 1e-6, zeros, zeros, time, np.full(41, 100.0), zeros, zeros
    )
    caught = warnings_about("", check_time_step, model, laser)
    assert len(caught) == warns


def test_the_step_of_the_path_the_warning_names_does_not_warn(
    model, material, LaserBeam
):
    spread = np.sqrt(2 * model.thermal_diffusivity * 4.5e-6)
    radii = dict(beam_x_radius=10 * spread, beam_y_radius=2.9 * spread)
    laser = LaserBeam(material, z_start=30, **radii)
    laser.create_build_path(material)
    with pytest.warns(UserWarning, match="laser_step_voxel_fraction of 0.8[34] or"):
        check_time_step(model, laser)
    laser = LaserBeam(material, z_start=30, laser_step_voxel_fraction=0.83, **radii)
    laser.create_build_path(material)
    assert not warnings_about("", check_time_step, model, laser)


def test_the_fraction_the_warning_names_uses_the_speed_of_an_imported_path(
    model, material, LaserBeam
):
    # Steps of 4.5 us at 0.5 m/s, with a beam made for 1 m/s. The time step to use is
    # 4.5 us * (2.85 / 3)**2 = 4.06 us, in which this beam moves 0.406 voxels
    spread = np.sqrt(2 * model.thermal_diffusivity * 4.5e-6)
    radii = dict(beam_x_radius=10 * spread, beam_y_radius=2.85 * spread)
    laser = LaserBeam(material, z_start=30, laser_velocity=1.0, **radii)
    steps, zeros = np.arange(9), np.zeros(9)
    power = np.full(9, 100.0)
    laser.import_beam_path(
        steps * 2.25e-6, zeros, zeros, steps * 4.5e-6, power, zeros, zeros
    )
    messages = warnings_about("time step", check_time_step, model, laser)
    assert len(messages) == 1
    assert "laser_step_voxel_fraction of 0.4 or less" in messages[0]


def test_a_very_small_beam_is_not_told_to_use_no_time_step(model, material, LaserBeam):
    laser = LaserBeam(material, beam_x_radius=0.1e-6, beam_y_radius=0.1e-6, z_start=30)
    laser.create_build_path(material)
    with pytest.warns(UserWarning, match="time step of 4.62e-05 us or less"):
        check_time_step(model, laser)


def test_the_warnings_point_at_the_model_that_gives_them(module, model, material):
    # Not at the file of the checks, from which Python would show the warnings of a
    # second model as repeats of the first
    laser = module.LaserBeam(material, z_start=30, beam_x_radius=50e-6)
    laser.create_build_path(material)
    model.z_range = 5
    with pytest.warns(UserWarning) as caught:
        model._initiate_temperature_simulation(material, laser, "temperature")
    assert len(caught) == 2
    assert {warning.filename for warning in caught} == {module.__file__}


# Where the path is held


def test_cpu_model_says_that_it_cannot_use_a_path_on_the_gpu(material):
    # A stand-in, so that this runs without CuPy
    on_the_gpu = type("ndarray", (np.ndarray,), {"__module__": "cupy"})
    laser = convolution_model.LaserBeam(material, z_start=30)
    laser.create_build_path(material)
    laser.beam_power = laser.beam_power.view(on_the_gpu)
    model = convolution_model.ConvolutionModel()
    with pytest.raises(TypeError, match="held on the GPU.*NumPy arrays"):
        model._initiate_temperature_simulation(material, laser, "temperature")


# The voxels


@pytest.mark.parametrize("z_spacing", [2.5e-6, SPACING * (1 + 1e-6)])
def test_non_cubic_voxels_raise(model, laser, z_spacing):
    material = block(z_spacing=z_spacing)
    with pytest.raises(ValueError, match="cubic"):
        model._initiate_temperature_simulation(material, laser, "temperature")


def test_voxels_that_are_cubic_to_rounding_are_accepted(model, laser):
    # A spacing that comes out of arithmetic differs in the last digits
    material = block(z_spacing=SPACING * (1 + 1e-12))
    model._initiate_temperature_simulation(material, laser, "temperature")


# The laser and its path


def test_heat_input_follows_the_beam_formula(module, model, material, laser):
    to_numpy = np.asarray if module is convolution_model else module.cp.asnumpy
    model._initiate_temperature_simulation(material, laser, "temperature")
    grid = [each.sub_set for each in (model._x, model._y, model._z)]
    # Different radii in x, y and z, so that mixing up the axes would show
    laser.beam_x_radius, laser.beam_y_radius, laser.beam_z_radius = 60e-6, 40e-6, 30e-6
    laser.time_step = step = 20
    # The power of this step, and not the laser_power the beam was made with
    laser.beam_power[step] = 0.6 * laser.laser_power

    heat_input = to_numpy(laser.heat_input(*grid))

    # The beam written out at every point of the grid, scaled to the beam power
    x, y, z = map(to_numpy, grid)
    shape = np.exp(
        -2 * (x - laser.x_pos[step]) ** 2 / laser.beam_x_radius**2
        - 2 * (y - laser.y_pos[step]) ** 2 / laser.beam_y_radius**2
        - 2 * (z - laser.z_pos[step]) ** 2 / laser.beam_z_radius**2
    )
    expected = shape * laser.beam_power[step] / (shape.sum() * laser.dx**3)

    assert heat_input.shape == x.shape
    assert np.allclose(heat_input, expected, rtol=1e-8, atol=0.0)
    assert np.isclose(heat_input.sum() * laser.dx**3, laser.beam_power[step])


@pytest.mark.parametrize("x_size", [28, 37, 46])
def test_build_path_gives_every_line_one_point_count(LaserBeam, x_size):
    # The scan lines here are a whole number of path steps long (18, 27 and 36 voxels
    # at 0.9 voxel per step). Rounding then gave the x and y points of a line a
    # different count from its other arrays, and the path could not be built
    material = block([x_size, 30, 10])
    laser = LaserBeam(material, z_start=10, laser_velocity=1.0)

    laser.create_build_path(material)

    assert laser.x_pos.size > 0
    assert laser.x_pos.size == laser.y_pos.size == laser.z_pos.size
    assert laser.x_pos.size == laser.time.size == laser.beam_power.size


def steps_in_one_line(laser):
    """Which steps of the path are of one scan line: the beam is on at both ends."""
    beam_on = laser.beam_power > 0
    in_one_line = (np.diff(laser.scan_number) == 0) & beam_on[1:] & beam_on[:-1]
    assert np.count_nonzero(in_one_line) > 0
    return in_one_line


def test_scan_line_points_are_nine_tenths_of_a_voxel_apart(LaserBeam):
    material = block([28, 30, 10])
    laser = LaserBeam(material, z_start=10, laser_velocity=1.0)

    laser.create_build_path(material)

    steps = np.hypot(np.diff(laser.x_pos), np.diff(laser.y_pos))
    np.testing.assert_allclose(steps[steps_in_one_line(laser)], 0.9 * 5e-6, rtol=1e-9)


@pytest.mark.parametrize("fraction", [0.25, 0.9])
def test_the_path_steps_by_the_fraction_of_a_voxel_asked_for(
    material, LaserBeam, fraction
):
    laser = LaserBeam(material, z_start=30, laser_step_voxel_fraction=fraction)
    laser.create_build_path(material)
    assert laser.dt == pytest.approx(fraction * 5e-6 / 1.0)
    duration = np.diff(laser.time)
    np.testing.assert_allclose(duration[steps_in_one_line(laser)], laser.dt, rtol=1e-6)


@on_the_gpu
@pytest.mark.parametrize("fraction", [0.0, -0.5, 1.5])
def test_a_path_step_that_makes_no_sense_raises(material, LaserBeam, fraction):
    with pytest.raises(ValueError, match="laser_step_voxel_fraction"):
        LaserBeam(material, laser_step_voxel_fraction=fraction)


def test_scan_speed_is_taken_where_the_beam_is_on(material, LaserBeam):
    laser = LaserBeam(material, z_start=30)
    steps, ones, zeros = np.arange(9), np.ones(9), np.zeros(9)

    def speed(x, power):
        laser.import_beam_path(x, zeros, zeros, steps * 1e-6, power, zeros, zeros)
        return get_scan_speed(laser)

    # 2 m/s with the beam on; the fast moves with the beam off do not count,
    # though there are more of them
    x = np.array([0, 2, 4, 44, 84, 124, 164, 204, 206]) * 1e-6
    power = np.array([0, 100, 100, 0, 0, 0, 0, 0, 100])
    assert speed(x, power) == pytest.approx(2.0)

    # A beam that hops 2 um in 1 us and then stays for 3 us moves at 0.5 m/s
    x = np.array([0, 2, 2, 2, 2, 4, 4, 4, 4]) * 1e-6
    assert speed(x, 100 * ones) == pytest.approx(0.5)

    # A beam that never moves has no speed of its own
    assert speed(zeros, 100 * ones) == laser.laser_velocity


@on_the_gpu
@pytest.mark.parametrize("time_step", [0.25e-6, 4.5e-6, 20e-6])
def test_heat_is_conducted_as_in_the_cpu_model(module, model, time_step):
    cpu_model = convolution_model.ConvolutionModel()
    for each in (model, cpu_model):
        each.thermal_diffusivity = 12e-6
        each.initial_temperature = 300.0
        each.dx = 5e-6
        each.dt = time_step
    # Hot at the sides, the top and the bottom too, where the boundaries act
    field = np.random.default_rng(3).uniform(300.0, 3000.0, size=(12, 9, 7))
    on_gpu = model._conduct(module.cp.asarray(field))
    np.testing.assert_allclose(
        module.cp.asnumpy(on_gpu), cpu_model._conduct(field), rtol=1e-12
    )

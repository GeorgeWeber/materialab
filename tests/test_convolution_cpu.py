import warnings

import numpy as np
import pandas as pd
import pytest  # Includes: tmp_path, mocker
from materialite import Material
from materialite.models.convolution_model import (
    ConvolutionModel,
    LaserBeam,
    _scan_speed,
)


@pytest.fixture
def model():
    thermophysical_props = {"thermal_diffusivity": 12e-6}
    thermophysical_props.update({"volumetric_specific_heat": 678.6 * 4252})
    thermophysical_props.update({"power_absorptivity": 0.5})
    thermophysical_props.update({"melt_temperature": 1923.0})

    enth_adjustment = 1.0
    rho = 4000.0
    enthalpy_props = {"vapor_temperature": 3000.0}
    enthalpy_props.update({"heat_of_fusion": 370000.0 * rho * enth_adjustment})
    enthalpy_props.update({"heat_of_vapor": 10000000 * rho * enth_adjustment})
    enthalpy_props.update({"melt_range": 25.0})
    enthalpy_props.update({"vapor_range": 10.0})

    return ConvolutionModel(
        save_frequency=50,
        time_steps=50,
        thermophysical_props=thermophysical_props,
        enthalpy_props=enthalpy_props,
        adjust_xy_radii_multiple=3,
        adjust_xy_extra_voxels=0,
        z_range=int(35),
    )


@pytest.fixture
def material():
    material = Material(dimensions=[50, 50, 30], spacing=[5e-6, 5e-6, 5e-6])
    material = material.create_uniform_field("temperature", 300.0)

    return material


@pytest.fixture
def laser(material):

    laser = LaserBeam(
        material,
        laser_power=100,
        hatch_spacing=20,
        beam_x_radius=50.0e-6,
        beam_y_radius=50.0e-6,
        beam_z_radius=30.0e-6,
        num_layers=1,
        scan_offset_start=0,
        hatch_offset_start=0,
        hatch_offset_end=0,
        z_start=30,
        layer_thickness=8,
        time_between_scans=0.000,
        time_between_layers=0.0,
        rotation_angle_increment=np.deg2rad(67),
    )

    domain_epsilon = 5e-6
    laser.create_build_path(material, adjust_domain=True, domain_epsilon=domain_epsilon)

    return laser


def test_laser_create_build_path(material, laser):
    laser.create_build_path(material, adjust_domain=True, domain_epsilon=5e-6)

    assert laser.x_pos.size > 0
    assert laser.y_pos.size > 0
    assert laser.z_pos.size > 0
    assert laser.time.size > 0
    assert laser.beam_power.size > 0
    assert laser.scan_number.size > 0
    assert laser.layer_number.size > 0
    assert laser.x_pos.size == laser.y_pos.size == laser.z_pos.size
    assert laser.x_pos.size == laser.beam_power.size == laser.scan_number.size
    assert laser.x_pos.size == laser.scan_number.size == laser.layer_number.size

    assert np.isnan(laser.x_pos).any() == np.False_
    assert np.isnan(laser.y_pos).any() == np.False_
    assert np.isnan(laser.z_pos).any() == np.False_
    assert np.isnan(laser.time).any() == np.False_
    assert np.isnan(laser.beam_power).any() == np.False_
    assert np.isnan(laser.scan_number).any() == np.False_
    assert np.isnan(laser.layer_number).any() == np.False_


def test_laser_adjust_build_path(material):
    laser = LaserBeam(
        material,
        laser_power=100,
        hatch_spacing=20,
        beam_x_radius=50.0e-6,
        beam_y_radius=50.0e-6,
        beam_z_radius=30.0e-6,
        num_layers=10,
        scan_offset_start=0,
        hatch_offset_start=0,
        hatch_offset_end=0,
        z_start=30,
        layer_thickness=8,
        time_between_scans=0.000,
        time_between_layers=0.0,
        rotation_angle_increment=np.deg2rad(67),
    )

    laser.create_build_path(material, adjust_domain=False, domain_epsilon=5e-6)
    assert np.min(laser.x_pos) < 0
    assert np.min(laser.y_pos) < 0

    domain_epsilon = 5e-6
    laser.create_build_path(material, adjust_domain=True, domain_epsilon=domain_epsilon)
    assert np.min(laser.x_pos) > -domain_epsilon
    assert np.min(laser.y_pos) > -domain_epsilon


def test_run_model(model, material, laser):
    new_material = model(material, laser=laser, temperature_label="temperature")

    start_minimum_temperature = np.min(new_material.state["temperature_history"][0])
    expected_start_minimum_temperature = 300.0
    assert start_minimum_temperature == expected_start_minimum_temperature

    end_max_temperature = np.max(new_material.state["temperature_history"][50])
    assert end_max_temperature > start_minimum_temperature

    assert np.isnan(new_material.state["temperature_history"][0]).any() == np.False_
    assert np.isnan(new_material.state["temperature_history"][50]).any() == np.False_


def small_block(spacing=5e-6, points=(16, 16, 8), origin=(0.0, 0.0, 0.0)):
    material = Material(list(points), origin=list(origin), spacing=[spacing] * 3)
    return material.create_uniform_field("temperature", 300.0)


def small_laser(material, hatch_spacing=6, adjust_domain=True):
    laser = LaserBeam(
        material,
        laser_power=50,
        hatch_spacing=hatch_spacing,
        beam_x_radius=20e-6,
        beam_y_radius=20e-6,
        beam_z_radius=15e-6,
        num_layers=1,
        scan_offset_start=0,
        hatch_offset_start=2,
        hatch_offset_end=-2,
        z_start=8,
        time_between_scans=0.0,
    )
    laser.create_build_path(material, adjust_domain=adjust_domain, domain_epsilon=5e-6)
    return laser


def small_run(material, laser, z_range=8):
    model = ConvolutionModel(time_steps=20, z_range=z_range, progress_bar=False)
    return model.run(material, laser, "temperature").extract("temperature")


def test_a_reused_laser_starts_again_at_the_beginning():
    material = small_block()
    laser = small_laser(material)
    first = small_run(material, laser)
    # It used to carry on along the path, and then run off its end
    for _ in range(3):
        np.testing.assert_array_equal(small_run(material, laser), first)


def test_the_laser_follows_a_material_that_does_not_start_at_zero():
    origin = np.array([200e-6, -100e-6, 50e-6])
    at_zero, moved = small_block(), small_block(origin=origin)
    laser, moved_laser = small_laser(at_zero), small_laser(moved)

    np.testing.assert_allclose(moved_laser.x_pos - origin[0], laser.x_pos, atol=1e-12)
    np.testing.assert_allclose(moved_laser.y_pos - origin[1], laser.y_pos, atol=1e-12)
    np.testing.assert_allclose(moved_laser.z_pos - origin[2], laser.z_pos, atol=1e-12)
    np.testing.assert_allclose(
        small_run(moved, moved_laser), small_run(at_zero, laser), rtol=1e-9
    )

    model = ConvolutionModel(time_steps=5, z_range=8, progress_bar=False)
    model.run(moved, moved_laser, "temperature")
    np.testing.assert_array_equal(model.get_material_from_snapshot(0).origin, origin)


def test_a_laser_deposits_the_same_heat_on_a_finer_grid():
    coarse = small_block()
    fine = small_block(spacing=2.5e-6, points=(32, 32, 16))
    laser = small_laser(coarse)

    rise_coarse = small_run(coarse, laser).mean() - 300.0
    # z_range is in points, so twice as many reach the same depth
    rise_fine = small_run(fine, laser, z_range=16).mean() - 300.0

    np.testing.assert_allclose(rise_fine, rise_coarse, rtol=0.05)


def test_a_short_path_does_not_shorten_later_runs():
    material = small_block()
    model = ConvolutionModel(
        time_steps=40, z_range=8, save_frequency=1, progress_bar=False
    )

    model.run(material, small_laser(material, hatch_spacing=40), "temperature")
    model.run(material, small_laser(material), "temperature")

    assert max(model.temperature_history) == 40


def test_a_run_without_history():
    material = small_block()
    laser = small_laser(material)
    model = ConvolutionModel(
        time_steps=20, z_range=8, save_history=False, progress_bar=False
    )

    result = model.run(material, laser, "temperature")

    np.testing.assert_array_equal(
        result.extract("temperature"), small_run(material, laser)
    )
    assert result.state["temperature_history"] == {}


def test_a_path_that_was_not_trimmed_can_be_run():
    material = small_block()
    laser = small_laser(material, adjust_domain=False)
    points = laser.x_pos.copy()
    everything = small_laser(material)
    everything.create_build_path(material, adjust_domain=True, domain_epsilon=np.inf)

    result = small_run(material, laser)

    # The same as trimming with a margin so wide that nothing is cut
    assert result.max() > 300.0
    np.testing.assert_array_equal(result, small_run(material, everything))
    np.testing.assert_array_equal(laser.x_pos, points)

    # Nothing is left over from a trimmed path built earlier on the same laser
    rebuilt = small_laser(material)
    rebuilt.create_build_path(material)
    np.testing.assert_array_equal(small_run(material, rebuilt), result)

    # An imported path brings its own times
    imported = small_laser(material, adjust_domain=False)
    imported.import_beam_path(
        everything.x_pos,
        everything.y_pos,
        everything.z_pos,
        everything.time,
        everything.beam_power,
        everything.scan_number,
        everything.layer_number,
    )
    np.testing.assert_allclose(small_run(material, imported), result, rtol=1e-9)


def test_shallow_z_range_warns(model, material, laser):
    model.z_range = 5
    with pytest.warns(UserWarning, match="z_range"):
        model._initiate_temperature_simulation(material, laser, "temperature")


@pytest.mark.parametrize("z_range", [28, 35])
def test_adequate_z_range_does_not_warn(model, material, laser, z_range):
    model.z_range = z_range
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*z_range.*")
        model._initiate_temperature_simulation(material, laser, "temperature")


def test_z_range_reaching_domain_bottom_does_not_warn(model, material):
    laser = LaserBeam(
        material,
        beam_x_radius=50.0e-6,
        beam_y_radius=50.0e-6,
        beam_z_radius=30.0e-6,
        z_start=20,
    )
    laser.create_build_path(material, adjust_domain=True, domain_epsilon=5e-6)
    model.z_range = 25  # more than the 20 voxels below the layer
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*z_range.*")
        model._initiate_temperature_simulation(material, laser, "temperature")


def test_non_cubic_voxels_raise(model, laser):
    material = Material(dimensions=[50, 50, 30], spacing=[5e-6, 5e-6, 2.5e-6])
    material = material.create_uniform_field("temperature", 300.0)
    with pytest.raises(ValueError, match="cubic"):
        model._initiate_temperature_simulation(material, laser, "temperature")


def test_heat_input_follows_the_beam_formula(model, material, laser):
    model._initiate_temperature_simulation(material, laser, "temperature")
    x, y, z = model._x.sub_set, model._y.sub_set, model._z.sub_set
    # Different radii in x, y and z, so that mixing up the axes would show
    laser.beam_x_radius, laser.beam_y_radius, laser.beam_z_radius = 60e-6, 40e-6, 30e-6
    laser.time_step = step = 20

    heat_input = laser.heat_input(x, y, z)

    # The beam written out at every point of the grid, scaled to the beam power
    shape = np.exp(
        -2 * (x - laser.x_pos[step]) ** 2 / laser.beam_x_radius**2
        - 2 * (y - laser.y_pos[step]) ** 2 / laser.beam_y_radius**2
        - 2 * (z - laser.z_pos[step]) ** 2 / laser.beam_z_radius**2
    )
    expected = shape * laser.beam_power[step] / (shape.sum() * laser.dx**3)

    assert laser.beam_power[step] > 0
    assert heat_input.shape == x.shape
    assert np.allclose(heat_input, expected, rtol=1e-8, atol=0.0)
    assert np.isclose(heat_input.sum() * laser.dx**3, laser.beam_power[step])


@pytest.mark.parametrize("x_size", [28, 37, 46])
def test_build_path_gives_every_line_one_point_count(x_size):
    # The scan lines here are a whole number of path steps long (18, 27 and 36 voxels
    # at 0.9 voxel per step). Rounding then gave the x and y points of a line a
    # different count from its other arrays, and the path could not be built
    material = Material(dimensions=[x_size, 30, 10], spacing=[5e-6, 5e-6, 5e-6])
    laser = LaserBeam(material, z_start=10, laser_velocity=1.0)

    laser.create_build_path(material)

    assert laser.x_pos.size > 0
    assert laser.x_pos.size == laser.y_pos.size == laser.z_pos.size
    assert laser.x_pos.size == laser.time.size == laser.beam_power.size


def test_z_range_warning_follows_the_origin_of_the_material(model):
    # The layer is 20 voxels above the bottom of the material, wherever that is
    material = Material(
        dimensions=[50, 50, 30],
        origin=[200e-6, -100e-6, 500e-6],
        spacing=[5e-6, 5e-6, 5e-6],
    ).create_uniform_field("temperature", 300.0)
    laser = LaserBeam(
        material,
        beam_x_radius=50.0e-6,
        beam_y_radius=50.0e-6,
        beam_z_radius=30.0e-6,
        z_start=20,
    )
    laser.create_build_path(material, adjust_domain=True, domain_epsilon=5e-6)
    model.z_range = 25
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*z_range.*")
        model._initiate_temperature_simulation(material, laser, "temperature")

    model.z_range = 5
    with pytest.warns(UserWarning, match="z_range"):
        model._initiate_temperature_simulation(material, laser, "temperature")


def test_z_range_one_voxel_short_of_the_needed_depth_warns(model, material, laser):
    # Heat penetrates 2 * sqrt(4 * 12e-6 m2/s * 100 um / 1 m/s) = 139 um while the
    # beam passes, which is 27.7 voxels: 28 are enough (tested above), 27 are not
    model.z_range = 27
    with pytest.warns(UserWarning, match="135 um deep.*about 139 um.*z_range >= 28"):
        model._initiate_temperature_simulation(material, laser, "temperature")


@pytest.mark.parametrize("z_range, warns", [(19, True), (20, False)])
def test_z_range_warning_stops_exactly_at_the_bottom(model, material, z_range, warns):
    laser = LaserBeam(
        material,
        beam_x_radius=50.0e-6,
        beam_y_radius=50.0e-6,
        beam_z_radius=30.0e-6,
        z_start=20,
    )
    laser.create_build_path(material, adjust_domain=True, domain_epsilon=5e-6)
    model.z_range = z_range  # the layer has 20 voxels below it
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model._initiate_temperature_simulation(material, laser, "temperature")
    assert any("z_range" in str(warning.message) for warning in caught) == warns


@pytest.mark.parametrize("z_range, warns", [(30, True), (32, True), (33, False)])
def test_a_window_that_starts_above_the_material_warns(model, material, z_range, warns):
    # The layer is 5 voxels above the 30 voxel material, so those 5 voxels of the
    # window are not in it: z_range=30 leaves 25 voxels, 125 um, of the 139 needed
    laser = LaserBeam(
        material,
        beam_x_radius=50.0e-6,
        beam_y_radius=50.0e-6,
        beam_z_radius=30.0e-6,
        z_start=35,
    )
    laser.create_build_path(material, adjust_domain=True, domain_epsilon=5e-6)
    model.z_range = z_range
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model._initiate_temperature_simulation(material, laser, "temperature")
    messages = [str(w.message) for w in caught if "z_range" in str(w.message)]
    assert (len(messages) > 0) == warns
    if warns:
        assert f"{(z_range - 5) * 5} um deep" in messages[0]
        assert "z_range >= 33" in messages[0]


@pytest.mark.parametrize("z_range, warns", [(8, True), (9, False)])
def test_z_range_warning_uses_the_speed_of_an_imported_path(
    model, material, laser, z_range, warns
):
    # The same path ten times faster than the laser_velocity the beam was made
    # with: heat penetrates 2 * sqrt(4 * 12e-6 * 100 um / 10 m/s) = 44 um, 8.8 voxels
    imported = LaserBeam(
        material,
        beam_x_radius=50.0e-6,
        beam_y_radius=50.0e-6,
        beam_z_radius=30.0e-6,
        z_start=30,
    )
    imported.import_beam_path(
        laser.x_pos,
        laser.y_pos,
        laser.z_pos,
        laser.time / 10,
        laser.beam_power,
        laser.scan_number,
        laser.layer_number,
    )
    np.testing.assert_allclose(
        imported.dt_step, np.diff(laser.time / 10, prepend=0.0), rtol=1e-12
    )
    model.z_range = z_range
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model._initiate_temperature_simulation(material, imported, "temperature")
    assert any("z_range" in str(warning.message) for warning in caught) == warns


def test_voxels_that_are_cubic_to_rounding_are_accepted(model, laser):
    def block(z_spacing):
        material = Material(dimensions=[50, 50, 30], spacing=[5e-6, 5e-6, z_spacing])
        return material.create_uniform_field("temperature", 300.0)

    # A spacing that comes out of arithmetic differs in the last digits
    model._initiate_temperature_simulation(
        block(5e-6 * (1 + 1e-12)), laser, "temperature"
    )
    with pytest.raises(ValueError, match="cubic"):
        model._initiate_temperature_simulation(
            block(5e-6 * (1 + 1e-6)), laser, "temperature"
        )


def test_scan_line_points_are_nine_tenths_of_a_voxel_apart():
    material = Material(dimensions=[28, 30, 10], spacing=[5e-6, 5e-6, 5e-6])
    laser = LaserBeam(material, z_start=10, laser_velocity=1.0)

    laser.create_build_path(material)

    steps = np.hypot(np.diff(laser.x_pos), np.diff(laser.y_pos))
    # Steps of one scan line: the beam is on at both ends
    beam_on = laser.beam_power > 0
    in_one_line = (np.diff(laser.scan_number) == 0) & beam_on[1:] & beam_on[:-1]
    assert np.count_nonzero(in_one_line) > 0
    np.testing.assert_allclose(steps[in_one_line], 0.9 * 5e-6, rtol=1e-9)


def test_scan_speed_is_taken_where_the_beam_is_on():
    material = Material(dimensions=[50, 50, 30], spacing=[5e-6, 5e-6, 5e-6])
    laser = LaserBeam(material, z_start=30)
    ones = np.ones(9)

    def speed(x, time, power):
        laser.import_beam_path(x, 0 * ones, 0 * ones, time, power, 0 * ones, 0 * ones)
        return _scan_speed(laser)

    # 2 m/s with the beam on; the fast moves with the beam off do not count,
    # though there are more of them
    x = np.array([0, 2, 4, 44, 84, 124, 164, 204, 206]) * 1e-6
    power = np.array([0, 100, 100, 0, 0, 0, 0, 0, 100])
    assert speed(x, np.arange(9) * 1e-6, power) == pytest.approx(2.0)

    # A beam that hops 2 um in 1 us and then stays for 3 us moves at 0.5 m/s
    x = np.array([0, 2, 2, 2, 2, 4, 4, 4, 4]) * 1e-6
    time = np.array([0, 1, 2, 3, 4, 5, 6, 7, 8]) * 1e-6
    assert speed(x, time, 100 * ones) == pytest.approx(0.5)

    # A beam that never moves has no speed of its own
    assert speed(0 * ones, np.arange(9) * 1e-6, 100 * ones) == laser.laser_velocity


@pytest.mark.parametrize("radius_in_spreads, warns", [(2.9, True), (3.1, False)])
def test_a_time_step_that_is_long_for_the_beam_warns(
    model, material, radius_in_spreads, warns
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
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model._warn_if_time_step_is_long(laser)
    messages = [str(w.message) for w in caught if "time step" in str(w.message)]
    assert len(messages) == (1 if warns else 0)
    if warns:
        # The time step it names, 4.5 us * (2.9 / 3)**2 rounded down, does not warn
        assert "4.2 us or less" in messages[0]


def test_a_path_with_the_beam_off_has_no_time_step_to_warn_about(model, material):
    laser = LaserBeam(material, beam_x_radius=5e-6, beam_y_radius=5e-6, z_start=30)
    ones = np.ones(4)
    laser.import_beam_path(
        np.arange(4) * 5e-6,
        0 * ones,
        0 * ones,
        np.arange(4) * 4.5e-6,
        0 * ones,
        0 * ones,
        0 * ones,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model._warn_if_time_step_is_long(laser)


def test_z_range_warning_reads_a_path_given_as_pandas_series(model, material, laser):
    imported = LaserBeam(
        material,
        beam_x_radius=50.0e-6,
        beam_y_radius=50.0e-6,
        beam_z_radius=30.0e-6,
        z_start=30,
    )
    imported.import_beam_path(
        *(
            pd.Series(values)
            for values in (
                laser.x_pos,
                laser.y_pos,
                laser.z_pos,
                laser.time,
                laser.beam_power,
                laser.scan_number,
                laser.layer_number,
            )
        )
    )
    model.z_range = 5
    with pytest.warns(UserWarning, match="z_range=5.*about 139 um"):
        model._warn_if_z_range_is_shallow(material, imported)


def test_starting_a_run_warns_of_a_long_time_step(model, material):
    # The LaserBeam as it comes: 10 um radius, and 10.4 um of spread in a step
    laser = LaserBeam(material, z_start=30)
    laser.create_build_path(material)
    with pytest.warns(UserWarning, match="more than a third of the beam radius"):
        model._initiate_temperature_simulation(material, laser, "temperature")


@pytest.mark.parametrize("long_steps, warns", [(8, True), (2, False)])
def test_the_time_step_warning_goes_by_nine_steps_in_ten(
    model, material, long_steps, warns
):
    # 40 steps of 1 us, some of them 1000 us. Two long ones are a wait, which
    # the mean would take for the time step; eight are a fifth of the path,
    # which the median would not see
    duration = np.full(40, 1e-6)
    duration[5 : 5 + long_steps] = 1000e-6
    ones = np.ones(41)
    laser = LaserBeam(material, beam_x_radius=50e-6, beam_y_radius=50e-6, z_start=30)
    laser.import_beam_path(
        np.arange(41) * 1e-6,
        0 * ones,
        0 * ones,
        np.concatenate([[0.0], np.cumsum(duration)]),
        100 * ones,
        0 * ones,
        0 * ones,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        model._warn_if_time_step_is_long(laser)
    assert len(caught) == (1 if warns else 0)


def test_the_step_of_the_path_the_warning_names_does_not_warn(model, material):
    spread = np.sqrt(2 * model.thermal_diffusivity * 4.5e-6)
    radii = dict(beam_x_radius=10 * spread, beam_y_radius=2.9 * spread)
    laser = LaserBeam(material, z_start=30, **radii)
    laser.create_build_path(material)
    with pytest.warns(UserWarning, match="laser_step_voxel_fraction of 0.8[34] or"):
        model._warn_if_time_step_is_long(laser)
    laser = LaserBeam(material, z_start=30, laser_step_voxel_fraction=0.83, **radii)
    laser.create_build_path(material)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        model._warn_if_time_step_is_long(laser)


def test_a_very_small_beam_is_not_told_to_use_no_time_step(model, material):
    laser = LaserBeam(material, beam_x_radius=0.1e-6, beam_y_radius=0.1e-6, z_start=30)
    laser.create_build_path(material)
    with pytest.warns(UserWarning, match="time step of 4.62e-05 us or less"):
        model._warn_if_time_step_is_long(laser)


@pytest.mark.parametrize("time_step", [0.25e-6, 4.5e-6])
def test_conduction_spreads_heat_by_the_variance_of_the_time_step(model, time_step):
    model.thermal_diffusivity = 12e-6
    model.initial_temperature = 300.0
    model.dx = 5e-6
    model.dt = time_step
    rise = np.zeros((41, 41, 41))
    rise[20, 20, 20] = 1000.0
    after = model._conduct(300.0 + rise) - 300.0
    assert after.sum() == pytest.approx(1000.0, rel=1e-9)
    points = np.arange(41) - 20
    variance = 2 * 12e-6 * time_step / 5e-6**2
    for axis in range(3):
        other = tuple(a for a in range(3) if a != axis)
        along = after.sum(axis=other) / 1000.0
        assert np.sum(along * points**2) == pytest.approx(variance, rel=1e-6)


def test_conduction_keeps_heat_at_the_top_and_bottom_and_loses_it_at_the_sides(model):
    model.thermal_diffusivity = 12e-6
    model.initial_temperature = 300.0
    model.dx = 5e-6
    model.dt = 4.5e-6

    def heat_left(point):
        rise = np.zeros((41, 41, 41))
        rise[point] = 1000.0
        return (model._conduct(300.0 + rise) - 300.0).sum()

    # The top and the bottom reflect; the sides are held at the initial temperature
    assert heat_left((20, 20, 0)) == pytest.approx(1000.0, rel=1e-9)
    assert heat_left((20, 20, 40)) == pytest.approx(1000.0, rel=1e-9)
    assert heat_left((0, 20, 20)) == pytest.approx(500.0, rel=0.2)
    assert heat_left((20, 40, 20)) == pytest.approx(500.0, rel=0.2)

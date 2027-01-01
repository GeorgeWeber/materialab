import numpy as np
import pytest  # Includes: tmp_path, mocker
from materialite import Material
from materialite.models.convolution_model import ConvolutionModel, LaserBeam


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


@pytest.mark.parametrize("heat_of_fusion", [0.0, 1.5e9])
def test_the_phase_is_that_of_the_temperature_at_the_same_time(heat_of_fusion):
    material = small_block()
    enthalpy_props = {
        "vapor_temperature": 3000.0,
        "heat_of_fusion": heat_of_fusion,
        "heat_of_vapor": 0.0,
        "melt_range": 100.0,
        "vapor_range": 100.0,
    }
    model = ConvolutionModel(
        time_steps=20, z_range=8, save_frequency=1, progress_bar=False,
        enthalpy_props=enthalpy_props,
    )  # fmt: skip
    model.run(material, small_laser(material), "temperature")

    places, phases = [1500.0], [0, 1]
    if heat_of_fusion:
        places, phases = [1400.0, 1500.0, 2900.0, 3000.0], [0, 1, 2, 3, 4]
    num_changed = 0
    for step in range(1, 21):
        temperature, phase = model.temperature_history[step], model.phase_history[step]
        expected = np.array(phases)[np.digitize(temperature, places)]
        np.testing.assert_array_equal(phase, expected)
        num_changed += np.sum(phase != model.phase_history[step - 1])
    assert num_changed > 20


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


def test_saved_temperatures_carry_the_time_of_their_last_step(material):
    # Until heat reaches the sides, the heat in the block is power times time
    laser = LaserBeam(
        material,
        laser_power=20,
        beam_x_radius=15e-6,
        beam_y_radius=15e-6,
        beam_z_radius=15e-6,
        hatch_spacing=100,
        scan_offset_start=-15,
        hatch_offset_start=25,
        hatch_offset_end=-25,
        z_start=30,
        time_between_scans=1e-3,
        minimum_time_step=1e-3,
    )
    laser.create_build_path(material, adjust_domain=True)
    model = ConvolutionModel(
        time_steps=10, save_frequency=1, z_range=30, progress_bar=False
    )
    new_material = model.run(material, laser, "temperature")

    times = new_material.state["time_history"]
    assert times[0] == 0.0
    heat_capacity = model.volumetric_specific_heat * 5e-6**3
    for step, temperature in new_material.state["temperature_history"].items():
        if step == 0:
            continue
        # The model never heats the first point of a path, so heating starts there
        heat = heat_capacity * np.sum(temperature - 300.0)
        np.testing.assert_allclose(
            times[step] - laser.time[0], heat / (0.5 * 20), rtol=1e-3, atol=1e-15
        )
        np.testing.assert_allclose(times[step], laser.time[step - 1])


@pytest.mark.parametrize("wait", [5e-6, 29e-6, 50e-6, 100e-6])
def test_the_waits_in_the_path_last_as_long_as_asked(material, wait):
    laser = LaserBeam(
        material,
        hatch_spacing=20,
        num_layers=2,
        z_start=20,
        time_between_scans=wait,
        time_between_layers=3 * wait,
        minimum_time_step=20e-6,
    )
    laser.create_build_path(material, adjust_domain=True)

    laser_off = laser.beam_power == 0
    num_scans = np.unique(laser.scan_number).size
    expected = num_scans * wait + 3 * wait
    np.testing.assert_allclose(laser.dt_step[laser_off].sum(), expected)
    np.testing.assert_allclose(laser.time[-1], np.sum(laser.dt_step))


def test_a_hot_edge_is_not_extrapolated_out_of_the_material(material, laser):
    # Hot at one side, as an earlier run can leave it
    x = material.extract("x")
    temperature = 300.0 + 1500.0 * np.exp(-((x / 15e-6) ** 2))
    temperature += 500.0 * np.exp(-(((x - np.max(x) + 20e-6) / 15e-6) ** 2))
    material = material.create_fields({"temperature": temperature})

    laser.beam_power = np.zeros_like(laser.beam_power)
    model = ConvolutionModel(time_steps=10, save_frequency=1, progress_bar=False)
    new_material = model.run(material, laser, "temperature")

    # With the laser off, nothing gets hotter or colder than it was at the start
    for field in new_material.state["temperature_history"].values():
        assert np.min(field) > 300.0 - 1e-6
        assert np.max(field) < np.max(temperature) + 1e-6


@pytest.mark.parametrize("axis", [0, 1])
def test_a_slice_one_point_thick_is_padded_like_a_thicker_one(axis):
    # The laser runs along the slice, and the model adds points on both sides of it.
    # Both materials end up as the same block, so the temperatures are the same
    def heat_slice(thickness, extra_voxels):
        dimensions = [20, 20, 10]
        dimensions[axis] = thickness
        material = Material(dimensions, spacing=[5e-6, 5e-6, 5e-6])
        material = material.create_uniform_field("temperature", 300.0)
        middle = thickness // 2
        laser = LaserBeam(
            material,
            beam_x_radius=20e-6,
            beam_y_radius=20e-6,
            hatch_spacing=100,
            z_start=10,
            first_rotation_angle=-np.pi / 2 * (1 - axis),
            scan_offset_start=0,
            hatch_offset_start=middle,
            hatch_offset_end=-middle,
        )
        laser.create_build_path(material, adjust_domain=True, domain_epsilon=1e-6)
        model = ConvolutionModel(
            time_steps=15,
            z_range=10,
            adjust_xy_extra_voxels=extra_voxels,
            progress_bar=False,
        )
        new_material = model.run(material, laser, "temperature")
        temperature = new_material.extract("temperature").reshape(dimensions)
        return np.take(temperature, middle, axis=axis)

    # Far more padding than the heat can cross in this time
    thin = heat_slice(1, 20)
    thick = heat_slice(3, 20)
    assert thick.max() > 1000
    np.testing.assert_allclose(thin, thick, rtol=1e-3)

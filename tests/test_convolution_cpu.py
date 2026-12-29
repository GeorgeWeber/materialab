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

import numpy as np
import pytest
from materialite import Material
from materialite.models import LaserPath, RosenthalSolidificationModel
from materialite.tensor import Scalar
from numpy.testing import assert_allclose, assert_array_equal


@pytest.fixture
def small_material():
    rng = np.random.default_rng(42)
    material = Material(
        dimensions=[10, 10, 10], spacing=[0.001, 0.001, 0.001]
    ).create_random_integer_field("grain", low=0, high=10**3, rng=rng)
    return material


@pytest.fixture
def laser_path():
    return LaserPath.single_line_scan(
        start=[0, 0, 0.009],
        end=[0.02, 0, 0.009],
        velocity=1.0,
        power=50,
    )


@pytest.fixture
def model(laser_path):
    """Create a basic RosenthalSolidificationModel."""
    return RosenthalSolidificationModel(
        laser_path=laser_path,
        initial_temperature=300,
        thermophysical_properties={
            "diffusivity": 5.0e-6,
            "conductivity": 10.0,
            "absorptivity": 0.5,
            "melt_temperature": 1500.0,
        },
        time_steps=10,
        time_step_duration=0.001,
    )


def test_model_initialization(laser_path):
    """Test model initialization with default parameters."""
    model = RosenthalSolidificationModel(laser_path)
    assert model.initial_temperature == 300
    assert model.diffusivity == 5.0e-6
    assert model.conductivity == 10.0
    assert model.absorptivity == 0.5
    assert model.melt_temperature == 1500.0
    assert model.time_step_duration == 0.001
    assert model.output_times is None
    assert model.time_steps == int(np.ceil(laser_path.total_time / 0.001)) + 1


def test_model_initialization_custom(laser_path):
    """Test model initialization with custom parameters."""
    model = RosenthalSolidificationModel(
        laser_path=laser_path,
        initial_temperature=400,
        time_steps=50,
        output_times=[0.01, 0.015],
    )
    assert model.initial_temperature == 400
    assert model.time_steps == 50
    assert_array_equal(model.output_times, [0.01, 0.015, 0.02])


def test_rosenthal_temperature():
    """Test Rosenthal temperature calculation."""
    laser_path = LaserPath.single_line_scan(
        start=[0, 0, 0],
        end=[0.01, 0, 0],
        velocity=0.5,
        power=50,
    )
    model = RosenthalSolidificationModel(laser_path=laser_path)

    x_prime = Scalar(np.array([0.0, 0.001, 0.002]), dims="p")
    R = Scalar(np.array([0.001, 0.001, 0.001]), dims="p")

    temperature = model.rosenthal_temperature(
        x_prime=x_prime,
        R=R,
        Qp=50,
        v=0.5,
    )

    assert isinstance(temperature, Scalar)
    assert temperature.dims_str == "p"

    # Check that temperatures are reasonable
    assert np.all(temperature.components >= 300)
    assert np.all(temperature.components <= 1500)


def test_rosenthal_temperature_cap():
    """Test that temperature is capped at melt temperature."""
    laser_path = LaserPath.single_line_scan(
        start=[0, 0, 0],
        end=[0.01, 0, 0],
        velocity=0.1,
        power=1000,
    )
    model = RosenthalSolidificationModel(laser_path=laser_path)

    # Create conditions that would exceed melt temp
    x_prime = Scalar(np.array([0.0]), dims="p")
    R = Scalar(np.array([0.0001]), dims="p")

    temperature = model.rosenthal_temperature(
        x_prime=x_prime,
        R=R,
        Qp=1000,
        v=0.1,
    )

    assert np.all(temperature.components <= 1500)


def test_run_basic(small_material, model):
    new_material = model.run(small_material)

    assert "temperature" in list(new_material.fields)

    temperature = new_material.extract("temperature")

    assert isinstance(temperature, Scalar)
    assert temperature.dims_str == "p"

    assert np.all(temperature.components >= model.initial_temperature)
    assert np.all(temperature.components <= model.melt_temperature)


def test_run_with_history(small_material, laser_path):
    """Test run with history saving enabled."""
    output_times = [0.005, 0.01, 0.015]
    model = RosenthalSolidificationModel(
        laser_path=laser_path,
        time_step_duration=0.001,
        output_times=output_times,
    )

    new_material = model.run(small_material)

    assert "temperature" in list(new_material.fields)
    assert "time_history" in new_material.state

    temp_history = new_material.extract("temperature")
    time_history = new_material.state["time_history"]

    assert isinstance(temp_history, Scalar)
    assert temp_history.dims_str == "pt"

    # total_time is automatically appended to output_times
    assert temp_history.components.shape[0] == small_material.num_points
    assert temp_history.components.shape[1] == len(model.output_times)
    assert_array_equal(time_history, output_times + [0.02])


def test_output_times_none_vs_specified(small_material, laser_path):
    """Test difference between output_times=None and output_times specified."""
    model_no_history = RosenthalSolidificationModel(
        laser_path=laser_path,
        time_step_duration=0.001,
        output_times=None,
    )
    material_no_history = model_no_history.run(small_material)
    temp_no_history = material_no_history.extract("temperature")

    assert isinstance(temp_no_history, Scalar)
    assert temp_no_history.dims_str == "p"
    assert temp_no_history.components.shape == (small_material.num_points,)
    assert "time_history" not in material_no_history.state

    output_times = [0.005, 0.01, 0.015]
    model_with_history = RosenthalSolidificationModel(
        laser_path=laser_path,
        time_step_duration=0.001,
        output_times=output_times,
    )
    material_with_history = model_with_history.run(small_material)
    temp_with_history = material_with_history.extract("temperature")

    assert isinstance(temp_with_history, Scalar)
    assert temp_with_history.dims_str == "pt"
    assert temp_with_history.components.shape[0] == small_material.num_points
    assert "time_history" in material_with_history.state


def test_temperature_field_shape(small_material, model):
    """Test that output temperature field has correct shape."""
    new_material = model.run(small_material)
    temperature = new_material.extract("temperature")

    assert temperature.components.shape == (small_material.num_points,)


def test_custom_grain_id_label(small_material, laser_path):
    """Test using a custom grain ID field label."""
    rng = np.random.default_rng(42)
    small_material = small_material.create_fields(
        {"grain_custom": small_material.extract("grain") + 1000}
    )
    material_custom = Material(dimensions=[10, 10, 10], spacing=[0.001, 0.001, 0.001])
    material_custom = material_custom.create_voronoi(
        num_regions=5, label="grain_custom", rng=rng
    ).remove_field("grain")

    model = RosenthalSolidificationModel(
        laser_path=laser_path,
        time_steps=10,
        time_step_duration=0.001,
    )

    new_material = model.run(material_custom, grain_id_label="grain_custom")

    assert "grain_custom" in list(new_material.fields)
    assert "temperature" in list(new_material.fields)


def test_laser_movement(small_material):
    """Test that laser position changes over time when history is saved."""
    # small_material is 0.01 x 0.01 x 0.01 meters
    laser_path = LaserPath.single_line_scan(
        start=[0.0, 0.005, 0.009],
        end=[0.01, 0.005, 0.009],
        velocity=0.5,  # 0.01 m distance / 0.5 m/s = 0.02 seconds duration
        power=100,
    )

    output_times = [0.005, 0.01, 0.015]
    model = RosenthalSolidificationModel(
        time_step_duration=0.001,
        output_times=output_times,
        laser_path=laser_path,
    )

    new_material = model.run(small_material)

    temp_history = new_material.extract("temperature")

    assert isinstance(temp_history, Scalar)
    assert temp_history.dims_str == "pt"

    # Temperature distributions should be different at different times
    temp_0 = temp_history.components[:, 0]
    temp_1 = temp_history.components[:, 1]
    temp_2 = temp_history.components[:, 2]

    assert not np.allclose(temp_0, temp_1)
    assert not np.allclose(temp_1, temp_2)


def test_model_with_raster_scan(small_material):
    """Test model with a raster scan pattern."""
    laser_path = LaserPath.raster_scan(
        x_start=0,
        x_end=0.01,
        y_start=0,
        y_end=0.01,
        num_passes=3,
        velocity=0.5,
        power=100,
        z_height=0.009,
    )

    output_times = [0.01, 0.02, 0.03]
    model = RosenthalSolidificationModel(
        laser_path=laser_path,
        time_step_duration=0.001,
        output_times=output_times,
    )

    new_material = model.run(small_material)

    temperature = new_material.extract("temperature")
    assert isinstance(temperature, Scalar)
    assert temperature.dims_str == "pt"
    assert_array_equal(
        output_times + [laser_path.total_time], new_material.state["time_history"]
    )


def test_model_with_multi_segment_path(small_material):
    """Test model with multiple scan segments."""
    segments = [
        {"start": [0, 0, 0.009], "end": [0.01, 0, 0.009], "velocity": 1.0, "power": 75},
        {
            "start": [0.01, 0.001, 0.009],
            "end": [0, 0.001, 0.009],
            "velocity": 1.0,
            "power": 75,
        },
        {
            "start": [0, 0.002, 0.009],
            "end": [0.01, 0.002, 0.009],
            "velocity": 1.0,
            "power": 75,
        },
    ]

    laser_path = LaserPath.from_segments(segments)

    model = RosenthalSolidificationModel(
        laser_path=laser_path, time_step_duration=0.0005
    )

    new_material = model.run(small_material)
    temperature = new_material.extract("temperature")

    assert isinstance(temperature, Scalar)
    assert np.all(temperature.components >= model.initial_temperature)


def test_laser_off_time_handling(small_material):
    """Test that model handles times when laser is not active."""
    path1 = LaserPath.single_line_scan(
        start=[0, 0.005, 0.009],
        end=[0.005, 0.005, 0.009],
        velocity=0.5,
        start_time=0.0,
        power=50,
    )

    # Use this path but simulate more time than it covers
    model = RosenthalSolidificationModel(
        laser_path=path1, time_steps=20, time_step_duration=0.001
    )

    new_material = model.run(small_material)
    temperature = new_material.extract("temperature")
    assert isinstance(temperature, Scalar)
    assert_allclose(temperature.components, model.initial_temperature)


def test_liquid_solidifies_while_laser_is_off():
    """Test that melted voxels solidify after the end of the scan."""
    d = 5.0e-6
    material = Material(dimensions=[3, 1, 1], spacing=[d, d, d])
    material = material.create_fields({"grain": np.array([1, 2, 3])})
    dt = 1.0e-5
    growth_speed = 0.005  # 100 time steps per voxel
    # The scan melts the middle voxel
    laser_path = LaserPath.single_line_scan([d, -1e-5, 0], [d, 1e-5, 0], 1.0, 0.5)

    def run(time_steps):
        model = RosenthalSolidificationModel(
            laser_path=laser_path,
            solidification_properties={
                "prefactor": growth_speed / 1200**2,
                "exponent": 2,
            },
            time_step_duration=dt,
            time_steps=time_steps,
        )
        return model.run(material).extract("grain")

    assert_array_equal(run(100), [1, 2, 3])
    assert run(105)[1] in [1, 3]


def test_nothing_happens_while_the_laser_is_off_and_all_is_solid():
    """Test that time steps without laser and liquid don't even use random numbers."""
    d = 5.0e-6
    material = Material(dimensions=[3, 1, 1], spacing=[d, d, d])
    material = material.create_fields({"grain": np.array([1, 2, 3])})
    laser_path = LaserPath.single_line_scan([d, -1e-5, 0], [d, 1e-5, 0], 1.0, 0.5)

    def next_random_number(time_steps):
        model = RosenthalSolidificationModel(
            laser_path=laser_path,
            solidification_properties={"prefactor": 0.005 / 1200**2, "exponent": 2},
            time_step_duration=1.0e-5,
            time_steps=time_steps,
        )
        np.random.seed(0)
        model.run(material)
        return np.random.random()

    assert next_random_number(150) == next_random_number(200)


def test_remelted_voxel_takes_full_time_to_solidify():
    """Test that growth into a voxel starts over when the voxel melts again."""
    d = 5.0e-6
    material = Material(dimensions=[3, 1, 1], spacing=[d, d, d])
    material = material.create_fields({"grain": np.array([1, 2, 3])})
    dt = 1.0e-5
    growth_speed = 0.005  # 100 time steps per voxel
    start, end = [d, -1e-5, 0], [d, 1e-5, 0]
    # The first and third scans melt the middle voxel, the others are too far away
    laser_path = LaserPath.from_list(
        [
            LaserPath.single_line_scan(start, end, 1.0, 0.5),
            LaserPath.single_line_scan([1, 1, 1], [1 + 87e-5, 1, 1], 1.0, 1e-9, 2.5e-5),
            LaserPath.single_line_scan(start, end, 1.0, 0.5, 90 * dt),
            LaserPath.single_line_scan([1, 1, 1], [2, 1, 1], 1.0, 1e-9, 92.5 * dt),
        ]
    )
    model = RosenthalSolidificationModel(
        laser_path=laser_path,
        solidification_properties={"prefactor": growth_speed / 1200**2, "exponent": 2},
        time_step_duration=dt,
        time_steps=250,
        output_times=np.append((np.arange(250) - 0.5) * dt, 10.0),
    )

    grain_history = model.run(material).extract("grain_history").components[1, :250]

    first_solid_step = np.flatnonzero(grain_history != 2)[0]
    assert abs(first_solid_step - 92 - 100) <= 1


@pytest.mark.parametrize(
    "spacing, expected_steps",
    [
        ([5.0e-6, 5.0e-6, 5.0e-6], 100),
        ([1.0e-5, 1.0e-5, 1.0e-5], 200),
        ([5.0e-6, 1.5e-5, 5.0e-6], 300),
    ],
)
def test_growth_speed_does_not_depend_on_voxel_size(spacing, expected_steps):
    """Test the time to grow through one voxel between two solid voxels."""
    material = Material(dimensions=[1, 3, 1], spacing=spacing)
    material = material.create_fields({"grain": np.array([1, 2, 3])})
    dt = 1.0e-5
    growth_speed = 0.005
    y = spacing[1]
    # The first scan melts the middle voxel, the second is too far away to heat it
    laser_path = LaserPath.from_list(
        [
            LaserPath.single_line_scan([-1e-5, y, 0], [1e-5, y, 0], 1.0, 0.5),
            LaserPath.single_line_scan([1, 1, 1], [2, 1, 1], 1.0, 1e-9, 2.5 * dt),
        ]
    )
    model = RosenthalSolidificationModel(
        laser_path=laser_path,
        solidification_properties={"prefactor": growth_speed / 1200**2, "exponent": 2},
        time_step_duration=dt,
        time_steps=400,
        output_times=np.append((np.arange(400) - 0.5) * dt, 10.0),
    )

    grain_history = model.run(material).extract("grain_history").components[1, :400]

    first_solid_step = np.flatnonzero(grain_history != 2)[0]
    assert abs(first_solid_step - 2 - expected_steps) <= 1


def test_output_times_shared_by_one_time_step(small_material, laser_path):
    """Test that output times in the same time step give the same output."""
    model = RosenthalSolidificationModel(
        laser_path=laser_path,
        time_step_duration=0.001,
        output_times=[0.0042, 0.0044, 0.0046, 0.01],
    )
    reference_model = RosenthalSolidificationModel(
        laser_path=laser_path, time_step_duration=0.001, output_times=[0.005, 0.01]
    )

    temperature = model.run(small_material).extract("temperature").components
    reference = reference_model.run(small_material).extract("temperature").components

    assert_array_equal(temperature, reference[:, [0, 0, 0, 1, 2]])


def test_output_times_with_more_time_steps(small_material, laser_path):
    """Test that the simulation may go on after the last output time."""
    model = RosenthalSolidificationModel(
        laser_path=laser_path,
        time_step_duration=0.001,
        time_steps=30,
        output_times=[0.005],
    )

    temperature = model.run(small_material).extract("temperature").components

    assert np.all(temperature >= model.initial_temperature)


def test_output_times_not_reached(small_material, laser_path):
    """Test that output times after the last time step give nan."""
    model = RosenthalSolidificationModel(
        laser_path=laser_path,
        time_step_duration=0.001,
        time_steps=10,
        output_times=[0.005],
    )

    new_material = model.run(small_material)

    for field in ["temperature", "grain_history"]:
        history = new_material.extract(field).components
        assert np.all(np.isfinite(history[:, 0]))
        assert np.all(np.isnan(history[:, 1]))


@pytest.mark.parametrize("num_voxels", range(1, 100))
def test_end_of_path_is_output(num_voxels):
    """Test that the last output is not lost to rounding of the last time step."""
    velocity = 0.96
    laser_path = LaserPath.single_line_scan(
        start=[0, 0, 0], end=[num_voxels * 5.0e-6, 0, 0], velocity=velocity, power=50
    )
    model = RosenthalSolidificationModel(
        laser_path=laser_path,
        time_step_duration=5.0e-6 / velocity,
        output_times=[0.0],
    )
    material = Material(dimensions=[2, 2, 1], spacing=[5.0e-6] * 3)
    material = material.create_uniform_field("grain", 1)

    temperature = model.run(material).extract("temperature").components

    assert np.all(temperature[:, -1] >= model.initial_temperature)

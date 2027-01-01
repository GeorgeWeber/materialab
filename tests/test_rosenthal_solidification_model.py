import numpy as np
import pytest
from materialite import Material
from materialite.models import LaserPath, RosenthalSolidificationModel
from materialite.models.rosenthal_solidification_model import (
    _potts_monte_carlo_flips,
)
from materialite.tensor import Scalar
from numba import njit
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


def test_each_scan_uses_its_own_power(small_material):
    def run(powers):
        laser_path = LaserPath.from_segments(
            [
                {
                    "start": [0, y, 0.009],
                    "end": [0.01, y, 0.009],
                    "velocity": 1.0,
                    "power": power,
                }
                for y, power in zip([0, 0.005], powers)
            ]
        )
        # One output time during each scan
        model = RosenthalSolidificationModel(
            laser_path, time_step_duration=0.0005, output_times=[0.005, 0.015]
        )
        return model.run(small_material).extract("temperature").components

    temperature = run([75, 25])
    high_power = run([75, 75])
    low_power = run([25, 25])

    assert np.any(high_power[:, 1] != low_power[:, 1])
    assert_array_equal(temperature[:, 0], high_power[:, 0])
    assert_array_equal(temperature[:, 1], low_power[:, 1])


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


@njit
def seed_numba(seed):
    np.random.seed(seed)


@pytest.mark.parametrize("initial_temperature", [300.0, 1300.0, 1700.0])
@pytest.mark.parametrize("velocity, power", [(0.05, 10.0), (0.96, 40.0), (5.0, 100.0)])
@pytest.mark.parametrize("height_change", [0, 10.0])
def test_calculating_only_the_track_changes_nothing(
    initial_temperature, velocity, power, height_change, mocker
):
    material = Material(
        dimensions=[20, 20, 12], spacing=[5.0e-6] * 3
    ).create_random_integer_field("grain", 1, 10000)
    # The second scan starts while the first track is still liquid, and leaves the block
    points = [
        [[-50, 20, 40], [150, 80, 40 + height_change], power],
        [[120, 50, 55], [-500, 20, 55], 2 * power],
    ]
    path = LaserPath.from_segments(
        [
            {
                "start": np.array(start) * 1.0e-6,
                "end": np.array(end) * 1.0e-6,
                "velocity": velocity,
                "power": scan_power,
            }
            for start, end, scan_power in points
        ]
    )
    model = RosenthalSolidificationModel(
        path,
        initial_temperature=initial_temperature,
        thermophysical_properties={
            "conductivity": 29.6,
            "diffusivity": 4.79e-6,
            "absorptivity": 0.46,
            "melt_temperature": 1609.0,
        },
        solidification_properties={"prefactor": 1.2e-5, "exponent": 2.6},
        time_step_duration=5.0e-6 / velocity,
    )

    def run():
        np.random.seed(0)
        seed_numba(0)
        new_material = model.run(material)
        return [new_material.extract("grain"), new_material.extract("temperature")]

    grains, temperature = run()
    mocker.patch.object(model, "_find_track", lambda x, *_: np.ones(len(x), bool))
    expected_grains, expected_temperature = run()

    if initial_temperature < 1609.0:  # The hottest block stays liquid
        assert np.any(grains != material.extract("grain"))
    assert_array_equal(grains, expected_grains)
    assert_array_equal(temperature.components, expected_temperature.components)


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


def count_coarsening_attempts(model, mocker, num_solid, num_steps, spacing=5.0e-6):
    import materialite.models.rosenthal_solidification_model as module

    counts = []

    def counting_flips(grain_ids, voxel_status, neighbors, mobility, selected):
        counts.append(len(selected))
        return grain_ids

    mocker.patch.object(module, "_potts_monte_carlo_flips", counting_flips)
    num_points = 2 * num_solid
    solid = np.arange(num_points) < num_solid
    model._flip_attempts_carried = 0.0
    model._spacing = spacing  # that of the Material, which run sets
    for _ in range(num_steps):
        model._coarsen_microstructure(
            np.where(solid, 3, 1),
            np.arange(num_points),
            Scalar(np.full(num_points, 1000.0), dims="p"),
            np.full((num_points, 1), -1),
            solid,
        )
    return counts


def test_coarsening_attempts_follow_the_time_step_and_the_solid_voxels(model, mocker):
    # One sweep, an attempt for every solid voxel, takes
    # dx^2 * K_MC / K_0 * exp(Q / (R * T_melt)) of real time, with dx = 5 um
    sweeps_per_second = (
        0.2994 / (5.0e-6**2 * 0.27695) * np.exp(-285000 / 8.314 / 1500.0)
    )
    for time_step_duration in [0.001, 0.004]:
        model.time_step_duration = time_step_duration
        counts = count_coarsening_attempts(model, mocker, num_solid=500, num_steps=40)
        expected = 500 * 40 * time_step_duration * sweeps_per_second
        assert expected > 40  # enough for the count to mean something
        assert sum(counts) == pytest.approx(expected, abs=1.0)
        # No step is more than one attempt away from its share
        assert max(counts) - min(counts) <= 1

    # Twice the solid voxels get twice the attempts
    counts = count_coarsening_attempts(model, mocker, num_solid=1000, num_steps=40)
    assert sum(counts) == pytest.approx(2 * expected, abs=1.0)


def test_coarsening_is_off_when_K_0_is_zero(model, mocker):
    model.potts_properties = {"Q": 285000, "K_0": 0.0, "K_MC": 0.27695}
    counts = count_coarsening_attempts(model, mocker, num_solid=500, num_steps=5)
    assert counts == [0] * 5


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


def flip_first_voxel(grain_ids, voxel_status):
    """Make many flip attempts on voxel 0, whose neighbors are all the other voxels."""
    num_points = len(grain_ids)
    neighbors = np.tile(np.arange(1, num_points), (num_points, 1))
    return _potts_monte_carlo_flips(
        np.array(grain_ids),
        np.array(voxel_status, dtype=np.int8),
        neighbors,
        np.ones(num_points),
        np.zeros(100, dtype=np.int64),
    )[0]


@pytest.mark.parametrize("mushy_or_liquid", [1, 2])
def test_grain_is_not_copied_from_unsolidified_neighbor(mushy_or_liquid):
    voxel_status = [3, 3] + [mushy_or_liquid] * 3

    assert flip_first_voxel([1, 1, 2, 2, 2], voxel_status) == 1


@pytest.mark.parametrize("mushy_or_liquid", [1, 2])
def test_unsolidified_neighbor_is_not_counted(mushy_or_liquid):
    # Among solid neighbors grain 2 is in the majority. Counting the others would keep
    # grain 1.
    voxel_status = [3, 3, 3, 3] + [mushy_or_liquid] * 5

    assert flip_first_voxel([1, 1, 2, 2, 1, 1, 1, 1, 1], voxel_status) == 2


def test_layers_not_yet_deposited_pass_on_no_grains():
    # The laser is at the height of the 7th plane, so the planes above don't exist yet
    material = Material(dimensions=[20, 20, 12], spacing=[5.0e-6] * 3)
    z_id = material.extract("z_id")
    material = material.create_fields({"grain": np.where(z_id > 6, 2, 1)})
    path = LaserPath.single_line_scan(
        start=[0, 50.0e-6, 30.0e-6],
        end=[95.0e-6, 50.0e-6, 30.0e-6],
        velocity=0.96,
        power=285.0,
    )
    model = RosenthalSolidificationModel(
        path,
        thermophysical_properties={
            "conductivity": 29.6,
            "diffusivity": 4.79e-6,
            "absorptivity": 0.46,
            "melt_temperature": 1609.0,
        },
        solidification_properties={"prefactor": 1.2e-5, "exponent": 2.6},
        time_step_duration=5.2e-6,
    )

    result = model.run(material)

    assert_array_equal(result.extract("grain")[z_id <= 6], 1)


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

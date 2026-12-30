import importlib.util
import warnings

import numpy as np
import pandas as pd
import pytest  # Includes: tmp_path, mocker
from materialite.tensor import Orientation

from materialite import Material

cupy_installed = importlib.util.find_spec("cupy") is not None

# Modules that have cupy imports
try:
    import cupy
    from materialite.models.convolution_microstructure_model import (
        ConvolutionMicrostructureGPUModel,
        LaserBeam,
    )

    # should return False but actually raises an error if there is no device available
    cupy_available = cupy.is_available()

except Exception:
    cupy_available = False

# Most runs here stop mid-scan, so the warning about unsolidified points is expected
pytestmark = pytest.mark.filterwarnings("ignore:.*had not solidified")


@pytest.fixture
def model():
    thermophysical_props = {
        "thermal_diffusivity": 12e-6,
        "volumetric_specific_heat": 678.6 * 4252,
        "power_absorptivity": 0.5,
        "melt_temperature": 1923.0,
    }

    enth_adjustment = 1.0
    rho = 4000.0
    enthalpy_props = {
        "vapor_temperature": 3000.0,
        "heat_of_fusion": 370000.0 * rho * enth_adjustment,
        "heat_of_vapor": 10000000 * rho * enth_adjustment,
        "melt_range": 25.0,
        "vapor_range": 10.0,
    }

    num_spins = 10000
    orientations = Orientation.random(num_spins, rng=np.random.default_rng(123))
    orientations[0] = Orientation.identity()

    return ConvolutionMicrostructureGPUModel(
        save_frequency=50,
        time_steps=50,
        thermophysical_props=thermophysical_props,
        enthalpy_props=enthalpy_props,
        adjust_xy_radii_multiple=3,
        adjust_xy_extra_voxels=0,
        z_range=int(35),
        orientations=orientations,
    )


@pytest.fixture
def material():
    material = Material(dimensions=[50, 50, 30], spacing=[5e-6, 5e-6, 5e-6])

    material = material.create_uniform_field("temperature", 300.0)

    num_spins = 10000
    orientations = Orientation.random(num_spins, rng=np.random.default_rng(123))
    orientations[0] = Orientation.identity()
    unique_spins = np.arange(num_spins)
    feature_field = pd.DataFrame({"spin": unique_spins, "orientation": orientations})
    material = material.create_random_integer_field(
        "spin", low=1, high=num_spins
    ).create_regional_fields(region_label="spin", regional_fields=feature_field)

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


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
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


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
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


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_run_model(model, material, laser):
    num_spins = 10000
    orientations = Orientation.random(num_spins)
    orientations[0] = Orientation.identity()
    unique_spins = np.arange(num_spins)
    feature_field = pd.DataFrame({"spin": unique_spins, "orientation": orientations})
    material = material.create_random_integer_field(
        "spin", low=1, high=num_spins
    ).create_regional_fields(region_label="spin", regional_fields=feature_field)

    new_material = model(
        material, laser=laser, temperature_label="temperature", spin_label="spin"
    )

    start_minimum_temperature = np.min(new_material.state["temperature_history"][0])
    expected_start_minimum_temperature = 300.0
    assert start_minimum_temperature == expected_start_minimum_temperature

    end_max_temperature = np.max(new_material.state["temperature_history"][50])
    assert end_max_temperature > start_minimum_temperature

    assert np.isnan(new_material.state["temperature_history"][0]).any() == np.False_
    assert np.isnan(new_material.state["temperature_history"][50]).any() == np.False_


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_run_model_without_history(model, material, laser):
    num_spins = 10000
    orientations = Orientation.random(num_spins)
    orientations[0] = Orientation.identity()
    unique_spins = np.arange(num_spins)
    feature_field = pd.DataFrame({"spin": unique_spins, "orientation": orientations})
    material = material.create_random_integer_field(
        "spin", low=1, high=num_spins
    ).create_regional_fields(region_label="spin", regional_fields=feature_field)

    model.save_history = False
    new_material = model(
        material, laser=laser, temperature_label="temperature", spin_label="spin"
    )

    assert new_material.state["temperature_history"] == {}
    assert new_material.state["spin_history"] == {}
    assert not np.isnan(new_material.extract("temperature")).any()


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_shallow_z_range_warns(model, material, laser):
    model.z_range = 5
    with pytest.warns(UserWarning, match="z_range"):
        model._initiate_temperature_simulation(material, laser, "temperature")


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
@pytest.mark.parametrize("z_range", [28, 35])
def test_adequate_z_range_does_not_warn(model, material, laser, z_range):
    model.z_range = z_range
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*z_range.*")
        model._initiate_temperature_simulation(material, laser, "temperature")


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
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


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_run_model_with_unadjusted_path(model, material):
    laser = LaserBeam(
        material,
        beam_x_radius=50.0e-6,
        beam_y_radius=50.0e-6,
        beam_z_radius=30.0e-6,
        z_start=30,
    )
    laser.create_build_path(material)  # default: not adjusted to the domain
    new_material = model(
        material, laser=laser, temperature_label="temperature", spin_label="spin"
    )

    assert not np.isnan(new_material.extract("temperature")).any()


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_run_model_with_imported_path(model, material, laser):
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
        laser.time,
        laser.beam_power,
        laser.scan_number,
        laser.layer_number,
    )
    new_material = model(
        material, laser=imported, temperature_label="temperature", spin_label="spin"
    )

    assert np.allclose(imported.dt_step[1:], np.diff(laser.time))
    assert not np.isnan(new_material.extract("temperature")).any()


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_spin_zero_raises(model, material, laser):
    material = material.create_uniform_field("grain", 0)
    with pytest.raises(ValueError, match="spin 0"):
        model(
            material, laser=laser, temperature_label="temperature", spin_label="grain"
        )


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_smoothing_flip_skips_site_without_solid_neighbor():
    # Three sites that are all neighbors of each other; sites 1 and 2 are liquid
    spin_field = np.array([5, 0, 0])
    neighbors = np.array([[1, 2], [0, 2], [0, 1]])
    num_neighbors = np.array([2, 2, 2])
    site_ids = np.array([0])

    new_spin_field, successful_flips = (
        ConvolutionMicrostructureGPUModel._do_specified_site_flips(
            spin_field,
            neighbors,
            num_neighbors,
            3,  # num_points
            0,  # record_frequency
            1e-8,  # kbTs
            site_ids,
            2,  # num_attempts
        )
    )

    assert successful_flips == 0
    assert np.array_equal(new_spin_field, [5, 0, 0])


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_non_cubic_voxels_raise(model, laser):
    material = Material(dimensions=[50, 50, 30], spacing=[5e-6, 5e-6, 2.5e-6])
    material = material.create_uniform_field("temperature", 300.0)
    with pytest.raises(ValueError, match="cubic"):
        model._initiate_temperature_simulation(material, laser, "temperature")


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_capture_distance_grows_by_speed_times_dt():
    # Site 0 is solid (spin 5); site 1 is mushy, 60 K below the melt temperature
    a_dendrite, b_dendrite, dx = 1.09e-10, 5.23, 5e-6
    speed = a_dendrite * 60.0**b_dendrite  # about 0.2 m/s

    def capture(dt):
        return ConvolutionMicrostructureGPUModel._determine_solidifying_sites(
            np.array([1]),  # current_mushy_1D_sites
            np.array([1, 1]),  # sub_num_neighbors
            np.array([[1], [0]]),  # sub_neighbors
            np.array([5, 0]),  # spin_vector
            np.array([[1.0], [1.0]]),  # sub_neighbor_distances [voxels]
            np.zeros(2),  # grab_vector
            np.array([60.0]),  # undercooling
            np.zeros((6, 3)),  # all_euler_angles
            np.array([0.0]),  # dTdx
            np.array([0.0]),  # dTdy
            np.array([1.0]),  # dTdz
            np.zeros((3, 3)),  # Axr
            np.identity(3),  # Ax
            np.zeros((3, 3)),  # rotation_matrix
            a_dendrite,
            b_dendrite,
            dt,
            dx,  # grab_distance
        )

    # A short step moves the front a fraction of a voxel: the site stays mushy
    new_spins, new_grab_distances, new_status, solidified = capture(1e-6)
    assert new_grab_distances[0] == pytest.approx(speed * 1e-6)
    assert new_spins[0] == 0 and new_status[0] == 1 and not solidified[0]

    # A step long enough to cross the voxel captures the site
    new_spins, new_grab_distances, new_status, solidified = capture(1e-4)
    assert new_spins[0] == 5 and new_status[0] == 0 and solidified[0]


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_capture_with_no_temperature_gradient():
    # Site 0 is solid (spin 5); site 1 is mushy and its temperature gradient is
    # exactly zero, which used to divide by zero in the alignment factor
    new_spins, _, new_status, solidified = (
        ConvolutionMicrostructureGPUModel._determine_solidifying_sites(
            np.array([1]),  # current_mushy_1D_sites
            np.array([1, 1]),  # sub_num_neighbors
            np.array([[1], [0]]),  # sub_neighbors
            np.array([5, 0]),  # spin_vector
            np.array([[1.0], [1.0]]),  # sub_neighbor_distances [voxels]
            np.zeros(2),  # grab_vector
            np.array([60.0]),  # undercooling
            np.full((6, 3), 0.3),  # all_euler_angles: not aligned with any axis
            np.array([0.0]),  # dTdx
            np.array([0.0]),  # dTdy
            np.array([0.0]),  # dTdz
            np.zeros((3, 3)),  # Axr
            np.identity(3),  # Ax
            np.zeros((3, 3)),  # rotation_matrix
            1.09e-10,  # a_dendrite
            5.23,  # b_dendrite
            1e-4,  # dt: speed times dt is more than four voxels
            5e-6,  # grab_distance
        )
    )

    # No direction is preferred, so the grain counts as fully aligned and captures
    assert new_spins[0] == 5 and new_status[0] == 0 and solidified[0]


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_capture_kernel_changes_only_the_mushy_distances():
    # The model passes its own spin and distance arrays to the kernel, without a copy.
    # Site 0 is solid (spin 5), site 1 is mushy, site 2 is liquid and not in the list
    spin_vector = np.array([5, 0, 0])
    grab_vector = np.array([1e-6, 2e-6, 3e-6])
    new_spins, _, _, _ = ConvolutionMicrostructureGPUModel._determine_solidifying_sites(
        np.array([1]),  # current_mushy_1D_sites
        np.array([2, 2, 2]),  # sub_num_neighbors
        np.array([[1, 2], [0, 2], [0, 1]]),  # sub_neighbors
        spin_vector,
        np.ones((3, 2)),  # sub_neighbor_distances [voxels]
        grab_vector,
        np.array([60.0]),  # undercooling
        np.zeros((6, 3)),  # all_euler_angles
        np.array([0.0]),  # dTdx
        np.array([0.0]),  # dTdy
        np.array([1.0]),  # dTdz
        np.zeros((3, 3)),  # Axr
        np.identity(3),  # Ax
        np.zeros((3, 3)),  # rotation_matrix
        1.09e-10,  # a_dendrite
        5.23,  # b_dendrite
        1e-4,  # dt: long enough for site 1 to be captured
        5e-6,  # grab_distance
    )

    assert new_spins[0] == 5  # site 1 was captured by site 0
    assert np.array_equal(spin_vector, [5, 0, 0])
    assert grab_vector[0] == 1e-6 and grab_vector[2] == 3e-6


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_capture_distance_resets_when_site_melts(model, material, laser):
    model._initiate_temperature_simulation(material, laser, "temperature")
    model._initiate_microstructure_simulation(material, "spin")
    model._update_z_domain(laser)

    # Give every site a capture distance, then melt the top five planes
    model._grab_distance.sub_vector[:] = 1e-6
    model._temperature.sub_set[:, :, -5:] = model.melt_temperature + 100.0
    model._update_liquid_and_mushy_sites()

    melted = cupy.asnumpy(model._temperature.sub_set >= model.melt_temperature)
    grab_distance = np.copy(model._grab_distance.sub_vector).reshape(melted.shape)
    model._clear_gpu_fields()

    assert np.all(grab_distance[melted] == 0.0)
    assert np.all(grab_distance[~melted] == 1e-6)


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_seeded_flips_differ_from_call_to_call():
    from materialite.models.convolution_microstructure_model import _seed_numba_rngs

    # A ring of 200 sites, each a different grain; every site gets one flip attempt
    num_points = 200
    sites = np.arange(num_points)
    neighbors = np.stack([np.roll(sites, 1), np.roll(sites, -1)], axis=1)
    num_neighbors = np.full(num_points, 2)
    spin_field = np.arange(1, num_points + 1)

    def flip():
        new_spin_field, _ = ConvolutionMicrostructureGPUModel._do_specified_site_flips(
            np.copy(spin_field),
            neighbors,
            num_neighbors,
            num_points,
            0,  # record_frequency
            1e-8,  # kbTs
            sites,  # site_ids
            1,  # num_attempts
        )
        return new_spin_field

    # Seeded once, as run() does: two calls must not use the same random numbers
    _seed_numba_rngs(123)
    first, second = flip(), flip()
    assert not np.array_equal(first, second)

    # The same seed still gives the same sequence
    _seed_numba_rngs(123)
    assert np.array_equal(flip(), first)
    assert np.array_equal(flip(), second)


def _record_coarsening_calls(model):
    # Replace the coarsening flip function with one that only notes what it was asked for
    calls = []

    def record_only(
        spin_field, mobility, neighbors, num_neighbors, num_flips, num_points, *_
    ):
        calls.append((num_flips, num_points, float(model.dt)))
        return spin_field, 0, None

    model._do_neighbor_flips = record_only
    return calls


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_coarsening_attempts_follow_the_time_step(model, material, laser):
    # Settings for which one time step is worth less than one flip attempt
    model.Q, model.K_0 = 285000.0, 1.0e-4
    calls = _record_coarsening_calls(model)
    model.run(material, laser, "temperature", "spin")
    num_flips, num_points, dt = np.array(calls).T

    # Attempts = sites * time step / time of one Monte Carlo sweep at the melt temperature
    sweeps_per_second = (
        model.K_0
        / (model.dx**2 * model.K_MC)
        * np.exp(-model.Q / 8.314 / model.melt_temperature)
    )
    expected = np.sum(num_points * dt * sweeps_per_second)

    # The total is only right if the fractions are carried from step to step
    assert np.max(num_points * dt * sweeps_per_second) < 1
    assert expected > 5
    assert abs(num_flips.sum() - expected) < 1


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_coarsening_is_off_when_K_0_is_zero(model, material, laser):
    model.K_0 = 0.0
    calls = _record_coarsening_calls(model)
    model.run(material, laser, "temperature", "spin")
    assert len(calls) > 0
    assert all(num_flips == 0 for num_flips, _, _ in calls)


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_unsolidified_points_at_the_end_warn(model, material, laser):
    # The run stops after 50 steps, with the melt pool still liquid
    with pytest.warns(UserWarning, match="had not solidified"):
        new_material = model.run(material, laser, "temperature", "spin")
    assert np.count_nonzero(new_material.extract("spin") == 0) > 0


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_fully_solidified_run_does_not_warn(model, material, laser):
    # One scan, then 0.6 ms with the laser off so the melt pool solidifies before the end
    laser.hatch_spacing = 100  # voxels: wider than the block, so only one scan fits
    laser.time_between_scans = 0.0006
    laser.create_build_path(material, adjust_domain=True, domain_epsilon=5e-6)
    model.time_steps = 10**6  # run to the end of the path
    with warnings.catch_warnings():
        warnings.filterwarnings("error", message=".*had not solidified.*")
        new_material = model.run(material, laser, "temperature", "spin")
    spins = new_material.extract("spin")
    assert np.any(spins != material.extract("spin"))  # the scan melted some grains
    assert np.count_nonzero(spins == 0) == 0


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_nucleation_marks_its_grains(model, material, laser):
    # Many sites that nucleate at a small undercooling, on one scan that solidifies fully
    model.nucleation_density = 4.0e14  # 5% of the voxels
    model.nucleation_undercooling = 5.0
    model.nucleation_undercooling_std = 2.0
    laser.hatch_spacing = 100  # voxels: wider than the block, so only one scan fits
    laser.time_between_scans = 0.0006
    laser.create_build_path(material, adjust_domain=True, domain_epsilon=5e-6)
    model.time_steps = 10**6  # run to the end of the path
    new_material = model.run(material, laser, "temperature", "spin")

    spins = new_material.extract("spin")
    origin = new_material.extract("grain_origin")
    is_nucleated = origin > 0
    num_supplied = model.orientations.rotation_matrix.shape[0]

    # Some voxels belong to nucleated grains, and some of those grains have grown
    num_grains = np.unique(origin[is_nucleated]).size
    assert num_grains > 0
    assert np.count_nonzero(is_nucleated) > num_grains
    assert origin.min() == 0
    assert origin.max() <= model._num_nucleation_sites

    # Every returned spin is a supplied one: that of the site for a nucleated grain
    assert spins.max() < num_supplied
    assert np.count_nonzero(spins == 0) == 0
    assert np.array_equal(
        spins[is_nucleated], model._nucleus_supplied_spin[origin[is_nucleated] - 1]
    )
    for frame in new_material.state["spin_history"].values():
        assert frame.max() < num_supplied

    # Each site drew its own nucleation undercooling
    assert abs(np.mean(model._nucleation_undercoolings) - 5.0) < 0.2
    assert abs(np.std(model._nucleation_undercoolings) - 2.0) < 0.2


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_nucleated_spins_are_split():
    # Three sites, numbered 10 to 12 during a run, with the orientations of spins 4, 7, 4
    model = ConvolutionMicrostructureGPUModel()
    model._num_nucleation_sites = 3
    model._first_nucleus_spin = 10
    model._nucleus_supplied_spin = np.array([4, 7, 4])
    run_spins = np.array([1, 10, 12, 9, 11, 0, 12])
    spins, origin = model._split_nucleated_spins(run_spins)
    assert np.array_equal(spins, [1, 4, 4, 9, 7, 0, 4])
    assert np.array_equal(origin, [0, 1, 3, 0, 2, 0, 3])
    assert run_spins[1] == 10  # the spins of the run are left as they were


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_nucleation_rule():
    from types import SimpleNamespace

    # 3000 mushy voxels fill a 10 x 10 x 30 window that starts at z = 5 of the domain.
    # Voxel k would start grain 100 + k at 20 K of undercooling; 500 are not sites
    shape, z_lower, num = (10, 10, 30), 5, 3000
    site_spin = 100 + np.arange(num)
    site_spin[1500:2000] = 0
    model = ConvolutionMicrostructureGPUModel()
    model._first_nucleus_spin = 100
    model._nucleus_spin = np.zeros((10, 10, 40), dtype=int)
    model._nucleus_spin[:, :, z_lower : z_lower + 30] = site_spin.reshape(shape)
    model._nucleation_undercoolings = np.full(num, 20.0)
    model._nucleation_rng = np.random.default_rng(0)
    model.domain = SimpleNamespace(z_sub_adjustment=[z_lower, z_lower + 30])

    # The first 1000 are not undercooled enough; the last 1000 were also captured, by grain 7
    mushy_sites = np.arange(num)
    undercooling = np.where(mushy_sites < 1000, 10.0, 30.0)
    captured = mushy_sites >= 2000
    new_spins = np.where(captured, 7, 0)
    new_grab_distances = np.ones(num)
    new_solid_status = np.where(captured, 0, 1)
    successfully_solidified = captured.copy()
    model._nucleate_sites(
        mushy_sites,
        shape,
        undercooling,
        new_spins,
        new_grab_distances,
        new_solid_status,
        successfully_solidified,
    )

    # Too warm, or not a site: left mushy
    for untouched in (slice(0, 1000), slice(1500, 2000)):
        assert np.all(new_spins[untouched] == 0)
        assert np.all(new_solid_status[untouched] == 1)
        assert np.all(new_grab_distances[untouched] == 1.0)

    # Undercooled enough: its own grain, solid, and no smoothing flip
    nucleated = slice(1000, 1500)
    assert np.array_equal(new_spins[nucleated], site_spin[nucleated])
    assert np.all(new_solid_status[nucleated] == 0)
    assert np.all(new_grab_distances[nucleated] == 0.0)
    assert not np.any(successfully_solidified[nucleated])

    # Captured in the same step: a coin flip between the capturing grain and its own
    kept_capture = new_spins[2000:] == 7
    assert 400 < np.count_nonzero(kept_capture) < 600
    assert np.array_equal(
        new_spins[2000:][~kept_capture], site_spin[2000:][~kept_capture]
    )
    assert np.array_equal(successfully_solidified[2000:], kept_capture)


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_neighbor_table_is_rebuilt_only_when_the_window_changes_shape(
    model, material, laser
):
    model._initiate_temperature_simulation(material, laser, "temperature")
    model._initiate_microstructure_simulation(material, "spin")
    model._update_z_domain(laser)
    table = model.sub_neighbors

    # A window of the same shape, as at a new layer: the table is kept
    model._update_z_domain(laser)
    assert model.sub_neighbors is table

    # A shallower window: a new table, with one row per site of the window
    model.z_range = 20
    model._update_z_domain(laser)
    num_sites = model._spin.sub_set.size
    model._clear_gpu_fields()

    assert model.sub_neighbors is not table
    assert model.sub_neighbors.shape[0] == num_sites
    assert num_sites < table.shape[0]

    # The tables for the whole block, which nothing read, are no longer built
    assert not hasattr(model, "neighbors")
    assert not hasattr(model, "super_neighbors")


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_mobility_reaches_the_flip_kernel_in_one_reused_array(model, material, laser):
    model._initiate_temperature_simulation(material, laser, "temperature")
    model._initiate_microstructure_simulation(material, "spin")
    model._update_z_domain(laser)

    model._take_microstructure_time_step()
    first_array = model._mobility_on_cpu
    assert np.array_equal(first_array, cupy.asnumpy(model._mobility.sub_set))

    # Heat the top planes: the same array is filled again with the new mobility
    model._temperature.sub_set[:, :, -5:] = model.melt_temperature - 50.0
    model._take_microstructure_time_step()
    mobility = cupy.asnumpy(model._mobility.sub_set)
    reused = model._mobility_on_cpu is first_array
    sent = np.copy(model._mobility_on_cpu)
    model._clear_gpu_fields()

    assert reused
    assert np.array_equal(sent, mobility)
    assert sent[:, :, -5:].min() > sent[:, :, :-5].max()
    # The array is in page-locked memory, which makes the transfer faster
    assert isinstance(first_array.base, cupy.cuda.PinnedMemoryPointer)


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_solidification_update_stops_early_when_no_site_is_mushy(
    model, material, laser
):
    model._initiate_temperature_simulation(material, laser, "temperature")
    model._initiate_microstructure_simulation(material, "spin")
    model._update_z_domain(laser)
    capture_kernel = model._determine_solidifying_sites
    calls = []

    def counted_kernel(mushy_sites, *args):
        calls.append(mushy_sites.size)
        return capture_kernel(mushy_sites, *args)

    model._determine_solidifying_sites = counted_kernel
    spin_before = np.copy(model._spin.sub_vector)

    # Melt the top five planes: liquid sites, but no mushy site
    model._temperature.sub_set[:, :, -5:] = model.melt_temperature + 100.0
    model._update_liquid_and_mushy_sites()
    melted = cupy.asnumpy(model._temperature.sub_set >= model.melt_temperature)
    melted = melted.ravel()
    spin_melted = np.copy(model._spin.sub_vector)
    calls_when_melted = len(calls)

    # Cool them to just below the melt temperature: now they are mushy
    model._temperature.sub_set[:, :, -5:] = model.melt_temperature - 10.0
    model._update_liquid_and_mushy_sites()
    model._clear_gpu_fields()

    # The liquid sites still got spin 0, and the capture kernel was not called
    assert np.all(spin_melted[melted] == 0)
    assert np.array_equal(spin_melted[~melted], spin_before[~melted])
    assert calls_when_melted == 0
    # With mushy sites it is called once, with all of them
    assert calls == [int(melted.sum())]


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_heat_input_follows_the_beam_formula(model, material, laser):
    model._initiate_temperature_simulation(material, laser, "temperature")
    # Different radii in x, y and z, so that mixing up the axes would show
    laser.beam_x_radius, laser.beam_y_radius, laser.beam_z_radius = 60e-6, 40e-6, 30e-6
    laser.time_step = step = 20

    heat_input = cupy.asnumpy(
        laser.heat_input(model._x.sub_set, model._y.sub_set, model._z.sub_set)
    )
    x = cupy.asnumpy(model._x.sub_set)
    y = cupy.asnumpy(model._y.sub_set)
    z = cupy.asnumpy(model._z.sub_set)
    model._clear_gpu_fields()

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


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_zero_kbTs_accepts_no_flip_that_raises_the_energy():
    # 1000 sites, each with six neighbors, and a random grain on each
    num_points = 1000
    sites = np.arange(num_points)
    neighbors = (sites[:, None] + np.array([1, -1, 10, -10, 100, -100])) % num_points
    num_neighbors = np.full(num_points, 6)
    spin_field = np.random.default_rng(0).integers(1, 20, num_points)
    mobility_field = np.ones(num_points)

    def energy():
        return np.count_nonzero(spin_field[neighbors] != spin_field[:, None])

    # One flip attempt at a time: the energy must never go up
    first_energy = last_energy = energy()
    for _ in range(3000):
        ConvolutionMicrostructureGPUModel._do_neighbor_flips(
            spin_field,
            mobility_field,
            neighbors,
            num_neighbors,
            1,  # num_monte_carlo_attempts
            num_points,
            0,  # record_frequency
            0.0,  # kbTs
        )
        new_energy = energy()
        assert new_energy <= last_energy
        last_energy = new_energy

    assert last_energy < first_energy


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_texture_selection_exponent_weights_the_capturing_grain():
    # Sites 0 and 1 are solid and every other site is mushy, with those two as its
    # neighbors. The gradient is along z: grain 1 has a <100> axis along it
    # (alignment 1) and the nearest axis of grain 2 is 45 degrees away (0.707)
    num_sites = 20000
    num_points = num_sites + 2
    neighbors = np.zeros((num_points, 2), dtype=int)
    neighbors[:, 1] = 1
    spin_vector = np.zeros(num_points, dtype=int)
    spin_vector[:2] = [1, 2]
    euler_angles = np.zeros((3, 3))
    euler_angles[2] = [0.0, np.pi / 4, 0.0]
    capture = ConvolutionMicrostructureGPUModel._determine_solidifying_sites

    def share_of_grain_1(texture_selection_exponent):
        new_spins, _, _, _ = capture(
            np.arange(2, num_points),  # current_mushy_1D_sites
            np.full(num_points, 2),  # sub_num_neighbors
            neighbors,
            spin_vector,
            np.ones((num_points, 2)),  # sub_neighbor_distances [voxels]
            np.zeros(num_points),  # grab_vector
            np.full(num_sites, 60.0),  # undercooling
            euler_angles,
            np.zeros(num_sites),  # dTdx
            np.zeros(num_sites),  # dTdy
            np.ones(num_sites),  # dTdz
            np.zeros((3, 3)),  # Axr
            np.identity(3),  # Ax
            np.zeros((3, 3)),  # rotation_matrix
            1.09e-10,  # a_dendrite
            5.23,  # b_dendrite
            1e-4,  # dt: long enough for every site to be captured
            5e-6,  # grab_distance
            texture_selection_exponent,
        )
        assert np.all((new_spins == 1) | (new_spins == 2))
        return np.mean(new_spins == 1)

    # With exponent 0 the two grains capture equally often
    assert share_of_grain_1(0.0) == pytest.approx(0.5, abs=0.02)
    # With exponent 4 the weights are 1 and 0.707**4 = 0.25
    assert share_of_grain_1(4.0) == pytest.approx(0.8, abs=0.02)


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_texture_selection_exponent_reaches_the_capture_kernel(model, material, laser):
    model.texture_selection_exponent = 3.0
    capture_kernel = model._determine_solidifying_sites
    exponents = []

    def recording_kernel(*args):
        exponents.append(args[-1])
        return capture_kernel(*args)

    model._determine_solidifying_sites = recording_kernel
    model.run(material, laser, "temperature", "spin")

    assert len(exponents) > 0
    assert all(exponent == 3.0 for exponent in exponents)


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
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


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_z_range_one_voxel_short_of_the_needed_depth_warns(model, material, laser):
    # Heat penetrates 2 * sqrt(4 * 12e-6 m2/s * 100 um / 1 m/s) = 139 um while the
    # beam passes, which is 27.7 voxels: 28 are enough (tested above), 27 are not
    model.z_range = 27
    with pytest.warns(UserWarning, match="135 um deep.*about 139 um.*z_range >= 28"):
        model._initiate_temperature_simulation(material, laser, "temperature")


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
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


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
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


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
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


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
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


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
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


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_the_capture_kernel_gets_the_time_step_of_the_model(model, material, laser):
    capture_kernel = model._determine_solidifying_sites
    passed = []

    def recording_kernel(*args):
        # dt comes after a_dendrite and b_dendrite, before the capture distance
        passed.append((args[14], args[15], args[16], args[17], float(model.dt)))
        return capture_kernel(*args)

    model._determine_solidifying_sites = recording_kernel
    model.run(material, laser, "temperature", "spin")

    assert len(passed) > 0
    for a_dendrite, b_dendrite, dt, grab_distance, model_dt in passed:
        assert (a_dendrite, b_dendrite) == (model.a_dendrite, model.b_dendrite)
        assert dt == model_dt and dt > 0
        assert grab_distance == model.dx


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_a_run_seeds_the_random_numbers_once(model, material, laser, mocker):
    import materialite.models.convolution_microstructure_model as module

    seeding = mocker.spy(module, "_seed_numba_rngs")
    model.seed = 12345
    model.run(material, laser, "temperature", "spin")

    # Seeding again at a later step would replay the same random numbers there
    seeding.assert_called_once_with(12345)


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_two_runs_with_one_seed_give_the_same_grains(model, material):
    def run(seed):
        laser = LaserBeam(
            material,
            laser_power=100,
            hatch_spacing=20,
            beam_x_radius=50.0e-6,
            beam_y_radius=50.0e-6,
            beam_z_radius=30.0e-6,
            z_start=30,
            time_between_scans=0.0,
        )
        laser.create_build_path(material, adjust_domain=True, domain_epsilon=5e-6)
        model.seed = seed
        return model.run(material, laser, "temperature", "spin").extract("spin")

    first = run(12345)
    assert np.count_nonzero(first != material.extract("spin")) > 0
    np.testing.assert_array_equal(run(12345), first)
    assert np.count_nonzero(run(54321) != first) > 0


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_the_front_crosses_a_voxel_in_a_whole_number_of_steps():
    # A row of mushy sites behind one solid site, all at the same undercooling
    a_dendrite, b_dendrite, dx, dt = 1.09e-10, 5.23, 5e-6, 4.5e-6
    num_sites, num_steps = 200, 40

    def front_speed(undercooling):
        spins = np.zeros(num_sites, dtype=np.int64)
        spins[0] = 5
        distances = np.zeros(num_sites)
        neighbors = np.array(
            [[max(i - 1, 0), min(i + 1, num_sites - 1)] for i in range(num_sites)]
        )
        for _ in range(num_steps):
            mushy = np.flatnonzero(spins == 0)
            new_spins, new_distances, _, solidified = (
                ConvolutionMicrostructureGPUModel._determine_solidifying_sites(
                    mushy,
                    np.full(num_sites, 2),  # sub_num_neighbors
                    neighbors,
                    spins,
                    np.ones((num_sites, 2)),  # sub_neighbor_distances [voxels]
                    distances,
                    np.full(mushy.size, undercooling),
                    np.zeros((6, 3)),  # all_euler_angles
                    np.zeros(mushy.size),  # dTdx
                    np.zeros(mushy.size),  # dTdy
                    np.ones(mushy.size),  # dTdz
                    np.zeros((3, 3)),  # Axr
                    np.identity(3),  # Ax
                    np.zeros((3, 3)),  # rotation_matrix
                    a_dendrite,
                    b_dendrite,
                    dt,
                    dx,  # grab_distance
                )
            )
            distances[mushy] = new_distances
            spins[mushy[solidified]] = new_spins[solidified]
        return (np.count_nonzero(spins) - 1) * dx / (num_steps * dt)

    # At 80 K the law gives 0.98 m/s, 0.88 voxel a step: two steps for each voxel
    assert a_dendrite * 80.0**b_dendrite == pytest.approx(0.979, abs=0.001)
    assert front_speed(80.0) == pytest.approx(dx / (2 * dt))
    # However fast the law, the front moves one voxel a step at most
    assert front_speed(400.0) == pytest.approx(dx / dt)


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
@pytest.mark.parametrize(
    "setting, value",
    [
        ("nucleation_density", -1.0),
        ("nucleation_density", np.nan),
        ("nucleation_density", 1.0e16),  # 1.25 sites per 5 um voxel
        ("nucleation_undercooling", np.inf),
        ("nucleation_undercooling_std", -1.0),
        ("nucleation_undercooling_std", np.nan),
    ],
)
def test_nucleation_settings_that_make_no_sense_raise(
    model, material, laser, setting, value
):
    model.nucleation_density = 4.0e14
    setattr(model, setting, value)
    with pytest.raises(ValueError, match=setting):
        model.run(material, laser, "temperature", "spin")


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_z_range_warning_reads_a_path_held_on_the_gpu(model, material, laser):
    imported = LaserBeam(
        material,
        beam_x_radius=50.0e-6,
        beam_y_radius=50.0e-6,
        beam_z_radius=30.0e-6,
        z_start=30,
    )
    imported.import_beam_path(
        *(
            cupy.asarray(values)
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


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_one_nucleation_site_in_every_voxel_is_allowed(model, material, laser):
    # 1 / (5 um)^3 is 8e15 per m^3, and round-off puts 8e15 * (5e-6)^3 just above 1
    model.nucleation_density = 8.0e15
    model.dx = 5e-6
    model._check_nucleation_settings()

    model.nucleation_density = 8.1e15
    # The density it names is rounded down, so that it is one the check accepts
    with pytest.raises(ValueError, match="use 7.99e\\+15 per m\\^3 or less"):
        model._check_nucleation_settings()
    model.nucleation_density = 7.99e15
    model._check_nucleation_settings()


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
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


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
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


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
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


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_starting_a_run_warns_of_a_long_time_step(model, material):
    # The LaserBeam as it comes: 10 um radius, and 10.4 um of spread in a step
    laser = LaserBeam(material, z_start=30)
    laser.create_build_path(material)
    with pytest.warns(UserWarning, match="more than a third of the beam radius"):
        model._initiate_temperature_simulation(material, laser, "temperature")


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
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


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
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


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
def test_a_very_small_beam_is_not_told_to_use_no_time_step(model, material):
    laser = LaserBeam(material, beam_x_radius=0.1e-6, beam_y_radius=0.1e-6, z_start=30)
    laser.create_build_path(material)
    with pytest.warns(UserWarning, match="time step of 4.62e-05 us or less"):
        model._warn_if_time_step_is_long(laser)


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
@pytest.mark.parametrize("fraction", [0.25, 0.9])
def test_the_path_steps_by_the_fraction_of_a_voxel_asked_for(material, fraction):
    laser = LaserBeam(material, z_start=30, laser_step_voxel_fraction=fraction)
    laser.create_build_path(material)
    assert laser.dt == pytest.approx(fraction * 5e-6 / 1.0)
    duration = np.diff(laser.time)
    beam_on = (laser.beam_power[1:] > 0) & (laser.beam_power[:-1] > 0)
    in_one_line = (np.diff(laser.scan_number) == 0) & beam_on
    np.testing.assert_allclose(duration[in_one_line], laser.dt, rtol=1e-6)


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
@pytest.mark.parametrize("fraction", [0.0, -0.5, 1.5])
def test_a_path_step_that_makes_no_sense_raises(material, fraction):
    with pytest.raises(ValueError, match="laser_step_voxel_fraction"):
        LaserBeam(material, laser_step_voxel_fraction=fraction)


@pytest.mark.skipif(
    not cupy_available, reason="cupy not installed or compatible device not available"
)
@pytest.mark.parametrize("time_step", [0.25e-6, 4.5e-6, 20e-6])
def test_heat_is_conducted_as_in_the_cpu_model(model, time_step):
    from materialite.models.convolution_model import ConvolutionModel

    cpu_model = ConvolutionModel()
    for each in (model, cpu_model):
        each.thermal_diffusivity = 12e-6
        each.initial_temperature = 300.0
        each.dx = 5e-6
        each.dt = time_step
    # Hot at the sides, the top and the bottom too, where the boundaries act
    field = np.random.default_rng(3).uniform(300.0, 3000.0, size=(12, 9, 7))
    on_gpu = model._conduct(cupy.asarray(field))
    np.testing.assert_allclose(
        cupy.asnumpy(on_gpu), cpu_model._conduct(field), rtol=1e-12
    )

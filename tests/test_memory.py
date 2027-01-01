import warnings
from contextlib import contextmanager

import numpy as np
import pytest
from materialite import (
    Material,
    Order2SymmetricTensor,
    Order4SymmetricTensor,
    Orientation,
    Scalar,
    SlipSystem,
)
from materialite.models import (
    DecoupledCrystalElasticity,
    GrainCoarseningModel,
    LaserPath,
    RosenthalSolidificationModel,
    TaylorModel,
    forget,
)
from materialite.models.convolution_model import ConvolutionModel, LaserBeam
from materialite.models.small_strain_fft import (
    Elastic,
    ElasticViscoplastic,
    FlowModel,
    IsotropicElasticPlastic,
    LoadSchedule,
    Multiphase,
    SmallStrainFFT,
    armstrong_frederick,
    linear,
    voce,
)
from materialite.models.small_strain_fft.temperature_history import TemperatureHistory
from numpy.testing import assert_allclose, assert_array_equal

STIFFNESS = Order4SymmetricTensor.from_cubic_constants(C11=250e3, C12=140e3, C44=120e3)
TIGHT = {
    "global_tolerance": 1.0e-6,
    "strain_correction_tolerance": 1.0e-5,
    "linear_solver_tolerance": 1.0e-8,
}


def crystal(hardening_function=voce, properties=None, slip_resistance=143.0, **kwargs):
    if properties is None:
        properties = {"tau_1": 50.0, "theta_0": 1450.0, "theta_1": 95.0}
    return ElasticViscoplastic(
        stiffness=STIFFNESS,
        slip_systems=SlipSystem.octahedral(),
        reference_slip_rate=1.0,
        rate_exponent=10.0,
        slip_resistance=slip_resistance,
        hardening_function=hardening_function,
        hardening_properties=properties,
        **kwargs,
    )


def isotropic():
    return IsotropicElasticPlastic(
        modulus=200.0e3,
        shear_modulus=77.0e3,
        yield_stress=300.0,
        hardening_function=linear,
        hardening_properties={"hardening_rate": 5000.0},
    )


def flow_model():
    def rule(stress, state):
        effective = stress.dev - state["backstress"]
        mises = np.sqrt(1.5) * effective.norm
        rate = (mises / state["resistance"]) ** 10
        flow = 1.5 * rate / mises * effective
        backstress_rate = 2000.0 * flow - 100.0 * rate * state["backstress"]
        return flow, {"backstress": backstress_rate, "resistance": 2000.0 * rate}

    return FlowModel(
        STIFFNESS,
        rule,
        state={"backstress": Order2SymmetricTensor.zero(), "resistance": 200.0},
    )


def two_phases(material, model_1, model_2):
    return Multiphase.from_material(material, "phase", [1, 2], [model_1, model_2])


def pull(model, end_time=0.002, start_time=0.0, direction="z", **kwargs):
    return SmallStrainFFT(
        LoadSchedule.from_constant_uniaxial_strain_rate(1.0, direction),
        start_time=start_time,
        end_time=end_time,
        initial_time_increment=0.001,
        constitutive_model=model,
        **kwargs,
    )


def change_stress(model, first, last):
    stresses = Order2SymmetricTensor(np.stack([first.components, last.components]))
    return SmallStrainFFT(
        LoadSchedule.from_ramp([0.0, 0.001], 0.0 * stresses, stresses, np.ones(6)),
        end_time=0.001,
        initial_time_increment=0.00025,
        constitutive_model=model,
    )


def slip_resistances(material):
    return material.extract("slip_resistances").components


@pytest.fixture
def material():
    rng = np.random.default_rng(0)
    return (
        Material(dimensions=[6, 6, 6])
        .create_voronoi(num_regions=5, rng=rng)
        .assign_random_orientations(rng=rng)
        .create_fields({"phase": np.where(np.arange(216) % 6 < 3, 1, 2)})
    )


@contextmanager
def quiet():
    """Fails on any UserWarning."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        yield


@pytest.mark.parametrize(
    "make_model",
    [
        lambda m: Elastic(STIFFNESS),
        lambda m: isotropic(),
        lambda m: crystal(),
        lambda m: crystal(
            armstrong_frederick,
            {"direct_hardening": 10000.0, "dynamic_recovery": 15.0},
        ),
        lambda m: two_phases(m, crystal(), isotropic()),
        lambda m: two_phases(m, Elastic(STIFFNESS), crystal()),
        lambda m: flow_model(),
        lambda m: two_phases(m, flow_model(), crystal()),
    ],
)
def test_two_runs_equal_one_run(material, make_model):
    model = make_model(material)
    variables = model.available_state_variables or []
    settings = {"output_variables": variables, **TIGHT}
    one = material.run(pull(model, 0.004), remember=True, **settings)
    half = material.run(pull(model, 0.002), remember=True, **settings)
    two = half.run(pull(model, 0.004, start_time=0.002), **settings)

    for label in ["stress", "strain", "memory", *variables]:
        a, b = (m.extract(label).components for m in (one, two))
        assert_allclose(a, b, atol=1.0e-6 if "strain" in label else 0.01)


@pytest.mark.parametrize("is_strain", [True, False])
def test_many_runs_equal_one_run_at_default_tolerances(material, is_strain):
    # Pull and push in four runs, with one or two time steps in each
    if is_strain:
        amplitude = Order2SymmetricTensor([0.0, 0.0, 0.004, 0.0, 0.0, 0.0])
        free = np.array([1, 1, 0, 1, 1, 1])
        load = LoadSchedule.from_cyclic_strain(amplitude, 100.0, free)
    else:
        amplitude = Order2SymmetricTensor([0.0, 0.0, 300.0, 0.0, 0.0, 0.0])
        load = LoadSchedule.from_cyclic_stress(amplitude, 100.0)

    def cycle(start_time, end_time):
        return SmallStrainFFT(
            load,
            start_time=start_time,
            end_time=end_time,
            initial_time_increment=0.001,
            constitutive_model=crystal(),
        )

    one = material.run(cycle(0.0, 0.007))
    many = material
    for start_time, end_time in [(0, 0.002), (0.002, 0.003), (0.003, 0.005)]:
        many = many.run(cycle(start_time, end_time), remember=True)
    many = many.run(cycle(0.005, 0.007))
    for label in ["stress", "strain"]:
        a, b = (m.extract(label).components for m in (one, many))
        assert_allclose(a, b, atol=5.0e-3 * np.abs(a).max())


def test_second_run_ends_at_its_end_time(material):
    # The default time step is as long as the time from zero to the end
    result = material
    for start_time, end_time in [(0.0, 0.002), (0.002, 0.004)]:
        solver = SmallStrainFFT(
            LoadSchedule.from_constant_uniaxial_strain_rate(),
            start_time=start_time,
            end_time=end_time,
            constitutive_model=Elastic(STIFFNESS),
        )
        result = result.run(solver, remember=True)
    assert_allclose(result.extract("strain").mean().cartesian[2, 2], 0.004)


def test_two_runs_equal_one_run_with_heating(material):
    model = crystal(
        thermal_expansion_coefficients=Order2SymmetricTensor.identity() * 1.2e-5
    )
    temperature_history = TemperatureHistory(
        Scalar(np.tile([0.0, 40.0], (216, 1)), "pt"), np.array([0.0, 0.004])
    )
    heat = {"temperature_history": temperature_history}
    one = material.run(pull(model, 0.004, **heat), remember=True, **TIGHT)
    half = material.run(pull(model, 0.002, **heat), remember=True, **TIGHT)
    two = half.run(pull(model, 0.004, start_time=0.002, **heat), **TIGHT)

    for label, tolerance in [("stress", 0.01), ("thermal_strain", 1.0e-12)]:
        a, b = (m.extract(label).components for m in (one, two))
        assert_allclose(a, b, atol=tolerance)


def test_heat_after_new_material(material):
    expansion = Order2SymmetricTensor.identity() * 1.2e-5
    model = crystal(thermal_expansion_coefficients=expansion)
    temperature_history = TemperatureHistory(
        Scalar(np.tile([0.0, 400.0], (216, 1)), "pt"), np.array([0.0, 0.004])
    )
    heat = {"temperature_history": temperature_history}
    is_new = np.arange(216) < 108
    first = material.run(pull(model, 0.002, **heat), remember=True)
    first = forget(first, is_new)
    half = first.run(pull(model, 0.003, 0.002, **heat), **TIGHT)
    two = half.run(pull(model, 0.004, 0.003, **heat), **TIGHT)
    one = first.run(pull(model, 0.004, 0.002, **heat), **TIGHT)
    for label, tolerance in [("stress", 0.01), ("thermal_strain", 1.0e-12)]:
        a, b = (m.extract(label).components for m in (one, two))
        assert_allclose(a, b, atol=tolerance)

    # New material expands like the rest, and has no stress in its present shape
    expected = np.tile(expansion.components * 400.0, (216, 1))
    assert_allclose(one.extract("thermal_strain").components, expected, atol=1.0e-12)
    start = first.run(pull(model, 0.002 + 1.0e-8, 0.002, **heat))
    stresses = [m.extract("stress").components[is_new, 2] for m in (first, start)]
    assert np.abs(stresses[1]).max() < 0.2 * np.abs(stresses[0]).min()


def test_the_temperature_is_remembered():
    expansion = Order2SymmetricTensor.identity() * 1.2e-5
    model = Elastic(STIFFNESS, expansion)
    material = Material([4, 4, 4]).create_uniform_field(
        "orientation", Orientation.identity()
    )
    zero = Order2SymmetricTensor.zero()
    free = LoadSchedule.from_constant_rates(zero, zero, np.ones(6))

    def heated(start, end):
        history = TemperatureHistory([start, end], [0.0, 1.0])
        return SmallStrainFFT(
            free, constitutive_model=model, temperature_history=history
        )

    hot = material.run(heated(300.0, 900.0), remember=True)
    # A history that starts elsewhere shrinks the metal from where it was
    cooled = hot.run(heated(500.0, 300.0))
    assert_allclose(cooled.extract("strain").components, 0.0, atol=1.0e-12)
    # Without a history the metal stays hot, and keeps its shape
    still = hot.run(SmallStrainFFT(free, constitutive_model=model)).run(
        heated(900.0, 300.0)
    )
    assert_allclose(still.extract("strain").components, 0.0, atol=1.0e-12)


@pytest.mark.parametrize("make_model", [crystal, isotropic])
def test_unload_and_pull_again(material, make_model):
    model, zero = make_model(), Order2SymmetricTensor.zero()
    pulled = material.run(pull(model, 0.004), remember=True)
    released = pulled.run(change_stress(model, pulled.extract("stress").mean(), zero))
    again = released.run(change_stress(model, zero, zero)).run(pull(model, 0.001))

    strains = [m.extract("strain").mean().cartesian[2, 2] for m in (released, again)]
    assert 0.001 < strains[0] < 0.004
    assert_allclose(strains[1] - strains[0], 0.001, rtol=1.0e-4)
    assert_allclose(released.extract("stress").mean().components, 0.0, atol=1.0e-3)


def test_remember_changes_nothing_else(material):
    without = material.run(pull(crystal()))
    remembered = material.run(pull(crystal()), remember=True)
    at_times = material.run(pull(crystal()), output_times=[0.001, 0.002], remember=True)
    copy = remembered.copy()
    results = [remembered.run(pull(crystal())) for _ in range(2)]

    assert "memory" not in without.get_fields()
    for a, b, label in [
        (without, remembered, "stress"),
        (remembered, at_times, "memory"),
        (remembered, copy, "memory"),
        (*results, "memory"),
    ]:
        assert_array_equal(a.extract(label).components, b.extract(label).components)


def test_cropping_crops_the_memory(material):
    remembered = material.run(pull(crystal()), remember=True)
    region = remembered[1:5, 1:5, 1:5]
    result = region.run(pull(crystal(), 0.001))

    expected_strain = region.extract("strain").mean().cartesian[2, 2] + 0.001
    assert_allclose(result.extract("strain").mean().cartesian[2, 2], expected_strain)


@pytest.mark.parametrize("in_groups", [False, True])
def test_new_crystals_are_new_material(material, in_groups):
    first = material.run(pull(crystal(), 0.004), remember=True)
    growth = GrainCoarseningModel(num_flip_attempts=2000, seed=0, in_groups=in_groups)
    grown = first.run(growth, grain_label="region")
    is_new = grown.extract("region") != first.extract("region")
    assert np.any(is_new)
    zero = Order2SymmetricTensor.zero()
    hold = change_stress(crystal(), zero, zero)
    with quiet():  # the model made them new on purpose
        result = grown.run(hold, output_variables=["slip_resistances"])

    old = first.run(hold, output_variables=["slip_resistances"])
    assert_allclose(slip_resistances(result)[is_new], 143.0, atol=1.0)
    assert_allclose(
        slip_resistances(result)[~is_new], slip_resistances(old)[~is_new], atol=1.0
    )

    # They keep their shape: without any load, nothing moves much, and there's little stress
    strains = [m.extract("strain").mean().cartesian[2, 2] for m in (result, old)]
    assert_allclose(*strains, atol=5.0e-4)
    assert np.max(np.abs(result.extract("stress").components)) < 400.0


@pytest.mark.parametrize("angle, num_new", [(1.0e-9, 0), (1.0e-4, 50)])
def test_turned_crystals_are_new_material(material, angle, num_new):
    rotations = material.extract("orientation").rotation_matrix
    first = Material([6, 6, 6]).create_fields({"orientation": Orientation(rotations)})
    first = first.run(pull(Elastic(STIFFNESS)), remember=True)
    turn = Orientation.from_euler_angles([angle, 0.0, 0.0]).rotation_matrix
    rotations[:50] = rotations[:50] @ turn
    turned = first.create_fields({"orientation": Orientation(rotations)})
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always", UserWarning)
        turned.run(pull(Elastic(STIFFNESS)))
    messages = [str(w.message) for w in record if w.category is UserWarning]
    assert len(messages) == (num_new > 0)
    assert all(f"{num_new} of 216 points" in m for m in messages)


def get_forgotten_points(material):
    rotations = material.extract("memory").components[:, 24:33]
    return np.any(np.isnan(rotations), axis=1)


def test_melted_points_are_new_material(material):
    first = material.run(pull(crystal(), 0.004), remember=True)
    path = LaserPath.single_line_scan([0, 3, 5], [5, 3, 5], velocity=1000.0, power=3e5)
    printed = first.run(RosenthalSolidificationModel(path), grain_id_label="region")
    with quiet():
        printed.run(pull(crystal(), 0.001))

    # Only the points on the path of the laser melted
    y, z = (printed.get_fields()[label].to_numpy() for label in ("y", "z"))
    assert_array_equal(get_forgotten_points(printed), (y == 3) & (z == 5))


@pytest.mark.parametrize("latent_heat", [0.0, 1.0e9])
def test_melted_points_are_new_material_in_convolution_model(latent_heat):
    material = Material([20, 12, 8], spacing=[5.0e-6] * 3)
    material = material.create_uniform_field("orientation", Orientation.identity())
    first = material.run(pull(Elastic(STIFFNESS)), remember=True)
    first = first.create_uniform_field("temperature", 300.0)
    laser = LaserBeam(first, laser_power=30, z_start=8, time_between_scans=0.0)
    laser.create_build_path(first, adjust_domain=True)
    solver = ConvolutionModel(
        save_frequency=1,
        time_steps=20,
        z_range=8,
        enthalpy_props={
            "vapor_temperature": 3000.0,
            "heat_of_fusion": latent_heat,
            "heat_of_vapor": 0.0,
            "melt_range": 25.0,
            "vapor_range": 10.0,
        },
        progress_bar=False,
    )
    printed = first.run(solver, laser=laser, temperature_label="temperature")

    snapshots = [solver.get_material_from_snapshot(i) for i in solver.time_history]
    temperatures = np.max([s.extract("temperature") for s in snapshots], axis=0)
    has_melted = temperatures >= solver.melt_temperature
    assert np.any(printed.extract("temperature")[has_melted] < solver.melt_temperature)
    assert not np.all(has_melted)
    assert_array_equal(get_forgotten_points(printed), has_melted)


def test_new_phase_is_new_material(material):
    first = material.run(pull(crystal()), remember=True)
    model = two_phases(first, crystal(), Elastic(0.0 * STIFFNESS))
    with pytest.warns(UserWarning, match="108 of 216 points have a new"):
        result = first.run(pull(model, 0.001))
    in_hole = result.extract("phase") == 2
    assert_array_equal(result.extract("stress").components[in_hole], 0.0)
    result.run(pull(model, 0.001))


@pytest.mark.parametrize(
    "models",
    [
        (crystal(), crystal(slip_resistance=400.0)),
        (Elastic(STIFFNESS), Elastic(2.0 * STIFFNESS)),
    ],
)
def test_new_phase_with_the_same_kind_of_model_is_new_material(material, models):
    # Both models remember the same number of values, and every crystal stays the same
    x_id = np.arange(216) // 36
    material = material.create_fields({"phase": np.where(x_id < 3, 1, 2)})
    first = material.run(pull(two_phases(material, *models)), remember=True)
    is_new = x_id == 0
    first = first.create_fields({"phase": np.where((x_id < 3) & ~is_new, 1, 2)})
    with pytest.warns(UserWarning, match="36 of 216 points have a new"):
        result = first.run(pull(two_phases(first, *models), 1.0e-9))

    before, after = (m.extract("stress").components[:, 2] for m in (first, result))
    assert np.abs(after[is_new]).max() < 0.2 * before[is_new].min()
    assert_allclose(after[~is_new], before[~is_new], rtol=0.2)


def test_model_can_change_but_not_its_starting_values(material):
    first = material.run(pull(crystal()), remember=True)
    softer = crystal(properties={"tau_1": 50.0, "theta_0": 145.0, "theta_1": 9.5})
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        result = first.run(pull(softer), output_variables=["slip_resistances"])
    assert slip_resistances(result).min() > 143.0
    with pytest.raises(ValueError, match="starts from the same values"):
        first.run(pull(crystal(slip_resistance=400.0)))


def test_forget(material):
    first = material.run(pull(isotropic(), 0.004), remember=True)
    points = np.arange(216) < 100
    with quiet():
        forget(first, points).run(pull(isotropic(), 0.001))
    # Points made new on purpose don't hide crystals that were turned by hand
    rotations = material.extract("orientation").rotation_matrix
    single = Material([6, 6, 6]).create_fields({"orientation": Orientation(rotations)})
    single = single.run(pull(Elastic(STIFFNESS)), remember=True)
    turn = Orientation.from_euler_angles([0.1, 0.0, 0.0]).rotation_matrix
    rotations[200:] = rotations[200:] @ turn
    by_hand = forget(single, points).create_fields(
        {"orientation": Orientation(rotations)}
    )
    with pytest.warns(UserWarning, match="16 of 216 points have a new"):
        by_hand.run(pull(Elastic(STIFFNESS)))
    # One point made new on purpose does not excuse other crystals everywhere else
    turned = forget(first, np.arange(216) < 1).assign_random_orientations(
        rng=np.random.default_rng(5)
    )
    with pytest.raises(ValueError, match="other crystals .* at every point"):
        turned.run(pull(isotropic(), 0.001))
    # All of it may be new on purpose, for example after recrystallization
    with quiet():
        forget(first, points | True).run(pull(isotropic(), 0.001))
    assert forget(material, points) is material

    with pytest.warns(UserWarning, match="was deformed before, but doesn't remember"):
        again = first.remove_field("memory").run(pull(isotropic(), 0.004))
    assert_array_equal(
        again.extract("stress").components, first.extract("stress").components
    )


def test_warning_from_models_without_memory(material):
    strain = Order2SymmetricTensor.from_strain_voigt([-0.0005, -0.0005, 0.001, 0, 0, 0])
    first = material.run(pull(crystal(), 0.001), remember=True)
    first = first.create_uniform_field("stiffness", STIFFNESS)
    for model in [TaylorModel(strain), DecoupledCrystalElasticity(strain)]:
        with pytest.warns(UserWarning, match="results are for undeformed material"):
            result = first.run(model)
        assert_array_equal(
            result.extract("memory").components, first.extract("memory").components
        )


def test_error_if_constitutive_model_does_not_fit(material):
    first = material.run(pull(crystal(), 0.001), remember=True)
    with pytest.raises(ValueError, match="another constitutive model at every point"):
        first.run(pull(isotropic(), 0.001))

    class AnotherModel(Elastic):
        pass

    first = material.run(pull(Elastic(STIFFNESS)), remember=True)
    with pytest.raises(ValueError, match="another constitutive model at every point"):
        first.run(pull(AnotherModel(STIFFNESS)))

    class NoMemory(Elastic):
        @property
        def memory(self):
            raise AttributeError

    material.run(pull(NoMemory(STIFFNESS), 0.001))
    with pytest.raises(ValueError, match="NoMemory can't be remembered"):
        material.run(pull(NoMemory(STIFFNESS), 0.001), remember=True)


def test_new_material_has_no_stored_energy():
    energy = np.linspace(1.0, 2.0, 216)
    material = Material([6, 6, 6]).create_fields({"stored_energy": energy})
    points = np.arange(216) < 100

    left = forget(material, points).extract("stored_energy")

    assert_array_equal(left[points], 0.0)
    assert_array_equal(left[~points], energy[~points])


def test_a_measured_strain_is_not_taken_for_an_earlier_simulation(material):
    strain = Order2SymmetricTensor.zero().repeat(216)
    with quiet():
        material.create_fields({"strain": strain}).run(pull(crystal(), 0.001))

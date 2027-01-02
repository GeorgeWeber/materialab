import numpy as np
import pytest
from materialite import (
    Material,
    Order2SymmetricTensor,
    Order4SymmetricTensor,
    Orientation,
    SlipSystem,
    Vector,
)
from materialite.models.small_strain_fft import (
    Damageable,
    Elastic,
    ElasticViscoplastic,
    LoadSchedule,
    SmallStrainFFT,
    linear,
)
from numpy.testing import assert_allclose


def check_outputs(
    load_schedule, time, time_step, expected_dstrain, expected_dstress, expected_stress
):
    dstrain = load_schedule.strain_increment(time, time_step)
    dstress = load_schedule.stress_increment(time, time_step)
    stress = load_schedule.stress(time, time_step)
    assert_allclose(dstrain.components, expected_dstrain, atol=1.0e-14)
    assert_allclose(dstress.components, expected_dstress, atol=1.0e-14)
    assert_allclose(stress.components, expected_stress, atol=1.0e-14)


def test_from_constant_rates():
    strain_rate = Order2SymmetricTensor([1.0, 0, 2.0, 0, 0, 0])
    stress_rate = Order2SymmetricTensor([0, 3.0, 1.0, 0, 0, 0])
    stress_mask = np.array([1, 1, 0, 1, 1, 1])
    dt = 2.0
    t = 3.0
    load_schedule = LoadSchedule.from_constant_rates(
        strain_rate, stress_rate, stress_mask
    )
    expected_dstrain = [0, 0, 4.0, 0, 0, 0]
    expected_dstress = [0, 6.0, 0, 0, 0, 0]
    expected_stress = [0, 15.0, 0, 0, 0, 0]
    check_outputs(
        load_schedule, t, dt, expected_dstrain, expected_dstress, expected_stress
    )


def test_from_constant_uniaxial_strain_rate():
    expected_dstrain_x = [2.0, 0, 0, 0, 0, 0]
    expected_dstrain_y = [0, 2.0, 0, 0, 0, 0]
    expected_dstrain_z = [0, 0, 2.0, 0, 0, 0]
    expected_dstress = np.zeros(6)
    expected_stress = np.zeros(6)
    load_schedule_x = LoadSchedule.from_constant_uniaxial_strain_rate(direction="x")
    load_schedule_y = LoadSchedule.from_constant_uniaxial_strain_rate(direction="y")
    load_schedule_z = LoadSchedule.from_constant_uniaxial_strain_rate(direction="z")
    t = 1.0
    dt = 2.0
    check_outputs(
        load_schedule_x, t, dt, expected_dstrain_x, expected_dstress, expected_stress
    )
    check_outputs(
        load_schedule_y, t, dt, expected_dstrain_y, expected_dstress, expected_stress
    )
    check_outputs(
        load_schedule_z, t, dt, expected_dstrain_z, expected_dstress, expected_stress
    )


def test_from_ramp():
    strains = Order2SymmetricTensor([[1.0, 0, 1.0, 0, 0, 0], [1.0, 0, 3.0, 0, 0, 0]])
    stresses = Order2SymmetricTensor([[0, 1.0, 1.0, 0, 0, 0], [0, 4.0, 1.0, 0, 0, 0]])
    stress_mask = np.array([1, 1, 0, 1, 1, 1])
    times = [1.0, 5.0]
    dt = 2.0
    t = 3.0
    load_schedule = LoadSchedule.from_ramp(times, strains, stresses, stress_mask)
    expected_dstrain = [0, 0, 1.0, 0, 0, 0]
    expected_dstress = [0, 1.5, 0, 0, 0, 0]
    expected_stress = [0, 4.0, 0, 0, 0, 0]
    check_outputs(
        load_schedule, t, dt, expected_dstrain, expected_dstress, expected_stress
    )


def test_from_stress_amplitude():
    stress_amplitude = Order2SymmetricTensor([0, 0, 2.0, 0, 0, 0])
    frequency = 1.0
    load_schedule = LoadSchedule.from_cyclic_stress(stress_amplitude, frequency)
    t = 0.0
    dt = 0.25
    expected_dstrain = np.zeros(6)
    expected_dstress = [0, 0, 2.0, 0, 0, 0]
    expected_stress = [0, 0, 2.0, 0, 0, 0]
    check_outputs(
        load_schedule, t, dt, expected_dstrain, expected_dstress, expected_stress
    )

    t = 0.25
    dt = 0.25
    expected_dstrain = np.zeros(6)
    expected_dstress = [0, 0, -2.0, 0, 0, 0]
    expected_stress = [0, 0, 0, 0, 0, 0]
    check_outputs(
        load_schedule, t, dt, expected_dstrain, expected_dstress, expected_stress
    )


def test_from_strain_amplitude():
    strain_amplitude = Order2SymmetricTensor([0, 0, 2.0, 0, 0, 0])
    stress_mask = np.array([1, 1, 0, 1, 1, 1])
    frequency = 1.0
    load_schedule = LoadSchedule.from_cyclic_strain(
        strain_amplitude, frequency, stress_mask
    )
    t = 0.0
    dt = 0.25
    expected_dstrain = [0, 0, 2.0, 0, 0, 0]
    expected_dstress = np.zeros(6)
    expected_stress = np.zeros(6)
    check_outputs(
        load_schedule, t, dt, expected_dstrain, expected_dstress, expected_stress
    )

    t = 0.25
    dt = 0.25
    expected_dstrain = [0, 0, -2.0, 0, 0, 0]
    expected_dstress = np.zeros(6)
    expected_stress = np.zeros(6)
    check_outputs(
        load_schedule, t, dt, expected_dstrain, expected_dstress, expected_stress
    )


X, Y, Z = Vector([1.0, 0, 0]), Vector([0, 1.0, 0]), Vector([0, 0, 1.0])


def outer(a, b):
    return Order2SymmetricTensor.from_tensor_product(a, b)


def solve(load_schedule, model, orientation=None, material=None):
    if material is None:
        orientation = Orientation.identity() if orientation is None else orientation
        material = Material([4, 4, 4]).create_uniform_field("orientation", orientation)
    return material.run(
        SmallStrainFFT(
            load_schedule,
            end_time=0.004,
            initial_time_increment=0.002,
            constitutive_model=model,
        ),
        global_tolerance=1.0e-8,
        strain_correction_tolerance=1.0e-8,
        linear_solver_tolerance=1.0e-10,
    )


def means(material):
    return [material.extract(f).mean().components for f in ("strain", "stress")]


def crystal():
    return ElasticViscoplastic(
        Order4SymmetricTensor.from_cubic_constants(243300, 156700, 117800),
        SlipSystem.octahedral(),
        1.0,
        10.0,
        143.0,
        linear,
        {"hardening_rate": 100.0},
    )


def polycrystal():
    rng = np.random.default_rng(3)
    return (
        Material([6, 6, 6])
        .create_voronoi(num_regions=5, rng=rng)
        .assign_random_orientations(rng=rng)
    )


def turn(axis, angle):
    """The rotation by angle about the axis, as a matrix."""
    a = np.array(axis, dtype=float) / np.linalg.norm(axis)
    cross = np.array([[0, -a[2], a[1]], [a[2], 0, -a[0]], [-a[1], a[0], 0]])
    return np.eye(3) + np.sin(angle) * cross + (1 - np.cos(angle)) * cross @ cross


def test_a_tilted_pull_equals_a_pull_of_a_turned_crystal():
    rotation = turn([1.0, 2.0, 0.5], 0.9)
    crystal_orientation = turn([0.3, -1.0, 1.0], 0.4)
    n = Vector(rotation @ np.array([0, 0, 1.0]))
    tilted = solve(
        LoadSchedule.from_constant_uniaxial_strain_rate(1.0, n),
        crystal(),
        Orientation(crystal_orientation),
    )
    along_z = solve(
        LoadSchedule.from_constant_uniaxial_strain_rate(1.0, "z"),
        crystal(),
        Orientation(rotation.T @ crystal_orientation),
    )
    for field in ("strain", "stress"):
        turned = along_z.extract(field).rotate(Orientation(rotation))
        assert_allclose(
            tilted.extract(field).components,
            turned.components,
            rtol=1.0e-6,
            atol=1.0e-9 if field == "strain" else 1.0e-4,
        )


@pytest.mark.parametrize("direction", ["x", "y", "z"])
def test_a_vector_along_an_axis_equals_the_axis(direction):
    vector = Vector(2.0 * np.eye(3)["xyz".index(direction)])  # any length
    loads = [
        LoadSchedule.from_constant_uniaxial_strain_rate(1.0, d)
        for d in (direction, vector)
    ]
    first, second = [means(solve(s, crystal(), material=polycrystal())) for s in loads]
    assert_allclose(first[0], second[0], atol=1.0e-9)
    assert_allclose(first[1], second[1], atol=1.0e-4)


def test_uniaxial_stress_along_any_direction():
    n = Vector([1.0, 2.0, -0.5]).unit
    along = outer(n, n)
    load_schedule = LoadSchedule.from_constant_uniaxial_strain_rate(1.0, n)
    strain, stress = means(solve(load_schedule, crystal(), material=polycrystal()))
    # Only stress along n, and the prescribed strain along n
    assert_allclose(stress, (stress @ along.components) * along.components, atol=1.0e-4)
    assert_allclose(strain @ along.components, 0.004, rtol=1.0e-9)


def test_pure_shear():
    shear = outer(X, Vector([0.0, 0.8, 0.6]))
    unit = shear.components / np.linalg.norm(shear.components)
    load_schedule = LoadSchedule.from_constant_rates(shear, strain_along=shear)
    strain, stress = means(solve(load_schedule, crystal(), material=polycrystal()))
    assert_allclose(stress, (stress @ unit) * unit, atol=1.0e-4)
    assert_allclose(strain @ unit, 0.004 * np.linalg.norm(shear.components), rtol=1e-9)


def test_strain_along_axes_equals_a_stress_mask():
    rate = Order2SymmetricTensor([1.0, 0.5, 0, 0, 0, 0])
    stress_rate = Order2SymmetricTensor([0, 0, -2.0e4, 0, 0, 1.0e4])
    mask = np.array([0, 0, 1, 1, 1, 1])
    loads = [
        LoadSchedule.from_constant_rates(rate, stress_rate, mask),
        LoadSchedule.from_constant_rates(
            rate, stress_rate, strain_along=[outer(X, X), outer(Y, Y)]
        ),
    ]
    first, second = [means(solve(s, crystal(), material=polycrystal())) for s in loads]
    assert_allclose(first[0], second[0], atol=1.0e-9)
    assert_allclose(first[1], second[1], atol=1.0e-4)
    assert_allclose(second[0][:2], [0.004, 0.002], rtol=1.0e-9)


def test_confining_pressure_around_a_tilted_axis():
    n = Vector([1.0, 1.0, 1.0]).unit
    along = outer(n, n)
    # A pressure: its part along n is left to the strain, which is prescribed there
    pressure = -2.0e4 * Order2SymmetricTensor.identity()
    load_schedule = LoadSchedule.from_constant_rates(
        -1.0 * along, pressure, strain_along=along
    )
    strain, stress = means(solve(load_schedule, crystal(), material=polycrystal()))
    sideways = load_schedule.stress_projector @ Order2SymmetricTensor(stress)
    assert_allclose(
        sideways.components,
        (load_schedule.stress_projector @ (0.004 * pressure)).components,
        atol=1.0e-4,
    )
    assert_allclose(strain @ along.components, -0.004, rtol=1.0e-9)


def test_one_tensor_alone_is_prescribed_whole():
    tensor = Order2SymmetricTensor([1.0, -0.5, 0, 0.3, 0, 0])
    dt = 2.0
    strained = LoadSchedule.from_constant_rates(tensor)
    assert_allclose(strained.stress_mask, np.zeros(6))
    assert_allclose(strained.strain_increment(0, dt).components, dt * tensor.components)
    stressed = LoadSchedule.from_constant_rates(stress_rate=tensor)
    assert_allclose(stressed.stress_mask, np.ones(6))
    assert_allclose(stressed.strain_increment(0, dt).components, 0)
    assert_allclose(stressed.stress(0, dt).components, dt * tensor.components)
    assert_allclose(
        LoadSchedule.from_cyclic_strain(tensor, 1.0).stress_mask, np.zeros(6)
    )


def test_a_ramp_between_two_tensors():
    start, end = [Order2SymmetricTensor([s, 0, 0, 0, 0, 0]) for s in (100.0, 20.0)]
    load_schedule = LoadSchedule.from_ramp([0.0, 4.0], stresses=[start, end])
    assert_allclose(load_schedule.stress_mask, np.ones(6))
    assert_allclose(load_schedule.stress(1.0, 1.0).components, [60, 0, 0, 0, 0, 0])
    assert_allclose(
        load_schedule.stress_increment(1.0, 1.0).components, [-20, 0, 0, 0, 0, 0]
    )
    assert_allclose(load_schedule.strain_increment(1.0, 1.0).components, 0)


def test_cycles_along_a_tilted_direction():
    n = Vector([1.0, 1.0, 0]).unit
    amplitude = 0.01 * outer(n, n)
    strain_cycle = LoadSchedule.from_cyclic_strain(
        amplitude, 0.25, strain_along=amplitude
    )
    assert_allclose(
        strain_cycle.strain_increment(0, 1.0).components,
        amplitude.components,
        atol=1.0e-16,
    )
    stress_cycle = LoadSchedule.from_cyclic_stress(100 * outer(n, n), 0.25)
    assert_allclose(
        stress_cycle.stress(0, 1.0).components, 100 * outer(n, n).components
    )


def test_strain_along_nothing_is_stress_control():
    load_schedule = LoadSchedule.from_constant_rates(
        stress_rate=Order2SymmetricTensor.identity(), strain_along=[]
    )
    assert_allclose(load_schedule.stress_projector.components, np.eye(6), atol=1e-15)


def test_loads_that_do_not_say_enough_or_say_too_much():
    xx = outer(X, X)
    with pytest.raises(ValueError, match="strain_along"):
        LoadSchedule.from_constant_rates(xx, xx)
    with pytest.raises(ValueError, match="strain_along"):
        LoadSchedule.from_constant_rates()
    with pytest.raises(ValueError, match="outside"):
        LoadSchedule.from_constant_rates(outer(Y, Y), strain_along=xx)
    with pytest.raises(ValueError, match="either"):
        LoadSchedule.from_constant_rates(xx, stress_mask=np.ones(6), strain_along=xx)
    with pytest.raises(ValueError, match="not zero"):
        LoadSchedule.from_constant_rates(strain_along=Order2SymmetricTensor.zero())
    with pytest.raises(ValueError, match="not zero"):
        LoadSchedule.from_constant_uniaxial_strain_rate(1.0, Vector.zero())
    # One tensor, one or three ends, or a value at every point
    for ends in (xx, [xx], [xx, xx, xx], xx.repeat(3), [xx.components, xx]):
        with pytest.raises(ValueError, match="both times"):
            LoadSchedule.from_ramp([0.0, 1.0], stresses=ends)
    for mask in ([1, 1, 0], np.ones(7), np.ones((3, 3)), [0, 0.5, 1, 1, 1, 1]):
        with pytest.raises(ValueError, match="six entries"):
            LoadSchedule.from_constant_rates(xx, stress_mask=mask)
    for along in (Vector([1.0, 0, 0]), np.nan * xx, xx.repeat(2)):
        with pytest.raises(ValueError, match="not zero"):
            LoadSchedule.from_constant_rates(strain_along=along)
    with pytest.raises(ValueError, match="none of it"):
        LoadSchedule.from_cyclic_stress(100 * xx, 1.0, strain_along=xx)


def test_a_mask_may_be_a_list_and_may_be_changed():
    load_schedule = LoadSchedule.from_constant_rates(
        Order2SymmetricTensor.identity(), stress_mask=[0, 1, 1, 1, 1, 1]
    )
    assert_allclose(load_schedule.stress_projector.components.diagonal()[:2], [0, 1])
    load_schedule.stress_mask = np.zeros(6)
    assert_allclose(load_schedule.stress_projector.components, 0)


def test_pull_then_unload_to_zero_stress():
    n = Vector([1.0, 2.0, -0.5]).unit
    pull = LoadSchedule.from_constant_uniaxial_strain_rate(1.0, n)
    model = crystal()
    pulled = polycrystal().run(
        SmallStrainFFT(
            pull,
            end_time=0.004,
            initial_time_increment=0.001,
            constitutive_model=model,
        ),
        remember=True,
    )
    unload = LoadSchedule.from_ramp(
        [0.0, 1.0],
        stresses=[pulled.extract("stress").mean(), Order2SymmetricTensor.zero()],
    )
    unloaded = pulled.run(
        SmallStrainFFT(unload, initial_time_increment=0.5, constitutive_model=model)
    )
    strain, stress = means(unloaded)
    assert_allclose(stress, 0, atol=0.2)
    # The elastic part of the strain comes back, the plastic part stays
    left = strain @ outer(n, n).components
    assert 0.001 < left < 0.0039


def test_a_cracked_body_under_a_tilted_load(monkeypatch):
    # The second linear solver, for damaged metal, takes the same loads
    model = Damageable(Elastic(Order4SymmetricTensor.from_isotropic_constants(200, 77)))
    material = polycrystal()
    damage = np.where(material.fields.x_id == 3, 0.95, 0.0)
    material = material.create_fields({"damage": damage})
    n = Vector([1.0, 1.0, 1.0]).unit
    load_schedule = LoadSchedule.from_constant_uniaxial_strain_rate(1.0, n)
    preconditioned = solve(load_schedule, model, material=material)
    monkeypatch.setattr(Damageable, "softened", property(lambda self: False))
    plain = solve(load_schedule, model, material=material)
    for field in ("strain", "stress"):
        assert_allclose(
            preconditioned.extract(field).components,
            plain.extract(field).components,
            atol=1.0e-9 if field == "strain" else 1.0e-6,
        )
    strain, stress = means(preconditioned)
    along = outer(n, n).components
    assert_allclose(stress, (stress @ along) * along, atol=1.0e-6)
    assert_allclose(strain @ along, 0.004, rtol=1.0e-9)

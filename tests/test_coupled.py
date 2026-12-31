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
from materialite.models import Coupled, Damage, HeatConduction, solve_field
from materialite.models.small_strain_fft import (
    Damageable,
    Elastic,
    ElasticViscoplastic,
    IsotropicElasticPlastic,
    LoadSchedule,
    SmallStrainFFT,
    perfect_plasticity,
    voce,
)
from materialite.models.small_strain_fft.green_jacobi import GreenJacobiSolver
from materialite.models.small_strain_fft.temperature_history import TemperatureHistory

E, NU = 200000.0, 0.3
MU = E / (2 * (1 + NU))
STIFFNESS = Order4SymmetricTensor.from_isotropic_constants(E, MU)
PULL = LoadSchedule.from_constant_uniaxial_strain_rate(direction="x")


def uniform_material(dimensions):
    material = Material(dimensions=dimensions, spacing=[0.25] * 3)
    return material.create_uniform_field("orientation", Orientation.identity())


def weak_plane_material(dimensions):
    material = Material(dimensions=dimensions, spacing=[1 / dimensions[0]] * 3)
    x = np.indices(dimensions)[0].ravel()
    toughness = np.where(x == dimensions[0] // 2, 0.2, 2.0)
    return material.create_uniform_field(
        "orientation", Orientation.identity()
    ).create_fields({"toughness": Scalar(toughness, "p")})


def polycrystal(dimensions, num_grains):
    rng = np.random.default_rng(3)
    return (
        Material(dimensions=dimensions, spacing=[1 / dimensions[0]] * 3)
        .create_voronoi(num_grains, label="grain", rng=rng)
        .assign_random_orientations(region_label="grain", rng=rng)
    )


def crystal():
    return ElasticViscoplastic(
        stiffness=Order4SymmetricTensor.from_cubic_constants(243300, 156700, 117800),
        slip_systems=SlipSystem.octahedral(),
        reference_slip_rate=1.0,
        rate_exponent=10.0,
        slip_resistance=143.0,
        hardening_function=voce,
        hardening_properties={"tau_1": 50.0, "theta_0": 1450.0, "theta_1": 95.0},
    )


def isotropic():
    return IsotropicElasticPlastic(E, MU, 300.0, perfect_plasticity, {})


def cracking(
    load_schedule, model, toughness, length, plastic_fraction=0.0, threshold=0.0, **time
):
    damageable = Damageable(model, plastic_fraction, threshold)
    return Coupled(
        [
            SmallStrainFFT(load_schedule, constitutive_model=damageable),
            Damage(toughness, length),
        ],
        **time,
    )


def mean_xx(material, label):
    return material.extract(label).mean("p").components[..., 0]


# --------------------------------------------------------------- the field equation


def test_field_solution_of_a_cosine():
    n, h, reaction, diffusion = 16, 0.1, 2.0, 0.05
    u = np.cos(2 * np.pi * np.arange(n) / n)
    u = np.repeat(u, 4 * 3)  # points in the order x, y, z
    eigenvalue = (2 - 2 * np.cos(2 * np.pi / n)) / h**2
    source = (reaction + diffusion * eigenvalue) * u
    solution = solve_field(reaction, diffusion, source, [n, 4, 3], [h, h, h])
    assert np.allclose(solution, u, atol=1.0e-7)


def test_field_with_varying_coefficients_matches_a_dense_solve():
    rng = np.random.default_rng(0)
    grid, spacing = (4, 3, 2), (0.5, 0.2, 0.3)
    n = np.prod(grid)
    reaction, diffusion, source = rng.random((3, n))
    diffusion[rng.random(n) < 0.2] = 0.0  # nothing flows into such a point
    matrix = np.diag(reaction)
    index = np.arange(n).reshape(grid)
    for axis in range(3):
        for i, j in zip(index.ravel(), np.roll(index, -1, axis).ravel()):
            a, b = diffusion[i], diffusion[j]
            face = 2 * a * b / (a + b) / spacing[axis] ** 2 if a + b > 0 else 0.0
            matrix[[i, j], [i, j]] += face
            matrix[[i, j], [j, i]] -= face
    solution = solve_field(reaction, diffusion, source, grid, spacing)
    assert np.allclose(solution, np.linalg.solve(matrix, source), atol=1.0e-5)


# --------------------------------------------------------------------- known answers


def test_uniform_bar_follows_the_exact_solution():
    toughness, length = 0.6, 0.25
    critical = np.sqrt(toughness / (3 * E * length))  # strain at the peak stress
    times = critical * np.arange(1, 11) / 9
    model = cracking(
        PULL,
        Elastic(STIFFNESS),
        toughness,
        length,
        end_time=times[-1],
        initial_time_increment=critical / 9,
    )
    material = uniform_material([4, 4, 1]).run(model, output_times=times)

    damage = E * times**2 / (toughness / length + E * times**2)
    stress = ((1 - damage) ** 2 * (1 - 1.0e-3) + 1.0e-3) * E * times
    assert np.allclose(material.extract("damage").components[0], damage, atol=3.0e-3)
    assert np.allclose(mean_xx(material, "stress"), stress, rtol=5.0e-3)


def test_uniform_bar_with_plasticity_follows_the_exact_solution():
    toughness, length, beta, strain_yield = 40.0, 0.25, 0.5, 300.0 / E
    times = strain_yield * np.arange(1, 9) / 4  # one step ends at the yield point
    model = cracking(
        PULL,
        isotropic(),
        toughness,
        length,
        beta,
        end_time=times[-1],
        initial_time_increment=strain_yield / 4,
    )
    material = uniform_material([4, 4, 1]).run(model, output_times=times)

    elastic_strain = np.minimum(times, strain_yield)
    stored = E * elastic_strain**2 / 2 + beta * 300.0 * (times - elastic_strain)
    damage = 2 * stored / (toughness / length + 2 * stored)
    stress = ((1 - damage) ** 2 * (1 - 1.0e-3) + 1.0e-3) * E * elastic_strain
    assert np.allclose(material.extract("damage").components[0], damage, atol=3.0e-3)
    assert np.allclose(mean_xx(material, "stress"), stress, rtol=5.0e-3)


def test_a_closed_crack_carries_pressure():
    squeeze = LoadSchedule.from_constant_rates(
        Order2SymmetricTensor([-1, -1, -1, 0, 0, 0]),
        Order2SymmetricTensor.zero(),
        np.zeros(6),
    )
    models = [
        SmallStrainFFT(squeeze, end_time=0.002, constitutive_model=Elastic(STIFFNESS)),
        cracking(squeeze, Elastic(STIFFNESS), 1.0e-4, 0.5, end_time=0.002),
    ]
    results = [uniform_material([2, 2, 2]).run(model) for model in models]
    stresses = [r.extract("stress").components for r in results]
    assert np.allclose(*stresses)
    assert np.abs(results[1].extract("damage").components).max() < 1.0e-12


@pytest.mark.parametrize("make_model", [crystal, isotropic])
def test_tough_material_behaves_as_the_model_alone(make_model):
    material = polycrystal([6, 6, 6], 8)
    times = dict(end_time=0.004, initial_time_increment=0.001)
    models = [
        SmallStrainFFT(PULL, constitutive_model=make_model(), **times),
        cracking(PULL, make_model(), 1.0e12, 0.5, 1.0, **times),
    ]
    alone, tough = [material.run(m).extract("stress").components for m in models]
    assert np.allclose(tough, alone, atol=1.0e-3 * np.abs(alone).max())


# ------------------------------------------------------------------- cracks


def run_weak_plane(initial_time_increment, dimensions=(16, 4, 1), **kwargs):
    model = cracking(
        PULL,
        Elastic(STIFFNESS),
        "toughness",
        0.125,
        end_time=0.006,
        initial_time_increment=initial_time_increment,
    )
    return weak_plane_material(list(dimensions)).run(model, **kwargs)


def test_crack_opens_along_a_weak_plane_in_3d():
    material = run_weak_plane(2.5e-4, dimensions=(16, 6, 6))
    damage = material.extract("damage").components.reshape(16, 6, 6)
    assert np.all(damage[8] > 0.95)
    assert np.all(damage[[0, 1, 2, 3, 13, 14, 15]] < 0.3)
    assert mean_xx(material, "stress") < 0.05 * E * 0.006


def test_a_long_first_step_is_shortened_to_follow_the_damage():
    short = run_weak_plane(5.0e-5)
    long = run_weak_plane(0.006)
    damage = [m.extract("damage").components for m in (long, short)]
    assert np.allclose(*damage, atol=0.05)
    assert np.allclose(
        mean_xx(long, "stress"), mean_xx(short, "stress"), atol=0.01 * E * 0.006
    )


def test_damage_never_decreases_and_is_kept_at_output_times():
    pull_and_release = LoadSchedule.from_cyclic_strain(
        Order2SymmetricTensor([0.003, 0, 0, 0, 0, 0]),
        frequency=1.0,
        stress_mask=np.array([0, 1, 1, 1, 1, 1]),
    )
    model = cracking(
        pull_and_release,
        Elastic(STIFFNESS),
        "toughness",
        0.125,
        end_time=0.5,
        initial_time_increment=0.0125,
    )
    material = weak_plane_material([8, 4, 1]).run(
        model, output_times=np.linspace(0.05, 0.5, 10)
    )
    damage = material.extract("damage").components
    assert damage.shape == (32, 10)
    assert np.all(np.diff(damage, axis=1) >= 0.0)
    assert damage[:, -1].max() > 0.5


def test_crack_runs_through_a_crystal_plasticity_polycrystal():
    model = cracking(
        LoadSchedule.from_constant_rates(
            Order2SymmetricTensor([1, 0, 0, 0, 0, 0]),
            Order2SymmetricTensor.zero(),
            np.array([0, 1, 0, 1, 1, 1]),
        ),
        crystal(),
        toughness=0.5,
        length=0.1,
        plastic_fraction=1.0,
        threshold=8.0,
        end_time=0.018,
        initial_time_increment=5.0e-4,
    )
    times = np.arange(1, 37) * 5.0e-4
    material = polycrystal([20, 20, 1], 10).run(model, output_times=times)
    stress = mean_xx(material, "stress")
    damage = material.extract("damage").components[:, -1]
    assert stress[-1] < 0.6 * stress.max()
    assert damage.max() > 0.95
    assert np.mean(damage > 0.9) < 0.3  # a crack, not damage everywhere


# ---------------------------------------------------------- the two linear solvers


def test_preconditioned_solver_agrees_with_the_standard_one():
    rng = np.random.default_rng(0)
    load = PULL
    model = SmallStrainFFT(load)
    model._G_type = "staggered"
    model._dimensions = np.array([8, 6, 5])
    model._spacing = np.array([1.0, 1.0, 2.0])
    model._num_points = 8 * 6 * 5
    model._projection = model._get_projection_operator()
    softening = 10.0 ** (-3 * rng.random(model._num_points))
    tangent = Order4SymmetricTensor(
        softening[:, None, None] * STIFFNESS.components, "p"
    )
    target = Order2SymmetricTensor([100.0, 0, 0, 0, 0, 0])
    stress = Order2SymmetricTensor(50.0 * rng.random((model._num_points, 6)), "p")

    standard = model._get_fluctuation_strain(
        tangent,
        6 * model._num_points,
        model._apply_projection_tensor(target - stress),
        1.0e-11,
    )
    solver = GreenJacobiSolver(
        model._get_strain_operator(model._frequencies()),
        model._dimensions,
        load.stress_mask,
    )
    preconditioned = solver.solve(tangent, target - stress, 1.0e-10)
    assert np.allclose(
        preconditioned.components,
        standard.components,
        atol=1.0e-5 * np.abs(standard.components).max(),
    )


# ------------------------------------------------- heat, coupled by the same Coupled


def cosine_material(n=16):
    x = (np.arange(n) + 0.5) / n
    temperature = 100.0 * np.cos(2 * np.pi * x)
    material = uniform_material([n, 4, 4]).create_fields(
        {"initial_temperature": Scalar(np.repeat(temperature, 16), "p")}
    )
    return material, temperature


def decayed(temperature, conductivity, capacity, time_increment, steps, spacing):
    """A cosine after backward Euler steps of the finite differences on the grid."""
    n = len(temperature)
    eigenvalue = (2 - 2 * np.cos(2 * np.pi / n)) / spacing**2
    factor = 1 + time_increment * conductivity * eigenvalue / capacity
    return temperature / factor**steps


def test_heat_conduction_of_a_cosine():
    material, initial = cosine_material()
    model = Coupled(
        [HeatConduction(0.02, 2.0, "initial_temperature")],
        end_time=0.5,
        initial_time_increment=0.1,
    )
    result = material.run(model)
    expected = decayed(initial, 0.02, 2.0, 0.1, 5, 0.25)
    assert np.allclose(
        result.extract("temperature").components, np.repeat(expected, 16), atol=1.0e-6
    )


@pytest.mark.parametrize("heat_first", [False, True])
def test_thermal_stress_of_a_cooling_cosine(heat_first):
    expansion = 1.0e-5
    material, initial = cosine_material()
    elastic = Elastic(
        STIFFNESS, Order2SymmetricTensor([expansion] * 3 + [0.0] * 3)
    )
    no_load = LoadSchedule.from_constant_rates(
        Order2SymmetricTensor.zero(), Order2SymmetricTensor.zero(), np.ones(6)
    )
    models = [
        SmallStrainFFT(no_load, constitutive_model=elastic),
        HeatConduction(0.02, 2.0, "initial_temperature"),
    ]
    model = Coupled(
        models[::-1] if heat_first else models,
        end_time=0.5,
        initial_time_increment=0.1,
    )
    result = material.run(model)
    cooled = decayed(initial, 0.02, 2.0, 0.1, 5, 0.25) - initial
    # Free of mean stress, varying along x only: no stress across x, equal ones along it
    expected = np.zeros((len(cooled), 6))
    expected[:, 1:3] = (-E * expansion * cooled / (1 - NU))[:, None]
    stress = result.extract("stress").components
    assert np.allclose(stress, np.repeat(expected, 16, axis=0), atol=1.0e-3)


def test_temperature_given_twice_is_refused():
    history = TemperatureHistory(np.zeros((1, 2)), np.array([0.0, 1.0]))
    models = [
        SmallStrainFFT(
            PULL, constitutive_model=Elastic(STIFFNESS), temperature_history=history
        ),
        HeatConduction(1.0),
    ]
    with pytest.raises(ValueError, match="not both"):
        uniform_material([4, 4, 1]).run(Coupled(models))

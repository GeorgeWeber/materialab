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
from materialite.models.small_strain_fft import (
    Cracking,
    Elastic,
    ElasticViscoplastic,
    IsotropicElasticPlastic,
    LoadSchedule,
    SmallStrainFFT,
    perfect_plasticity,
    solve_field,
    voce,
)
from materialite.models.small_strain_fft.green_jacobi import GreenJacobiSolver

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
    model = SmallStrainFFT(
        PULL,
        end_time=times[-1],
        initial_time_increment=critical / 9,
        constitutive_model=Cracking(Elastic(STIFFNESS), toughness, length),
    )
    material = uniform_material([4, 4, 1]).run(model, output_times=times)

    damage = E * times**2 / (toughness / length + E * times**2)
    stress = ((1 - damage) ** 2 * (1 - 1.0e-3) + 1.0e-3) * E * times
    assert np.allclose(material.extract("damage").components[0], damage, atol=3.0e-3)
    assert np.allclose(mean_xx(material, "stress"), stress, rtol=5.0e-3)


def test_uniform_bar_with_plasticity_follows_the_exact_solution():
    toughness, length, beta, strain_yield = 40.0, 0.25, 0.5, 300.0 / E
    times = strain_yield * np.arange(1, 9) / 4  # one step ends at the yield point
    model = SmallStrainFFT(
        PULL,
        end_time=times[-1],
        initial_time_increment=strain_yield / 4,
        constitutive_model=Cracking(isotropic(), toughness, length, beta),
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
    results = [
        uniform_material([2, 2, 2]).run(
            SmallStrainFFT(squeeze, end_time=0.002, constitutive_model=model)
        )
        for model in [Elastic(STIFFNESS), Cracking(Elastic(STIFFNESS), 1.0e-4, 0.5)]
    ]
    stresses = [r.extract("stress").components for r in results]
    assert np.allclose(*stresses)
    assert np.abs(results[1].extract("damage").components).max() < 1.0e-12


@pytest.mark.parametrize("make_model", [crystal, isotropic])
def test_tough_material_behaves_as_the_model_alone(make_model):
    material = polycrystal([6, 6, 6], 8)
    results = [
        material.run(
            SmallStrainFFT(
                PULL,
                end_time=0.004,
                initial_time_increment=0.001,
                constitutive_model=model,
            ),
            global_tolerance=1.0e-5,
        )
        for model in [make_model(), Cracking(make_model(), 1.0e12, 0.5, 1.0)]
    ]
    alone, cracking = [r.extract("stress").components for r in results]
    assert np.allclose(cracking, alone, atol=1.0e-3 * np.abs(alone).max())


# ------------------------------------------------------------------- cracks


def run_weak_plane(initial_time_increment, dimensions=(16, 4, 1), **kwargs):
    model = SmallStrainFFT(
        PULL,
        end_time=0.006,
        initial_time_increment=initial_time_increment,
        constitutive_model=Cracking(Elastic(STIFFNESS), "toughness", 0.125),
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
    model = SmallStrainFFT(
        pull_and_release,
        end_time=0.5,
        initial_time_increment=0.0125,
        constitutive_model=Cracking(Elastic(STIFFNESS), "toughness", 0.125),
    )
    material = weak_plane_material([8, 4, 1]).run(
        model, output_times=np.linspace(0.05, 0.5, 10)
    )
    damage = material.extract("damage").components
    assert damage.shape == (32, 10)
    assert np.all(np.diff(damage, axis=1) >= 0.0)
    assert damage[:, -1].max() > 0.5


def test_crack_runs_through_a_crystal_plasticity_polycrystal():
    model = SmallStrainFFT(
        LoadSchedule.from_constant_rates(
            Order2SymmetricTensor([1, 0, 0, 0, 0, 0]),
            Order2SymmetricTensor.zero(),
            np.array([0, 1, 0, 1, 1, 1]),
        ),
        end_time=0.018,
        initial_time_increment=5.0e-4,
        constitutive_model=Cracking(
            crystal(), toughness=0.5, length=0.1, plastic_fraction=1.0, threshold=8.0
        ),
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


def test_cracking_needs_a_grid():
    with pytest.raises(ValueError, match="grid"):
        Cracking(Elastic(STIFFNESS), 1.0, 0.1).initialize(
            Orientation.identity().repeat(2)
        )

import warnings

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
    Coupled,
    Damage,
    FieldModel,
    HeatConduction,
    RecordedTemperature,
    solve_field,
)
from materialite.models.small_strain_fft import (
    Damageable,
    Elastic,
    Meltable,
    ElasticViscoplastic,
    IsotropicElasticPlastic,
    LoadSchedule,
    Multiphase,
    Nested,
    SmallStrainFFT,
    perfect_plasticity,
    voce,
)
from materialite.models.memory import forget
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


def test_a_damaged_crystal_lowers_all_but_the_pressure_on_a_shut_crack():
    stiffness = Order4SymmetricTensor.from_cubic_constants(243300, 156700, 117800)
    orientations = Orientation.random(2, rng=np.random.default_rng(0))
    turned = Elastic(stiffness).initialize(orientations)[0]
    model = Damageable(Elastic(stiffness))
    model.initialize(orientations)
    g = 0.4**2 * (1 - 1.0e-3) + 1.0e-3

    def stress_and_tangent(strain):
        model.receive({"damage": Scalar(np.full(2, 0.6), "p")})
        model.begin_step()
        stress, tangent, _ = model.calculate_stress_and_tangent(
            strain.repeat(2), Order2SymmetricTensor.zero().repeat(2), 1.0
        )
        return stress[0], tangent[0]

    squeeze = Order2SymmetricTensor([-1.0e-3, -1.0e-3, -1.0e-3, 0, 0, 0])
    shear = Order2SymmetricTensor([0, 0, 0, 1.0e-3, 0, 0])
    stretch = -1.0 * squeeze
    for strain, share in [(squeeze, 1.0), (shear, g), (stretch, g)]:
        stress, _ = stress_and_tangent(strain)
        assert np.allclose(stress.components, share * (turned @ strain).components)

    mixed = squeeze + shear  # the tangent is the derivative of the stress
    tangent = stress_and_tangent(mixed)[1].components
    step = 1.0e-7 * np.eye(6)
    differences = [
        stress_and_tangent(mixed + Order2SymmetricTensor(h))[0].components
        - stress_and_tangent(mixed - Order2SymmetricTensor(h))[0].components
        for h in step
    ]
    assert np.allclose(tangent, np.array(differences).T / 2.0e-7, atol=1.0e-2)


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


def test_a_pore_stores_nothing_and_does_not_disturb_the_rest():
    material = uniform_material([8, 8, 1])
    pore = np.zeros(64, dtype=bool)
    pore[[27, 28, 35, 36]] = True

    def phases():
        models = [Elastic(STIFFNESS), Elastic(0.0 * STIFFNESS)]
        return Multiphase(
            [0, 1], models, [np.flatnonzero(~pore), np.flatnonzero(pore)], 64
        )

    times = dict(end_time=0.001)
    alone = material.run(SmallStrainFFT(PULL, constitutive_model=phases(), **times))
    tough = material.run(cracking(PULL, phases(), 1.0e12, 0.5, **times))
    assert np.allclose(
        tough.extract("stress").components,
        alone.extract("stress").components,
        atol=1.0e-3 * E * 0.001,
    )


def test_no_crack_where_the_toughness_is_zero():
    x, y = np.indices((16, 8)).reshape(2, -1)
    empty = (x == 8) & (y < 3)
    toughness = np.where(empty, 0.0, np.where(x == 8, 0.2, 2.0))
    material = weak_plane_material((16, 8, 1)).create_fields(
        {"toughness": Scalar(toughness, "p")}
    )
    model = cracking(
        PULL,
        Elastic(STIFFNESS),
        "toughness",
        0.125,
        end_time=0.012,
        initial_time_increment=0.0005,
    )

    damage = material.run(model).extract("damage").components

    assert damage[(x == 8) & (y >= 3)].max() > 0.9
    assert np.all(damage[empty] == 0.0)


def test_each_phase_can_have_its_own_threshold():
    material = uniform_material([8, 4, 1]).create_fields(
        {"threshold": Scalar(np.repeat([0.0, 1.0e9], 16), "p")}
    )
    model = cracking(
        PULL, Elastic(STIFFNESS), 10.0, 0.5, threshold="threshold", end_time=0.002
    )
    damage = material.run(model).extract("damage").components
    assert damage[:16].min() > damage[16:].max()


# ----------------------------------------------------------------- the coupler


def test_an_idle_field_changes_nothing():
    material = polycrystal([6, 6, 6], 8)
    times = dict(end_time=0.004, initial_time_increment=0.001)
    alone = material.run(SmallStrainFFT(PULL, constitutive_model=crystal(), **times))
    with_heat = material.run(
        Coupled(
            [SmallStrainFFT(PULL, constitutive_model=crystal()), HeatConduction(1.0)],
            **times,
        )
    )
    assert np.array_equal(
        with_heat.extract("stress").components, alone.extract("stress").components
    )


def test_settings_of_the_models_are_given_to_run():
    material = uniform_material([4, 4, 1]).create_fields(
        {"other": Orientation.identity().repeat(16)}
    )
    model = cracking(PULL, Elastic(STIFFNESS), 1.0, 0.5, end_time=0.001)
    result = material.run(model, orientation_label="other", global_tolerance=1.0e-6)
    assert "damage" in result.get_fields()
    with pytest.raises(TypeError, match="global_tolerence"):
        material.run(model, global_tolerence=1.0e-6)


def test_a_model_without_its_partner_is_refused():
    model = Coupled(
        [
            SmallStrainFFT(PULL, constitutive_model=Elastic(STIFFNESS)),
            Damage(1.0, 0.5),
        ]
    )
    with pytest.raises(ValueError, match="driving_energy"):
        uniform_material([4, 4, 1]).run(model)


class Creeping:
    """A field that comes one fiftieth closer to 0.15 in each turn."""

    tolerances = {"value": 2.0e-3}

    def start(self, material):
        self.value = Scalar(np.zeros(material.num_points), "p")
        return {"value": self.value}

    def begin_step(self, time, time_increment, fields):
        pass

    def iterate(self, fields, settled):
        self.value = fields["value"] + 0.02 * (0.15 - fields["value"])
        return {"value": self.value}, True

    def accept(self):
        return np.inf

    def outputs(self, output_variables, final):
        return {"value": self.value}


def test_a_field_that_creeps_is_not_taken_as_settled():
    result = uniform_material([2, 2, 1]).run(Coupled([Creeping()]))
    assert np.allclose(result.extract("value").components, 0.15, atol=2.0e-3)


def test_damage_and_heat_together_in_any_order():
    material = weak_plane_material([16, 4, 1])
    expansion = Order2SymmetricTensor([1.0e-5] * 3 + [0.0] * 3)
    held = LoadSchedule.from_constant_rates(
        Order2SymmetricTensor.zero(),
        Order2SymmetricTensor.zero(),
        np.array([0, 1, 1, 1, 1, 1]),
    )
    results = []
    for order in (1, -1):
        models = [
            SmallStrainFFT(
                held, constitutive_model=Damageable(Elastic(STIFFNESS, expansion))
            ),
            Damage("toughness", 0.125),
            HeatConduction(1.0, source=-600.0),  # cooled while held in x
        ]
        model = Coupled(models[::order], end_time=1.0, initial_time_increment=0.05)
        results.append(material.run(model).extract("damage").components)
    assert results[0].max() > 0.95
    assert np.allclose(*results, atol=1.0e-3)


def test_field_without_a_source_is_zero():
    zero = solve_field(1.0, 1.0, 0.0, [8, 1, 1], [1, 1, 1], guess=np.arange(8.0))
    assert np.all(zero == 0.0)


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
        rounding_error=0.0,
    )
    solver = GreenJacobiSolver(
        model._get_strain_operator(model._frequencies()),
        model._dimensions,
        load.stress_basis,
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
    elastic = Elastic(STIFFNESS, Order2SymmetricTensor([expansion] * 3 + [0.0] * 3))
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


# ------------------------------------------- with pores, memory and error control


def test_no_crack_in_or_through_a_pore_given_by_the_field_solid():
    material = weak_plane_material((16, 8, 1))
    solid = np.ones(128)
    x, y = np.indices((16, 8)).reshape(2, -1)
    pore = (x == 8) & (y < 3)
    solid[pore] = 0.0
    solid[(x == 8) & (y == 3)] = 0.5
    material = material.create_fields({"solid": solid})
    model = cracking(
        PULL,
        Elastic(STIFFNESS),
        "toughness",
        0.125,
        end_time=0.012,
        initial_time_increment=0.0005,
    )

    result = material.run(model)

    damage = result.extract("damage").components
    assert damage[(x == 8) & (y > 3)].max() > 0.9
    assert np.all(damage[pore] == 0.0)
    assert np.all(result.extract("stress").components[pore] == 0.0)


def test_memory_with_heat_makes_two_runs_equal_one():
    material, _ = cosine_material(8)
    still = LoadSchedule.from_constant_rates(
        Order2SymmetricTensor.zero(), Order2SymmetricTensor.zero(), np.ones(6)
    )
    elastic = Elastic(STIFFNESS, Order2SymmetricTensor([1.0e-5] * 3 + [0.0] * 3))

    def heated(start, end_time):
        return Coupled(
            [
                HeatConduction(0.02, initial_temperature=start),
                SmallStrainFFT(still, constitutive_model=elastic),
            ],
            end_time=end_time,
            initial_time_increment=0.1,
        )

    whole = material.run(heated("initial_temperature", 0.4))
    half = material.run(heated("initial_temperature", 0.2), remember=True)
    halves = half.run(heated("temperature", 0.2))

    for label in ("temperature", "stress", "thermal_strain"):
        expected = whole.extract(label).components
        assert np.allclose(
            halves.extract(label).components,
            expected,
            atol=1.0e-3 * np.abs(expected).max(),
        )


def test_two_pulls_of_a_cracking_material_equal_one():
    toughness, length, beta, strain_yield = 40.0, 0.25, 0.5, 300.0 / E
    times = strain_yield * np.arange(1, 9) / 4

    def pull(start, end):
        return cracking(
            PULL,
            isotropic(),
            toughness,
            length,
            beta,
            start_time=start,
            end_time=end,
            initial_time_increment=strain_yield / 4,
        )

    material = uniform_material([4, 4, 1])
    whole = material.run(pull(0.0, times[-1]))
    half = material.run(pull(0.0, times[4]), remember=True)
    rest = half.run(pull(times[4], times[-1]))
    for label in ("stress", "damage"):
        expected = whole.extract(label).components
        atol = 1.0e-3 * np.abs(expected).max()
        assert np.allclose(rest.extract(label).components, expected, atol=atol)


def test_cracking_continues_what_the_model_alone_remembers():
    material = polycrystal([6, 6, 6], 8)
    z = LoadSchedule.from_constant_uniaxial_strain_rate(direction="z")

    def solver(model, start, end):
        return SmallStrainFFT(
            z,
            start_time=start,
            end_time=end,
            initial_time_increment=0.0005,
            constitutive_model=model,
        )

    deformed = material.run(solver(crystal(), 0.0, 0.004), remember=True)
    plain = deformed.run(solver(crystal(), 0.004, 0.005))
    # Too tough to crack: no damage, and no plastic work from before counts as new
    tough = deformed.run(
        cracking(
            z,
            crystal(),
            1.0e6,
            0.4,
            1.0,
            start_time=0.004,
            end_time=0.005,
            initial_time_increment=0.0005,
        )
    )
    assert np.allclose(
        tough.extract("stress").components,
        plain.extract("stress").components,
        atol=0.5,
    )
    assert tough.extract("damage").components.max() < 1.0e-4
    # And back: the model alone continues what cracked
    again = tough.run(solver(crystal(), 0.005, 0.006))
    expected = plain.run(solver(crystal(), 0.005, 0.006))
    assert np.allclose(
        again.extract("stress").components,
        expected.extract("stress").components,
        atol=0.5,
    )


def test_a_later_run_starts_from_the_damage_that_is_there():
    material = weak_plane_material([16, 4, 1])
    model = cracking(
        PULL,
        Elastic(STIFFNESS),
        "toughness",
        0.125,
        end_time=0.004,
        initial_time_increment=0.0005,
    )
    cracked = material.run(model)
    damage = cracked.extract("damage").components
    assert damage.max() > 0.5
    # Without any load the crack stays, whether or not Damage takes part
    zero = Order2SymmetricTensor.zero()
    still = LoadSchedule.from_constant_rates(zero, zero, np.ones(6))
    for model in (
        cracking(still, Elastic(STIFFNESS), "toughness", 0.125, end_time=0.001),
        SmallStrainFFT(still, constitutive_model=Damageable(Elastic(STIFFNESS))),
    ):
        again = cracked.remove_field("stress").remove_field("strain").run(model)
        if "damage" in again.get_fields():
            assert np.all(again.extract("damage").components >= damage - 1.0e-12)
    stiffness = cracked.run(
        SmallStrainFFT(
            PULL,
            constitutive_model=Damageable(Elastic(STIFFNESS)),
            end_time=0.0001,
        )
    )
    assert mean_xx(stiffness, "stress") < 0.5 * E * 0.0001


def test_cracking_with_properties_that_depend_on_temperature():
    expansion = Order2SymmetricTensor.zero()
    history = TemperatureHistory([800.0, 800.0], [0.0, 0.002])

    def stiffness_at(T):
        return STIFFNESS * (1.0 - (T - 293.15) / 2000.0)

    material = uniform_material([4, 4, 1])
    varying = Coupled(
        [
            SmallStrainFFT(
                PULL,
                constitutive_model=Damageable(Elastic(stiffness_at, expansion)),
                temperature_history=history,
            ),
            Damage(0.4, 0.25),
        ],
        end_time=0.002,
        initial_time_increment=0.00025,
    )
    constant = Coupled(
        [
            SmallStrainFFT(
                PULL,
                constitutive_model=Damageable(Elastic(stiffness_at(800.0), expansion)),
                temperature_history=history,
            ),
            Damage(0.4, 0.25),
        ],
        end_time=0.002,
        initial_time_increment=0.00025,
    )
    a, b = material.run(varying), material.run(constant)
    for label in ("stress", "damage"):
        assert np.allclose(
            a.extract(label).components, b.extract(label).components, rtol=1.0e-6
        )
    assert a.extract("damage").components.max() > 0.01


def test_stress_error_tolerance_needs_the_solver_alone():
    material, _ = cosine_material(8)
    together = Coupled(
        [
            HeatConduction(0.02, initial_temperature="initial_temperature"),
            SmallStrainFFT(PULL, constitutive_model=Elastic(STIFFNESS)),
        ],
        end_time=0.001,
    )
    with pytest.raises(ValueError, match="runs alone"):
        material.run(together, stress_error_tolerance=0.01)
    # Damage can't be undone step by step yet
    solver = SmallStrainFFT(PULL, constitutive_model=Damageable(Elastic(STIFFNESS)))
    with pytest.raises(ValueError, match="state_variables"):
        material.run(solver, stress_error_tolerance=0.01)


# ------------------------------------------- continuing what cracked, harder cases


def damaged_pull(model, start, end, toughness=1.0e6, beta=1.0):
    return cracking(
        PULL,
        model,
        toughness,
        0.5,
        beta,
        start_time=start,
        end_time=end,
        initial_time_increment=300.0 / E / 4,
    )


def test_wrapper_state_is_found_when_the_models_change_width():
    strain = 300.0 / E
    material = uniform_material([4, 4, 4])
    both = Multiphase(
        ["a", "b"], [isotropic(), crystal()], [np.arange(60), np.arange(60, 64)], 64
    )
    history = material.run(damaged_pull(isotropic(), 0.0, 3 * strain), remember=True)
    same = history.run(damaged_pull(isotropic(), 3 * strain, 3.25 * strain))
    with pytest.warns(UserWarning, match="new crystal or constitutive model"):
        changed = history.run(damaged_pull(both, 3 * strain, 3.25 * strain))
    # The energy history of the points that did not change is still theirs. It is the
    # first of the 14 columns that Damageable adds at the end of the memory
    expected, got = (m.extract("memory").components[:60, -14] for m in (same, changed))
    assert np.all(expected > 0)
    assert np.allclose(got, expected, rtol=0.5)


def test_melting_closes_cracks():
    expansion = Order2SymmetricTensor([1.0e-5] * 3 + [0.0] * 3)
    material = uniform_material([4, 4, 1])
    cracked = material.run(
        damaged_pull(Elastic(STIFFNESS, expansion), 0.0, 3.0e-3, toughness=0.6),
        remember=True,
    )
    assert cracked.extract("damage").components.min() > 0.1
    forgotten = forget(cracked, np.arange(8), melted=True)
    damage = forgotten.extract("damage").components
    assert np.all(damage[:8] == 0.0) and np.all(damage[8:] > 0.1)
    # New crystals that did not melt stay cracked
    assert np.all(forget(cracked, np.arange(8)).extract("damage").components > 0.1)

    zero = Order2SymmetricTensor.zero()
    melt = SmallStrainFFT(
        LoadSchedule.from_constant_rates(zero, zero, np.ones(6)),
        temperature_history=TemperatureHistory([300.0, 1800.0, 300.0], [0, 1, 2]),
        constitutive_model=Meltable(Elastic(STIFFNESS, expansion), 1600.0),
        end_time=2.0,
        initial_time_increment=0.1,
    )
    with pytest.warns(UserWarning, match="This Material is cracked"):
        frozen = cracked.run(melt)
    assert np.all(frozen.extract("damage").components == 0.0)


def test_a_model_that_does_not_feel_cracks_warns():
    cracked = uniform_material([4, 4, 1]).run(
        damaged_pull(Elastic(STIFFNESS), 0.0, 3.0e-3, toughness=0.6), remember=True
    )
    with pytest.warns(UserWarning, match="This Material is cracked"):
        cracked.run(SmallStrainFFT(PULL, constitutive_model=Elastic(STIFFNESS)))


def test_damage_inside_a_point_is_refused():
    inside = uniform_material([2, 2, 2])
    with pytest.raises(NotImplementedError, match="inside a point"):
        Nested(inside, Damageable(Elastic(STIFFNESS)))


def test_a_field_the_stress_does_not_use_costs_no_solves(monkeypatch):
    class Creeping:
        """A field that is still moving for many turns and that no one else reads."""

        tolerances = {"creeping": 1.0e-6}

        def start(self, material):
            self._value = np.zeros(material.num_points)
            return {"creeping": Scalar(self._value, "p")}

        def begin_step(self, time, time_increment, fields):
            self._value = fields["creeping"].components

        def iterate(self, fields, settled):
            old = fields["creeping"].components
            return {"creeping": Scalar(0.5 * (old + 1.0), "p")}, True

        def accept(self):
            return 1.0

        def outputs(self, output_variables, final):
            return {}

    solves = []
    solve = SmallStrainFFT._get_fluctuation_strain
    monkeypatch.setattr(
        SmallStrainFFT,
        "_get_fluctuation_strain",
        lambda *args: solves.append(1) or solve(*args),
    )
    material = polycrystal([8, 8, 1], 4)
    solver = SmallStrainFFT(PULL, constitutive_model=Elastic(STIFFNESS))
    time = dict(end_time=0.002, initial_time_increment=0.001)

    alone = material.run(Coupled([solver], **time))
    num_alone = len(solves)
    together = material.run(Coupled([solver, Creeping()], **time))

    assert len(solves) == 2 * num_alone
    assert np.array_equal(
        together.extract("stress").components, alone.extract("stress").components
    )


def test_warning_if_a_model_has_an_end_time_that_coupled_ignores():
    solver = SmallStrainFFT(PULL, end_time=0.002, constitutive_model=Elastic(STIFFNESS))
    with pytest.warns(UserWarning, match="Coupled runs to its own end_time, 1,"):
        Coupled([solver])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        Coupled([solver], end_time=0.001 + 0.001)


def test_heat_conduction_runs_alone_with_its_own_times():
    material, initial = cosine_material()
    model = HeatConduction(
        0.02,
        2.0,
        "initial_temperature",
        end_time=0.5,
        initial_time_increment=0.1,
    )
    result = material.run(model)
    expected = decayed(initial, 0.02, 2.0, 0.1, 5, 0.25)
    assert np.allclose(
        result.extract("temperature").components, np.repeat(expected, 16), atol=1.0e-6
    )


def test_heat_conduction_starts_from_the_temperature_that_is_there():
    material = uniform_material([4, 4, 4]).create_fields(
        {"temperature": Scalar(np.full(64, 800.0), "p")}
    )
    result = material.run(HeatConduction(1.0))

    assert np.allclose(result.extract("temperature").components, 800.0)


def test_damage_of_the_size_of_rounding_is_not_in_the_way():
    # Such as a run at almost no load leaves behind
    material = uniform_material([2, 2, 2])
    noise = material.create_fields({"damage": Scalar(np.full(8, 1.0e-30), "p")})
    pulls = [
        m.run(
            cracking(PULL, Elastic(STIFFNESS), 1.0, 2.0, end_time=2.0e-3,
                     initial_time_increment=1.0e-4)  # fmt: skip
        )
        for m in (material, noise)
    ]
    np.testing.assert_allclose(
        *(p.extract("damage").components for p in pulls), rtol=1e-6
    )


# ------------------------------------------------------- a toughness that is a function


def test_a_toughness_function_that_gives_a_field_is_that_field():
    strain = np.sqrt(0.2 / (3 * E * 0.125))
    times = 3 * strain * np.arange(1, 5) / 4
    material = weak_plane_material([16, 2, 1])
    results = [
        material.run(
            cracking(
                PULL,
                Elastic(STIFFNESS),
                toughness,
                0.125,
                end_time=times[-1],
                initial_time_increment=strain / 10,
            ),
            output_times=times,
        )
        for toughness in ("toughness", lambda fields: fields["toughness"])
    ]
    assert results[0].extract("damage").components.max() > 0.9
    np.testing.assert_allclose(
        results[1].extract("damage").components,
        results[0].extract("damage").components,
        rtol=1e-12,
    )


class Cooling:
    """The temperature of every point, from 1900 K to where it ends."""

    def __init__(self, end):
        self.end = end

    def get_temperatures(self, material):
        for time, temperature in [(0.0, 300.0), (1.0, 1900.0), (2.0, self.end)]:
            yield time, np.full(material.num_points, temperature)


def test_metal_that_cools_cracks_as_its_toughness_and_liquid_say():
    # A bar held at both ends, born at 1600 K. Its damage has a closed form
    expansion, melting, end, length = 1.5e-5, 1600.0, 1550.0, 1.0
    liquid_fraction = 0.25  # at 1550 K
    energy = (1 - liquid_fraction) * (E * expansion * (melting - end)) ** 2 / (2 * E)
    strongest = 2 * energy * length  # the toughness at which damage would be 1/2

    def toughness(fields):
        return strongest * (1.0 - fields["liquid"].components) / 0.75

    elastic = IsotropicElasticPlastic(
        E,
        MU,
        1.0e9,
        perfect_plasticity,
        {},
        thermal_expansion_coefficients=Order2SymmetricTensor(
            [expansion] * 3 + [0, 0, 0]
        ),
    )
    zero = Order2SymmetricTensor.zero()
    held = LoadSchedule.from_constant_rates(zero, zero, np.array([1, 1, 0, 1, 1, 1]))
    model = Damageable(
        Meltable(
            elastic,
            melting,
            liquid_fraction=lambda T: float(np.interp(T, [1500, melting], [0, 0.5])),
        ),
        residual_stiffness=0.0,
    )
    material = uniform_material([2, 2, 2]).run(
        Coupled(
            [
                RecordedTemperature(Cooling(end)),
                SmallStrainFFT(held, constitutive_model=model),
                Damage(toughness, length),
            ],
            end_time=2.0,
            initial_time_increment=0.02,
        )
    )
    np.testing.assert_allclose(material.extract("damage").components, 0.5, rtol=1e-3)
    np.testing.assert_allclose(
        material.extract("stress").components[:, 2],
        0.25 * 0.75 * E * expansion * (melting - end),
        rtol=1e-3,
    )


def test_a_toughness_can_follow_the_field_of_another_model():
    # Hydrogen that halves the toughness, from a field model beside the crack
    strain = np.sqrt(0.2 / (3 * E * 0.125))
    material = uniform_material([4, 4, 1])
    times = 2 * strain * np.arange(1, 4) / 3
    plain = cracking(
        PULL,
        Elastic(STIFFNESS),
        0.3,
        0.125,
        end_time=times[-1],
        initial_time_increment=strain / 5,
    )
    weakened = cracking(
        PULL,
        Elastic(STIFFNESS),
        lambda fields: 0.6 / (1.0 + fields["hydrogen"].components),
        0.125,
        end_time=times[-1],
        initial_time_increment=strain / 5,
    )
    weakened.models.insert(0, FieldModel("hydrogen", 1.0, initial=1.0))
    results = [material.run(model, output_times=times) for model in (plain, weakened)]
    np.testing.assert_allclose(
        results[1].extract("damage").components,
        results[0].extract("damage").components,
        rtol=1e-6,
    )


def test_damage_in_partly_liquid_metal_counts_towards_the_step_limit():
    damage = Damage(1.0, 0.5)
    kept = {"damage": Scalar(np.zeros(2), "p"), "liquid": Scalar([0.5, 1.0], "p")}
    grown = {"damage": Scalar([0.5, 0.5], "p")}
    np.testing.assert_allclose(damage.change(grown, kept)["damage"], [0.5, 0.0])


def test_a_toughness_function_leaves_pores_alone():
    strain = np.sqrt(0.2 / (3 * E * 0.125))
    solid = np.ones(16)
    solid[5] = 0.0
    material = uniform_material([4, 4, 1]).create_fields({"solid": solid})
    results = [
        material.run(
            cracking(
                PULL,
                Elastic(STIFFNESS),
                toughness,
                0.125,
                end_time=2 * strain,
                initial_time_increment=strain / 5,
            )
        )
        .extract("damage")
        .components
        for toughness in (0.3, lambda fields: 0.3)
    ]
    assert results[1][5] == 0 and results[1].max() > 0.1
    np.testing.assert_allclose(results[1], results[0], rtol=1e-12)


def test_a_toughness_that_reads_a_temperature_that_stays_says_so():
    material = uniform_material([2, 2, 2])
    material = material.create_uniform_field("temperature", 300.0)
    model = cracking(
        PULL,
        Elastic(STIFFNESS),
        lambda fields: 1.0 + 0.0 * fields["temperature"],
        0.5,
        end_time=1.0e-4,
    )
    with pytest.warns(UserWarning, match="stays as it is"):
        material.run(model)


def test_a_toughness_function_must_be_positive_where_there_is_metal():
    model = cracking(PULL, Elastic(STIFFNESS), lambda fields: 0.0, 0.5, end_time=0.001)
    with pytest.raises(ValueError, match="positive"):
        uniform_material([2, 2, 2]).run(model)

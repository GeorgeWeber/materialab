import numpy as np
import pytest

from materialite import (
    Material,
    Order2SymmetricTensor,
    Order4SymmetricTensor,
    Orientation,
    Scalar,
)
from materialite.models import Coupled, FieldModel, HeatConduction, solve_field
from materialite.models.small_strain_fft import Elastic, LoadSchedule, SmallStrainFFT

TILTED = np.array([[2.0, 0.7, 0.3], [0.7, 1.5, -0.4], [0.3, -0.4, 1.0]])


def tensor(matrix, dims=None):
    return Order2SymmetricTensor.from_cartesian(np.asarray(matrix), dims)


def line(n):
    return Material(dimensions=[n, 1, 1], spacing=[1 / n] * 3)


def x_of(material):
    return np.arange(material.num_points) / material.num_points


def values(material, label):
    return material.extract(label).components


# ------------------------------------------------------------------- the equation


@pytest.mark.parametrize("grid", [(4, 3, 2), (5, 4, 1)])
def test_tensors_and_potential_against_a_dense_assembly(grid):
    # The operator, assembled from its energy: an eighth of g . K g for each of the
    # eight choices of sides of the gradient g at each point
    rng = np.random.default_rng(0)
    spacing = (0.5, 0.2, 0.3)
    num_points = np.prod(grid)
    half = rng.random((num_points, 3, 3)) - 0.5
    conductivity = half @ np.swapaxes(half, 1, 2) + 0.05 * np.eye(3)
    conductivity[[1, 7]] = 0.0  # nothing flows into such a point
    potential = rng.random(num_points) * 3
    reaction, source = rng.random((2, num_points)) + 0.1

    index = np.arange(num_points).reshape(grid)
    position = np.stack(np.unravel_index(np.arange(num_points), grid), 1)
    weight = np.exp(-potential)
    bernoulli = lambda x: 1.0 if x == 0 else x / np.expm1(x)
    matrix = np.diag(reaction * weight)
    for i in range(num_points):
        for sides in np.ndindex(2, 2, 2):
            gradient = np.zeros((3, num_points))
            for axis in (a for a in range(3) if grid[a] > 1):
                step = 1 if sides[axis] else -1
                there = position[i].copy()
                there[axis] = (there[axis] + step) % grid[axis]
                j = index[tuple(there)]
                k_i, k_j = conductivity[i, axis, axis], conductivity[j, axis, axis]
                share = 2 * k_j / (k_i + k_j) if k_i + k_j > 0 else 0.0
                share *= np.sqrt(bernoulli(potential[j] - potential[i]))
                gradient[axis, j] += step * share / spacing[axis]
                gradient[axis, i] -= step * share / spacing[axis]
            matrix += gradient.T @ (weight[i] * conductivity[i]) @ gradient / 8
    expected = weight * np.linalg.solve(matrix, source)

    solution = solve_field(
        reaction,
        tensor(conductivity, "p"),
        source,
        grid,
        spacing,
        tolerance=1.0e-12,
        potential=potential,
    )

    assert np.allclose(solution, expected, rtol=1.0e-8)
    assert np.isclose(solution @ reaction, source.sum())  # nothing is lost


def test_a_field_rests_at_exp_of_minus_its_potential_on_a_coarse_grid():
    material = line(12)
    x = x_of(material)
    potential = 2 * np.cos(2 * np.pi * x) + np.sin(4 * np.pi * x)
    material = material.create_fields(
        {
            "potential": Scalar(potential, "p"),
            "diffusivity": Scalar(1 + 0.8 * np.sin(2 * np.pi * x), "p"),
        }
    )
    solute = FieldModel(
        "solute",
        "diffusivity",
        potential="potential",
        initial=1.0,
        end_time=20.0,
        initial_time_increment=0.5,
    )

    c = values(material.run(solute), "solute")

    expected = np.exp(-potential) / np.exp(-potential).mean()
    assert expected.max() > 50 * expected.min()
    assert np.allclose(c, expected, rtol=1.0e-6)
    assert np.isclose(c.mean(), 1.0)


def test_a_wave_decays_as_the_continuum_says_in_a_tilted_tensor():
    k = 2 * np.pi * np.array([1, 1, -1])
    duration, steps = 0.005, 50
    expected = (1 + k @ TILTED @ k * duration / steps) ** -steps
    errors = []
    for n in (8, 16):
        material = Material(dimensions=[n] * 3, spacing=[1 / n] * 3)
        wave = np.cos(k @ (np.indices((n, n, n)).reshape(3, -1) / n))
        material = material.create_fields({"u": Scalar(wave, "p")})
        model = FieldModel(
            "u",
            tensor(TILTED),
            end_time=duration,
            initial_time_increment=duration / steps,
        )
        amplitude = values(material.run(model), "u") @ wave / (wave @ wave)
        errors.append(abs(amplitude - expected))

    assert errors[1] < 0.03 * expected
    assert errors[0] > 3.5 * errors[1]  # second order in the spacing


def test_a_tensor_is_a_property_of_the_crystal_unless_it_is_a_field():
    rng = np.random.default_rng(1)
    material = Material(dimensions=[8, 8, 1], spacing=[1 / 8] * 3)
    material = material.create_voronoi(
        5, label="grain", rng=rng
    ).assign_random_orientations(region_label="grain", rng=rng)
    crystal = tensor(np.diag([1.0, 1.0, 0.1]))
    material = material.create_fields(
        {
            "u": Scalar(rng.random(64), "p"),
            "turned": crystal.rotate(material.extract("orientation")),
            "unturned": crystal.repeat(64),
        }
    )

    def run(conductivity):
        model = FieldModel("u", conductivity, end_time=0.01)
        return values(material.run(model), "u")

    given = run(crystal)

    assert np.allclose(given, run("turned"))
    assert np.allclose(given, run(lambda fields: crystal))
    assert np.allclose(given, run(crystal.repeat(64)))
    assert not np.allclose(given, run("unturned"), atol=1.0e-3)


def test_a_conductivity_that_depends_on_the_field():
    # u - d/dx((1 + u^2) du/dx) = f has the solution u = sin(2 pi x)
    errors = []
    for n in (32, 64):
        material = line(n)
        angle = 2 * np.pi * x_of(material)
        u, du, k = np.sin(angle), 2 * np.pi * np.cos(angle), 2 * np.pi
        source = u - (2 * u * du * du - (1 + u**2) * k**2 * u)
        material = material.create_fields({"f": Scalar(source, "p")})
        model = FieldModel(
            "u",
            lambda fields: 1 + fields["u"] * fields["u"],
            capacity=0.0,
            source=lambda fields: fields["f"] - fields["u"],
        )
        errors.append(np.abs(values(material.run(model), "u") - u).max())

    assert errors[1] < 0.01
    assert errors[0] > 3.5 * errors[1]


def test_two_small_fields_that_annihilate_follow_the_exact_solution():
    # dc/dt = G - K c c', both from zero: c = sqrt(G/K) tanh(sqrt(G K) t). The values
    # are far below any fixed tolerance
    made, rate = 1.0e-3, 5.0e3

    def defect(name, other, diffusivity):
        return FieldModel(
            name,
            diffusivity,
            source=lambda fields: made - rate * fields[name] * fields[other],
        )

    material = line(2).run(
        Coupled(
            [defect("v", "i", 0.01), defect("i", "v", 1.0)],
            end_time=1.0,
            initial_time_increment=0.0125,
        )
    )

    expected = np.sqrt(made / rate) * np.tanh(np.sqrt(made * rate))
    assert np.allclose(values(material, "v"), expected, rtol=3.0e-3)
    assert np.allclose(values(material, "i"), values(material, "v"), rtol=1.0e-4)


def test_anisotropic_defects_make_a_grain_grow():
    # Interstitials that move faster in the basal plane feed the walls normal to it,
    # vacancies the basal walls: irradiation growth (Woo, J. Nucl. Mater. 1988, 159:237)
    n = 16
    i, j = np.indices((n, n))
    walls = ((i == 0) | (j == 0)).ravel()
    c_along_y = Orientation(np.array([[1.0, 0, 0], [0, 0, 1.0], [0, -1.0, 0]]))
    material = Material(dimensions=[n, n, 1], spacing=[1 / n] * 3)
    material = material.create_uniform_field("orientation", c_along_y)
    material = material.create_fields({"sink": Scalar(1.0e4 * walls, "p")})

    def defect(name, other, diffusivity):
        return FieldModel(
            name,
            tensor(diffusivity),
            source=lambda f: 1.0e-3 - 5.0e3 * f[name] * f[other] - f["sink"] * f[name],
        )

    material = material.run(
        Coupled(
            [
                defect("v", "i", 0.01 * np.eye(3)),
                defect("i", "v", np.diag([1.0, 1.0, 1 / 3])),
            ],
            end_time=100.0,
            initial_time_increment=5.0,
        )
    )

    gained = (1.0e4 * walls * (values(material, "i") - values(material, "v"))).reshape(
        n, n
    )
    normal_to_a, normal_to_c = gained[0, 1:].sum(), gained[1:, 0].sum()
    assert normal_to_a > 0.01
    assert normal_to_c < -0.01
    assert abs(gained.sum()) < 1.0e-3 * normal_to_a


def test_a_solute_gathers_where_a_loaded_polycrystal_is_stretched():
    rng = np.random.default_rng(3)
    material = Material(dimensions=[16, 16, 1], spacing=[1 / 16] * 3)
    material = material.create_voronoi(
        6, label="grain", rng=rng
    ).assign_random_orientations(region_label="grain", rng=rng)
    stiffness = Order4SymmetricTensor.from_cubic_constants(243300, 156700, 117800)
    load = LoadSchedule.from_constant_uniaxial_strain_rate(direction="x")

    def pull(fields):
        return -2000.0 * fields["stress"].trace / 3 / (8314.0 * 300.0)

    loaded = material.run(
        Coupled(
            [
                SmallStrainFFT(load, constitutive_model=Elastic(stiffness)),
                FieldModel("hydrogen", 0.05, potential=pull, initial=1.0),
            ],
            end_time=0.004,
            initial_time_increment=0.001,
        )
    )
    # held there, it settles on the stress that is left on the Material
    rested = loaded.run(
        FieldModel(
            "hydrogen",
            0.05,
            potential=pull,
            end_time=10.0,
            initial_time_increment=0.5,
        )
    )

    stretch = loaded.extract("stress").trace.components
    hydrogen = values(loaded, "hydrogen")
    assert np.isclose(hydrogen.mean(), 1.0)
    assert np.corrcoef(stretch, hydrogen)[0, 1] > 0.5
    expected = np.exp(-pull({"stress": loaded.extract("stress")}).components)
    assert np.allclose(
        values(rested, "hydrogen"), expected / expected.mean(), rtol=1.0e-5
    )


# ------------------------------------------------------------------------- its use


def test_fields_that_push_each_other_hard_are_solved_in_shorter_steps():
    # Heating that falls as the stress grows compressive. Turn by turn, the long step
    # grows without limit, so the run has to shorten it and forget what it tried
    rng = np.random.default_rng(3)
    material = (
        Material(dimensions=[8, 8, 1], spacing=[1 / 8] * 3)
        .create_voronoi(4, label="grain", rng=rng)
        .assign_random_orientations(region_label="grain", rng=rng)
    )
    material = material.create_fields(
        {"q": Scalar(1.0e4 * rng.random(material.num_points), "p")}
    )
    model = Elastic(
        Order4SymmetricTensor.from_cubic_constants(243300, 156700, 117800),
        tensor(1.0e-5 * np.eye(3)),
    )
    load_schedule = LoadSchedule.from_constant_uniaxial_strain_rate(direction="x")

    def heating(fields):
        return fields["q"] + 1.0e3 * fields["stress"].trace

    def temperature(time_increment):
        solver = SmallStrainFFT(load_schedule, constitutive_model=model)
        heat = HeatConduction(1.0, initial_temperature=300.0, source=heating)
        coupled = Coupled(
            [solver, heat], end_time=0.002, initial_time_increment=time_increment
        )
        return values(material.run(coupled), "temperature")

    np.testing.assert_allclose(temperature(1.0e-3), temperature(6.25e-5), rtol=1e-4)


def test_heat_conduction_is_a_field_model():
    material = line(16)
    material = material.create_fields({"T0": Scalar(x_of(material), "p")})
    time = dict(end_time=0.01, initial_time_increment=0.001)

    heat = material.run(Coupled([HeatConduction(0.5, 2.0, "T0", 3.0)], **time))
    field = material.run(FieldModel("temperature", 0.5, 2.0, 3.0, initial="T0", **time))

    assert np.allclose(values(heat, "temperature"), values(field, "temperature"))


def test_two_runs_equal_one():
    material = line(16)
    material = material.create_fields({"u": Scalar(x_of(material), "p")})
    model = lambda end: FieldModel("u", 0.1, end_time=end, initial_time_increment=0.01)

    whole = material.run(model(0.1))
    halves = material.run(model(0.05)).run(model(0.05))

    assert np.allclose(values(whole, "u"), values(halves, "u"))


def test_output_times_give_the_field_in_time():
    material = line(8).create_fields({"u": Scalar(np.arange(8.0), "p")})
    model = FieldModel("u", 0.1, end_time=0.1, initial_time_increment=0.05)

    result = material.run(model, output_times=[0.05, 0.1])

    assert values(result, "u").shape == (8, 2)
    # a later run starts from the last
    assert np.allclose(
        values(result.run(FieldModel("u", 0.0, end_time=0.1)), "u"),
        values(result, "u")[:, -1],
    )


def test_a_field_stays_in_its_bounds():
    material = line(4).create_fields({"push": Scalar([5.0, -5.0, 0.2, 0.0], "p")})
    model = FieldModel("d", 0.0, source="push", initial=0.5, bounds=(0.0, 1.0))

    d = values(material.run(model), "d")

    assert np.allclose(d, [1.0, 0.0, 0.7, 0.5])


@pytest.mark.parametrize("rate", [10.0, 1000.0])
def test_fields_that_exchange_quickly_keep_their_total(rate):
    # Taken in turns, each turn moves them only a little towards each other
    def side(name, other, initial):
        return FieldModel(
            name,
            0.0,
            source=lambda fields: rate * (fields[other] - fields[name]),
            initial=initial,
        )

    material = line(2).run(
        Coupled(
            [side("a", "b", 1.0), side("b", "a", 0.0)],
            end_time=1.0,
            initial_time_increment=0.1,
        )
    )

    total = values(material, "a") + values(material, "b")
    assert np.allclose(total, 1.0, rtol=1.0e-4)
    assert np.allclose(values(material, "a"), 0.5, atol=0.04)


def test_a_small_change_of_a_large_value_is_not_lost():
    model = FieldModel(
        "temperature",
        1.0,
        source=2.0e-3,
        initial=300.0,
        initial_time_increment=1.0e-2,
    )

    temperature = values(line(4).run(model), "temperature")

    assert np.allclose(temperature - 300.0, 2.0e-3, rtol=1.0e-3)


def test_a_function_can_use_a_field_in_time():
    material = line(8).create_fields({"u": Scalar(np.arange(8.0), "p")})
    first = FieldModel("u", 0.1, end_time=0.1, initial_time_increment=0.05)
    material = material.run(first, output_times=[0.05, 0.1])
    model = FieldModel("v", 0.0, source=lambda fields: fields["u"] * 1.0, end_time=1.0)

    v = values(material.run(model), "v")

    assert np.allclose(v, values(material, "u")[:, -1])


@pytest.mark.parametrize(
    "model, message",
    [
        (FieldModel("u", -1.0), "can't be negative"),
        (FieldModel("u", tensor(np.diag([1.0, 1.0, -1.0]))), "negative eigenvalues"),
        (FieldModel("u", 1.0, capacity=0.0), "nothing fixes"),
        (FieldModel("u", 1.0, potential=lambda f: 100 * f["x"]), "vary by more"),
        (FieldModel("u", 1.0, source=np.nan), "not numbers"),
    ],
)
def test_what_can_not_be_solved_is_refused(model, message):
    with pytest.raises(ValueError, match=message):
        line(4).run(model)


def test_an_unknown_field_is_named():
    with pytest.raises(KeyError, match="stress"):
        line(4).run(FieldModel("u", 1.0, potential=lambda f: f["stress"].trace))

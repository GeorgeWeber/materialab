import numpy as np
import pytest
from numpy.testing import assert_allclose

from materialite import (
    Material,
    Order2SymmetricTensor,
    Order4SymmetricTensor,
    Scalar,
    SlipSystem,
    Vector,
)
from materialite.models.small_strain_fft import (
    Elastic,
    ElasticViscoplastic,
    FlowModel,
    LoadSchedule,
    Meltable,
    Multiphase,
    SmallStrainFFT,
    TemperatureHistory,
    perfect_plasticity,
    voce,
)
from materialite.models.small_strain_fft.lattice_bending import lattice_bending
from materialite.tensor import Order2Tensor, Orientation

BURGERS = 2.56e-4  # um


def single_slip_distortion(slip, direction=0, normal=1):
    distortion = np.zeros((slip.size, 3, 3))
    distortion[:, direction, normal] = slip.ravel()
    return Order2Tensor(distortion, "p")


@pytest.mark.parametrize("varying_along, bends", [(0, True), (2, True), (1, False)])
def test_only_slip_varying_in_the_slip_plane_bends_the_lattice(varying_along, bends):
    length = 16.0

    def bending_and_exact(points):
        dimensions, spacing = [1, 1, 1], [length / points] * 3
        dimensions[varying_along] = points
        x = np.indices(dimensions)[varying_along] * length / points
        distortion = single_slip_distortion(np.sin(2 * np.pi * x / length + 0.1))
        exact = np.abs(
            2 * np.pi / length * np.cos(2 * np.pi * x / length + 0.1)
        ).ravel()
        return lattice_bending(distortion, dimensions, spacing), exact

    errors = []
    for points in (32, 64):
        bending, exact = bending_and_exact(points)
        if not bends:
            assert_allclose(bending, 0.0, atol=1e-14)
            return
        errors.append(abs(bending.mean() / exact.mean() - 1))

    # upwind differences are first order
    assert errors[0] < 0.1
    assert errors[1] < 0.6 * errors[0]


@pytest.mark.parametrize("points_across", [0.0, 0.5, 1.1, 1.5, 2.4, 4.0, 9.46])
def test_a_jump_keeps_its_burgers_vector_on_any_grid(points_across):
    # points_across: the shortest distance, in units of the spacing. The two jumps are
    # more than twice that apart.
    for points in (40, 64):
        spacing = [10.0 / points, 1.0, 1.0]
        slip = (np.arange(points) < points // 2).astype(float)
        distortion = single_slip_distortion(slip)

        bending = lattice_bending(
            distortion, [points, 1, 1], spacing, points_across * spacing[0]
        )

        # two jumps of one, so the line across them collects two
        assert_allclose(bending.sum() * spacing[0], 2.0)


@pytest.mark.parametrize("points_across", [0.0, 1.5, 4.0])
@pytest.mark.parametrize("low, high", [(-1.0, 1.0), (-0.3, 1.0), (0.2, 1.0)])
@pytest.mark.parametrize("axis", [0, 1, 2])
def test_a_jump_is_counted_once_whatever_its_sign(axis, low, high, points_across):
    dimensions = [1, 1, 1]
    dimensions[axis] = 40
    values = np.where(np.arange(40) < 20, low, high)
    for profile in (values, values[::-1]):
        distortion = single_slip_distortion(profile.copy(), normal=(axis + 1) % 3)

        bending = lattice_bending(distortion, dimensions, [1, 1, 1], points_across)

        assert_allclose(bending.sum(), 2 * (high - low))


# Normals of interfaces that the grid holds without jags
PLANES = [(1, 0, 0), (1, 1, 0), (0, 1, -1), (1, 1, 1), (1, -1, 1)]


@pytest.mark.parametrize("points_across", [0.0, 2.4])
@pytest.mark.parametrize("plane", PLANES)
def test_a_compatible_jump_holds_no_dislocations(plane, points_across):
    n = 16
    x = np.indices((n, n, n))
    beyond = np.tensordot(plane, x, 1) % n < n // 2
    normal = np.array(plane) / np.linalg.norm(plane)
    rng = np.random.default_rng(0)
    for _ in range(3):
        background = rng.uniform(-1, 1, (3, 3))
        jump = np.outer(rng.uniform(-1, 1, 3), normal)
        distortion = Order2Tensor(background + beyond.reshape(-1, 1, 1) * jump, "p")

        bending = lattice_bending(distortion, [n, n, n], [1, 1, 1], points_across)

        assert_allclose(bending, 0.0, atol=1e-12)


@pytest.mark.parametrize("plane", PLANES)
def test_an_incompatible_jump_has_its_burgers_vector_on_any_background(plane):
    n = 16
    x = np.indices((n, n, n))
    beyond = np.tensordot(plane, x, 1) % n < n // 2
    normal = np.array(plane) / np.linalg.norm(plane)
    across = np.cross(normal, [0.3, 0.5, 0.7])
    across /= np.linalg.norm(across)
    rng = np.random.default_rng(1)
    for _ in range(3):
        background = rng.uniform(-1, 1, (3, 3))
        jump = np.outer([1.0, 0.0, 0.0], across)
        distortion = Order2Tensor(background + beyond.reshape(-1, 1, 1) * jump, "p")

        bending = lattice_bending(distortion, [n, n, n], [1, 1, 1])

        # two planes up and down, each of area |plane| n**2 in the periodic box
        assert_allclose(bending.sum(), 2 * np.linalg.norm(plane) * n**2)


def test_no_difference_is_taken_over_less_than_the_shortest_distance():
    # a jump of one is spread over that distance, on any grid
    for points in (100, 400):
        spacing = [10.0 / points, 1.0, 1.0]
        slip = (np.arange(points) < points // 2).astype(float)
        distortion = single_slip_distortion(slip)

        bending = lattice_bending(distortion, [points, 1, 1], spacing, shortest=1.0)

        assert_allclose(bending.max(), 1.0)
        assert_allclose(bending.sum() * spacing[0], 2.0)


def test_the_curl_of_any_distortion_on_any_grid():
    sides = np.array([8.0, 6.0, 10.0])
    wave = 2 * np.pi / sides * [1, 1, 1]
    amplitude = np.random.default_rng(0).standard_normal((3, 3))

    def errors(points):
        """The mean error over the points, and the error of the total."""
        dimensions = [points, points + 4, points + 8]
        spacing = sides / dimensions
        x = np.stack(np.indices(dimensions), axis=-1) * spacing
        phase = (x @ wave).ravel() + 0.1
        distortion = Order2Tensor(amplitude * np.sin(phase)[:, None, None], "p")
        # curl of H sin(k.x) is the cross product of k with each row of H, times cos
        exact = np.linalg.norm(np.cross(wave, amplitude)) * np.abs(np.cos(phase))
        bending = lattice_bending(distortion, dimensions, spacing)
        return (
            np.abs(bending - exact).mean() / exact.mean(),
            abs(bending.mean() / exact.mean() - 1),
        )

    coarse, coarse_total = errors(16)
    fine, fine_total = errors(32)

    # first order point by point, and close in total, also where the distortion
    # changes sign
    assert fine < 0.2
    assert fine < 0.65 * coarse
    assert coarse_total < 0.02
    assert fine_total < 0.01


def test_nothing_is_bent_against_a_pore_or_a_liquid():
    distortion = Order2Tensor(np.tile(np.arange(9.0).reshape(3, 3), (36, 1, 1)), "p")
    empty = np.zeros(36, bool)
    empty[14:17] = True
    distortion[empty] = Order2Tensor(np.zeros((3, 3, 3)), "p")

    assert lattice_bending(distortion, [6, 6, 1], [1, 1, 1]).max() > 1.0
    assert_allclose(lattice_bending(distortion, [6, 6, 1], [1, 1, 1], empty=empty), 0.0)


def test_a_uniform_distortion_does_not_bend_the_lattice():
    distortion = Order2Tensor(np.tile(np.arange(9.0).reshape(3, 3), (64, 1, 1)), "p")
    bending = lattice_bending(distortion, [4, 4, 4], [1, 1, 1])
    assert_allclose(bending, 0.0)


# One slip system in a slab of width 20 between walls that don't slip, sheared along
# the slip direction, so the stress is the same at every point. Without rate sensitivity
# the slip is a tent and
#     stress**2 = resistance**2 + 4 (c mu)**2 b * (mean slip) / width.
MU, WIDTH, LENGTH, RESISTANCE = 54.6e3, 20.0, 25.0, 16.0


def tent_strength(mean_slip):
    return np.sqrt(RESISTANCE**2 + 4 * (0.3 * MU) ** 2 * BURGERS * mean_slip / WIDTH)


@pytest.mark.parametrize("spacing", [1.0, 0.25, 0.0625])
def test_the_scheme_finds_the_tent_at_any_spacing(spacing):
    # A scheme that lets a lagging point harden is 75% too high at spacing 0.25
    points, exponent = round(LENGTH / spacing), 20
    free = np.arange(points) * spacing < WIDTH
    slip = np.zeros(points)
    resistance = np.full(points, RESISTANCE)
    mean_slip = 0.0
    while mean_slip < 0.02 - 1e-12:
        weakest = resistance[free].min()
        rate = np.where(free, (weakest / resistance) ** exponent, 0.0)
        # short enough for an explicit step
        largest = weakest**2 * spacing / (exponent * (0.3 * MU) ** 2 * BURGERS)
        step = min(largest * rate.sum() / free.sum(), 0.02 - mean_slip, 1e-4)
        change = single_slip_distortion(step * rate * free.sum() / rate.sum())
        slip += change.components[:, 0, 1]
        bending = lattice_bending(
            single_slip_distortion(slip), [points, 1, 1], [spacing, 1, 1]
        )
        resistance = np.sqrt(RESISTANCE**2 + (0.3 * MU) ** 2 * BURGERS * bending)
        mean_slip += step
    stress = (free.sum() / (free * resistance**-exponent).sum()) ** (1 / exponent)

    assert 0.92 * tent_strength(0.02) < stress < tent_strength(0.02)


def test_slab_between_walls_in_the_solver():
    mu, length, resistance, spacing = MU, LENGTH, RESISTANCE, 1.0
    width = WIDTH
    points = round(length / spacing)
    stiffness = Order4SymmetricTensor.from_cubic_constants(3 * mu, mu, mu)
    wall = (np.arange(points) * spacing >= width).astype(int)
    material = Material(
        dimensions=[points, 1, 1], spacing=[spacing, spacing, spacing]
    ).create_fields(
        {
            "phase": wall,
            "orientation": Orientation(np.tile(np.eye(3), (points, 1, 1)), "p"),
        }
    )
    crystal = ElasticViscoplastic(
        stiffness,
        SlipSystem(Vector([[0, 1, 0]], "s"), Vector([[1, 0, 0]], "s")),
        reference_slip_rate=1.0,
        rate_exponent=20.0,
        slip_resistance=resistance,
        hardening_function=perfect_plasticity,
        hardening_properties={},
        burgers_vector=BURGERS,
        shear_modulus=mu,
    )
    model = Multiphase.from_material(
        material, "phase", [0, 1], [crystal, Elastic(stiffness)]
    )
    shear = Order2SymmetricTensor([0, 0, 0, 0, 0, np.sqrt(2.0)])
    load = LoadSchedule.from_constant_rates(
        shear, Order2SymmetricTensor.zero(), np.array([1, 1, 1, 1, 1, 0])
    )

    sheared = material.run(
        SmallStrainFFT(
            load,
            end_time=0.0082,
            initial_time_increment=0.00005,
            constitutive_model=model,
        ),
        output_variables=["slip_system_shear_strains"],
    )

    stress = sheared.extract("stress").components[:, 5].mean() / np.sqrt(2.0)
    slip = sheared.extract("slip_system_shear_strains").components[wall == 0].mean()
    expected = tent_strength(slip)
    assert expected > 1.3 * resistance
    assert 0.92 * expected < stress < expected


def copper(**kwargs):
    return ElasticViscoplastic(
        Order4SymmetricTensor.from_cubic_constants(168.4e3, 121.4e3, 75.4e3),
        SlipSystem.octahedral(),
        reference_slip_rate=1.0,
        rate_exponent=10.0,
        slip_resistance=16.0,
        hardening_function=voce,
        hardening_properties={"tau_1": 100.0, "theta_0": 250.0, "theta_1": 10.0},
        **kwargs,
    )


def grains(points, grain_size):
    rng = np.random.default_rng(1)
    side = grain_size * 3.0
    seeds = rng.random((9, 3)) * [side, side, 0]
    spacing = side / points
    return (
        Material(dimensions=[points, points, 1], spacing=[spacing] * 3)
        .create_voronoi(seeds=seeds, periodic=True, label="grain")
        .assign_random_orientations(region_label="grain", rng=rng)
    )


def pulled(points, grain_size, model, strain=0.01, **kwargs):
    return grains(points, grain_size).run(
        SmallStrainFFT(
            LoadSchedule.from_constant_uniaxial_strain_rate(1.0),
            end_time=strain,
            initial_time_increment=0.00025,
            max_time_increment=0.0005,
            constitutive_model=model,
        ),
        **kwargs,
    )


def stress_of(material, direction="z"):
    return material.extract("stress").components[:, "xyz".index(direction)].mean()


def test_smaller_grains_are_stronger_at_either_spacing():
    plain = stress_of(pulled(24, 5.0, copper()))
    small = [
        stress_of(pulled(n, 5.0, copper(burgers_vector=BURGERS))) for n in (24, 48)
    ]
    large = stress_of(pulled(24, 80.0, copper(burgers_vector=BURGERS)))

    assert small[0] > 1.2 * plain
    assert plain < large < 1.1 * plain
    assert_allclose(small[0], small[1], rtol=0.07)


def test_bending_is_counted_once_in_the_stored_energy():
    model = copper(burgers_vector=BURGERS, shear_modulus=MU)
    model.initialize(Orientation.random(4, rng=np.random.default_rng(0)))
    bending = np.array([0.0, 0.01, 0.1, 1.0])

    for _ in range(2):
        model.harden_by_bending(bending)
        energy = model.state_variables["stored_energy"].components
        density = model.state_variables["geometric_dislocation_density"].components

    assert_allclose(density, bending / BURGERS)
    assert_allclose(energy, 0.5 * MU * BURGERS**2 * density)


def strained(material, strain_rate, end_time, step=0.00025, **kwargs):
    # with the same load steps every time
    return material.run(
        SmallStrainFFT(
            LoadSchedule.from_constant_uniaxial_strain_rate(strain_rate),
            end_time=end_time,
            initial_time_increment=step,
            max_time_increment=step,
            constitutive_model=copper(burgers_vector=BURGERS),
        ),
        **kwargs,
    )


def test_two_runs_equal_one_run():
    # to 0.6% strain at once, or to 0.5% and then one more step, which has to look
    # ahead from where the first run was going
    one = strained(grains(16, 2.0), 1.0, 0.006, step=0.001)
    first = strained(grains(16, 2.0), 1.0, 0.005, step=0.001, remember=True)
    second = strained(first, 1.0, 0.001, step=0.001)

    assert_allclose(stress_of(second), stress_of(one), rtol=1e-4)


def test_unloading_leaves_the_dislocations_where_they_are():
    material = pulled(24, 5.0, copper(burgers_vector=BURGERS), remember=True)

    def density(strain_rate, end_time):
        result = strained(
            material,
            strain_rate,
            end_time,
            output_variables=["geometric_dislocation_density"],
        )
        return result.extract("geometric_dislocation_density").components.mean()

    # held as it is, or taken back by 0.1% strain
    assert_allclose(density(-1.0, 0.001), density(0.0, 0.00025), rtol=0.02)


def test_every_phase_that_deforms_must_say_how():
    phases = np.arange(8) % 2
    with pytest.raises(ValueError, match="burgers_vector"):
        Multiphase(
            [0, 1],
            [copper(burgers_vector=BURGERS), copper()],
            [np.flatnonzero(phases == i) for i in (0, 1)],
            8,
        )


def test_a_melt_beside_deformed_metal_does_not_bend_it():
    crystal = copper(
        burgers_vector=BURGERS,
        thermal_expansion_coefficients=Order2SymmetricTensor.zero(),
    )
    material = Material(dimensions=[16, 1, 1], spacing=[1.0] * 3).create_fields(
        {"orientation": Orientation(np.tile(np.eye(3), (16, 1, 1)), "p")}
    )
    temperatures = np.full((16, 3), 300.0)
    temperatures[:8, 2] = 1500.0  # half of it melts in the second half of the run
    history = TemperatureHistory(Scalar(temperatures, "pt"), np.array([0, 0.01, 0.012]))

    melted = material.run(
        SmallStrainFFT(
            LoadSchedule.from_constant_uniaxial_strain_rate(1.0),
            temperature_history=history,
            constitutive_model=Meltable(crystal, melting_temperature=1358.0),
            end_time=0.012,
            initial_time_increment=0.00025,
            max_time_increment=0.00025,
        ),
        output_variables=["geometric_dislocation_density"],
    )

    assert_allclose(
        melted.extract("geometric_dislocation_density").components, 0.0, atol=1e-6
    )


def test_dislocation_density_is_an_output():
    result = pulled(
        16,
        5.0,
        copper(burgers_vector=BURGERS),
        output_variables=["geometric_dislocation_density"],
    )
    density = result.extract("geometric_dislocation_density").components
    assert np.all(density >= 0)
    # of the order of 4 * slip / (b * grain size), per um**2
    assert 10 < density.mean() < 100


def test_without_a_burgers_vector_nothing_changes():
    assert copper().plastic_distortion() is None
    assert "geometric_dislocation_density" not in copper().available_state_variables


def test_smaller_hard_particles_strengthen_more():
    # The same volume fraction of elastic particles (fibers along z, pulled across),
    # spaced more finely
    def strength(size, burgers_vector):
        points = 24
        x, y = np.indices([points, points]) - points / 2
        particle = (x**2 + y**2 < (points / 5) ** 2).astype(int).ravel()
        spacing = size / points
        material = Material(
            dimensions=[points, points, 1], spacing=[spacing] * 3
        ).create_fields(
            {
                "phase": particle,
                "orientation": Orientation.random(
                    1, rng=np.random.default_rng(3)
                ).repeat(points**2),
            }
        )
        stiffness = Order4SymmetricTensor.from_cubic_constants(400e3, 150e3, 125e3)
        model = Multiphase.from_material(
            material,
            "phase",
            [0, 1],
            [copper(burgers_vector=burgers_vector), Elastic(stiffness)],
        )
        return stress_of(
            material.run(
                SmallStrainFFT(
                    LoadSchedule.from_constant_uniaxial_strain_rate(1.0, "x"),
                    end_time=0.01,
                    initial_time_increment=0.00025,
                    max_time_increment=0.0005,
                    constitutive_model=model,
                )
            ),
            "x",
        )

    assert strength(2.0, BURGERS) > strength(20.0, BURGERS) > strength(20.0, None)


def test_a_written_flow_rule_feels_the_bending_too():
    # Isotropic plasticity written by the user, around hard elastic particles
    shear_modulus = 48e3

    def flow_rule(stress, state):
        resistance = 60.0
        if "geometric_dislocation_density" in state:
            density = state["geometric_dislocation_density"].components
            taylor = 3.0 * 0.3 * shear_modulus * BURGERS
            resistance = np.sqrt(resistance**2 + taylor**2 * density)
        mises = np.sqrt(1.5) * stress.dev.norm.components
        rate = (mises / resistance) ** 10
        return stress.dev * Scalar(1.5 * rate / np.maximum(mises, 1e-12), "p"), {}

    def strength(size, burgers_vector):
        points = 24
        x, y = np.indices([points, points]) - points / 2
        particle = (x**2 + y**2 < (points / 5) ** 2).astype(int).ravel()
        material = Material(
            dimensions=[points, points, 1], spacing=[size / points] * 3
        ).create_fields(
            {
                "phase": particle,
                "orientation": Orientation(np.tile(np.eye(3), (points**2, 1, 1)), "p"),
            }
        )
        stiffness = Order4SymmetricTensor.from_cubic_constants(400e3, 150e3, 125e3)
        matrix = Order4SymmetricTensor.from_cubic_constants(144e3, 48e3, 48e3)
        flow = FlowModel(matrix, flow_rule, burgers_vector=burgers_vector)
        model = Multiphase.from_material(
            material, "phase", [0, 1], [flow, Elastic(stiffness)]
        )
        return stress_of(
            material.run(
                SmallStrainFFT(
                    LoadSchedule.from_constant_uniaxial_strain_rate(1.0, "x"),
                    end_time=0.01,
                    initial_time_increment=0.00025,
                    max_time_increment=0.0005,
                    constitutive_model=model,
                )
            ),
            "x",
        )

    plain = strength(20.0, None)
    assert strength(2.0, BURGERS) > 1.1 * strength(20.0, BURGERS)
    assert strength(20.0, BURGERS) > plain


@pytest.mark.parametrize("pore", ["a phase without stiffness", "the field solid"])
def test_nothing_is_bent_against_a_free_surface(pore):
    # A film with free faces, pulled in its own plane, slips the same everywhere:
    # it holds no dislocations and is as strong as without a burgers_vector
    points = 16
    film = (np.arange(points) >= 4).astype(int)
    fields = {"orientation": Orientation(np.tile(np.eye(3), (points, 1, 1)), "p")}
    if pore == "the field solid":
        fields["solid"] = film.astype(float)
    else:
        fields["phase"] = film
    material = Material(
        dimensions=[points, 1, 1], spacing=[0.1, 0.1, 0.1]
    ).create_fields(fields)

    def pulled_film(**kwargs):
        model = copper(**kwargs)
        if pore == "a phase without stiffness":
            model = Multiphase.from_material(
                material,
                "phase",
                [1, 0],
                [model, Elastic(Order4SymmetricTensor.zero())],
            )
        return material.run(
            SmallStrainFFT(
                LoadSchedule.from_constant_uniaxial_strain_rate(1.0),
                end_time=0.01,
                initial_time_increment=0.001,
                constitutive_model=model,
            ),
            output_variables=(["geometric_dislocation_density"] if kwargs else None),
        )

    def metal_stress(result):
        return result.extract("stress").components[film == 1, 2].mean()

    bent = pulled_film(burgers_vector=BURGERS)

    density = bent.extract("geometric_dislocation_density").components
    assert_allclose(density, 0.0, atol=1e-6)
    assert_allclose(metal_stress(bent), metal_stress(pulled_film()), rtol=1e-6)

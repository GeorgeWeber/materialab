import numpy as np
import pytest
from materialite import (
    Box,
    KeyedRandom,
    Material,
    Order2SymmetricTensor,
    Order4SymmetricTensor,
    Orientation,
    Part,
    RegionStress,
    Scalar,
    ShapeStress,
)
from materialite.models import VoronoiGrains
from materialite.models.small_strain_fft import (
    Elastic,
    IsotropicElasticPlastic,
    LoadSchedule,
    Multiphase,
    SmallStrainFFT,
    linear,
)

E, G = 200.0e3, 80.0e3
ISOTROPIC = Order4SymmetricTensor.from_isotropic_constants(E, G)
CUBIC = Order4SymmetricTensor.from_cubic_constants(C11=250e3, C12=140e3, C44=120e3)
INNER, OUTER, PRESSURE = 10.0, 20.0, 100.0
ZERO = Order2SymmetricTensor.zero()
STRAIN = Order2SymmetricTensor([1e-3, -4e-4, 2e-4, 3e-4, 0, 1e-4])


def tube(x, y, z):
    return (np.hypot(x, y) > INNER) & (np.hypot(x, y) < OUTER)


def bore(x, y, z):
    return np.hypot(x, y) <= INNER


def make_box(spacing):
    n = 2 * int(OUTER / spacing + 2)
    return Material(
        [n, n, 1], origin=[-(n - 1) / 2 * spacing] * 2 + [0], spacing=[spacing] * 3
    )


def solve_tube(points):
    # Exact stress in a closed tube with a pressure inside (Lame)
    x, y, _ = points.T
    r = np.hypot(x, y)
    axial = PRESSURE * INNER**2 / (OUTER**2 - INNER**2)
    radial, hoop = axial * (1 - (OUTER / r) ** 2), axial * (1 + (OUTER / r) ** 2)
    c, s = x / r, y / r
    stress = np.zeros((len(r), 3, 3))
    stress[:, 0, 0] = c**2 * radial + s**2 * hoop
    stress[:, 1, 1] = s**2 * radial + c**2 * hoop
    stress[:, 0, 1] = stress[:, 1, 0] = c * s * (radial - hoop)
    stress[:, 2, 2] = axial
    return stress


def make_loaded(material, strain, stress=None):
    stress = ISOTROPIC @ strain if stress is None else stress
    return material.create_fields({"strain": strain, "stress": stress})


def make_grains(material):
    material = material.run(VoronoiGrains(grain_size=4))
    rng = KeyedRandom(0, material.extract("grain"))
    orientations = Orientation.random(material.num_points, rng=rng)
    return material.create_fields({"orientation": orientations})


def get_error(stress, expected):
    norms = [
        np.linalg.norm(s, axis=(1, 2)).mean() for s in (stress - expected, expected)
    ]
    return norms[0] / norms[1]


def test_tube_under_pressure():
    errors = []
    for spacing in (2.0, 1.0):
        box = make_box(spacing)
        coarse = box.run(
            ShapeStress(tube, Elastic(ISOTROPIC), pressure=PRESSURE, cavity=bore)
        )
        solid = coarse.extract("solid")
        area = np.pi * (OUTER**2 - INNER**2)
        np.testing.assert_allclose(solid.sum() * spacing**2, area, rtol=0.01)
        stress = coarse.extract("stress").cartesian
        assert np.all(stress[solid == 0] == 0)
        expected = solve_tube(box.extract(["x", "y", "z"]))
        errors.append(get_error(stress[solid == 1], expected[solid == 1]))
    assert errors[0] < 0.2
    assert errors[1] < 0.1


def test_solid_box_is_an_ordinary_calculation():
    material = Material([8, 8, 8]).create_uniform_field("seed", 0)
    material = make_grains(material)
    schedule = LoadSchedule.from_constant_uniaxial_strain_rate(1e-3, "z")
    shape = Box(min_corner=[-1, -1, -1], max_corner=[8, 8, 8])
    coarse = material.run(ShapeStress(shape, Elastic(CUBIC), schedule))
    expected = material.run(SmallStrainFFT(schedule, constitutive_model=Elastic(CUBIC)))
    np.testing.assert_array_equal(coarse.extract("solid"), 1)
    # A second calculation replaces the fields of the first
    coarse = coarse.create_uniform_field("strain", ZERO)
    coarse = coarse.run(
        ShapeStress(shape, Elastic(CUBIC), schedule), keep_history=False
    )
    for label in ("strain", "stress"):
        np.testing.assert_allclose(
            coarse.extract(label).components, expected.extract(label).components
        )


def test_plastic_tube_yields_from_the_inside():
    law = IsotropicElasticPlastic(E, G, 250.0, linear, {"hardening_rate": 20000.0})
    model = ShapeStress(
        tube, law, pressure=lambda t: 140 * t, cavity=bore, initial_time_increment=0.1
    )
    times = [0.25, 0.5, 1.0]
    box = make_box(2.0)
    coarse = box.run(model, output_times=times, output_variables=["eq_plastic_strains"])
    assert coarse.extract("stress").shape == (box.num_points, 3)
    plastic = coarse.extract("eq_plastic_strains").components
    r = np.hypot(*box.extract(["x", "y"]).T)
    solid = coarse.extract("solid") == 1
    assert np.all(plastic[:, 0] == 0)
    assert np.max(plastic[solid & (r < 12), -1]) > 1e-4
    assert np.all(plastic[solid & (r > 14), -1] == 0)


def test_loads_are_interpolated():
    coarse = Material([6, 6, 6], origin=[-2, -2, -2], spacing=[4, 4, 4])
    x = coarse.extract("x")
    strain = Order2SymmetricTensor(np.outer(x, [1, 2, 3, 4, 5, 6]) * 1e-4, "p")
    part = Part(lambda x, y, z: x < 100, 1.0).with_loads(make_loaded(coarse, strain))
    region = part.crop(x=[3, 9], y=[0, 4], z=[1, 5])
    expected = np.outer(region.extract("x"), [1, 2, 3, 4, 5, 6]) * 1e-4
    result = region.extract("part_strain")
    np.testing.assert_allclose(result.components, expected, atol=1e-15)
    np.testing.assert_allclose(
        region.extract("part_stress").components, (ISOTROPIC @ result).components
    )


def test_loads_at_the_surface_come_from_the_metal():
    coarse = Material([4, 2, 2], spacing=[4, 4, 4])
    strain = STRAIN * Scalar(coarse.extract("x"), "p")
    solid = np.where(coarse.extract("x") > 5, 1.0, 0.1)
    coarse = make_loaded(coarse, strain).create_fields({"solid": solid})
    part = Part(lambda x, y, z: x > 3, 1.0).with_loads(coarse)
    region = part.crop(x=[2, 10], y=[0, 3], z=[0, 3])
    x = np.maximum(region.extract("x"), 8)
    np.testing.assert_allclose(
        region.extract("part_strain").components, np.outer(x, STRAIN.components)
    )


def test_errors_for_loads():
    material = Material([4, 4, 4], spacing=[2, 2, 2])
    part = Part(lambda x, y, z: x < 100, 1.0)
    with pytest.raises(ValueError, match="no field strain"):
        part.with_loads(material)
    part = part.with_loads(make_loaded(material, STRAIN.repeat(64)))
    with pytest.raises(ValueError, match="does not cover"):
        part.crop(x=[5, 9], y=[0, 4], z=[0, 4])
    region = part.crop(x=[0, 4], y=[0, 4], z=[0, 4])
    region = region.assign_random_orientations("x_id")
    with pytest.raises(ValueError, match="1 times, but 2"):
        region.run(RegionStress(Elastic(CUBIC), times=[0.5, 1]))
    with pytest.raises(ValueError, match="no field part_strain"):
        material.run(RegionStress(Elastic(CUBIC)))
    with pytest.raises(ValueError, match="No point"):
        material.run(ShapeStress(lambda x, y, z: x > 100, Elastic(ISOTROPIC)))


def test_nothing_changes_without_grains():
    # Pure bending: the exact stress varies in space and needs no periodic box
    region = Material([6, 6, 6]).assign_random_orientations("x_id")
    y = region.extract("y")
    stress = Order2SymmetricTensor(np.outer(100 * (y - 1), [1, 0, 0, 0, 0, 0]), "p")
    fields = {"part_strain": ISOTROPIC.inv @ stress, "part_stress": stress}
    result = region.create_fields(fields).run(RegionStress(Elastic(ISOTROPIC)))
    for label in ("strain", "stress"):
        np.testing.assert_allclose(
            result.extract(label).components,
            fields[f"part_{label}"].components,
            atol=1e-8,
        )


def test_region_matches_whole_material_with_grains():
    whole = make_grains(Material([24, 24, 24]).create_uniform_field("seed", 0))
    schedule = LoadSchedule.from_constant_rates(STRAIN, ZERO, np.zeros(6))
    law = Elastic(CUBIC)
    average = Order4SymmetricTensor.from_isotropic_constants(225.8e3, 87.7e3)
    strain = STRAIN.repeat(whole.num_points)
    loads = {"part_strain": strain, "part_stress": average @ strain}
    expected = whole.run(SmallStrainFFT(schedule, constitutive_model=law))
    region = whole.create_fields(loads).crop_by_id([4, 19], [4, 19], [4, 19])
    result = region.run(RegionStress(Elastic(CUBIC)))
    center = [[4, 11]] * 3
    result = result.crop_by_id(*center)
    expected = expected.crop_by_id([8, 15], [8, 15], [8, 15])
    expected = expected.extract("stress").cartesian
    error = get_error(result.extract("stress").cartesian, expected)
    smooth = get_error(result.extract("part_stress").cartesian, expected)
    assert error < 0.05
    assert smooth > 3 * error


def test_region_follows_the_history_of_the_loads():
    # A point that is loaded past yield, unloaded, and held
    times = np.arange(1, 16) / 10
    law = IsotropicElasticPlastic(E, G, 100.0, linear, {"hardening_rate": 5000.0})
    region = Material([4, 4, 4]).assign_random_orientations("x_id")
    rates = [4 * STRAIN, -2 * STRAIN, ZERO]
    schedule = LoadSchedule(
        lambda t, dt: rates[int((t + dt / 2) / 0.5)] * dt,
        lambda t, dt: ZERO,
        lambda t, dt: ZERO,
        np.zeros(6),
    )
    options = {"output_times": times, "output_variables": ["eq_plastic_strains"]}
    expected = region.run(
        SmallStrainFFT(
            schedule, end_time=1.5, initial_time_increment=0.1, constitutive_model=law
        ),
        **options,
    )
    loads = {f"part_{k}": expected.extract(k) for k in ("strain", "stress")}
    result = region.create_fields(loads).run(
        RegionStress(law, times, initial_time_increment=0.1), **options
    )
    for label in ("strain", "stress", "eq_plastic_strains"):
        np.testing.assert_allclose(
            result.extract(label).components,
            expected.extract(label).components,
            rtol=1e-6,
            atol=1e-9,
        )


def test_whole_chain_with_two_phases():
    def process(material):
        material = make_grains(material)
        phase = np.where(material.extract("inside"), 1, 2)
        material = material.create_fields({"phase": phase})
        phases = np.unique(phase)
        laws = [Elastic(CUBIC) for _ in phases]
        law = Multiphase.from_material(material, "phase", phases, laws)
        return material.run(RegionStress(law))

    coarse = make_box(2.0).run(
        ShapeStress(tube, Elastic(ISOTROPIC), pressure=PRESSURE, cavity=bore)
    )
    part = Part(tube, 1.0, process, border=2).with_loads(coarse)
    region = part.crop(x=[12, 17], y=[-3, 2], z=[0, 5])
    assert region.num_points == 216
    inside = region.extract("inside")
    mean = region.extract("stress")[inside].mean("p").cartesian
    expected = solve_tube(region.extract(["x", "y", "z"])[inside]).mean(axis=0)
    np.testing.assert_allclose(mean, expected, atol=25)


def make_model(name):
    if name == "ShapeStress":
        schedule = LoadSchedule.from_constant_uniaxial_strain_rate(1e-3, "z")
        return ShapeStress(lambda x, y, z: x < 100, Elastic(CUBIC), schedule)
    return RegionStress(Elastic(CUBIC))


def make_region():
    region = Material([4, 4, 4]).assign_random_orientations("x_id")
    strain = STRAIN.repeat(64)
    return region.create_fields(
        {"part_strain": strain, "part_stress": ISOTROPIC @ strain}
    )


@pytest.mark.parametrize("name", ["ShapeStress", "RegionStress"])
def test_error_for_the_history_of_an_earlier_simulation(name):
    region = make_region()
    model = make_model(name)
    deformed = region.create_fields({"history_strain": STRAIN.repeat(64)})
    with pytest.raises(ValueError, match=f"history_strain.*{name}.*keep_history=False"):
        deformed.run(model)
    result = deformed.run(model, keep_history=False)
    assert "history_strain" not in result.get_fields().columns
    np.testing.assert_array_equal(
        result.extract("stress").components,
        region.run(model).extract("stress").components,
    )
    # Running again starts over, and says so
    with pytest.warns(UserWarning, match=f"{name} starts from undeformed metal"):
        result.run(model)


@pytest.mark.parametrize("name", ["ShapeStress", "RegionStress"])
@pytest.mark.parametrize(
    "option, message",
    [
        ({"keep_history": True}, "cannot continue from an earlier simulation"),
        ({"changed_crystals": "soft"}, "cannot continue from an earlier simulation"),
        ({"stress_error_tolerance": 0.01}, "initial_time_increment"),
        ({"postprocessor": lambda outputs: outputs}, "output_times"),
    ],
)
def test_errors_for_solver_options(name, option, message):
    with pytest.raises(ValueError, match=f"^{name} .*{message}"):
        make_region().run(make_model(name), **option)


def test_errors_for_solver_settings():
    law = Elastic(CUBIC)
    with pytest.raises(ValueError, match="temperature_history"):
        ShapeStress(tube, law, temperature_history=object())
    with pytest.raises(ValueError, match="temperature_history"):
        RegionStress(law, temperature_history=object())
    with pytest.raises(ValueError, match="end_time"):
        RegionStress(law, end_time=2.0)

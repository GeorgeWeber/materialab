import warnings

import numpy as np
import pytest
import pyvista as pv
from materialite import (
    Box,
    Material,
    Order2SymmetricTensor,
    Order4SymmetricTensor,
    Orientation,
    Part,
    SlipSystem,
    Sphere,
    reroll,
)
from materialite.models import (
    GrainCoarseningModel,
    LaserPath,
    RosenthalSolidificationModel,
)
from materialite.models.small_strain_fft import (
    Elastic,
    ElasticViscoplastic,
    IsotropicElasticPlastic,
    LoadSchedule,
    Multiphase,
    Nested,
    SmallStrainFFT,
    linear,
)
from numpy.testing import assert_allclose, assert_array_equal

MODULUS, SHEAR_MODULUS = 200.0e3, 80.0e3


@pytest.fixture
def elastic():
    return Elastic(
        Order4SymmetricTensor.from_isotropic_constants(MODULUS, SHEAR_MODULUS)
    )


@pytest.fixture
def crystal():
    return ElasticViscoplastic(
        Order4SymmetricTensor.from_cubic_constants(243.3e3, 156.7e3, 117.8e3),
        SlipSystem.octahedral(),
        reference_slip_rate=1.0,
        rate_exponent=20.0,
        slip_resistance=100.0,
        hardening_function=linear,
        hardening_properties={"hardening_rate": 300.0},
    )


def pull(material, constitutive_model, strain=0.004, num_steps=4, **options):
    schedule = LoadSchedule.from_constant_uniaxial_strain_rate(direction="x")
    model = SmallStrainFFT(
        schedule,
        end_time=strain,
        initial_time_increment=strain / num_steps,
        constitutive_model=constitutive_model,
    )
    return material.run(model, **options)


def create_crystals(dimensions, num_regions=6, seed=0):
    rng = np.random.default_rng(seed)
    material = Material(dimensions).create_voronoi(num_regions, "grain", rng=rng)
    return material.assign_random_orientations("grain", rng=rng)


def get_stress(material):
    return np.asarray(material.extract("stress").cartesian)


@pytest.mark.parametrize("value", [-0.1, 1.1, np.nan])
def test_solid_must_be_a_share(elastic, value):
    material = create_crystals([2, 2, 2]).create_fields({"solid": [value] + [1.0] * 7})
    with pytest.raises(ValueError, match="from 0 to 1"):
        pull(material, elastic)


def test_inserting_a_pore_without_solid_around_it_is_an_error(elastic):
    material = create_crystals([4, 4, 4]).insert_feature(
        Sphere(1, [2, 2, 2]), {"solid": 0}
    )
    with pytest.raises(ValueError, match="zero everywhere"):
        pull(material, elastic)


def test_solid_everywhere_changes_nothing(crystal):
    material = create_crystals([6, 6, 6])
    expected = pull(material, crystal)
    result = pull(material.create_uniform_field("solid", 1), crystal)
    for label in ("stress", "strain"):
        assert_array_equal(
            result.extract(label).components, expected.extract(label).components
        )


@pytest.mark.parametrize("share", [0.0, 0.02, 0.5])
def test_plate_with_free_surfaces_carries_its_share(crystal, share):
    # A single crystal is uniform, so free surfaces don't change the stress in it
    dense = Material([4, 4, 1]).create_uniform_field(
        "orientation", Orientation.identity()
    )
    expected = get_stress(pull(dense, crystal))[0]
    material = Material([4, 4, 6]).create_uniform_field(
        "orientation", Orientation.identity()
    )
    solid = np.select(
        [material.extract("z") < 3, material.extract("z") == 3], [1, share]
    )
    stress = get_stress(pull(material.create_fields({"solid": solid}), crystal))
    assert_allclose(stress, solid[:, np.newaxis, np.newaxis] * expected, atol=0.01)


@pytest.mark.parametrize("G_type, tolerance", [("staggered", 0.06), ("rotated", 0.03)])
def test_round_hole_matches_kirsch(elastic, G_type, tolerance):
    # Kirsch (1898): a small round hole in a plate under tension along x
    num_points, radius, num_subpoints = 64, 4.0, 8
    material = Material([num_points, num_points, 1])
    x = material.extract("x") - (num_points - 1) / 2
    y = material.extract("y") - (num_points - 1) / 2
    steps = (np.arange(num_subpoints) + 0.5) / num_subpoints - 0.5
    solid = np.mean([np.hypot(x + i, y + j) > radius for i in steps for j in steps], 0)
    material = material.create_uniform_field("orientation", Orientation.identity())
    schedule = LoadSchedule.from_constant_rates(
        Order2SymmetricTensor.zero(),
        Order2SymmetricTensor([1.0, 0, 0, 0, 0, 0]),
        np.array([1, 1, 0, 1, 1, 1]),
    )
    result = material.create_fields({"solid": solid}).run(
        SmallStrainFFT(schedule, constitutive_model=elastic), G_type=G_type
    )
    stress = get_stress(result)

    r, angle = np.hypot(x, y), np.arctan2(y, x)
    q = radius / np.maximum(r, radius)
    s_rr = (1 - q**2 + (1 - 4 * q**2 + 3 * q**4) * np.cos(2 * angle)) / 2
    s_tt = (1 + q**2 - (1 + 3 * q**4) * np.cos(2 * angle)) / 2
    s_rt = -(1 + 2 * q**2 - 3 * q**4) * np.sin(2 * angle) / 2
    c, s = np.cos(angle), np.sin(angle)
    expected = s_rr * c**2 + s_tt * s**2 - 2 * s_rt * s * c
    near = (solid == 1) & (r < 3 * radius)
    error = np.linalg.norm((stress[:, 0, 0] - expected)[near])
    assert error < tolerance * np.linalg.norm(expected[near])
    assert np.all(stress[solid == 0] == 0)


def test_metal_with_a_pore_flows_and_loose_metal_carries_nothing(crystal):
    material = create_crystals([8, 8, 10]).create_uniform_field("solid", 1)
    dense = get_stress(pull(material, crystal))
    material = material.insert_feature(Sphere(1.6, [3.5, 3.5, 3]), {"solid": 0})
    material = material.insert_feature(Box([-1, -1, 6.5], [8, 8, 10]), {"solid": 0})
    material = material.insert_feature(Box([3, 3, 7.5], [5, 5, 8.5]), {"solid": 1})
    result = pull(material, crystal, output_variables=["plastic_strains"])
    stress, solid = get_stress(result), result.extract("solid")
    loose = (solid == 1) & (result.extract("z") > 6.5)
    assert np.sum(loose) == 9
    assert_allclose(stress[(solid == 0) | loose], 0, atol=0.5)
    assert 0.5 < stress[:, 0, 0].sum() / dense[solid == 1, 0, 0].sum() < 0.95
    # Free surfaces and pores do not change the average of the other stresses
    assert_allclose(stress.mean(axis=0).diagonal()[1:], 0, atol=0.1)
    assert np.all(result.extract("plastic_strains").components[solid == 0] == 0)


def test_pore_across_two_phases(crystal, elastic):
    material = create_crystals([6, 6, 6]).create_uniform_field("solid", 1)
    material = material.insert_feature(Sphere(1.6, [2.5, 2.5, 2.5]), {"solid": 0})
    phases = (material.extract("x") > 2).astype(int)
    material = material.create_fields({"phase": phases})
    law = Multiphase.from_material(material, "phase", [0, 1], [crystal, elastic])
    result = pull(material, law)
    stress, solid = get_stress(result), result.extract("solid")
    assert np.all(stress[solid == 0] == 0)
    assert stress[solid == 1, 0, 0].min() > 0


SPACING, MELT_TEMPERATURE = 10.0e-6, 1609.0


def create_powder_bed(num_layers):
    material = Material([10, 24, 12 + num_layers], spacing=[SPACING] * 3)
    height = material.extract("z_id")
    rng = np.random.default_rng(0)
    # Grain numbers show where a grain started: below 1000 in the plate
    grains = rng.integers(0, 1000, material.num_points) + 1000 * (height >= 12)
    return material.create_fields(
        {"grain": grains, "solid": (height < 12).astype(float)}
    )


def print_tracks(material, y_positions, end_offset=900.0e-6):
    top = (material.dimensions[2] - 0.5) * SPACING
    segments = [
        {
            "start": [-150.0e-6, y, top],
            "end": [material.sizes[0] + end_offset, y, top],
            "velocity": 0.96,
            "power": 285.0,
        }
        for y in y_positions
    ]
    return RosenthalSolidificationModel(
        LaserPath.from_segments(segments),
        thermophysical_properties={
            "conductivity": 29.6,
            "diffusivity": 4.79e-6,
            "absorptivity": 0.46,
            "melt_temperature": MELT_TEMPERATURE,
        },
        solidification_properties={"prefactor": 1.2e-5, "exponent": 2.6},
        time_step_duration=10.4e-6,
    )


def test_only_powder_that_melts_becomes_solid():
    material = create_powder_bed(num_layers=6)
    y_positions = np.array([40.0e-6, 200.0e-6])
    np.random.seed(0)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        result = material.run(print_tracks(material, y_positions))

    # The pool of these settings is 124.2 um wide. Its depth scale is 0.6 by default.
    radius = 62.1e-6
    x, y, z = material.extract(["x", "y", "z"]).T
    depth = (material.dimensions[2] - 0.5) * SPACING - z
    distance = np.hypot(y - y_positions[:, np.newaxis], 0.6 * depth).min(axis=0)
    was_solid = material.extract("solid") == 1
    expected = was_solid | (distance < radius)
    middle = (x > 2.5 * SPACING) & (x < 7.5 * SPACING)
    solid = result.extract("solid")
    assert_array_equal(solid[middle], expected[middle])
    assert 0.05 < np.mean(solid[~was_solid] == 0) < 0.6

    # New metal grows from the plate, never from powder
    assert np.all(result.extract("grain")[solid == 1] < 1000)


def test_warns_about_metal_that_is_still_liquid():
    material = create_powder_bed(num_layers=4)
    with pytest.warns(UserWarning, match="still liquid"):
        result = material.run(print_tracks(material, [120.0e-6], end_offset=0.0))
    assert np.any(result.extract("solid")[material.extract("solid") == 1] == 0)


def test_print_without_solid_adds_no_field():
    material = create_powder_bed(num_layers=1).remove_field("solid")
    result = material.run(print_tracks(material, [120.0e-6]))
    assert "solid" not in result.get_fields()


@pytest.mark.parametrize("from_luck", [False, True])
@pytest.mark.parametrize("only_neighbors", [True, False])
def test_loose_point_keeps_its_grain(only_neighbors, from_luck):
    material = Material([3, 3, 3]).create_random_integer_field("grain", 1, 9)
    solid = 1.0 * (np.arange(27) == 13)
    material = material.create_fields({"solid": solid})
    if from_luck:
        material = material.create_fields({"luck": np.random.default_rng(0).random(27)})
    model = GrainCoarseningModel(num_flip_attempts=1000, only_neighbors=only_neighbors)
    result = material.run(model)
    assert_array_equal(result.extract("grain"), material.extract("grain"))


@pytest.mark.parametrize("from_luck", [False, True])
@pytest.mark.parametrize("only_neighbors", [True, False])
def test_grains_do_not_grow_across_or_into_empty_points(only_neighbors, from_luck):
    material = Material([12, 12, 9]).create_random_integer_field(
        "grain", 0, 30, rng=np.random.default_rng(0)
    )
    height = material.extract("z")
    # Even labels below the gap, odd ones above it, and one of its own in the gap
    grains = 2 * material.extract("grain") + (height > 4)
    grains[height == 4] = 100
    material = material.create_fields({"grain": grains, "solid": 1.0 * (height != 4)})
    if from_luck:
        luck = np.random.default_rng(0).random(material.num_points)
        material = material.create_fields({"luck": luck})
    model = GrainCoarseningModel(
        max_grain_id=61, num_flip_attempts=30000, seed=1, only_neighbors=only_neighbors
    )
    result = material.run(model)
    new_grains = result.extract("grain")
    assert np.mean(new_grains != grains) > 0.3
    assert np.all(new_grains[height == 4] == 100)
    assert 100 not in new_grains[height != 4]
    if only_neighbors:
        assert np.all(new_grains[height < 4] % 2 == 0)
        assert np.all(new_grains[height > 4] % 2 == 1)
    # Filling the gap afterwards opens it to the grains again
    filled = result.create_uniform_field("solid", 1).run(model)
    assert np.any(filled.extract("grain")[height == 4] != 100)


def test_growth_from_luck_around_a_pore_equals_separate_pieces():
    # A gap that no grain can cross is the same as two materials
    rng = np.random.default_rng(0)
    material = Material([10, 10, 9]).create_random_integer_field(
        "grain", 0, 40, rng=rng
    )
    material = material.create_fields({"luck": rng.random(material.num_points)})
    height = material.extract("z")
    whole = material.create_fields({"solid": 1.0 * (height != 4)})
    whole = whole.run(GrainCoarseningModel(num_flip_attempts=3 * 900))
    for z in ([0, 3], [5, 8]):
        piece = material.crop(z=z)
        piece = piece.run(GrainCoarseningModel(num_flip_attempts=3 * 400))
        inside = (height >= z[0]) & (height <= z[1])
        for label in ("grain", "luck"):
            assert_array_equal(whole.extract(label)[inside], piece.extract(label))


@pytest.mark.parametrize("law", ["crystal", "two_phases"])
def test_two_runs_around_a_pore_equal_one(law, crystal, elastic):
    material = create_crystals([6, 6, 7]).create_uniform_field("solid", 1)
    material = material.insert_feature(Sphere(1.6, [2.5, 2.5, 2.5]), {"solid": 0})
    material = material.insert_feature(Box([-1, -1, 4.5], [9, 9, 5.5]), {"solid": 0.3})
    material = material.insert_feature(Box([-1, -1, 5.5], [9, 9, 9]), {"solid": 0})
    if law == "two_phases":
        material = material.create_fields({"phase": 1 * (material.extract("x") > 3)})
        crystal = Multiphase.from_material(
            material, "phase", [0, 1], [crystal, elastic]
        )
    once = pull(material, crystal, strain=0.004, num_steps=8)
    half = pull(material, crystal, strain=0.002, num_steps=4, remember=True)
    twice = pull(half, crystal, strain=0.002, num_steps=4)
    assert_allclose(get_stress(twice), get_stress(once), atol=0.2)

    # Metal that fills the pore, or the rest of a point, has no stress until it is
    # deformed, and filling up leaves the stress at the other points about as it was
    was_empty = material.extract("solid") == 0
    filled = half.create_fields({"solid": np.ones(material.num_points)})
    stress = get_stress(pull(filled, crystal, strain=1e-6, num_steps=1))
    assert np.abs(stress[was_empty]).max() < 5
    assert np.abs(stress[~was_empty]).max() > 200


def test_pore_inside_a_nested_point_is_refused(elastic):
    material = create_crystals([3, 3, 3]).create_uniform_field("solid", 1)
    Nested(material, elastic)
    material = material.insert_feature(Sphere(0.5, [1, 1, 1]), {"solid": 0})
    with pytest.raises(ValueError, match="pores"):
        Nested(material, elastic)


def test_added_metal_has_no_stress(elastic):
    # A block that is strained while it is partly solid. Metal added later is not
    # strained, and the metal that stayed keeps its stress
    block = Material([3, 3, 3]).create_uniform_field(
        "orientation", Orientation.identity()
    )
    block = block.create_uniform_field("solid", 1)
    half = pull(block, elastic, strain=0.002, remember=True)
    full_stress = get_stress(half)[:, 0, 0]

    def next_run(material, solid, strain):
        material = material.create_uniform_field("solid", solid)
        return pull(material, elastic, strain=strain, num_steps=1, remember=True)

    cut = next_run(half, 0.3, 1e-12)
    filled = next_run(cut, 1.0, 1e-12)
    for result in (cut, filled):
        assert_allclose(get_stress(result)[:, 0, 0], 0.3 * full_stress, rtol=1e-4)

    # From then on, all of it carries the load
    pulled = next_run(filled, 1.0, 0.002)
    assert_allclose(get_stress(pulled)[:, 0, 0], 1.3 * full_stress, rtol=1e-4)


def test_filled_point_has_the_hardening_of_its_old_metal_only():
    model = IsotropicElasticPlastic(
        MODULUS, SHEAR_MODULUS, 100.0, linear, {"hardening_rate": 1000.0}
    )
    block = Material([2, 2, 2]).create_uniform_field(
        "orientation", Orientation.identity()
    )
    block = block.create_uniform_field("solid", 0.25)
    options = {"output_variables": ["eq_plastic_strains", "yield_stresses"]}
    pulled = pull(block, model, strain=0.004, remember=True, **options)
    filled = pulled.create_uniform_field("solid", 1.0)
    filled = pull(filled, model, strain=1e-8, num_steps=1, **options)

    old = pulled.extract("eq_plastic_strains").components
    assert np.all(old > 0.001)
    assert_allclose(filled.extract("eq_plastic_strains").components, 0.25 * old)
    hardening = pulled.extract("yield_stresses").components - 100.0
    assert_allclose(
        filled.extract("yield_stresses").components, 100.0 + 0.25 * hardening
    )


@pytest.mark.parametrize("shape", [None, pv.Sphere(radius=20.3)])
def test_part_with_pores_or_a_free_surface(shape):
    def process(material):
        material = material.create_voronoi(material.num_points / 6**3, label="grain")
        luck = material.extract("luck")
        solid = material.extract("inside") & (reroll(luck, 7) > 0.02)
        material = material.create_fields({"solid": solid.astype(float)})
        attempts = 4 * material.num_points
        return material.run(GrainCoarseningModel(num_flip_attempts=attempts))

    part, first = Part(shape, seed=1).run(process), np.array([10, 0, 0])
    region = part.crop(*np.transpose([first, first + 9]))
    whole = part._calculate(first - 40, first + 49).crop_by_id(*[(40, 49)] * 3)
    assert 0 < np.mean(region.extract("solid")) < 1
    for label in ("grain", "solid", "luck"):
        assert_array_equal(region.extract(label), whole.extract(label))

import warnings

import numpy as np
import pytest
from materialite import Material, Orientation, Scalar
from materialite.models import BoundaryMigrationModel, NucleationModel
from materialite.models.small_strain_fft import (
    IsotropicElasticPlastic,
    LoadSchedule,
    SmallStrainFFT,
    linear,
)
from numpy.testing import assert_allclose, assert_array_equal

GAMMA = 0.625  # MPa um


def nucleation(sites_per_area=1.0, subgrain_radius=1.0, seed=0, **kwargs):
    return NucleationModel(
        GAMMA,
        sites_per_area,
        subgrain_radius,
        rng=np.random.default_rng(seed),
        **kwargs,
    )


def grains(spacing, size=24.0, energy=0.8, periodic=True):
    """The same cube of grains, cut into points of any size."""
    n = int(round(size / spacing))
    rng = np.random.default_rng(1)
    material = Material(dimensions=[n, n, n], spacing=[spacing] * 3)
    seeds = rng.random((12, 3)) * size
    return (
        material.create_voronoi(seeds=seeds, label="grain", periodic=periodic)
        .assign_random_orientations(region_label="grain", rng=rng)
        .create_uniform_field("stored_energy", energy)
    )


def test_expected_number_is_sites_times_area_times_chance():
    # Two flat boundaries of 16 x 16 spacings in a periodic box
    n, a = 16, 0.5
    material = Material(dimensions=[n, n, n], spacing=[a] * 3)
    x = np.indices((n, n, n))[0].ravel()
    material = material.create_fields(
        {"grain": (x < n // 2).astype(int), "stored_energy": np.full(n**3, 2.0)}
    )
    chance = np.exp(-np.pi * (GAMMA / (2.0 * 1.0)) ** 2)
    area = 2 * (n * a) ** 2
    assert_allclose(
        nucleation(periodic=True).expected_number(material),
        area * chance,
        rtol=0.08,  # the estimate of the area of a flat boundary along the grid
    )


def test_expected_number_does_not_depend_on_spacing():
    numbers = [
        nucleation(periodic=True).expected_number(grains(a)) for a in (1.0, 0.75, 0.5)
    ]
    assert_allclose(numbers, numbers[-1], rtol=0.03)


def test_expected_number_of_a_sheet_does_not_depend_on_spacing():
    numbers = []
    for n in (16, 32, 64):
        x = np.indices((n, n, 1))[0].ravel()
        material = Material(dimensions=[n, n, 1], spacing=[32 / n, 32 / n, 3.0])
        material = material.create_fields(
            {"grain": (x < n // 2).astype(int), "stored_energy": np.full(n * n, 2.0)}
        )
        numbers.append(nucleation(periodic=True).expected_number(material))
    chance = np.exp(-np.pi * (GAMMA / 2.0) ** 2)
    assert_allclose(numbers, 2 * 32 * 3.0 * chance, rtol=0.06)


def test_new_grains_take_only_deformed_metal():
    n = 16
    x = np.indices((n, n, n))[0].ravel()
    material = Material(dimensions=[n, n, n]).create_fields(
        {"grain": (x < n // 2).astype(int), "stored_energy": np.where(x < 8, 0.0, 1.0)}
    )
    new_material = nucleation(sites_per_area=0.05, periodic=True).run(material)
    seeded = new_material.extract("grain") != material.extract("grain")
    assert seeded.any()
    assert np.all(x[seeded] >= 8)


def test_area_of_a_ball():
    n = 48
    x = np.indices((n, n, n)).reshape(3, -1).T
    inside = np.linalg.norm(x - n / 2 + 0.5, axis=1) < 16
    material = Material(dimensions=[n, n, n]).create_fields(
        {"grain": inside.astype(int), "stored_energy": np.full(n**3, 1.0e3)}
    )
    assert_allclose(
        nucleation().expected_number(material), 4 * np.pi * 16**2, rtol=0.03
    )


def test_no_new_grains_without_stored_energy():
    material = grains(1.0, energy=0.0)
    assert nucleation(sites_per_area=100.0).expected_number(material) == 0.0
    assert nucleation(sites_per_area=100.0).run(material) is material


def test_new_grains_are_on_boundaries_with_their_own_orientations():
    material = grains(1.0)
    model = nucleation(sites_per_area=0.02, periodic=True)
    new_material = model.run(material)
    old, new = material.extract("grain"), new_material.extract("grain")
    seeded = old != new
    numbers = np.unique(new[seeded])
    assert numbers.min() == old.max() + 1
    assert 0 < len(numbers) <= 100
    assert_array_equal(new_material.extract("stored_energy")[seeded], 0.0)
    assert_array_equal(new_material.extract("stored_energy")[~seeded], 0.8)
    table = new_material.extract_regional_field("grain")
    assert table["grain"].is_unique
    assert set(numbers) <= set(table["grain"])
    assert len(new_material.extract("orientation")) == material.num_points


def test_new_grains_grow():
    material = grains(1.0, size=32.0, energy=1.0)
    new_material = nucleation(
        sites_per_area=0.003, periodic=True, subgrain_radius=1.0
    ).run(material)
    new = new_material.extract("grain") > material.extract("grain").max()
    annealing = BoundaryMigrationModel(1.0, GAMMA, time=6.0, periodic=True)
    annealed = new_material.run(annealing)
    assert new.any()
    assert np.sum(annealed.extract("grain") > material.extract("grain").max()) > (
        5 * new.sum()
    )


def test_grain_numbers_are_not_used_again():
    material = grains(1.0)
    first = nucleation(sites_per_area=0.01, seed=0).run(material)
    second = nucleation(sites_per_area=0.01, seed=1).run(first)
    table = second.extract_regional_field("grain")
    assert table["grain"].is_unique
    assert second.extract("grain").max() >= first.extract("grain").max()


def test_the_same_seed_gives_the_same_grains():
    material = grains(1.0)
    first, second = (nucleation(sites_per_area=0.01).run(material) for _ in range(2))
    assert_array_equal(first.extract("grain"), second.extract("grain"))


def test_orientations_per_point_are_refused():
    material = grains(1.0)
    material = material.remove_field("orientation", in_regional_field="grain")
    material = material.create_uniform_field("orientation", Orientation.random())
    with pytest.raises(ValueError, match="per grain"):
        nucleation().run(material)


def test_orientations_per_other_regions_are_refused():
    material = grains(1.0)
    material = material.remove_field("orientation", in_regional_field="grain")
    material = material.create_uniform_field("phase", 1).create_regional_fields(
        "phase", {"phase": [1], "orientation": [Orientation.identity()]}
    )
    with pytest.raises(ValueError, match="per grain"):
        nucleation().run(material)


def test_points_swept_and_swept_back_are_forgotten_too():
    # A ball grows into metal with a little stored energy, until the shell around it,
    # with more, drives it back
    n = 20
    x = np.indices((n, n, n)).reshape(3, -1).T
    r = np.linalg.norm(x - n / 2, axis=1)
    energy = np.where((r > 4) & (r < 6.5), 2.5, 0.0)
    material = Material(dimensions=[n, n, n]).create_fields(
        {"grain": (r <= 4).astype(int), "stored_energy": energy}
    )
    material = material.create_fields({"memory": Scalar(np.zeros((n**3, 34)), "ps")})

    def forgotten(passes):
        result = material
        for _ in range(passes):
            result = result.run(BoundaryMigrationModel(1.0, GAMMA, 12.0 / passes))
        return np.isnan(result.extract("memory").components[:, 24])

    assert_array_equal(forgotten(1), forgotten(24))


def test_values_are_checked():
    with pytest.raises(ValueError):
        NucleationModel(GAMMA, -1.0, 1.0)
    with pytest.raises(ValueError):
        NucleationModel(GAMMA, 1.0, 0.0)


def test_recrystallized_metal_starts_without_hardening():
    model = IsotropicElasticPlastic(
        modulus=120.0e3,
        shear_modulus=45.0e3,
        yield_stress=50.0,
        hardening_function=linear,
        hardening_properties={"hardening_rate": 2000.0},
    )

    def pull(material, start, **kwargs):
        loading = LoadSchedule.from_constant_uniaxial_strain_rate(1.0)
        solver = SmallStrainFFT(
            loading,
            start_time=start,
            end_time=start + 0.01,
            initial_time_increment=0.002,
            constitutive_model=model,
        )
        return material.run(solver, output_variables=["stored_energy"], **kwargs)

    material = grains(2.0)
    material = material.remove_field("stored_energy")
    deformed_material = pull(material, 0.0, remember=True)
    assert deformed_material.extract("stored_energy").components.min() > 0.0

    # Everything recrystallizes
    new_grains = nucleation(sites_per_area=0.05, periodic=True, subgrain_radius=100.0)
    annealing = BoundaryMigrationModel(1.0e4, GAMMA, time=1.0, periodic=True)
    annealed = deformed_material.run(new_grains).run(annealing)
    old = material.extract("grain").max()
    assert annealed.extract("grain").min() > old
    with warnings.catch_warnings():
        warnings.simplefilter("error", UserWarning)
        again = pull(annealed, 0.01)
    fresh = pull(annealed.remove_field("memory"), 0.01)
    assert_allclose(
        again.extract("stored_energy").components,
        fresh.extract("stored_energy").components,
        rtol=0.05,
    )


def test_empty_points_are_walls():
    n = 16
    x = np.indices((n, n, n))[0].ravel()
    # Two grains with an empty slab between them, and one grain boundary
    grain = np.where(x < 6, 0, 1)
    grain[x >= 12] = 2
    material = Material(dimensions=[n, n, n]).create_fields(
        {
            "grain": grain,
            "stored_energy": np.full(n**3, 2.0),
            "solid": np.where((x >= 4) & (x < 6), 0.0, 1.0),
        }
    )
    model = nucleation(sites_per_area=0.05)
    wall = material.create_fields({"grain": np.where(x < 12, 1, 2)})
    assert_allclose(
        model.expected_number(material), model.expected_number(wall), rtol=1.0e-12
    )
    new_material = model.run(material)
    seeded = new_material.extract("grain") != material.extract("grain")
    assert seeded.any()
    assert np.all(material.extract("solid")[seeded] > 0)


def test_a_field_with_several_times_gives_its_last():
    material = grains(2.0)
    energy = np.outer(material.extract("stored_energy"), [0.0, 1.0])
    timed = material.create_fields({"stored_energy": Scalar(energy, "pt")})

    assert nucleation().expected_number(timed) == nucleation().expected_number(material)

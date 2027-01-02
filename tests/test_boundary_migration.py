import numpy as np
import pytest
from materialite import Material, Scalar
from materialite.models import BoundaryMigrationModel
from numpy.testing import assert_allclose, assert_array_equal

M, GAMMA = 0.1, 0.6  # um/(s MPa) and MPa um, for lengths in um


def make_material(grain, spacing=1.0, energy=None):
    material = Material(dimensions=list(grain.shape), spacing=[spacing] * 3)
    fields = {"grain": grain.ravel()}
    if energy is not None:
        fields["stored_energy"] = energy.ravel()
    return material.create_fields(fields)


def fraction(material, grain):
    """Volume fraction of a grain, counting the parts of the points on its boundary."""
    components = material.extract("grain_fractions").components
    ids, fractions = components[:, :6], components[:, 6:]
    return (fractions * (ids == grain)).sum() / len(components)


def ball(n, radius):
    """Grain 1 is a ball of the given radius (in points) inside grain 0."""
    x, y, z = np.indices((n, n, n)) + 0.5 - n / 2
    return (x**2 + y**2 + z**2 < radius**2).astype(int)


@pytest.mark.parametrize("spacing", [1.0, 0.5])
def test_ball_shrinks_as_its_curvature_says(spacing):
    n, radius = int(24 / spacing), 8.0 / spacing
    material = make_material(ball(n, radius), spacing)
    model = BoundaryMigrationModel(M, GAMMA, time=50.0, periodic=True)
    squared_radius = []
    for _ in range(3):
        material = material.run(model)
        volume = fraction(material, 1) * (n * spacing) ** 3
        squared_radius.append((3 * volume / (4 * np.pi)) ** (2 / 3))

    assert_allclose(np.diff(squared_radius), -4 * M * GAMMA * 50.0, rtol=0.04)


@pytest.mark.parametrize("energy", [0.3, 0.003])
@pytest.mark.parametrize("normal, rtol", [((1, 0, 0), 0.01), ((1, 1, 0), 0.02)])
def test_flat_boundary_moves_however_small_the_push(energy, normal, rtol):
    n = 32
    x, y, _ = np.indices((n, n if normal[1] else 4, 4))
    phase = ((normal[0] * x + normal[1] * y + 0.5) / n) % 1.0
    grain = (phase >= 0.4).astype(int)
    material = make_material(grain, energy=energy * grain)
    time = 2.0 / (M * energy)  # a move of two points
    material = material.run(BoundaryMigrationModel(M, GAMMA, time / 4, periodic=True))
    before = fraction(material, 0)

    material = material.run(BoundaryMigrationModel(M, GAMMA, time, periodic=True))

    # Two boundaries, each of area |normal| / n per volume
    expected = 2 * np.linalg.norm(normal) / n * M * energy * time
    assert_allclose(fraction(material, 0) - before, expected, rtol=rtol)


def test_boundaries_meet_at_120_degrees():
    # Two grains side by side on a third, in a strip with walls. At 120 degrees the third grain
    # gains area at the rate pi * mobility * boundary_energy / 3
    n = 24
    x, y, _ = np.indices((n, 2 * n, 1))
    material = make_material(np.where(y < n // 2, 2, np.where(x < n // 2, 0, 1)))
    settle = (n / 2) ** 2 / (M * GAMMA)
    material = material.run(BoundaryMigrationModel(M, GAMMA, settle))
    before = fraction(material, 2) * 2 * n**2

    material = material.run(BoundaryMigrationModel(M, GAMMA, settle))

    rate = (fraction(material, 2) * 2 * n**2 - before) / settle
    assert_allclose(rate, np.pi * M * GAMMA / 3, rtol=0.03)


@pytest.mark.parametrize("radius, grows", [(4.0, False), (8.0, True)])
def test_ball_of_new_crystal_grows_above_the_critical_radius(radius, grows):
    # The critical radius is 2 * boundary_energy / energy = 6
    energy = 0.2
    grain = 1 - ball(24, radius)
    material = make_material(grain, energy=energy * grain)
    before = (grain == 0).sum()

    material = material.run(BoundaryMigrationModel(M, GAMMA, 150.0, periodic=True))

    assert (
        (material.extract("grain") == 0).sum() > before
        if grows
        else (material.extract("grain") == 0).sum() < before
    )


def polycrystal(num_grains=12):
    rng = np.random.default_rng(0)
    return (
        Material(dimensions=[16, 16, 16])
        .create_voronoi(num_regions=num_grains, periodic=True, label="grain", rng=rng)
        .assign_random_orientations(region_label="grain", rng=rng)
    )


def test_many_short_runs_equal_one_long_run():
    material = polycrystal()
    long = material.run(BoundaryMigrationModel(M, GAMMA, 40.0, periodic=True))
    short = material
    for _ in range(6):  # the same time steps as the long run takes
        short = short.run(BoundaryMigrationModel(M, GAMMA, 40.0 / 6, periodic=True))

    assert_array_equal(short.extract("grain"), long.extract("grain"))


def seeded_polycrystal(num_grains=12, energy=0.4, num_new=2):
    """Grains whose boundaries have settled, with new ones, free of stored energy, on them."""
    material = polycrystal(num_grains)
    material = material.run(BoundaryMigrationModel(M, GAMMA, 20.0, periodic=True))
    grain = material.extract("grain").reshape(16, 16, 16)
    energy = np.full(grain.shape, energy)
    on_a_boundary = np.flatnonzero(
        np.any([grain != np.roll(grain, 1, axis) for axis in range(3)], axis=0)
    )
    index = np.indices(grain.shape).reshape(3, -1)
    rng = np.random.default_rng(0)
    for number, center in enumerate(rng.choice(on_a_boundary, num_new, replace=False)):
        away = (index - index[:, [center]] + 8) % 16 - 8
        new = ((away**2).sum(0) <= 2.5**2).reshape(grain.shape)
        grain[new] = 100 + number
        energy[new] = 0.0
    return material.create_fields(
        {"grain": grain.ravel(), "stored_energy": energy.ravel()}
    )


# The second case has more grains near many points than a point can hold
@pytest.mark.parametrize("num_grains, num_new", [(12, 2), (30, 3)])
def test_new_grains_grow_however_short_the_runs(num_grains, num_new):
    material = seeded_polycrystal(num_grains, energy=3.0, num_new=num_new)
    long = material.run(BoundaryMigrationModel(M, GAMMA, 8.0, periodic=True))
    short = material
    for _ in range(64):
        short = short.run(BoundaryMigrationModel(M, GAMMA, 8.0 / 64, periodic=True))

    new = [(result.extract("grain") >= 100).mean() for result in (long, short)]
    assert new[0] > (material.extract("grain") >= 100).mean() + 0.05
    assert_allclose(new[1], new[0], rtol=0.15)


def test_a_run_in_parts_is_one_run():
    material = seeded_polycrystal()
    # The whole run takes 8 time steps, and each part is one of them
    model = BoundaryMigrationModel(M, GAMMA, 16.0, periodic=True)
    part = BoundaryMigrationModel(M, GAMMA, 2.0, periodic=True)
    long = material.run(model)
    short = material
    for _ in range(8):
        short = short.run(part)

    for label in ("grain", "stored_energy"):
        assert_array_equal(short.extract(label), long.extract(label))
    assert_array_equal(
        short.extract("grain_fractions").components,
        long.extract("grain_fractions").components,
    )


def test_energy_changed_between_runs_is_used():
    material = seeded_polycrystal()
    model = BoundaryMigrationModel(M, GAMMA, 2.0, periodic=True)
    material = material.run(model)
    recovered = material.create_fields(
        {"stored_energy": 0.5 * material.extract("stored_energy")}
    )

    result = recovered.run(model)
    # as for a Material that keeps no energies from the run before
    fresh = recovered.remove_field("grain_fractions_energy").run(model)

    assert_array_equal(
        result.extract("grain_fractions").components,
        fresh.extract("grain_fractions").components,
    )


def test_a_grain_leaves_no_trace_far_from_it():
    material = polycrystal().run(BoundaryMigrationModel(M, GAMMA, 100.0, periodic=True))
    components = material.extract("grain_fractions").components
    ids, fractions = components[:, :6], components[:, 6:]
    grain = material.extract("grain").reshape(16, 16, 16)
    index = np.indices(grain.shape).reshape(3, -1).T
    for number in np.unique(grain):
        # distance from the grain's own points, in a periodic box
        own = index[grain.ravel() == number]
        away = (index[:, None, :] - own[None] + 8) % 16 - 8
        far = np.sqrt((away**2).sum(-1).min(1)) > 4.0
        assert (fractions * (ids == number)).sum(1)[far].max(initial=0.0) < 2e-3


def test_a_point_that_changes_grain_is_a_new_crystal():
    material = polycrystal()
    energy = 0.05 * (material.extract("grain") % 3)
    material = material.create_fields({"stored_energy": energy})
    old_grain = material.extract("grain")
    old_orientation = material.extract("orientation").rotation_matrix
    orientation_of = {g: old_orientation[old_grain == g][0] for g in old_grain}

    result = material.run(BoundaryMigrationModel(M, GAMMA, 50.0, periodic=True))

    grain = result.extract("grain")
    changed = grain != old_grain
    assert changed.any()
    stored = result.extract("stored_energy")
    assert_array_equal(stored[changed], 0.0)
    # Elsewhere it is kept, except at a few points that a boundary took and gave back
    swept = (stored != energy) & ~changed
    assert_array_equal(stored[swept], 0.0)
    assert swept.sum() < 0.1 * changed.sum()
    expected = np.array([orientation_of[g] for g in grain])
    assert_allclose(result.extract("orientation").rotation_matrix, expected)


def test_points_given_a_new_grain_start_afresh():
    material = polycrystal().run(BoundaryMigrationModel(M, GAMMA, 20.0, periodic=True))
    grain = material.extract("grain")
    grain[:100] = 99
    material = material.create_fields({"grain": grain})

    result = material.run(BoundaryMigrationModel(M, GAMMA, 0.0, periodic=True))

    assert_array_equal(result.extract("grain"), grain)
    components = result.extract("grain_fractions").components[:100]
    assert_array_equal(components[:, 0], 99)
    assert_array_equal(components[:, 6], 1.0)


def test_one_grain_stays():
    material = make_material(np.zeros((4, 4, 1), int))

    result = material.run(BoundaryMigrationModel(M, GAMMA, 100.0))

    assert_array_equal(result.extract("grain"), 0)
    assert "stored_energy" not in result.get_fields()


def test_unequal_spacing_is_refused():
    material = Material(dimensions=[4, 4, 4], spacing=[1, 2, 1])
    material = material.create_fields({"grain": np.zeros(64, int)})

    with pytest.raises(ValueError, match="equal spacing"):
        material.run(BoundaryMigrationModel(M, GAMMA, 1.0))
    for bad in [(M, GAMMA, -1.0), (M, GAMMA, np.nan), (M, 0.0, 1.0)]:
        with pytest.raises(ValueError, match="must be"):
            BoundaryMigrationModel(*bad)


def test_grain_numbers_and_stored_energy_are_checked():
    material = polycrystal()
    energy = np.full(material.num_points, 0.1)
    energy[0] = np.nan
    model = BoundaryMigrationModel(M, GAMMA, 1.0)

    with pytest.raises(ValueError, match="finite"):
        material.create_fields({"stored_energy": energy}).run(model)
    with pytest.raises(ValueError, match="whole"):
        make_material(np.full((4, 4, 4), 0.5)).run(model)


def test_stored_energy_given_per_grain():
    material = polycrystal()
    grains = np.unique(material.extract("grain"))
    material = material.create_regional_fields(
        "grain", {"grain": grains, "stored_energy": 0.05 * (grains % 3)}
    )

    result = material.run(BoundaryMigrationModel(M, GAMMA, 20.0, periodic=True))

    again = result.run(BoundaryMigrationModel(M, GAMMA, 1.0, periodic=True))
    assert (again.extract("stored_energy") == 0).any()
    assert "orientation" in again.get_fields()


def test_large_stored_energy_that_is_nearly_uniform():
    # Nothing is stored behind a boundary that has moved, so a large energy drives it hard even
    # where it hardly differs between grains. The time steps must be short enough for that
    n = 96
    grain = (np.arange(n) >= 24).astype(int).reshape(n, 1, 1)
    material = make_material(grain, energy=2.0 - 0.01 * (grain == 0))
    long = material.run(BoundaryMigrationModel(M, GAMMA, 100.0, periodic=True))
    short = material
    for _ in range(200):
        short = short.run(BoundaryMigrationModel(M, GAMMA, 0.5, periodic=True))

    assert_allclose(fraction(long, 0), fraction(short, 0), rtol=0.03)


def test_too_coarse_a_spacing_is_warned_about():
    grain = (np.arange(16) >= 8).astype(int).reshape(16, 1, 1)
    material = make_material(grain, energy=40.0 * grain)

    with pytest.warns(UserWarning, match="too slowly"):
        material.run(BoundaryMigrationModel(M, GAMMA, 0.1))


@pytest.mark.parametrize("axis", [0, 1, 2])
def test_walls_are_mirrors(axis):
    # Half a disc on a face shrinks as a whole disc does away from faces
    x, y = np.indices((32, 16)) + 0.5
    half_disc = ((x - 16) ** 2 + y**2 < 10**2).astype(int)[:, :, None]
    # the face is the one where the index along axis is 0
    grain = np.moveaxis(half_disc, (0, 1, 2), ((axis + 1) % 3, axis, (axis + 2) % 3))
    material = make_material(grain)
    for _ in range(2):
        material = material.run(BoundaryMigrationModel(M, GAMMA, 100.0))

    # dA/dt of a whole disc is -2 pi M gamma
    lost = half_disc.sum() - fraction(material, 1) * grain.size
    assert_allclose(lost, np.pi * M * GAMMA * 200.0, rtol=0.05)

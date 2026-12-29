import numpy as np
import pandas as pd
import pytest  # Includes: tmp_path, mocker
from materialite import Material, reroll
from materialite.models import GrainCoarseningModel
from materialite.models.grain_coarsening_model import (
    _get_energy,
    _get_neighbors,
    calculate_potts_energy,
)
from numpy.testing import assert_array_equal


@pytest.fixture
def model():
    max_grain_id = 1
    num_attempts = 300
    seed = 12345
    # sample_points = [5, 2, 3]
    # test_spins = [0, 0, 1]
    return GrainCoarseningModel(
        max_grain_id=max_grain_id, num_flip_attempts=num_attempts, seed=seed
    )


@pytest.fixture
def material():
    material = Material(dimensions=[2, 2, 2], spacing=[3, 3, 3])
    spin_field = np.ones(8)
    spin_field[3] = 0
    material = material.create_fields({"grain": spin_field})
    material = material.create_uniform_field("temperature", 1.0)
    material = material.create_uniform_field("mobility", 1.0)

    return material


def test_assign_neighbors():
    material = Material(dimensions=[2, 2, 3])
    neighbors, num_neighbors = _get_neighbors(material, np.sqrt(3))
    expected_num_neighbors = [7, 11, 7, 7, 11, 7, 7, 11, 7, 7, 11, 7]
    raw_neighbors = [
        [10, 9, 7, 6, 4, 3, 1],
        [11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 0],
        [11, 10, 8, 7, 5, 4, 1],
        [10, 9, 7, 6, 4, 1, 0],
        [11, 10, 9, 8, 7, 6, 5, 3, 2, 1, 0],
        [11, 10, 8, 7, 4, 2, 1],
        [10, 9, 7, 4, 3, 1, 0],
        [11, 10, 9, 8, 6, 5, 4, 3, 2, 1, 0],
        [11, 10, 7, 5, 4, 2, 1],
        [10, 7, 6, 4, 3, 1, 0],
        [11, 9, 8, 7, 6, 5, 4, 3, 2, 1, 0],
        [10, 8, 7, 5, 4, 2, 1],
    ]
    expected_neighbors = np.array([r + [-1] * (27 - len(r)) for r in raw_neighbors])
    assert_array_equal(num_neighbors, expected_num_neighbors)

    assert_array_equal(np.sort(neighbors[0])[::-1], expected_neighbors[0])
    assert_array_equal(np.sort(neighbors[2])[::-1], expected_neighbors[2])
    assert_array_equal(np.sort(neighbors[5])[::-1], expected_neighbors[5])


@pytest.mark.parametrize(
    "distance, expected",
    [(0.5, 0), (1, 6), (np.sqrt(2), 18), (np.sqrt(3), 26), (2, 32), (3, 122)],
)
def test_neighborhood_distance_sets_number_of_neighbors(distance, expected):
    material = Material(dimensions=[7, 7, 7])
    neighbors, num_neighbors = _get_neighbors(material, distance)
    ids = material.extract(["x_id", "y_id", "z_id"])
    center = np.flatnonzero(np.all(ids == 3, axis=1))[0]
    distances = np.linalg.norm(ids - 3, axis=1)
    assert num_neighbors[center] == expected
    assert_array_equal(
        np.sort(neighbors[center, :expected]),
        np.flatnonzero((distances > 0) & (distances < distance + 1e-6)),
    )


def test_run_model(model, material):
    expected_spins = np.ones(8, dtype=int)
    expected_successful_attempts = 300

    new_material = model(material)

    assert_array_equal(new_material.extract("grain"), expected_spins)
    assert (
        new_material.state["successful_flip_attempts"] == expected_successful_attempts
    )


def test_get_energy():
    material = Material(dimensions=[2, 2, 3])
    neighbors, num_neighbors = _get_neighbors(material, np.sqrt(3))

    spin_field = np.ones(12)
    material = material.create_fields({"grain": spin_field})
    num_points = 12

    current_energy = _get_energy(num_points, neighbors, num_neighbors, spin_field)
    expected_energy = 0
    assert_array_equal(current_energy, expected_energy)

    spin_field[3] = 0

    current_energy = _get_energy(num_points, neighbors, num_neighbors, spin_field)
    expected_energy = 14
    assert_array_equal(current_energy, expected_energy)


@pytest.mark.parametrize("only_neighbors", [True, False])
@pytest.mark.parametrize("neighborhood_distance", [np.sqrt(3), 2])
def test_recorded_energy_is_energy_of_grains(only_neighbors, neighborhood_distance):
    grain = np.random.default_rng(0).integers(0, 4, 216)
    material = Material(dimensions=[6, 6, 6]).create_fields({"grain": grain})

    def run(num_flip_attempts):
        model = GrainCoarseningModel(
            max_grain_id=4,
            num_flip_attempts=num_flip_attempts,
            neighborhood_distance=neighborhood_distance,
            seed=1,
            only_neighbors=only_neighbors,
            record_frequency=100,
            kbTs=1.0,
        )
        return model(material), model

    recorded_energy = run(1000)[0].recorded_energy
    energies = [calculate_potts_energy(*run(100 * i)) for i in range(10)]
    assert_array_equal(recorded_energy, energies)
    assert len(np.unique(recorded_energy)) > 5


def test_calculate_potts_energy(model, material):
    current_energy = calculate_potts_energy(material, model)
    expected_energy = 14
    assert_array_equal(current_energy, expected_energy)


def test_default_random_numbers_are_unchanged():
    grains = np.random.default_rng(1).integers(0, 20, size=1000)
    material = Material([10, 10, 10]).create_fields({"grain": grains})
    model = GrainCoarseningModel(num_flip_attempts=20000, seed=3, kbTs=0.8)
    new_material = model(material)
    assert new_material.successful_flip_attempts == 15215
    assert new_material.recorded_energy == [19918]
    assert new_material.extract("grain").sum() == 10000


@pytest.mark.parametrize("only_neighbors", [True, False])
def test_record_frequency_zero_records_nothing(material, only_neighbors):
    model = GrainCoarseningModel(
        max_grain_id=2,
        num_flip_attempts=10,
        only_neighbors=only_neighbors,
        record_frequency=0,
    )
    new_material = model(material)

    assert len(new_material.recorded_energy) == 0


@pytest.mark.parametrize("only_neighbors", [True, False])
def test_zero_kbTs_accepts_no_flip_that_raises_the_energy(only_neighbors):
    material = Material(dimensions=[8, 8, 8])
    neighbors, num_neighbors = _get_neighbors(material, np.sqrt(3))
    num_points = material.num_points
    spin_field = np.random.default_rng(0).integers(0, 10, num_points)
    mobility_field = np.ones(num_points, dtype=np.float32)
    # The arguments after the neighbor table: num_flip_attempts, [max_spin,]
    # num_points, seed, record_frequency, kbTs
    if only_neighbors:
        flip = GrainCoarseningModel._do_neighbor_flips
        settings = (1, num_points, None, 0, 0.0)
    else:
        flip = GrainCoarseningModel._do_flips
        settings = (1, 10, num_points, None, 0, 0.0)

    # One flip attempt at a time: the energy must never go up
    first_energy = _get_energy(num_points, neighbors, num_neighbors, spin_field)
    last_energy = first_energy
    for _ in range(3000):
        flip(spin_field, mobility_field, neighbors, num_neighbors, *settings)
        new_energy = _get_energy(num_points, neighbors, num_neighbors, spin_field)
        assert new_energy <= last_energy
        last_energy = new_energy

    assert last_energy < first_energy


def test_neighborhood_distance_changes_between_runs():
    material = Material(dimensions=[6, 6, 6])
    grains = np.random.default_rng(0).integers(0, 5, material.num_points)
    material = material.create_fields({"grain": grains})
    wide = GrainCoarseningModel(num_flip_attempts=0, neighborhood_distance=np.sqrt(3))
    narrow = GrainCoarseningModel(
        num_flip_attempts=2000, neighborhood_distance=1, seed=1
    )
    after_wide = wide(material)
    assert calculate_potts_energy(after_wide, narrow) == calculate_potts_energy(
        material, narrow
    )
    result = narrow(after_wide)
    assert result.num_neighbors.max() == 6
    assert_array_equal(result.extract("grain"), narrow(material).extract("grain"))


def test_neighbors_are_kept_for_the_next_run(model, material, monkeypatch):
    material = model(material)
    # Looking for them again would raise an error
    monkeypatch.setattr(
        "materialite.models.grain_coarsening_model._get_neighbors", None
    )
    model(material)
    calculate_potts_energy(material, model)


def grow_with_every_turn(material, num_sweeps, distance, max_spin, kbTs):
    # What the model does with luck, in plain Python and without skipping any turn
    points = material.extract(["x_id", "y_id", "z_id"])
    grain, luck = material.extract("grain").copy(), material.extract("luck")
    for _ in range(num_sweeps):
        turns = []
        for point in range(len(luck)):
            roll, time = 1, -np.log1p(-reroll(luck[point], 1))
            while time < 1:
                chances = reroll(luck[point], roll + 1), reroll(luck[point], roll + 2)
                turns.append((time, point, *chances))
                roll += 3
                time -= np.log1p(-reroll(luck[point], roll))
        for _, point, chance, choice in sorted(turns):
            distances = np.linalg.norm(points - points[point], axis=1)
            neighbors = np.flatnonzero((distances > 0) & (distances < distance + 1e-8))
            if max_spin is None:
                test_spin = grain[neighbors[int(choice * len(neighbors))]]
            else:
                test_spin = int(choice * max_spin)
            num_same = np.sum(grain[neighbors] == grain[point])
            energy_change = max(0, num_same - np.sum(grain[neighbors] == test_spin))
            if (
                energy_change == 0
                or kbTs
                and np.exp(-0.5 * energy_change / kbTs) > chance
            ):
                grain[point] = test_spin
        luck = reroll(luck, 0)
    return grain, luck


@pytest.mark.parametrize("distance", [1, np.sqrt(3), 2])
@pytest.mark.parametrize("max_spin", [None, 3])
@pytest.mark.parametrize("kbTs", [0, 0.01, 1.0])
def test_skipped_turns_change_nothing(distance, max_spin, kbTs):
    material = Material(dimensions=[8, 5, 6])
    rng = np.random.default_rng(0)
    grain = np.where(material.extract("x") < 5, 0, rng.integers(0, 3, 240))
    material = material.create_fields({"grain": grain, "luck": rng.random(240)})
    model = GrainCoarseningModel(
        num_flip_attempts=3 * 240,
        neighborhood_distance=distance,
        only_neighbors=max_spin is None,
        max_grain_id=max_spin,
        kbTs=kbTs,
    )

    new_material = model(material)

    grain, luck = grow_with_every_turn(material, 3, distance, max_spin, kbTs)
    assert_array_equal(new_material.extract("grain"), grain)
    assert_array_equal(new_material.extract("luck"), luck)
    assert np.any(grain != material.extract("grain"))
    # The energy is recorded before each sweep
    assert new_material.recorded_energy[0] == calculate_potts_energy(material, model)
    last_energy = model(new_material).recorded_energy[0]
    assert last_energy == calculate_potts_energy(new_material, model)

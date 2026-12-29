# Copyright 2025 United States Government as represented by the Administrator of the
# National Aeronautics and Space Administration.  All Rights Reserved.
#
# The Materialite platform is licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

import random

import numpy as np
from materialite.keyed_random import KeyedRandom
from materialite.models import Model
from numba import jit
from scipy import spatial


class GrainCoarseningModel(Model):
    """
    Grain coarsening by the Potts Monte Carlo method.

    Only the options that are not described by their names are listed here.

    Parameters
    ----------
    sweeps : int, optional
        Number of flip attempts per point. Overrides num_flip_attempts, which is a
        total for the whole material.
    keyed : bool, default False
        If True, take the random numbers from the place and sweep of each attempt
        (see ``KeyedRandom``). The rules of coarsening are the same, but any part of
        a larger material can then be calculated on its own (see ``find_border``).
        This needs sweeps, and a field of seeds in the material. Give two runs on
        the same material a different `seed` so that they do not share their luck.
    """

    def __init__(
        self,
        max_grain_id=20,
        num_flip_attempts=100,
        neighborhood_distance=np.sqrt(3),
        seed=None,
        only_neighbors=True,
        auto_assign_fields=False,
        temperature_mobility_relationship=None,
        record_frequency=100000,
        kbTs=0.00000001,
        sweeps=None,
        keyed=False,
    ):
        self.max_grain_id = max_grain_id
        self.num_flip_attempts = num_flip_attempts
        self.neighborhood_distance = neighborhood_distance
        self.seed = seed
        self.only_neighbors = only_neighbors
        self.record_frequency = record_frequency
        self.kbTs = kbTs
        self.temperature_mobility_relationship = temperature_mobility_relationship
        self.auto_assign_fields = auto_assign_fields
        self.sweeps = sweeps
        self.keyed = keyed
        if keyed and sweeps is None:
            raise ValueError(
                "Set sweeps to use keyed random numbers. num_flip_attempts is a total for the whole material, so the result would depend on where the material is cut."
            )

    def run(
        self,
        material,
        grain_label="grain",
        mobility_label="mobility",
        temperature_label="temperature",
        seed_label="seed",
    ):
        keyed_rng = None
        if self.keyed:
            stream = ("grain coarsening", self.seed)
            keyed_rng = KeyedRandom.from_material(
                material, stream, step=-1, seed_label=seed_label
            )
        num_flip_attempts = self.num_flip_attempts
        if self.sweeps is not None:
            num_flip_attempts = round(self.sweeps * material.num_points)

        try:
            spin_field = material.extract(grain_label).astype(int)
        except KeyError:
            rng = keyed_rng or np.random.default_rng(self.seed)
            spin_field = rng.integers(0, self.max_grain_id, size=material.num_points)
        try:
            mobility_field = material.extract(mobility_label).astype(np.float32)
        except KeyError:
            mobility_field = np.ones(material.num_points, dtype=np.float32)
        try:
            temperature_field = material.extract(temperature_label).astype(np.float32)
        except KeyError:
            temperature_field = np.ones(material.num_points, dtype=np.float32)

        if hasattr(material, "neighbors") and hasattr(material, "num_neighbors"):
            neighbors = material.neighbors
            num_neighbors = material.num_neighbors
        else:
            neighbors, num_neighbors = _get_neighbors(
                material, self.neighborhood_distance
            )

        if callable(self.temperature_mobility_relationship):
            mobility_field = self.temperature_mobility_relationship(temperature_field)

        if keyed_rng is not None:
            new_spin_field, successful_flip_attempts, recorded_energy = (
                self._do_keyed_flips(
                    spin_field, mobility_field, neighbors, num_neighbors, keyed_rng
                )
            )
        elif self.only_neighbors:
            new_spin_field, successful_flip_attempts, recorded_energy = (
                self._do_neighbor_flips(
                    spin_field,
                    mobility_field,
                    neighbors,
                    num_neighbors,
                    num_flip_attempts,
                    material.num_points,
                    self.seed,
                    self.record_frequency,
                    self.kbTs,
                )
            )
        else:
            new_spin_field, successful_flip_attempts, recorded_energy = self._do_flips(
                spin_field,
                mobility_field,
                neighbors,
                num_neighbors,
                num_flip_attempts,
                self.max_grain_id,
                material.num_points,
                self.seed,
                self.record_frequency,
                self.kbTs,
            )

        new_material = material.create_fields(
            {
                grain_label: new_spin_field,
                mobility_label: mobility_field,
                temperature_label: temperature_field,
            }
        )

        new_material.state["successful_flip_attempts"] = successful_flip_attempts

        # Not a recommended way of attaching data to a Material - should be fields or state instead
        new_material.neighbors = neighbors
        new_material.num_neighbors = num_neighbors
        new_material.recorded_energy = recorded_energy
        new_material.successful_flip_attempts = successful_flip_attempts

        return new_material

    def _do_keyed_flips(
        self, spin_field, mobility_field, neighbors, num_neighbors, rng
    ):
        # Put the neighbors of every point in the same order, wherever it is cut
        neighbors = np.sort(np.where(neighbors == -1, len(neighbors), neighbors))
        num_attempts = 0
        successful_flip_attempts = 0
        recorded_energy = []
        for sweep in range(self.sweeps):
            points, chances = rng.at(sweep).events(rate=1.0)
            successes, energies = _do_sweep(
                spin_field,
                mobility_field,
                neighbors,
                num_neighbors,
                points,
                chances,
                num_attempts,
                0 if self.only_neighbors else self.max_grain_id,
                self.record_frequency,
                self.kbTs,
            )
            num_attempts += len(points)
            successful_flip_attempts += successes
            recorded_energy.extend(energies)

        return spin_field, successful_flip_attempts, recorded_energy

    @staticmethod
    @jit(nopython=True)
    def _do_flips(
        spin_field,
        mobility_field,
        neighbors,
        num_neighbors,
        num_flip_attempts,
        max_spin,
        num_points,
        seed,
        record_frequency,
        kbTs,
    ):
        if seed is not None:
            random.seed(seed)
        successful_flip_attempts = 0
        recorded_energy = []

        for current_flip in range(num_flip_attempts):
            if current_flip % record_frequency == 0:
                recorded_energy.append(
                    _get_energy(num_points, neighbors, num_neighbors, spin_field)
                )

            sample_point = random.randrange(0, num_points, 1)

            # Check if mobility is greater than random value. If not, will
            # not accept so skip
            probability_check = random.random()
            if mobility_field[sample_point] < probability_check:
                continue

            # randrange excludes max_spin, matching the 0 to max_grain_id - 1
            # range used when the grain field is generated
            test_spin = random.randrange(0, max_spin)
            successful_flip_attempts += _try_flip(
                spin_field,
                mobility_field,
                neighbors,
                num_neighbors,
                sample_point,
                test_spin,
                probability_check,
                kbTs,
            )

        return spin_field, successful_flip_attempts, recorded_energy

    @staticmethod
    @jit(nopython=True)
    def _do_neighbor_flips(
        spin_field,
        mobility_field,
        neighbors,
        num_neighbors,
        num_flip_attempts,
        num_points,
        seed,
        record_frequency,
        kbTs,
    ):
        if seed is not None:
            random.seed(seed)
        successful_flip_attempts = 0
        recorded_energy = []

        for current_flip in range(num_flip_attempts):

            if current_flip % record_frequency == 0:
                recorded_energy.append(
                    _get_energy(num_points, neighbors, num_neighbors, spin_field)
                )

            sample_point = random.randrange(0, num_points, 1)

            # Check if mobility is greater than random value. If not, will
            # not accept so skip
            probability_check = random.random()
            if mobility_field[sample_point] < probability_check:
                continue

            neighbor_range = num_neighbors[sample_point]
            eligible_spins = [
                spin_field[neighbors[sample_point, n]] for n in range(neighbor_range)
            ]
            test_spin_idx = random.randrange(0, neighbor_range)
            test_spin = eligible_spins[test_spin_idx]

            # If new spin is previous spin, energy will be the same
            if test_spin == spin_field[sample_point]:
                successful_flip_attempts += 1  # Not clear if this should count
                continue

            successful_flip_attempts += _try_flip(
                spin_field,
                mobility_field,
                neighbors,
                num_neighbors,
                sample_point,
                test_spin,
                probability_check,
                kbTs,
            )

        return spin_field, successful_flip_attempts, recorded_energy


@jit(nopython=True)
def _do_sweep(
    spin_field,
    mobility_field,
    neighbors,
    num_neighbors,
    points,
    chances,
    num_previous_attempts,
    max_spin,
    record_frequency,
    kbTs,
):
    # max_spin = 0 means that a point can only take the spin of a neighbor
    successful_flip_attempts = 0
    recorded_energy = [0 for _ in range(0)]

    for i, sample_point in enumerate(points):
        if (num_previous_attempts + i) % record_frequency == 0:
            recorded_energy.append(
                _get_energy(len(spin_field), neighbors, num_neighbors, spin_field)
            )
        spin_choice, probability_check = chances[i]
        if mobility_field[sample_point] < probability_check:
            continue
        if max_spin:
            test_spin = int(spin_choice * max_spin)
        elif num_neighbors[sample_point]:
            neighbor = int(spin_choice * num_neighbors[sample_point])
            test_spin = spin_field[neighbors[sample_point, neighbor]]
        else:
            continue
        successful_flip_attempts += _try_flip(
            spin_field,
            mobility_field,
            neighbors,
            num_neighbors,
            sample_point,
            test_spin,
            probability_check,
            kbTs,
        )

    return successful_flip_attempts, recorded_energy


@jit(nopython=True)
def _try_flip(
    spin_field,
    mobility_field,
    neighbors,
    num_neighbors,
    sample_point,
    test_spin,
    probability_check,
    kbTs,
):
    current_energy = 0
    test_energy = 0
    for n in range(num_neighbors[sample_point]):
        spin_to_check = spin_field[neighbors[sample_point, n]]
        current_energy += spin_to_check != spin_field[sample_point]
        test_energy += spin_to_check != test_spin

    if test_energy > current_energy:
        dE = 0.5 * (test_energy - current_energy)
        if np.exp(-dE / kbTs) * mobility_field[sample_point] <= probability_check:
            return False

    spin_field[sample_point] = test_spin
    return True


def _get_neighbors(material, neighborhood_distance):
    points = material.extract(["x_id", "y_id", "z_id"])
    epsilon = 10 ** (-8)
    distances, neighbors = spatial.KDTree(points).query(
        points,
        k=27,
        distance_upper_bound=(neighborhood_distance + epsilon),
        workers=-1,
    )
    neighbors[distances == 0] = -1
    neighbors[np.isinf(distances)] = -1
    neighbors = np.roll(neighbors, -1, axis=1)
    distances = np.roll(distances, -1, axis=1)  # Not needed for this application

    num_neighbors = np.sum(neighbors != -1, axis=1)
    return neighbors, num_neighbors


# This assumes that material has a grain, and will break if it does not
def calculate_potts_energy(material, model: GrainCoarseningModel):
    if hasattr(material, "neighbors") and hasattr(material, "num_neighbors"):
        neighbors = material.neighbors
        num_neighbors = material.num_neighbors
    else:
        neighbors, num_neighbors = _get_neighbors(material, model.neighborhood_distance)

    num_points = material.num_points
    spin_field = material.extract("grain").astype(int)
    current_energy = _get_energy(num_points, neighbors, num_neighbors, spin_field)

    return current_energy


@jit(nopython=True)
def _get_energy(num_points, neighbors, num_neighbors, spin_field):
    current_energy = 0
    for sample_point in range(num_points):
        neighbor_range = num_neighbors[sample_point]
        for n in range(neighbor_range):
            spin_to_check = spin_field[neighbors[sample_point, n]]
            current_energy += spin_to_check != spin_field[sample_point]

    return current_energy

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
from heapq import heappop, heappush

import numpy as np
from materialite.luck import reroll
from materialite.models import Model
from numba import jit
from scipy import spatial

UNKNOWN = np.iinfo(np.int64).min


class GrainCoarseningModel(Model):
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

    def run(
        self,
        material,
        grain_label="grain",
        mobility_label="mobility",
        temperature_label="temperature",
    ):
        luck = None
        if "luck" in material.get_fields():
            # The material is from a Part, so chance has to follow from the luck
            if grain_label not in material.get_fields():
                material = material.create_random_integer_field(
                    grain_label, self.max_grain_id
                )
            luck = material.extract("luck")
            if self.seed is not None:
                luck = reroll(luck, self.seed)
        try:
            spin_field = material.extract(grain_label).astype(int)
        except KeyError:
            rng = np.random.default_rng(self.seed)
            spin_field = rng.integers(0, self.max_grain_id, size=material.num_points)
        try:
            mobility_field = material.extract(mobility_label).astype(np.float32)
        except KeyError:
            mobility_field = np.ones(material.num_points, dtype=np.float32)
        try:
            temperature_field = material.extract(temperature_label).astype(np.float32)
        except KeyError:
            temperature_field = np.ones(material.num_points, dtype=np.float32)

        if luck is None:
            neighbors, num_neighbors = _reuse_or_get_neighbors(
                material, self.neighborhood_distance
            )

        if callable(self.temperature_mobility_relationship):
            mobility_field = self.temperature_mobility_relationship(temperature_field)

        is_solid = self.get_solid(material) > 0
        if luck is None:
            solid_neighbors, num_solid_neighbors = _drop_empty_neighbors(
                neighbors, num_neighbors, is_solid
            )
            solid_mobility = mobility_field * (num_solid_neighbors > 0)

        if luck is not None:
            is_box = "known" in material.fields
            spins = spin_field
            if is_box:
                spins = np.where(material.extract("known"), spin_field, UNKNOWN)
            attempts_per_point = self.num_flip_attempts / material.num_points
            new_spin_field, successful_flip_attempts, recorded_energy, luck = (
                _do_flips_from_luck(
                    spins,
                    mobility_field,
                    luck,
                    None if np.all(is_solid) else is_solid,
                    tuple(int(n) for n in material.dimensions),
                    _get_offsets(self.neighborhood_distance),
                    attempts_per_point,
                    None if self.only_neighbors else self.max_grain_id,
                    self.kbTs,
                    is_box,
                )
            )
            luck_fields = {"luck": luck}
            if is_box:
                known = new_spin_field != UNKNOWN
                new_spin_field = np.where(known, new_spin_field, spin_field)
                luck_fields["known"] = known
                material.state["rates"].append(attempts_per_point)
        elif self.only_neighbors:
            new_spin_field, successful_flip_attempts, recorded_energy = (
                self._do_neighbor_flips(
                    spin_field,
                    solid_mobility,
                    solid_neighbors,
                    num_solid_neighbors,
                    self.num_flip_attempts,
                    material.num_points,
                    self.seed,
                    self.record_frequency,
                    self.kbTs,
                )
            )
        else:
            new_spin_field, successful_flip_attempts, recorded_energy = self._do_flips(
                spin_field,
                solid_mobility,
                solid_neighbors,
                num_solid_neighbors,
                self.num_flip_attempts,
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
            | ({} if luck is None else luck_fields)
        )

        new_material.state["successful_flip_attempts"] = successful_flip_attempts

        # Not a recommended way of attaching data to a Material - should be fields or state instead
        if luck is None:
            new_material.neighbors = neighbors
            new_material.num_neighbors = num_neighbors
            new_material.neighborhood_distance = self.neighborhood_distance
        new_material.recorded_energy = recorded_energy
        new_material.successful_flip_attempts = successful_flip_attempts

        return new_material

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
        energy = _get_energy(num_points, neighbors, num_neighbors, spin_field)
        recorded_energy = []

        for current_flip in range(num_flip_attempts):
            if record_frequency > 0 and current_flip % record_frequency == 0:
                recorded_energy.append(energy)

            sample_point = random.randrange(0, num_points, 1)

            # Check if mobility is greater than random value. If not, will
            # not accept so skip
            probability_check = random.random()
            if mobility_field[sample_point] < probability_check:
                continue

            # randrange excludes max_spin, matching the 0 to max_grain_id - 1
            # range used when the grain field is generated
            test_spin = random.randrange(0, max_spin)
            energy_change = _get_energy_change(
                sample_point, test_spin, neighbors, num_neighbors, spin_field
            )
            if (
                energy_change <= 0
                or kbTs > 0
                and np.exp(-0.5 * energy_change / kbTs) * mobility_field[sample_point]
                > probability_check
            ):
                spin_field[sample_point] = test_spin
                successful_flip_attempts += 1
                energy += 2 * energy_change  # Each pair of neighbors counts twice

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
        energy = _get_energy(num_points, neighbors, num_neighbors, spin_field)
        recorded_energy = []

        for current_flip in range(num_flip_attempts):

            if record_frequency > 0 and current_flip % record_frequency == 0:
                recorded_energy.append(energy)

            sample_point = random.randrange(0, num_points, 1)

            # Check if mobility is greater than random value. If not, will
            # not accept so skip
            probability_check = random.random()
            if mobility_field[sample_point] < probability_check:
                continue

            test_neighbor = random.randrange(0, num_neighbors[sample_point])
            test_spin = spin_field[neighbors[sample_point, test_neighbor]]

            # If new spin is previous spin, energy will be the same
            if test_spin == spin_field[sample_point]:
                successful_flip_attempts += 1  # Not clear if this should count
                continue

            energy_change = _get_energy_change(
                sample_point, test_spin, neighbors, num_neighbors, spin_field
            )
            if (
                energy_change <= 0
                or kbTs > 0
                and np.exp(-0.5 * energy_change / kbTs) * mobility_field[sample_point]
                > probability_check
            ):
                spin_field[sample_point] = test_spin
                successful_flip_attempts += 1
                energy += 2 * energy_change  # Each pair of neighbors counts twice

        return spin_field, successful_flip_attempts, recorded_energy


def _reuse_or_get_neighbors(material, neighborhood_distance):
    # An earlier run leaves its neighbors on the material, which saves time if the
    # distance is still the same
    if getattr(material, "neighborhood_distance", None) == neighborhood_distance:
        return material.neighbors, material.num_neighbors
    return _get_neighbors(material, neighborhood_distance)


def _get_neighbors(material, neighborhood_distance):
    points = material.extract(["x_id", "y_id", "z_id"])
    epsilon = 10 ** (-8)
    max_distance = neighborhood_distance + epsilon
    # Number of points within this distance on an endless grid, with the point itself
    squares = np.arange(-int(max_distance), int(max_distance) + 1) ** 2
    num_within = np.sum(
        squares + squares[:, None] + squares[:, None, None] <= max_distance**2
    )
    distances, neighbors = spatial.KDTree(points).query(
        points,
        k=max(27, num_within),
        distance_upper_bound=max_distance,
        workers=-1,
    )
    neighbors[distances == 0] = -1
    neighbors[np.isinf(distances)] = -1
    neighbors = np.roll(neighbors.astype(np.int32), -1, axis=1)

    num_neighbors = np.sum(neighbors != -1, axis=1, dtype=np.int32)
    return neighbors, num_neighbors


@jit(nopython=True)
def _get_energy_change(sample_point, test_spin, neighbors, num_neighbors, spin_field):
    spin = spin_field[sample_point]
    energy_change = 0
    for n in range(num_neighbors[sample_point]):
        spin_to_check = spin_field[neighbors[sample_point, n]]
        energy_change += (spin_to_check != test_spin) - (spin_to_check != spin)

    return energy_change


def _drop_empty_neighbors(neighbors, num_neighbors, is_solid):
    if np.all(is_solid):
        return neighbors, num_neighbors
    is_solid = np.append(is_solid, False)  # the last one is for neighbor -1
    keep = is_solid[neighbors] & is_solid[:-1, np.newaxis]
    order = np.argsort(~keep, axis=1, kind="stable")
    neighbors = np.take_along_axis(np.where(keep, neighbors, -1), order, axis=1)
    return neighbors, np.sum(keep, axis=1, dtype=np.int32)


# This assumes that material has a grain, and will break if it does not
def calculate_potts_energy(material, model: GrainCoarseningModel):
    neighbors, num_neighbors = _reuse_or_get_neighbors(
        material, model.neighborhood_distance
    )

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


@jit(nopython=True)
def _do_flips_from_luck(
    spin_field,
    mobility_field,
    luck,
    is_solid,
    dimensions,
    offsets,
    num_sweeps,
    max_spin,
    kbTs,
    is_box,
):
    """
    Let each point attempt to flip at random times, once per sweep on average.

    The times and the outcomes follow from the luck of the point. So the turns of a point
    that can't flip, such as inside a grain, don't have to be calculated. When a neighbor
    flips, its next turn is still known. The result is the same as with every turn.

    In a box cut from a larger part (``is_box``), the spins outside are unknown. A spin
    becomes unknown when its flip depends on an unknown one.

    Counts the attempts that changed a spin, and records the energy before each sweep.
    """
    neighbors = np.zeros(len(offsets) + 1, dtype=np.int64)
    # How many more neighbors have the spin of the point than another spin. It is the
    # least that a flip can add to the energy
    support = np.zeros(len(spin_field), dtype=np.int64)
    energy = 0
    for point in range(len(spin_field)):
        num_neighbors, num_outside = _find_neighbors(
            point, is_solid, dimensions, offsets, neighbors
        )
        for neighbor in neighbors[:num_neighbors]:
            is_same = spin_field[neighbor] == spin_field[point]
            support[point] += 1 if is_same else -1
            energy += not is_same
        support[point] -= is_box * num_outside
    max_support = 1500 * kbTs  # above it, the chance exp(-0.5 * support / kbTs) is 0

    successful_flip_attempts = 0
    recorded_energy = []
    has_turn = np.zeros(len(spin_field), dtype=np.bool_)
    # Heap with the next turn of each point that can flip: time, point, and roll
    turns = [(0.0, 0, 0)][:0]
    for sweep in range(int(np.ceil(num_sweeps))):
        recorded_energy.append(energy)
        now, end = -1.0, min(1.0, num_sweeps - sweep)
        changed_points = np.arange(len(spin_field))
        while True:
            for point in changed_points:
                if (
                    support[point] <= max_support
                    and mobility_field[point] > 0
                    and spin_field[point] != UNKNOWN
                    and not has_turn[point]
                ):
                    time, roll = _get_next_turn(luck[point], now)
                    if time < end:
                        heappush(turns, (time, point, roll))
                        has_turn[point] = True
            if len(turns) == 0:
                break

            now, point, roll = heappop(turns)
            has_turn[point] = False
            num_neighbors, num_outside = _find_neighbors(
                point, is_solid, dimensions, offsets, neighbors
            )
            num_outside *= is_box
            neighbors[num_neighbors] = point
            changed_points = neighbors[num_neighbors : num_neighbors + 1]
            probability_check = reroll(luck[point], roll + 1)
            if num_neighbors + num_outside == 0:
                continue
            if mobility_field[point] < probability_check:
                continue

            spin, choice = spin_field[point], reroll(luck[point], roll + 2)
            if max_spin is not None:
                test_spin = int(choice * max_spin)
            elif num_outside > 0:
                test_spin = UNKNOWN
            else:
                test_spin = spin_field[neighbors[int(choice * num_neighbors)]]
            if test_spin == spin:
                continue

            num_same, num_test, num_unknown = 0, 0, num_outside
            for neighbor in neighbors[:num_neighbors]:
                num_same += spin_field[neighbor] == spin
                num_test += spin_field[neighbor] == test_spin
                num_unknown += spin_field[neighbor] == UNKNOWN
            # The unknown neighbors can have the old spin or the new one. If the new spin is
            # unknown, it can also be that of any other neighbor
            most_test = num_test + num_unknown
            if test_spin == UNKNOWN:
                most_test = num_neighbors + num_outside - num_same
            can_flip, will_flip = [
                change <= 0
                or kbTs > 0
                and np.exp(-0.5 * change / kbTs) * mobility_field[point]
                > probability_check
                for change in (num_same - most_test, num_same + num_unknown - num_test)
            ]
            if can_flip:
                # Without a solid neighbor it doesn't flip. The ones outside may be empty
                if not will_flip or num_neighbors == 0:
                    test_spin, num_test = UNKNOWN, num_unknown - num_outside
                spin_field[point] = test_spin
                successful_flip_attempts += 1
                energy += 2 * (num_same - num_test)  # each pair counts twice
                support[point] = 2 * num_test - num_neighbors - num_outside
                for neighbor in neighbors[:num_neighbors]:
                    support[neighbor] += 2 * (spin_field[neighbor] == test_spin)
                    support[neighbor] -= 2 * (spin_field[neighbor] == spin)
                changed_points = neighbors[: num_neighbors + 1]
        luck = reroll(luck, 0)

    return spin_field, successful_flip_attempts, recorded_energy, luck


@jit(nopython=True)
def _get_next_turn(luck, now):
    # Waiting times between turns, with an average of 1. Each turn uses three rolls
    roll = 1
    time = -np.log1p(-reroll(luck, roll))
    while time <= now:
        roll += 3
        time -= np.log1p(-reroll(luck, roll))
    return time, roll


def _get_offsets(neighborhood_distance):
    max_distance = neighborhood_distance + 1e-8
    steps = np.arange(-int(max_distance), int(max_distance) + 1)
    offsets = np.stack(np.meshgrid(steps, steps, steps, indexing="ij"), axis=-1)
    squares = np.sum(offsets**2, axis=-1)
    return offsets[(squares > 0) & (squares <= max_distance**2)]


@jit(nopython=True)
def _find_neighbors(point, is_solid, dimensions, offsets, neighbors):
    # Fill in the neighbors in order of their number. Return how many there are, and how
    # many are outside the material. Empty points have none, and are none
    if is_solid is not None and not is_solid[point]:
        return 0, 0
    num_x, num_y, num_z = dimensions
    point_x, point_yz = divmod(point, num_y * num_z)
    point_y, point_z = divmod(point_yz, num_z)
    num_neighbors, num_outside = 0, 0
    for n in range(len(offsets)):
        x = point_x + offsets[n, 0]
        y = point_y + offsets[n, 1]
        z = point_z + offsets[n, 2]
        if 0 <= x < num_x and 0 <= y < num_y and 0 <= z < num_z:
            neighbor = (x * num_y + y) * num_z + z
            if is_solid is None or is_solid[neighbor]:
                neighbors[num_neighbors] = neighbor
                num_neighbors += 1
        else:
            num_outside += 1
    return num_neighbors, num_outside

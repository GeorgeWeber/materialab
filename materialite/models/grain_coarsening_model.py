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
from materialite.models import Model
from materialite.models.device import RunsOnDevice, check_device
from materialite.models.memory import forget
from materialite.models.potts_groups import coarsen_in_groups
from materialite.tensor import Scalar
from numba import jit
from scipy import spatial


def _one_value_per_point(values, label):
    """The values of a field as an array, also when the field holds a Scalar."""
    if not isinstance(values, Scalar):
        return values
    if values.dims != "p":
        raise ValueError(
            f"the field '{label}' holds a Scalar with dimensions '{values.dims}', "
            "and GrainCoarseningModel needs one value per point"
        )
    return values.components


class GrainCoarseningModel(RunsOnDevice, Model):
    """
    Grain coarsening with the Potts model.

    In one flip attempt a random point may take the grain of a neighbor, if that adds
    no boundary. By default the attempts follow one another on one core of the CPU.

    Parameters
    ----------
    in_groups : bool, default False
        Let many points that are not neighbors attempt to flip at the same time, on all
        cores or on a GPU. This is much faster on large grids. The number of grains
        stays within about 1 % of that with single points (2 % in the first few attempts
        per point), so ``num_flip_attempts`` means the same. The random numbers are
        others, so a seed gives other grains. It works with ``only_neighbors`` and a
        ``neighborhood_distance`` of ``sqrt(3)``. Successful attempts are not counted
        (None) and no energy is recorded.
    use_gpu : bool, default False
        The older name for the device: True stands for ``device="gpu"``, whatever
        ``device`` says.
    device : {"cpu", "gpu"}, default "cpu"
        "gpu" runs on a CUDA GPU, which needs CuPy and ``in_groups``. The grains are
        those of the CPU.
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
        in_groups=False,
        use_gpu=False,
        device="cpu",
    ):
        self.in_groups = in_groups
        self.device = check_device(device, use_gpu)
        self._check_device_and_groups()
        if in_groups and not only_neighbors:
            raise ValueError("in_groups=True needs only_neighbors=True.")
        if in_groups and not np.isclose(neighborhood_distance, np.sqrt(3)):
            raise ValueError(
                "in_groups=True needs a neighborhood_distance of sqrt(3), not "
                f"{neighborhood_distance}."
            )
        self.max_grain_id = max_grain_id
        self.num_flip_attempts = num_flip_attempts
        self.neighborhood_distance = neighborhood_distance
        self.seed = seed
        self.only_neighbors = only_neighbors
        self.record_frequency = record_frequency
        self.kbTs = kbTs
        self.temperature_mobility_relationship = temperature_mobility_relationship
        self.auto_assign_fields = auto_assign_fields

    def _check_device_and_groups(self):
        if check_device(self.device) == "gpu" and not self.in_groups:
            raise ValueError('device="gpu" (or use_gpu=True) needs in_groups=True.')

    def run(
        self,
        material,
        grain_label="grain",
        mobility_label="mobility",
        temperature_label="temperature",
    ):
        self._check_device_and_groups()  # they may have changed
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
            temperature_field = _one_value_per_point(
                material.extract(temperature_label), temperature_label
            ).astype(np.float32)
        except KeyError:
            temperature_field = np.ones(material.num_points, dtype=np.float32)

        if callable(self.temperature_mobility_relationship):
            mobility_field = self.temperature_mobility_relationship(temperature_field)

        if self.in_groups:
            shape = tuple(material.dimensions)
            new_spin_field = coarsen_in_groups(
                spin_field.reshape(shape),
                self.num_flip_attempts / material.num_points,
                seed=self.seed,
                mobility=np.broadcast_to(
                    mobility_field, material.num_points
                ).reshape(shape),
                solid=self.get_solid(material).reshape(shape) > 0,
                kbTs=self.kbTs,
                use_gpu=self.use_gpu,
            )
            new_material = material.create_fields(
                {
                    grain_label: new_spin_field.ravel(),
                    mobility_label: mobility_field,
                    temperature_label: temperature_field,
                }
            )
            # As below: a point that another grain takes is a new crystal
            new_material = forget(new_material, new_spin_field.ravel() != spin_field)
            new_material.state["successful_flip_attempts"] = None
            new_material.recorded_energy = []
            new_material.successful_flip_attempts = None
            return new_material

        neighbors, num_neighbors = _reuse_or_get_neighbors(
            material, self.neighborhood_distance
        )

        solid_neighbors, num_solid_neighbors = _drop_empty_neighbors(
            neighbors, num_neighbors, self.get_solid(material) > 0
        )
        solid_mobility = mobility_field * (num_solid_neighbors > 0)

        grains_at_start = spin_field.copy()  # the flips change spin_field in place
        if self.only_neighbors:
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
        )
        # A point that another grain takes is a new crystal
        new_material = forget(new_material, new_spin_field != grains_at_start)

        new_material.state["successful_flip_attempts"] = successful_flip_attempts

        # Not a recommended way of attaching data to a Material - should be fields or state instead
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

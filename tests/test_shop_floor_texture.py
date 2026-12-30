# Copyright 2026 Brodan Richter
#
# Licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from materialite import Orientation, get_ipf_colors
from materialite.shop_floor import texture


def around_z(number, rng):
    """Crystals with [001] along z, turned about it at random."""
    angles = rng.uniform(0, 2 * np.pi, number)
    return Rotation.from_euler("z", angles[:, None]).as_matrix()


@pytest.mark.parametrize("family", texture.POLES)
def test_random_orientations_have_a_density_of_one(family):
    rotations = Rotation.random(200_000, random_state=np.random.default_rng(1))
    density = texture.pole_density(rotations.as_matrix(), np.ones(200_000), family)
    assert density.min() > 0.93 and density.max() < 1.07


def test_a_fibre_has_its_pole_in_the_middle():
    rng = np.random.default_rng(1)
    density = texture.pole_density(around_z(5000, rng), np.ones(5000), "100")
    inside = texture._disc()[0]
    figure = np.zeros(inside.shape)
    figure[inside] = density
    middle = texture.SIZE // 2
    assert figure[middle, middle] == density.max() > 10
    # {111} is 54.7 degrees away from it, at this radius of the disc
    density = texture.pole_density(around_z(5000, rng), np.ones(5000), "111")
    place = np.argwhere(inside)[np.argmax(density)]
    radius = np.linalg.norm((place + 0.5) / texture.SIZE * 2 - 1)
    assert radius == pytest.approx(np.sqrt(1 - np.cos(np.radians(54.7))), abs=0.05)


def test_poles_and_orientation_colours_agree():
    """A crystal with [100] tilted from z towards x has its pole there too."""
    tilt = np.radians(30.0)
    tilted = Rotation.from_euler("y", tilt).as_matrix()[None]
    density = texture.pole_density(tilted, np.ones(1), "100")
    place = np.argwhere(texture._disc()[0])[np.argmax(density)]
    x, y = (place + 0.5) / texture.SIZE * 2 - 1
    assert x == pytest.approx(np.sqrt(1 - np.cos(tilt)), abs=0.03)
    assert y == pytest.approx(0.0, abs=0.03)
    along = [np.sin(tilt), 0.0, np.cos(tilt)]
    colour = get_ipf_colors(along, Orientation.from_rotation_matrix(tilted), "cubic")
    assert np.allclose(colour, [[1, 0, 0]], atol=0.02)  # red: <001> is along it


def test_volumes_count_and_not_grains():
    rotations = np.concatenate([np.eye(3)[None], Rotation.from_euler("x", 45, degrees=True).as_matrix()[None]])  # fmt: skip
    orientations = Orientation.from_rotation_matrix(np.repeat(rotations, [90, 10], 0))
    every = texture.look(orientations)
    assert every["grains"] == 2 and [f["name"] for f in every["figures"]] == ["100", "110", "111"]  # fmt: skip
    only = texture.look(orientations, np.arange(100) >= 90)
    assert only["grains"] == 1
    assert texture.look(orientations, np.zeros(100, bool)) is None


def test_few_random_grains_are_not_called_a_texture():
    rng = np.random.default_rng(3)
    few = Rotation.random(50, random_state=rng).as_matrix()
    found = texture.look(Orientation.from_rotation_matrix(few))
    assert found["highest"] > 1.5 and found["highest"] <= 1.3 * found["chance"]
    aligned = texture.look(Orientation.from_rotation_matrix(around_z(50, rng)))
    assert aligned["highest"] > 2 * aligned["chance"]

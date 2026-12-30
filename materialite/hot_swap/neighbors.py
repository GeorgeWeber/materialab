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

"""Changes of a point to the grain of one of its neighbors."""


def split_apart(state, points):
    """Split points into eight groups, in none of which two points are neighbors."""
    x, y, z = state.get_places(points)
    group = 4 * (x % 2) + 2 * (y % 2) + z % 2
    return [points[group == number] for number in range(8)]


def try_neighbor(state, points, offsets):
    """
    Let points take the grain of a random solid neighbor if that adds no boundary.

    The points must not be neighbors of each other.
    """
    xp, grain = state.xp, state.grain
    if not len(points):
        return
    neighbors = grain[points[:, None] + offsets]
    choice = pick(xp, neighbors >= 0, state.random(len(points)))
    tries = xp.flatnonzero(choice >= 0)
    points, neighbors = points[tries], neighbors[tries]
    other = neighbors[xp.arange(len(tries)), choice[tries]]
    num_like_other = (neighbors == other[:, None]).sum(axis=1)
    num_like_own = (neighbors == grain[points][:, None]).sum(axis=1)
    changes = xp.flatnonzero(num_like_other >= num_like_own)
    grain[points[changes]] = other[changes]


def pick(xp, allowed, luck):
    """The column of one allowed entry in each row, at random, or -1 if none is."""
    count = xp.cumsum(allowed, axis=1)
    wanted = xp.floor(luck * count[:, -1]) + 1
    column = xp.argmax(count >= wanted[:, None], axis=1)
    return xp.where(count[:, -1] > 0, column, -1)

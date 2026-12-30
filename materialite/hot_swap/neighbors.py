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

import numpy as np
from materialite.hot_swap.driver import to_host

# With fewer points than this, a GPU loses more time than it saves
_FEW = 20_000


def try_neighbors(state, points, chances=1):
    """
    Let points take the grain of a random solid neighbor if that adds no boundary.

    Neighbors take turns, so each point sees what the ones before it did. The points
    must differ.
    """
    if chances < 1 or not len(points):
        return
    xp, grain = state.xp, state.grain
    offsets, _ = state.get_offsets()
    around = points[:, None] + offsets
    x, y, z = state.get_places(points)
    # No two points of a group are neighbors
    group = 4 * (x % 2) + 2 * (y % 2) + z % 2
    if xp is np or len(points) >= _FEW:
        _take_turns(xp, grain, points, around, group, chances, state.random)
        return
    # The same on the CPU, with a copy of the points and of all that they look at
    places = xp.concatenate([around.reshape(-1), points])
    places, where = np.unique(to_host(places), return_inverse=True)
    near = to_host(grain[xp.asarray(places)])
    around, own = np.split(where.reshape(-1), [around.size])
    around = around.reshape(len(points), -1)
    _take_turns(np, near, own, around, to_host(group), chances, state.rng.random)
    grain[points] = xp.asarray(near[own])


def _take_turns(xp, grain, points, around, group, chances, random):
    for number in range(8):
        members = xp.flatnonzero(group == number)
        for _ in range(chances if len(members) else 0):
            own, neighbors = points[members], grain[around[members]]
            choice = pick(xp, neighbors >= 0, random(len(members)))
            other = neighbors[xp.arange(len(members)), choice]
            num_like_other = (neighbors == other[:, None]).sum(axis=1)
            num_like_own = (neighbors == grain[own][:, None]).sum(axis=1)
            changes = (choice >= 0) & (num_like_other >= num_like_own)
            grain[own] = xp.where(changes, other, grain[own])


def pick(xp, allowed, luck):
    """The column of one allowed entry in each row, at random, or -1 if none is."""
    count = xp.cumsum(allowed, axis=1)
    wanted = xp.floor(luck * count[:, -1]) + 1
    column = xp.argmax(count >= wanted[:, None], axis=1)
    return xp.where(count[:, -1] > 0, column, -1)

# Copyright 2025 United States Government as represented by the Administrator of the
# National Aeronautics and Space Administration.  All Rights Reserved.
#
# The Materialite platform is licensed under the Apache License, Version 2.0
# (the "License"); you may not use this file except in compliance with the License.
# You may obtain a copy of the License at http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.


"""
Random numbers that belong to a place.

A ``Part`` gives each of its points one random number in [0, 1), its ``luck``, the same
number however the part is cropped. Whatever happens by chance at a point follows from it.

``reroll(luck, 1)``, ``reroll(luck, 2)``, and so on are further random numbers for the
same points. A step that has used them leaves ``reroll(luck, 0)`` as the new luck, so that
the next step does not get the same ones.
"""

import numpy as np
from numba import vectorize


@vectorize(["float64(float64, int64)"])
def reroll(luck, roll):
    """
    Get another random number in [0, 1) from the luck of a point.

    The same luck and roll (0, 1, 2, ...) always give the same number.
    """
    # The random number generator SplitMix64 (Steele, Lea, and Flood, 2014,
    # doi:10.1145/2660193.2660195), with its state set by the luck
    z = np.uint64(luck * 2.0**53) + np.uint64(roll + 1) * np.uint64(0x9E3779B97F4A7C15)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    return ((z ^ (z >> np.uint64(31))) >> np.uint64(11)) * 2.0**-53


def take_turns(luck, duration=1.0):
    """
    Let each point act at random times, once per unit of time on average.

    Returns the points in the order of their turns, and two random numbers for each turn.
    """
    points, times, roll = np.arange(len(luck)), np.zeros(len(luck)), 1
    turns = []
    while len(points):
        times = times - np.log1p(-reroll(luck[points], roll))
        points, times = points[times < duration], times[times < duration]
        chances = [reroll(luck[points], roll + i) for i in (1, 2)]
        turns.append(np.column_stack([times, points, *chances]))
        roll += 3
    turns = np.concatenate(turns)
    turns = turns[np.argsort(turns[:, 0])]
    return turns[:, 1].astype(np.int64), turns[:, 2:]


class Luck:
    """Use luck in place of a NumPy random number generator."""

    def __init__(self, luck):
        self.luck = luck
        self.num_rolls = 0

    def random(self, size=None):
        self.num_rolls += 1
        return reroll(self.luck, self.num_rolls)

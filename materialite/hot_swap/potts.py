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

"""Grain coarsening with the Potts model, at the temperature of each moment."""

import numpy as np
from materialite.hot_swap.driver import RIM, Rule, to_host
from materialite.hot_swap.neighbors import try_neighbors
from materialite.models.potts_groups import coarsen_in_groups

_GAS_CONSTANT = 8.314


class PottsCoarsening(Rule):
    """
    Let boundaries in the solid move by random changes that do not add boundary.

    Each solid point tries to take the grain of a random neighbor, at a rate of

        K_0 / (spacing**2 * K_MC) * exp(-Q / (R * T))

    tries per second [1]_. The rate follows the temperature of the point through time.

    Parameters
    ----------
    Q : float
        Activation energy of grain growth in J/mol.
    K_0 : float
        Prefactor of grain growth in m^2/s, for a grain size that grows as
        size**2 = size_0**2 + K_0 * exp(-Q / (R * T)) * time. It depends on how grain
        size is measured.
    K_MC : float
        The same constant for the Potts model itself, in grid spacings squared per try
        of each point. It has to be for the same measure of grain size as K_0. In 3D,
        use 0.21 for the mean intercept and 0.44 for the diameter of a sphere of the
        mean grain volume. The 0.27695 of the In718 sheet is meant for the cube root of
        the mean grain volume.
    in_groups : bool, default True
        Whether long steps, such as the hold of a heat treatment, run on the parallel
        loop of ``GrainCoarseningModel``. False lets all steps pick single points, which
        is much slower for holds, and gives the grains of versions without this setting.

    Notes
    -----
    A step in which a point at the liquidus would try once or more, as in the hold of a
    heat treatment, runs on the loop that ``GrainCoarseningModel`` uses with
    ``in_groups``. Shorter steps, as those of laser tracks, pick single points whatever
    ``in_groups`` says, which is faster for few tries. The rule is the same, and grains
    grow at the same rate, but a seed gives other grains in long steps.

    References
    ----------
    .. [1] T. M. Rodgers et al., Additive Manufacturing 41, 101953, 2021, Eq. 16.
    """

    # At most this share of the points tries at once, so that tries follow each other
    _SHARE = 0.25

    def __init__(self, Q, K_0, K_MC, in_groups=True):
        self.Q = float(Q)
        self.K_0 = float(K_0)
        self.K_MC = float(K_MC)
        self.in_groups = in_groups

    def get_rate(self, temperature, spacing):
        """Tries per second of a point."""
        activation = np.exp(-self.Q / (_GAS_CONSTANT * temperature))
        return self.K_0 / (spacing**2 * self.K_MC) * activation

    def advance(self, state, step):
        xp, liquidus = state.xp, state.liquidus_temperature
        num_points = int(np.prod(state.dimensions))
        # Points are picked at the highest rate there is, at the liquidus, and colder
        # ones then let most of their turns pass
        most = self.get_rate(liquidus, state.spacing) * step.duration * num_points
        if self.in_groups and most >= num_points:
            self._advance_all(state, step)
            return
        num_picks = int(state.rng.poisson(most))
        while num_picks > 0:
            number = min(num_picks, max(int(self._SHARE * num_points), 1))
            num_picks -= number
            points = self._pick_points(state, number)
            points = points[state.grain[points] >= 0]
            temperature = step.temperature[points]
            chance = xp.exp(-self.Q / _GAS_CONSTANT * (1 / temperature - 1 / liquidus))
            # Turns that pass are left out here, which leaves few points to look at
            points = points[state.random(len(points)) < chance]
            # A point may be picked more than once. Its turns come one after the other
            points = xp.sort(points)
            while len(points):
                is_repeat = xp.zeros(len(points), dtype=bool)
                is_repeat[1:] = points[1:] == points[:-1]
                try_neighbors(state, points[~is_repeat])
                points = points[is_repeat]

    def _advance_all(self, state, step):
        """The same for many tries per point, at the rate of the hottest solid."""
        shape = tuple(size + 2 * RIM for size in state.dimensions)
        inside = (slice(RIM, -RIM),) * 3
        grain = to_host(state.grain.reshape(shape)[inside])
        temperature = to_host(step.temperature.reshape(shape)[inside])
        solid = grain >= 0
        if not np.any(solid):
            return
        hottest = min(np.max(temperature[solid]), state.liquidus_temperature)
        mobility = np.zeros(grain.shape)
        mobility[solid] = np.exp(
            -self.Q / _GAS_CONSTANT * (1 / temperature[solid] - 1 / hottest)
        )
        new = coarsen_in_groups(
            grain,
            self.get_rate(hottest, state.spacing) * step.duration,
            seed=int(state.rng.integers(2**32)),
            mobility=mobility,
            solid=solid,
            use_gpu=state.xp is not np,
        )
        state.grain.reshape(shape)[inside] = state.xp.asarray(new)

    def _pick_points(self, state, number):
        points = 0
        for size, stride in zip(state.dimensions, state.strides):
            points = points + (state.rng.integers(size, size=number) + RIM) * stride
        return state.xp.asarray(points)

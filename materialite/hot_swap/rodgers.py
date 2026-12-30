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

"""
Solidification with the molten zone method of Rodgers et al. [1]_.

References
----------
.. [1] T. M. Rodgers et al., "Simulation of powder bed metal additive manufacturing
   microstructures with coupled finite difference-Monte Carlo method", Additive
   Manufacturing 41, 101953, 2021.
.. [2] J. D. Pribe et al., "A process-structure-property simulation framework for
   quantifying uncertainty in additive manufacturing: application to fatigue in
   Ti-6Al-4V", Integrating Materials and Manufacturing Innovation, 2023,
   doi 10.1007/s40192-023-00303-9.
"""

import numpy as np
from materialite.hot_swap.driver import Rule, to_host
from materialite.hot_swap.neighbors import pick, try_neighbors


class RodgersSolidification(Rule):
    """
    Let grains grow into undercooled liquid by the distance a dendrite tip would travel.

    A liquid point that is below the liquidus and beside solid adds up the distance that
    a tip covers at its undercooling. When this is more than one grid spacing, the point
    joins the grain of a neighbor within reach, picked at random. The reach of a
    neighbor is the distance times the cosine between the thermal gradient and the
    nearest <100> direction of its grain, so a well aligned grain gets the point more
    often. A point that joins a grain then has a few chances to change to the grain of
    another neighbor if that does not add boundary, which smooths the front.

    Parameters
    ----------
    tip_speed : callable
        Growth speed in m/s of a dendrite tip for an array of undercoolings in K.
    smoothing : int, default 1
        Number of chances to change for each new point.
    points_per_step : float, default 0.5
        The farthest that the front may move in one step, in grid spacings. The driver
        cuts the steps of the temperature source to keep to it.

    Notes
    -----
    The distance counts only while the point has a solid neighbor, and starts from zero
    if it loses that.

    The number of stray points depends on the length of the steps. In a long step the
    front may travel many grid spacings, so nearly every neighbor is within reach, and
    the random pick leaves single points with no face neighbor of their own grain.
    Nearly all of them touch it at an edge or a corner. In 24 runs of one short laser
    track, the melted metal had 100 such points with the steps of the laser and 31 with
    the default of 0.5. The number of grains also falls a little, from 91.5 to 89.9 in
    these runs and by 6 % in a test with very fine starting grains. ``points_per_step``
    also makes the steps follow the front, and not the laser, so that two temperature
    sources can be compared.

    ``numpy.inf`` leaves the steps to the source. Then the grains have the same
    statistics as those of ``ConvolutionMicrostructureGPUModel`` with its default
    texture setting: in 48 pairs of runs, the number of connected pieces of grain,
    stray points included, differed by 0.6 %, within the scatter. The rule was checked
    against that model and against the description in Pribe et al. [2]_, who follow
    Rodgers et al., and not against Rodgers et al. itself. Pribe et al. differ in two
    ways:

    - They add up the distance from when a point cools through the liquidus. Here it
      counts only beside solid, as in ``ConvolutionMicrostructureGPUModel``. For a laser
      track that gave the same grains. In directional solidification at 0.1 m/s and
      1e6 K/m, with a growth law that gives 52 K, counting from the liquidus gives a
      front at 48, 43 and 38 K for a spacing of 5, 2.5 and 1.25 micrometres. Here it is
      at 54, 53 and 52 K.
    - They use three smoothing sweeps. With ``smoothing=3`` in place of 1, and
      otherwise the defaults, 12 runs of a short track had 9 stray points in place of
      33, and 87 grains in place of 91.

    A growth law that rises without end makes steps very short where metal is quenched.
    """

    needs_orientations = True

    def __init__(self, tip_speed, smoothing=1, points_per_step=0.5):
        if not points_per_step > 0:
            raise ValueError("points_per_step must be above zero.")
        self.tip_speed = tip_speed
        self.smoothing = int(smoothing)
        self.points_per_step = float(points_per_step)

    def start(self, state):
        self._traveled = state.xp.zeros(len(state.grain))
        self._last_front = state.xp.zeros(0, dtype=int)
        self._offsets, self._lengths = state.get_offsets()

    def longest_step(self, state, step):
        if self.points_per_step == np.inf:
            return np.inf
        front, _ = self._get_front(state, step.undercooled)
        if not len(front):
            return np.inf
        farthest = self.points_per_step * state.spacing
        # A GPU is slow at many small steps, so the search is done on the CPU
        before = to_host(step.before[front])
        change = to_host(step.temperature[front]) - before

        def get_fastest(share):
            """The highest speed at the front after a share of the step."""
            undercooling = state.liquidus_temperature - (before + share * change)
            return self._get_speed(np.maximum(undercooling, 0.0)).max()

        fastest_now = get_fastest(0.0)

        def get_travel(duration):
            """Upper limit of the way that the front goes, as the metal cools."""
            return max(fastest_now, get_fastest(duration / step.duration)) * duration

        if get_travel(step.duration) <= farthest:
            return np.inf
        # The speed rises steeply with undercooling, so the speed at the end of the
        # interval says little about the start. Close in on the longest step
        short, long = 0.0, step.duration
        for _ in range(12):
            middle = 0.5 * (short + long)
            if get_travel(middle) <= farthest:
                short = middle
            else:
                long = middle
        while short == 0:
            long *= 0.5
            short = long if get_travel(long) <= farthest else 0.0
        return short

    def advance(self, state, step):
        xp, traveled = state.xp, self._traveled
        front, neighbors = self._get_front(state, step.undercooled)
        undercooling = state.liquidus_temperature - to_host(step.temperature[front])
        # The law may be written for NumPy only
        speed = xp.asarray(self._get_speed(undercooling))
        distance = traveled[front] + speed * step.duration
        traveled[self._last_front] = 0  # of every point that is not at the front
        traveled[front] = distance
        self._last_front = front

        far = xp.flatnonzero(distance > state.spacing)
        front, neighbors, distance = front[far], neighbors[far], distance[far]
        if not len(front):
            return
        alignment = self._get_alignment(state, step.temperature, front, neighbors)
        reach = distance[:, None] * alignment
        can_join = (neighbors >= 0) & (reach >= self._lengths * state.spacing)
        choice = pick(xp, can_join, state.random(len(front)))
        joins = xp.flatnonzero(choice >= 0)
        new = front[joins]
        state.grain[new] = neighbors[joins, choice[joins]]
        try_neighbors(state, new, self.smoothing)

    def _get_front(self, state, points):
        """The points with a solid neighbor, and the grains around them."""
        neighbors = state.grain[points[:, None] + self._offsets]
        at_front = state.xp.flatnonzero((neighbors >= 0).any(axis=1))
        return points[at_front], neighbors[at_front]

    def _get_speed(self, undercooling):
        speed = np.asarray(self.tip_speed(undercooling), dtype=float)
        if not np.all((speed >= 0) & np.isfinite(speed)):
            raise ValueError("The tip speed must be a finite number of zero or above.")
        return speed

    def _get_alignment(self, state, temperature, points, neighbors):
        """Cosine between the gradient and the nearest <100> of each neighbor."""
        xp = state.xp
        gradient = xp.stack(
            [_get_slope(xp, temperature, points, s) for s in state.strides], axis=1
        )
        size = xp.linalg.norm(gradient, axis=1)
        has_gradient = size > 0
        gradient /= xp.where(has_gradient, size, 1.0)[:, None]
        axes = state.rotations[xp.maximum(neighbors, 0)]
        cosines = xp.abs(xp.einsum("pi,pnij->pnj", gradient, axes)).max(axis=2)
        # Without a direction of cooling, no grain is ahead
        return xp.where(has_gradient[:, None], cosines, 1.0)


def _get_slope(xp, temperature, points, stride):
    """
    Difference in temperature per point along one direction.

    Central where both neighbors are there. At an edge, from the two points on the
    other side, or from the one that is there. Zero for a point alone.
    """
    here = temperature[points]
    after, after2 = (temperature[points + n * stride] for n in (1, 2))
    before, before2 = (temperature[points - n * stride] for n in (1, 2))
    slope = xp.zeros(len(points))
    # From the worst to the best, so the last one that is a number stays
    for guess in (
        here - before,
        after - here,
        (3 * here - 4 * before + before2) / 2,
        (4 * after - 3 * here - after2) / 2,
        (after - before) / 2,
    ):
        slope = xp.where(xp.isfinite(guess), guess, slope)
    return slope

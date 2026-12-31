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

"""The cellular automaton of ``SolidificationModel`` as a rule of Hot Swap."""

import numpy as np
from materialite.hot_swap.driver import LIQUID, RIM, Rule, to_host
from materialite.models.melt_by_melt import GatheredWarnings, grow_melt


class AutomatonSolidification(Rule):
    """
    Let grains grow along their <100> directions, with ``SolidificationModel``.

    The model grows a melt from when each point cooled through the liquidus and how
    fast, and wants to know that for all of the melt before it starts. So this rule
    writes both down as the metal cools, and lets the model run when no liquid is above
    the liquidus any more. In a build whose melt pool never vanishes, it also runs
    just before a point melts again that has cooled but not been grown yet.

    Parameters
    ----------
    model : SolidificationModel
        The model with its growth law, and with nucleation if it has a
        ``site_density``. Its labels, its ``seed`` and a field ``luck`` are not used:
        the labels and the random numbers are those of ``HotSwap``.

    Notes
    -----
    - After a point has cooled through the liquidus, the model takes its cooling rate
      as constant. The temperatures that the source gives later do not count.
    - Until the model runs, the metal that has cooled is liquid to the other parts. A
      coarsening rule does not see it and leaves out that time.
    - A growth can end later than the time at which it is run, so a ``capture_time`` can
      be later than the last time of the source.
    - The model runs on the CPU, also with ``device="gpu"``, unless it was made with
      ``device="gpu"`` itself. The melt is copied each time that it runs. Its warnings are
      shown when ``HotSwap`` ends, also with an error: each kind once, with how often
      it came and the largest numbers.
    - Where a powder point, with a ``solid`` of 0, gets hot, it stays powder, unless
      ``HotSwap`` has ``melt_powder=True``. ``SolidificationModel`` by itself always melts
      it, and sets ``solid`` to 1.
    - Boundaries depend on the grid, and nucleation has limits of its own: see
      ``SolidificationModel``.

    For one melt under a laser, the grains are those of ``SolidificationConditions`` and
    ``SolidificationModel`` called by themselves. They differ from that in these cases.
    For scale, a ``step_fraction`` of 0.19 in place of 0.2 alone puts 10 to 16 % of the
    melted points of three tracks in another grain, and 4 to 5 % of those of one track.

    - **Tracks that overlap.** Called once for several tracks, the model only grows the
      last melting of each point, from the grains before the first track. Here each
      track grows from what the one before it left, as if the model were called after
      each track. In tests with three tracks, 26 to 33 % of the melted points were in
      another grain than after one call.
    - **A melt pool that never vanishes.** The rule then runs the model many times, on
      the part that has cooled by then, which grows without the metal that cools later.
      In tests with three tracks and 17 to 38 runs of the model, 31 to 47 % of the
      melted points were in another grain than after one call. The number of
      grains was the same to within 2 % with 17 and 19 runs. With 38 it was 171 against
      179 in one test and 189 against 190 in another.
    - **Ties.** The model gets a block with the melt and one layer of points around it.
      Where envelopes reach a point equally deep, a number made from the places of
      the points in space picks the grain, and the block says where it is, so the
      choice is that of the whole Material. In tests with one melt, under a laser
      and where a flat front reaches whole layers at once, every point got the grain
      of the model called by itself. Before the block said where it was, 0 to 6 % of
      the melted points under a laser differed, and 10 to 12 % with a flat front.
    - **Nucleation.** The sites are other random ones, and a field ``luck`` is neither
      read nor renewed.
    """

    needs_orientations = True

    def __init__(self, model):
        self.model = model
        self._warnings = GatheredWarnings()

    def start(self, state):
        xp = state.xp
        self._liquidus_time = xp.full(len(state.grain), np.nan)
        self._cooling_rate = xp.full(len(state.grain), np.nan)
        self._has_new = False

    def advance(self, state, step):
        xp, liquidus = state.xp, state.liquidus_temperature
        is_liquid = state.grain == LIQUID
        is_hot = is_liquid & (step.temperature >= liquidus)
        # Metal that cooled and melts again froze in between. The metal around it that
        # is to grow now has to find it solid
        melts = is_hot | (is_liquid & (step.before >= liquidus))
        again = xp.flatnonzero(melts & xp.isfinite(self._liquidus_time))
        if len(again):
            self._grow(state)
            froze = again[state.grain[again] >= 0]
            state.last_grain[froze] = state.grain[froze]
            state.grain[again] = LIQUID
            state.capture_time[again] = np.nan
            self._liquidus_time[again] = np.nan

        points = step.undercooled
        points = points[state.grain[points] == LIQUID]
        points = points[step.before[points] >= liquidus]
        if len(points):
            before = step.before[points]
            drop = before - step.temperature[points]
            share = (before - liquidus) / drop
            self._liquidus_time[points] = step.start + share * step.duration
            self._cooling_rate[points] = drop / step.duration
            self._has_new = True
        if self._has_new and not is_hot.any():
            self._grow(state)

    def leave(self, state, points):
        self._liquidus_time[points] = np.nan

    def finish(self, state):
        if self._has_new:
            self._grow(state)

    def close(self):
        """Show the warnings of the model, each kind once."""
        self._warnings.show()

    def _grow(self, state):
        """Run the model on the metal that has cooled, and on what is around it."""
        xp = state.xp
        self._has_new = False
        has_cooled = xp.isfinite(self._liquidus_time) & (state.grain == LIQUID)
        melt = xp.flatnonzero(has_cooled)
        if not len(melt):
            return
        # A block with one layer of points around the melt
        places = [to_host(place) for place in state.get_places(melt)]
        x, y, z = (
            np.arange(max(p.min() - 1, RIM), min(p.max() + 2, RIM + number))
            for p, number in zip(places, state.dimensions)
        )
        sx, sy, sz = state.strides
        block = x[:, None, None] * sx + y[None, :, None] * sy + z[None, None, :] * sz
        dimensions, block = block.shape, xp.asarray(block.reshape(-1))

        grain, has_cooled, liquidus_time, cooling_rate = (
            to_host(values[block]).reshape(dimensions)
            for values in (
                state.grain,
                has_cooled,
                self._liquidus_time,
                self._cooling_rate,
            )
        )
        # With where the block starts in space, so that envelopes that reach a point
        # equally deep are told apart as in the whole Material
        start = np.array([x[0], y[0], z[0]]) - RIM
        seed = None
        if self.model.site_density > 0:
            seed = int(state.rng.integers(2**32))
        with self._warnings:
            froze, grown, capture_time, new_rotations = grow_melt(
                self.model,
                grain,
                to_host(state.rotations),
                np.where(has_cooled, liquidus_time, np.nan),
                cooling_rate,
                state.spacing,
                np.asarray(state.origin) + start * state.spacing,
                seed,
            )
        state.add_grains(new_rotations)
        points = block[xp.asarray(np.flatnonzero(froze))]
        state.grain[points] = xp.asarray(grown)
        state.capture_time[points] = xp.asarray(capture_time)
        self._liquidus_time[points] = np.nan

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
Simulates many load cycles by solving a few of them and jumping over the rest.

What a Material remembers (see ``materialite.models.memory``) changes a little in every cycle, and
that change itself changes in only a few patterns across the whole body. ``CycleJump`` finds the
patterns in the last solved cycles, by dynamic mode decomposition of the second differences
(Schmid, J. Fluid Mech. 656, 2010), adds them up over a jump, solves a few cycles where it lands,
and compares what it predicted with what it finds there. It needs no derivatives and nothing from
the constitutive model but the list of what it remembers.

For a change that is linear from one cycle to the next, a jump over patterns that were found
exactly is exact, however long. Everything else goes on in a straight line, which limits how long
the jumps get, to tens or hundreds of cycles.
"""

import logging

import numpy as np
import pandas as pd

from materialite.models.memory import quantities
from materialite.models.model import Model
from materialite.tensor import Scalar

_FIRST = 8  # cycles solved before the first jump
_SETTLE = 2  # cycles solved after a landing before the patterns are fitted again
_WINDOW = 5  # changes per cycle that the patterns are fitted to; also the shortest jump
_SHORTEST_JUMPABLE = (
    _FIRST + _SETTLE + 2 * _WINDOW
)  # fewer cycles than this are all solved
_SOLVER_TOLERANCE = 1.0e-5  # global_tolerance of the solved cycles, unless given


class CycleJump(Model):
    """
    Many load cycles of a simulation, most of them jumped over.

    Parameters
    ----------
    model : SmallStrainFFT
        A simulation of one load cycle. It is repeated as it is: in every cycle, its load
        schedule runs from start_time to end_time.
    num_cycles : int
        The number of cycles.
    tolerance : float, default 0.01
        The estimated error accepted in one jump: the largest difference at any point between
        the jumped state and the solved one, relative to the largest value that the quantity has
        (not to how much it has changed). It is an estimate, not a bound, and the errors of
        successive jumps can add up.
    record : callable, optional
        Takes the Material after a solved cycle and returns a dict of numbers, which become
        columns of the history.
    max_jump : int, optional
        The longest jump, at least 5 cycles. A change that starts and ends within one jump is
        never seen, so give one where something short-lived can happen.

    Examples
    --------
    >>> one_cycle = SmallStrainFFT(
    ...     load_schedule=LoadSchedule.from_cyclic_strain(amplitude, frequency=1.0, stress_mask=mask),
    ...     end_time=1.0,
    ...     initial_time_increment=1 / 16,
    ...     constitutive_model=constitutive_model,
    ... )
    >>> material = material.run(CycleJump(one_cycle, num_cycles=10_000))
    >>> material.state["cycle_history"]  # which cycles were solved

    Notes
    -----
    The last cycle is always solved, so the Material has its stress, strain and other outputs, and
    its memory, from which it can be loaded further. To see inside a cycle, run one more with
    ``output_times``.

    A jump only sees its two ends. Where the response changes for good, such as at the onset of
    softening or damage, the cycles after the landing disagree with the prediction and the jump
    is shortened, but a change that is over before the landing goes unnoticed. Jumps are also
    rejected where one solved cycle differs from the next because of the numerics, such as time
    steps too coarse for the model, and then little is gained.
    """

    def __init__(self, model, num_cycles, tolerance=0.01, record=None, max_jump=None):
        if not hasattr(model, "_constitutive_model"):
            raise ValueError(
                "CycleJump takes a SmallStrainFFT that simulates one cycle."
            )
        if num_cycles < 1 or int(num_cycles) != num_cycles:
            raise ValueError("num_cycles must be a positive whole number.")
        if not tolerance > 0:
            raise ValueError("tolerance must be positive.")
        if max_jump is not None and max_jump < _WINDOW:
            raise ValueError(f"max_jump must be at least {_WINDOW}.")
        self.model = model
        self.num_cycles = int(num_cycles)
        self.tolerance = tolerance
        self.record = record
        self.max_jump = max_jump
        self._logger = logging.getLogger("CycleJump")

    def run(self, material, **kwargs):
        """
        Run the cycles.

        Parameters
        ----------
        material : Material
            Its memory, if it has one, is where the first cycle starts.
        **kwargs
            Passed to every solved cycle. ``global_tolerance`` is 1e-5 unless given, tighter than
            the solver's own default, because a jump multiplies the noise left in a cycle.

        Returns
        -------
        Material
            After ``num_cycles`` cycles. ``state["cycle_history"]`` is a DataFrame with a row for
            each solved cycle that was kept: its number ("cycle"), how many cycles were jumped
            just before it ("jump"), the estimated error of that jump ("error_estimate"), and
            what ``record`` returned. ``state["num_solved_cycles"]`` counts every cycle that was
            solved: those, the cycles of rejected jumps, and one to look inside the first cycle.
        """
        for name in ("remember", "output_times", "postprocessor"):
            if name in kwargs:
                raise ValueError(
                    f"CycleJump sets '{name}' itself. To use it, run one more cycle of the model."
                )
        # The jumps multiply whatever noise is left in a solved cycle
        kwargs = {"global_tolerance": _SOLVER_TOLERANCE, **kwargs}
        cycle = _Cycles(self.model, material, kwargs, self.num_cycles)
        states = [cycle.first()]  # at the ends of the last solved cycles
        n = 1  # cycles simulated, solved or jumped
        jump = _WINDOW
        wait = _WINDOW  # cycles solved after the shortest jump fails, doubled each time
        longest = np.inf if self.max_jump is None else int(self.max_jump)
        history = [self._row(n, cycle.last)]

        def solve(num_cycles):
            nonlocal n
            for _ in range(min(num_cycles, self.num_cycles - n)):
                states.append(cycle(states[-1]))
                n += 1
                history.append(self._row(n, cycle.last))

        solve(_FIRST - 1)
        while True:
            size = min(jump, longest, self.num_cycles - n - _SETTLE - _WINDOW)
            if size < _WINDOW:
                break
            modes = _Modes(np.array(states[-_WINDOW - 1 :]), cycle.groups)
            saved = list(states), n, cycle.last
            landing = len(history)  # the row of the first cycle after the jump
            states = [modes.ahead(size)[0]]
            n += size
            try:
                solve(_SETTLE + _WINDOW)
                predicted = modes.ahead(size + _SETTLE + _WINDOW)[1]
                measured = states[-1] - states[-2]
                estimate = 0.5 * size * cycle.error(measured - predicted, states)
            except _SolveFailed:  # no solution where the jump landed
                estimate = np.inf
            estimate = estimate if np.isfinite(estimate) else np.inf
            growth = 0.8 * (self.tolerance / max(estimate, 1.0e-30)) ** (1 / 3)
            growth = np.clip(growth, 0.3, 3.0)
            if estimate <= self.tolerance:
                history[landing].update(jump=size, error_estimate=estimate)
                self._logger.info(
                    f"cycle {n}: jumped {size}, estimated error {estimate:.1e}, "
                    f"{cycle.num_solved} cycles solved"
                )
                jump = max(_WINDOW, int(size * growth))
                wait = _WINDOW
            else:
                states, n, cycle.last = saved
                del history[landing:]
                self._logger.info(
                    f"cycle {n}: rejected a jump of {size}, estimated error {estimate:.1e}"
                )
                if size <= _WINDOW:  # even the shortest jump is too long here
                    solve(wait)
                    wait *= 2  # so that jumping costs little where it doesn't work
                jump = max(_WINDOW, int(size * min(growth, 0.6)))
        solve(self.num_cycles - n)

        result = cycle.last
        result.state["cycle_history"] = pd.DataFrame(history)
        result.state["num_solved_cycles"] = cycle.num_solved
        return result

    def _row(self, cycle, material):
        row = {"cycle": cycle, "jump": 0, "error_estimate": np.nan}
        if self.record is not None:
            row.update(self.record(material))
        return row


class _SolveFailed(ValueError):
    """A cycle that could not be solved"""


class _Cycles:
    """
    One load cycle as a map from the state at its start to the state at its end, where the state
    is an array with a row for each point: what the Material remembers, without what stays.
    """

    def __init__(self, model, material, kwargs, num_cycles):
        self.model = model
        self.material = material
        self.kwargs = kwargs
        self.num_cycles = num_cycles
        self.num_solved = 0
        self.last = None  # the Material after the last solved cycle

    def first(self):
        result = self._run(self.material)
        self.memory = result.extract("memory").components.copy()
        # A run leaves the constitutive model empty; initialized, it says what it remembers
        constitutive_model = self.model._constitutive_model
        orientation_label = self.kwargs.get("orientation_label", "orientation")
        constitutive_model.initialize(result.extract(orientation_label))
        found = quantities(constitutive_model, len(self.memory))
        # The state is the memory's columns that change, side by side
        self.columns = np.unique(np.r_[tuple(columns for _, columns in found)])
        self.groups = [
            (points, slice(*np.searchsorted(self.columns, [c.start, c.stop])))
            for points, c in found
            if c.stop > c.start and len(points)
        ]
        self.floors = [0.0] * len(self.groups)
        if self.num_cycles >= _SHORTEST_JUMPABLE:
            # Look inside the first cycle: stress and strain are judged against their largest
            # values, not against what is left of them at the end of a cycle
            start, end = self.model.start_time, self.model.end_time
            times = start + (end - start) * np.arange(1, 5) / 4
            inside = self._run(self.material, output_times=times)
            for i, label in enumerate(["strain", "stress"]):
                self.floors[i] = np.abs(inside.extract(label).components).max()
        self.last = result
        # NaN fills the columns that a phase with fewer state variables doesn't use
        self.padding = np.isnan(self.memory[:, self.columns])
        return self._state(result)

    def __call__(self, state):
        memory = self.memory.copy()
        memory[:, self.columns] = np.where(self.padding, np.nan, state)
        start = self.material.create_fields({"memory": Scalar(memory, "ps")})
        try:
            self.last = self._run(start)
        except ValueError as error:
            raise _SolveFailed(*error.args) from error
        return self._state(self.last)

    def error(self, difference, states):
        """The largest difference in any quantity, relative to the largest value it has"""
        errors = [0.0]
        for (points, columns), floor in zip(self.groups, self.floors):
            recent = states[-_WINDOW - 1 :]
            scale = max(floor, *(np.abs(s[points, columns]).max() for s in recent))
            if scale > 0:
                errors.append(np.abs(difference[points, columns]).max() / scale)
        return np.max(errors)

    def _run(self, material, **look):
        self.num_solved += 1
        return material.run(self.model, remember=True, **look, **self.kwargs)

    def _state(self, material):
        memory = material.extract("memory").components
        state = np.where(self.padding, 0.0, memory[:, self.columns])
        if not np.isfinite(state).all():
            raise _SolveFailed("A cycle ended in values that are not finite.")
        return state


class _Modes:
    """How the change per cycle itself changes, as a few patterns fitted to solved cycles"""

    def __init__(self, states, groups):
        change = states[-1] - states[-2]
        second = np.diff(states, n=2, axis=0)
        # Weigh every quantity alike
        weights = np.ones_like(change)
        differences = np.abs(np.diff(states, axis=0)).max(axis=0)
        for points, columns in groups:
            size = differences[points, columns].max()
            if size > 0:
                weights[points, columns] = 1.0 / size

        # What is left of rounding says nothing about patterns
        second[np.abs(second) < 1.0e-13 * np.abs(states).max(axis=0)] = 0.0
        snapshots = (second * weights).reshape(len(second), -1).T
        U, S, Vt = np.linalg.svd(snapshots[:, :-1], full_matrices=False)
        rank = np.sum(S > 1.0e-3 * S[0])
        U, S, Vt = U[:, :rank], S[:rank], Vt[:rank]
        factors, W = np.linalg.eig(U.T @ snapshots[:, 1:] @ Vt.T / S)
        # No pattern may grow from cycle to cycle
        self.factors = factors / np.maximum(np.abs(factors), 1.0)
        # What never changed stays
        self.patterns = np.where(snapshots.any(axis=1)[:, None], U @ W, 0.0)
        self.amounts = np.linalg.lstsq(W, U.T @ snapshots[:, -1], rcond=None)[0]
        self.state, self.change, self.weights = states[-1], change, weights

    def ahead(self, num_cycles):
        """The state and its change per cycle, so many cycles after the last solved one"""
        powers = self.factors[:, None] ** np.arange(1, num_cycles + 1)
        changes = np.cumsum(powers, axis=1)

        def field(per_pattern):
            values = self.patterns @ (per_pattern * self.amounts)
            return values.real.reshape(self.change.shape) / self.weights

        state = self.state + num_cycles * self.change + field(changes.sum(axis=1))
        return state, self.change + field(changes[:, -1])

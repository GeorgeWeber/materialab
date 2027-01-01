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

"""Load steps chosen from an estimate of the error they make in stress.

Each step is solved three times: whole, then as two halves from the same starting
state. The two halves are kept if the estimated error is below the tolerance,
otherwise everything is put back and a shorter step is tried. The tolerance is a
goal for the error of the whole run, calibrated on test cases, not a proven bound.

The estimate is the larger of two numbers, relative to the stress:

1. the difference between the stress after one step and after two halves;
2. the difference between the stress relaxed by inelastic strain in the first half
   and in the second. This catches a step in which all the yielding falls in one
   half, where the first number can be zero although the error is not.

It cannot see a load or temperature that turns around and comes back between the
quarter points of a step. To rule that out, limit both initial_time_increment and
max_time_increment: the second alone does not shorten the first step.
"""

import numpy as np

SMALLEST_TOLERANCE = 0.001


class StepErrorControl:
    def __init__(self, tolerance, model, stiffness, min_time_increment):
        if not tolerance >= SMALLEST_TOLERANCE:
            raise ValueError(
                f"stress_error_tolerance is a fraction of the stress and must be at"
                f" least {SMALLEST_TOLERANCE}: the solver's own tolerances are too"
                " coarse for less"
            )
        self.tolerance = tolerance
        # Errors of single steps add up. Each step's error grows with the square of
        # its length and their sum with the length itself, so the limit on one step
        # has to fall with the square of the tolerance. The 1% is from measurements
        self.step_tolerance = tolerance * min(1.0, tolerance / 0.01)
        self.stiffness = stiffness
        self.min_time_increment = min_time_increment
        self.starting_a_step = True
        self._parts = list(_parts_with_history(model))
        self._halves_done = None
        self._largest = dict()

    def fit_to_load(self, load_schedule, temperature_history, time, step):
        """Shorten a step until the load is close to linear across it."""
        paths = [load_schedule.strain_increment, load_schedule.stress_increment]
        if temperature_history is not None:
            paths.append(temperature_history.temperature_increment)
        while not all(self._is_straight(path, time, step) for path in paths):
            step = self._halve(step, time)
        return step

    def save(self, solver_state, step):
        """Remember the state at the start of a step."""
        self.solver_state = solver_state
        self.step = step
        self._model_state = [dict(part.state_variables) for part in self._parts]

    def restore(self):
        """Put the model back and return the solver state from the last save."""
        for part, state in zip(self._parts, self._model_state):
            part.state_variables = dict(state)
        return self.solver_state

    def judge(self, converged, increment, time, stress, strain, thermal_strain):
        """Decide what to do with the increment just solved.

        Returns whether to keep it and the length of the next increment.
        """
        halves_done = self._halves_done
        if not converged:
            self._start_over()
            return False, self._halve(self.step, time)
        if self.starting_a_step:
            self.starting_a_step = False
            self._whole_stress = stress
            return False, increment / 2.0
        if halves_done is None:
            self._halves_done = (stress, strain - thermal_strain)
            return True, increment

        self._start_over()
        error = self._estimate(stress, strain - thermal_strain, *halves_done)
        # The error of one step grows with the square of its length
        factor = 0.9 * np.sqrt(self.step_tolerance / max(error, 1.0e-30))
        if error <= self.step_tolerance:
            self._largest["stress"] = max(
                self._largest.get("stress", 0.0), _size(stress.components)
            )
            return True, self.step * np.clip(factor, 0.5, 2.0)
        next_step = self.step * np.clip(factor, 0.25, 0.9)
        self._check_length(next_step, time)
        return False, next_step

    def _start_over(self):
        self.starting_a_step = True
        self._halves_done = None

    def _estimate(self, stress, strain, middle_stress, middle_strain):
        start_stress = self.solver_state["old_stress"]
        start_strain = (
            self.solver_state["old_strain"] - self.solver_state["old_thermal_strain"]
        )
        first_relaxation = self.stiffness @ (middle_strain - start_strain) - (
            middle_stress - start_stress
        )
        second_relaxation = self.stiffness @ (strain - middle_strain) - (
            stress - middle_stress
        )
        difference = max(
            _size((stress - self._whole_stress).components),
            _size((second_relaxation - first_relaxation).components),
        )
        # The last term keeps a stress of zero from being divided by its noise
        scale = max(
            self._largest.get("stress", 0.0),
            _size(stress.components),
            1.0e-6 * _size((self.stiffness @ strain).components),
        )
        return difference / scale if scale > 0.0 else 0.0

    def _is_straight(self, path, time, step):
        fractions = (0.25, 0.5, 0.75, 1.0)
        values = [np.asarray(path(time, f * step).components) for f in fractions]
        largest = max(self._largest.get(path, 0.0), *(np.abs(v).max() for v in values))
        self._largest[path] = largest
        return all(
            np.abs(value - fraction * values[-1]).max()
            <= max(self.tolerance, 1.0e-12) * largest
            for fraction, value in zip(fractions, values)
        )

    def _halve(self, step, time):
        self._check_length(step / 2.0, time)
        return step / 2.0

    def _check_length(self, step, time):
        # A step is solved as two halves, and neither may be below the minimum
        if step / 2.0 < self.min_time_increment:
            raise ValueError(
                f"min time increment reached at time {time}: no step met"
                " stress_error_tolerance. Check the load, or raise the tolerance."
            )


def _parts_with_history(model):
    """The models that hold history, looking inside composites such as Multiphase."""
    # A wrapper, such as Damageable, may keep state that can't be put back
    wrapper = hasattr(model, "wrapped")
    if hasattr(model, "models") and not wrapper:
        for part in model.models:
            yield from _parts_with_history(part)
    elif hasattr(model, "state_variables") and not wrapper:
        yield model
    else:
        raise ValueError(
            "stress_error_tolerance needs a constitutive model that keeps its"
            " history in state_variables, so that a step can be undone"
        )


def _size(components):
    """Root mean square over the points of the norm at each point."""
    return np.linalg.norm(components) / np.sqrt(len(components))

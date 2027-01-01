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
Models with their own fields, run together in time.

The models share fields, such as stress and damage, or temperature and strain. In every
load step they take turns: each checks its equations with the fields of the others and, if
they don't hold, improves once. The step is done when a turn changes nothing. Then every
model keeps it; a step that fails is tried again, shorter, from what was kept last.

The idea of partitioned coupling with checkpoints is old and established [1, 2]. Nothing
here is taken from the code of another project.

[1]: G. Chourdakis et al. preCICE v2: A sustainable and user-friendly coupling library. Open Research Europe, 2022, 2:51. doi: 10.12688/openreseurope.14445.2
[2]: C. Miehe, M. Hofacker, F. Welschinger. A phase field model for rate-independent crack propagation: Robust algorithmic implementation based on operator splits. Comput. Methods Appl. Mech. Engrg., 2010, 199:2765-2778. doi: 10.1016/j.cma.2010.04.011
"""

import logging
import warnings
from collections import defaultdict

import numpy as np
from materialite.models.model import Model


class Coupled(Model):
    """
    Run models together, passing the fields between them.

    Parameters
    ----------
    models : list
        Models that take part, in the order of their turns. Each has these methods:

        start(material)
            Set up. Returns a dict with the first values of the fields it provides.
            It also takes the settings of run that the model names in "settings".
        begin_step(time, time_increment, fields)
            Begin a try at a load step, from the fields kept last.
        iterate(fields, settled)
            Check the equations with these fields. If they hold, change nothing; if
            not, improve once. Returns (the fields it provides, whether they held), or
            None if it failed. settled is False while some field still moves: one has
            not met its tolerance, or another model did not hold. A model that solves
            its field outright may say True, and then has to give that field a
            tolerance.
        accept()
            Keep the step. Returns how much longer the next one may be, as a factor.
        outputs(output_variables, final)
            The fields to put on the Material.

        It may have finish(material), which returns the Material with what a later
        run needs. A model that runs alone may also choose its own steps:
        plan(time, time_increment) returns the length of the next try, and
        judge(converged, time, time_increment) returns (keep, time, time_increment)
        after it, with judges_steps True.

        A model may also have needs, the labels of fields that another model has to
        provide, irreversible, those of its fields that only grow, except where the
        material is made anew (only their growth is held against max_changes), and two dicts by the label of a field that it provides: tolerances,
        how close two turns must agree, and max_changes, how much the field may change
        in one load step.
    end_time, initial_time_increment, max_time_increment, min_time_increment, start_time
        As in SmallStrainFFT. The settings of the models themselves are not used.

    Examples
    --------
    Cracks, in any constitutive model::

        material = material.run(
            Coupled(
                [
                    SmallStrainFFT(load_schedule, constitutive_model=Damageable(crystal)),
                    Damage(toughness=0.5, length=0.04),
                ],
                end_time=0.02,
                initial_time_increment=0.00025,
            )
        )
    """

    # Turns allowed in a load step
    max_turns = 1000

    def __init__(
        self,
        models,
        end_time=1,
        initial_time_increment=None,
        max_time_increment=None,
        min_time_increment=1.0e-9,
        start_time=0.0,
    ):
        self.models = list(models)
        for model in self.models:
            # 1 is the default of a model: then nothing was said
            ignored = getattr(model, "end_time", 1)
            if ignored != 1 and not np.isclose(ignored, end_time):
                warnings.warn(
                    f"Coupled runs to its own end_time, {end_time}, and not to that of "
                    f"{type(model).__name__}, {ignored}. Give the times to Coupled."
                )
        self.end_time = end_time
        self.initial_time_increment = (
            end_time if initial_time_increment is None else initial_time_increment
        )
        self.max_time_increment = (
            self.initial_time_increment
            if max_time_increment is None
            else max_time_increment
        )
        self.min_time_increment = min_time_increment
        self.start_time = start_time
        self._logger = logging.getLogger("Coupled")

    def run(
        self,
        material,
        output_variables=None,
        output_times=None,
        postprocessor=None,
        **settings,
    ):
        """
        Run the models on a Material. Other keyword arguments are settings of the
        models' own run, such as global_tolerance of SmallStrainFFT.
        """
        fields = self._start(material, settings)
        judge = None
        if any(getattr(model, "judges_steps", False) for model in self.models):
            if len(self.models) > 1:
                raise ValueError(
                    "stress_error_tolerance works when SmallStrainFFT runs alone"
                )
            judge = self.models[0].judge
        tolerances = self._collect("tolerances")
        max_changes = self._collect("max_changes")
        irreversible = {f for m in self.models for f in getattr(m, "irreversible", ())}
        # A load step is not shortened below this for the growth of fields, which can
        # be sudden however short the step is. Shorter steps make it worse for a model
        # that depends on the rate of strain
        floor = (
            min(self.initial_time_increment, (self.end_time - self.start_time) / 50)
            / 16
        )

        time = self.start_time
        time_tolerance = self.min_time_increment / 2.0
        time_increment = min(self.initial_time_increment, self.end_time - time)
        next_output_time = np.inf
        if output_times is not None:
            time_idx = 0
            output_times = np.append(output_times, np.inf)
            next_output_time = output_times[time_idx]
            if next_output_time < time + time_increment:
                time_increment = next_output_time - time
        recorded = defaultdict(list)

        while time < (self.end_time - time_tolerance):
            wanted = time_increment
            for model in self.models:
                if hasattr(model, "plan"):
                    time_increment = model.plan(time, time_increment)
            self._logger.debug(f"New increment: time {time} + {time_increment}")
            new_fields = self._step(
                time,
                time_increment,
                fields,
                tolerances,
                max_changes,
                irreversible,
                floor,
            )
            if judge is not None:
                keep, start, next_increment = judge(
                    new_fields is not None, time, time_increment
                )
                if not keep:
                    time, time_increment = start, next_increment
                    continue
            if new_fields is None:
                time_increment = time_increment / 2.0
                if time_increment < self.min_time_increment:
                    raise ValueError(
                        "min time increment reached: no converged solution at time"
                        f" {time} even with the smallest step. Check the material"
                        " properties and the load."
                    )
                continue

            growth = _growth(new_fields, fields, max_changes, irreversible)
            if growth > 1.0:
                self._logger.warning(
                    f"A field changed by {growth:.1f} times its limit in one load step "
                    f"at time {time}, in a step too short to shorten further"
                )
            factor = min([model.accept() for model in self.models])
            longer = time_increment * factor
            if factor >= 1.0 and time_increment < wanted:
                # A step that plan shortened is no reason for the next ones to be short
                longer = max(longer, wanted)
            fields = new_fields
            time += time_increment
            if time >= (next_output_time - time_tolerance):
                outputs = self._outputs(output_variables, final=False)
                if postprocessor is not None:
                    outputs = postprocessor(outputs)
                for k, v in outputs.items():
                    recorded[k].append(v)
                time_idx += 1
                next_output_time = output_times[time_idx]

            new_time_increment = np.min(
                [
                    self.max_time_increment,
                    np.min([next_output_time - time, self.end_time - time]),
                    longer if judge is None else next_increment,
                ]
            )
            # Keep the steps short enough for the fields
            if growth > 0.6:
                new_time_increment = min(
                    new_time_increment, max(time_increment / 2.0, floor)
                )
            elif growth > 0.25:
                new_time_increment = min(new_time_increment, time_increment)
            time_increment = new_time_increment

        # Before the outputs, after which a constitutive model may forget its state
        for model in self.models:
            if hasattr(model, "finish"):
                material = model.finish(material)
        outputs = self._outputs(output_variables, final=True)
        if output_times is None:
            # get final values of output variables and create fields
            new_material = material.create_fields(outputs)
        elif postprocessor is None:
            # collect values of output variables into one tensor
            for k, v in recorded.items():
                tensor_type = type(v[0])
                num_tensor_dims = len(v[0].dims_str)
                recorded[k] = tensor_type.from_stack(
                    v, new_dim="t", axis=num_tensor_dims
                )
            new_material = material.create_fields(recorded)
        else:
            new_material = material.create_fields(outputs)
            new_material.state.update(recorded)

        return new_material

    def _step(
        self, time, time_increment, kept, tolerances, max_changes, irreversible, floor
    ):
        """The fields at the end of the step, or None if it failed."""
        for model in self.models:
            model.begin_step(time, time_increment, dict(kept))
        fields = dict(kept)
        changes = {label: [] for label in tolerances}
        held = [False] * len(self.models)
        for turn in range(1, self.max_turns + 1):
            for i, model in enumerate(self.models):
                others_held = all(held[:i] + held[i + 1 :])
                result = model.iterate(
                    fields, others_held and _settled(changes, tolerances)
                )
                if result is None:
                    return None
                provided, held[i] = result
                for label in changes.keys() & provided.keys():
                    difference = provided[label] - fields[label]
                    changes[label].append(np.max(np.abs(difference.components)))
                fields.update(provided)
            # The first turn is only a prediction
            if turn > 1 and time_increment > floor:
                if _growth(fields, kept, max_changes, irreversible) > 1.0:
                    self._logger.info("The fields grew too much in this step")
                    return None
            if all(held) and _settled(changes, tolerances):
                return fields
        self._logger.info("Too many turns in this step")
        return None

    def _start(self, material, settings):
        """Set up the models. Returns the first values of all the fields."""
        names = [getattr(model, "settings", ()) for model in self.models]
        unknown = set(settings).difference(*names)
        if unknown:
            raise TypeError(f"no model takes the settings {sorted(unknown)}")
        fields = {}
        for model, known in zip(self.models, names):
            provided = model.start(
                material, **{k: v for k, v in settings.items() if k in known}
            )
            twice = fields.keys() & provided.keys()
            if twice:
                raise ValueError(f"two models provide the fields {sorted(twice)}")
            fields.update(provided)
        for model in self.models:
            missing = set(getattr(model, "needs", ())) - fields.keys()
            if missing:
                raise ValueError(
                    f"{type(model).__name__} needs the fields {sorted(missing)} "
                    "from another model"
                )
        return fields

    def _collect(self, name):
        collected = {}
        for model in self.models:
            collected.update(getattr(model, name, {}))
        return collected

    def _outputs(self, output_variables, final):
        outputs = {}
        for model in self.models:
            outputs.update(model.outputs(output_variables, final))
        return outputs


def _settled(changes, tolerances):
    """True if every field is expected to change by less than its tolerance."""
    for label, history in changes.items():
        if not history:
            return False
        change = history[-1]
        if change <= 1.0e-12:
            continue
        # A small change doesn't mean settled: a field can creep on for many turns.
        # Estimate what is left if the changes keep shrinking as they did lately
        turns = min(len(history) - 1, 3)
        if turns == 0:
            return False
        ratio = (change / max(history[-1 - turns], 1.0e-300)) ** (1.0 / turns)
        remaining = change / (1.0 - min(ratio, 0.98))
        if remaining > tolerances[label]:
            return False
    return True


def _growth(fields, kept, max_changes, irreversible):
    """The change of the fields in this load step, as a multiple of what is accepted. Of
    a field that only grows, a fall is not counted: it is that of material made anew."""

    def change(label):
        difference = (fields[label] - kept[label]).components
        return np.max(difference if label in irreversible else np.abs(difference))

    limits = max_changes.items()
    return max((change(label) / limit for label, limit in limits), default=0.0)

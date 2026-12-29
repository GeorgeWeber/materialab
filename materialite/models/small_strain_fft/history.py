# Copyright 2025 United States Government as represented by the Administrator of the
# National Aeronautics and Space Administration.  All Rights Reserved.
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
Lets one stress simulation continue from the last one.

After a run with ``keep_history=True``, the Material holds a few more fields, named
``history_...``: everything the next run needs to continue. They're ordinary fields, so they
can be plotted, cropped with the Material, or changed by another step (e.g., a heat treatment
that lowers ``history_slip_resistances``).

What a constitutive model needs
-------------------------------
1. ``history_variables``: a dictionary of the state variables that a later run needs. Each name
   maps to ``SHAPE`` (a change of shape, which stays with the point if a new crystal grows
   through it) or ``HARDENING`` (which belongs to the crystal and is lost with it).
2. ``initialize(orientations, history=None)`` that starts from the values in ``history``, a
   dictionary with the same names, instead of from its usual starting values.

Tensors in the history are written in the axes of the Material, not in those of the crystal.
"""

import numpy as np

PREFIX = "history_"
SHAPE = "shape"
HARDENING = "hardening"

# Orientations are the same if no component of their rotation matrices differs by more
_ORIENTATION_TOLERANCE = 1.0e-6


def has_history(material):
    return PREFIX + "strain" in material.get_fields()


def forget_history(material):
    """Remove the history, so that the next run starts from undeformed material."""
    for label in [f for f in material.get_fields() if f.startswith(PREFIX)]:
        material = material.remove_field(label)
    return material


def write_history(constitutive_model, orientations, stress, strain, thermal_strain):
    """Fields that a later run needs to continue from this one."""
    num_points = len(strain)
    history = {
        "strain": strain,
        "stress": stress,
        "thermal_strain": thermal_strain,
        "orientation": orientations,
        **get_state(constitutive_model, num_points),
    }
    return {PREFIX + k: v for k, v in history.items()}


def read_history(material, constitutive_model, orientations, changed_crystals=None):
    """Read the history from the fields of a Material, and check that it can be used."""
    if changed_crystals not in (None, "soft", "keep"):
        raise ValueError("changed_crystals must be 'soft', 'keep', or None")
    variables = get_history_variables(constitutive_model)
    names = ["strain", "stress", "thermal_strain", "orientation", *variables]
    fields = material.get_fields()
    missing = [PREFIX + n for n in names if PREFIX + n not in fields]
    if missing:
        raise ValueError(
            f"Can't continue from the last simulation: {type(constitutive_model).__name__} needs the fields {missing}, "
            + "which aren't in the Material. The last simulation probably used a different constitutive model. "
            + "Use keep_history=False to start from undeformed material."
        )
    unused = [
        f for f in fields if f.startswith(PREFIX) and f[len(PREFIX) :] not in names
    ]
    if unused:
        raise ValueError(
            f"Can't continue from the last simulation: {type(constitutive_model).__name__} doesn't use the fields {unused}. "
            + "The last simulation probably used a different constitutive model. "
            + "Use keep_history=False to start from undeformed material."
        )
    history = {n: material.extract(PREFIX + n) for n in names}

    old_orientations = history.pop("orientation")
    if HARDENING not in variables.values():
        return history
    changed = _find_changed_crystals(old_orientations, orientations)
    if not np.any(changed) or changed_crystals == "keep":
        return history
    if changed_crystals is None:
        raise ValueError(
            f"The orientation changed at {np.sum(changed)} of {len(changed)} points since the last simulation. "
            + "Use changed_crystals='soft' if new crystals grew there (they keep the change of shape and lose the hardening), "
            + "or changed_crystals='keep' if they are the same crystals (they keep both)."
        )
    constitutive_model.initialize(orientations)
    new = get_state(constitutive_model, material.num_points)
    for name, kind in variables.items():
        if kind == HARDENING:
            history[name][changed] = new[name][changed]
    return history


def get_state(constitutive_model, num_points):
    """Current values of a constitutive model's history variables at each point."""
    if hasattr(constitutive_model, "get_state"):
        return constitutive_model.get_state()
    state = dict()
    for name in get_history_variables(constitutive_model):
        if name not in constitutive_model.state_variables:
            raise ValueError(
                f"{type(constitutive_model).__name__} lists {name} in history_variables, but it has no such state variable."
            )
        value = constitutive_model.state_variables[name]
        state[name] = (
            value.copy() if "p" in value.dims_str else value.repeat(num_points)
        )
    return state


def initialize_from_history(constitutive_model, orientations, history):
    """Initialize a constitutive model at points that all belong to it."""
    variables = get_history_variables(constitutive_model)
    constitutive_model.initialize(orientations)
    new = get_state(constitutive_model, len(orientations))
    for name in variables:
        value = history[name]
        unknown = np.isnan(value.components.reshape(len(value), -1)).any(axis=1)
        if np.any(unknown):
            raise ValueError(
                f"Can't continue from the last simulation: {PREFIX + name} is unknown at {np.sum(unknown)} points "
                + f"where {type(constitutive_model).__name__} needs it. They probably belonged to a different phase."
            )
        if value.components.shape != new[name].components.shape:
            raise ValueError(
                f"Can't continue from the last simulation: {PREFIX + name} has shape {value.components.shape}, but "
                + f"{type(constitutive_model).__name__} needs {new[name].components.shape}."
            )
    return constitutive_model.initialize(
        orientations, history={name: history[name] for name in variables}
    )


def get_history_variables(constitutive_model):
    try:
        return constitutive_model.history_variables
    except AttributeError:
        raise ValueError(
            f"{type(constitutive_model).__name__} can't continue from an earlier simulation or be continued, "
            + "because it has no history_variables."
        )


def _find_changed_crystals(old_orientations, orientations):
    difference = np.abs(old_orientations.rotation_matrix - orientations.rotation_matrix)
    return (
        difference.reshape(len(orientations), -1).max(axis=1) > _ORIENTATION_TOLERANCE
    )

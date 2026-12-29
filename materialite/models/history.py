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

A constitutive model's starting values, such as its initial slip resistance, only count for
undeformed material. Material with a history has the values from the end of the last run.

What other models do with a history
-----------------------------------
- Grain growth changes orientations. The next stress simulation notices that, and asks whether
  new crystals grew there (``changed_crystals``).
- ``TaylorModel`` and ``DecoupledCrystalElasticity`` give results for undeformed material, with
  a warning. They leave the history as it is.
- Models that melt material raise an error, because melted material loses its history, also
  where the same crystal grows back.
- Any other function leaves the history as it is, unless it changes the fields itself.

What a constitutive model needs
-------------------------------
1. ``history_variables``: a dictionary of the state variables that a later run needs. Each name
   maps to ``SHAPE`` (a change of shape, which stays with the point if a new crystal grows
   through it) or ``HARDENING`` (which belongs to the crystal and is lost with it).
2. ``initialize(orientations, history=None)`` that starts from the values in ``history``, a
   dictionary with the same names, instead of from its usual starting values.
3. Only for a model made of several others, such as ``Multiphase``: ``get_state()``, which
   returns the values of all ``history_variables``, with NaN where a point has none.

Tensors in the history are written in the axes of the Material, not in those of the crystal.
"""

import warnings

import numpy as np

PREFIX = "history_"
SHAPE = "shape"
HARDENING = "hardening"

_MECHANICAL = ("strain", "stress", "thermal_strain")
_NO_HISTORY_WARNING = (
    "This Material already has strains, but it doesn't have their history, so this simulation "
    "starts from undeformed material. To continue from an earlier simulation, run that one with "
    "keep_history=True. To start over without this warning, use keep_history=False or remove the "
    "field 'strain'."
)

# Orientations are the same if no component of their rotation matrices differs by more
_ORIENTATION_TOLERANCE = 1.0e-6


def has_history(material):
    return PREFIX + "strain" in material.get_fields()


def warn_if_history_is_ignored(model, material):
    if has_history(material):
        warnings.warn(
            f"{type(model).__name__} doesn't use the history of this Material: its results are for undeformed "
            + "material, and later stress simulations continue as if it hadn't been run."
        )


def check_no_history(model, material):
    if has_history(material):
        raise ValueError(
            f"{type(model).__name__} melts material, but can't update its history: melted material would keep the "
            + "stress and hardening it had before. Use forget_history(material) first. The next stress simulation "
            + "then starts from undeformed material."
        )


def forget_history(material):
    """Remove the history, so that the next run starts from undeformed material."""
    for label in [f for f in material.get_fields() if f.startswith(PREFIX)]:
        material = material.remove_field(label)
    return material


def start_constitutive_model(
    constitutive_model, material, orientations, keep_history, changed_crystals
):
    """
    Initialize a constitutive model from the history of a Material, or for undeformed material.
    Returns the tangent and the last (strain, stress, thermal strain), or None if undeformed.
    """
    if changed_crystals not in (None, "soft", "keep"):
        raise ValueError("changed_crystals must be 'soft', 'keep', or None")
    if keep_history is False or not has_history(material):
        if keep_history is not False and "strain" in material.get_fields():
            warnings.warn(_NO_HISTORY_WARNING)
        tangent = constitutive_model.initialize(orientations)
        if keep_history:
            # An error now, not after the simulation, if there's no state to keep
            get_state(constitutive_model, material.num_points)
        return tangent, None
    history = read_history(material, constitutive_model, orientations, changed_crystals)
    tangent = initialize_from_history(constitutive_model, orientations, history)
    return tangent, tuple(history[n] for n in _MECHANICAL)


def update_history(
    material, constitutive_model, orientations, mechanical, keep_history
):
    """Replace, start or remove the history of a Material after a simulation."""
    if keep_history is False:
        return forget_history(material)
    if not keep_history and not has_history(material):
        return material
    state = get_state(constitutive_model, material.num_points)
    history = {
        **dict(zip(_MECHANICAL, mechanical)),
        "orientation": orientations,
        **state,
    }
    return material.create_fields({PREFIX + k: v for k, v in history.items()})


def read_history(material, constitutive_model, orientations, changed_crystals=None):
    """Read the history from the fields of a Material, and check that it can be used."""
    variables = get_history_variables(constitutive_model)
    names = [*_MECHANICAL, "orientation", *variables]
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
    """Initialize a constitutive model that starts from a history."""
    if hasattr(constitutive_model, "get_state"):
        # A model made of several models checks the history of each at its own points
        return constitutive_model.initialize(orientations, history=history)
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

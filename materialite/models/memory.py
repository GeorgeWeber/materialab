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
Lets a stress simulation start where the last one ended, so that two runs equal one run.

After ``material.run(model, remember=True)``, the Material has one more field, ``memory``. Every
later run of ``SmallStrainFFT`` starts from it and updates it. If the Material is cropped, so is
its memory. Remove the field to start from undeformed material.

There is one rule. Where the crystal or its constitutive model changed since the last run, the
point is new material: it has no stress in its present shape, and the starting values of its
constitutive model, such as its yield stress. A model that makes new material, such as one that
grows or melts grains, says so with ``forget``. The next run warns only of other changes, such as
new orientations that you gave by hand.

A constitutive model is the same if it is of the same class, starts from the same values and
belongs to the same phase. Its other properties may change, such as the stiffness if the next run
is at another temperature.

Two runs equal one run within the tolerances of the solver, if they take the same time steps. The
solver may need shorter steps in the second run, because it starts without the last step as a
first guess. A cropped Material is out of balance with its new surroundings, so its stresses
change in the next run. Changing the fields ``strain`` and ``stress`` has no effect.

Heat can remove stored energy in between (see RecoveryModel). A constitutive model that supports
this has a method ``recover(left)``, which keeps that fraction of it at each point.

A constitutive model needs one line to be remembered: ``memory = [...]``, with the names of the
state variables that a time step starts from. ``update_state_variables`` must set all others that
change, such as old values.
"""

import warnings
import zlib

import numpy as np
from materialite.tensor import Order2SymmetricTensor, Scalar

# The memory of a point: strain, stress, thermal strain, birth strain (the strain, without the
# thermal strain, at which the point became new material), rotation matrix, constitutive model
# (see ``identify``), the fraction of stored energy that heat has left (see ``soften``), and the
# state variables of that model, followed by NaN if others have more
_ENDS = [6, 12, 18, 24, 33, 35, 36]
_ROTATION = slice(24, 33)
_LEFT = 35


def write_memory(
    material,
    constitutive_model,
    identities,
    orientations,
    strain,
    stress,
    thermal_strain,
    birth_strain,
):
    parts = _get_parts(constitutive_model, material.num_points)
    states = [_get_state(model, len(points)) for model, points in parts]
    state = np.full((material.num_points, max(s.shape[1] for s in states)), np.nan)
    for (_, points), s in zip(parts, states):
        state[points, : s.shape[1]] = s
    tensors = [t.components for t in (strain, stress, thermal_strain, birth_strain)]
    rotations = orientations.rotation_matrix.reshape(-1, 9)
    left = np.ones((material.num_points, 1))  # what is written has already recovered
    memory = np.hstack([*tensors, rotations, identities, left, state])
    material = material.create_fields({"memory": Scalar(memory, "ps")})
    return _refresh_stored_energy(material, parts)


def read_memory(material, constitutive_model, orientations, remember):
    """
    Give an initialized constitutive model the state that the Material remembers. Returns the last
    strain, stress, thermal strain and birth strain, or None if the Material has no memory, and
    what ``identify`` says about the model, or None if there is nothing to remember.
    """
    if "memory" not in material.get_fields():
        # Both are left by a simulation. A strain alone may be measured, as by Registration
        if {"strain", "stress"} <= set(material.get_fields()):
            warnings.warn(
                "This Material was deformed before, but doesn't remember it, so this simulation starts from "
                "undeformed material. To start where the earlier one ended, run that one with remember=True."
            )
        num_points = material.num_points
        return None, identify(constitutive_model, num_points) if remember else None
    identities = identify(constitutive_model, material.num_points)
    memory = material.extract("memory").components
    *last, rotations, last_identities, left, state = np.split(memory, _ENDS, axis=1)
    changes = np.abs(rotations - orientations.rotation_matrix.reshape(-1, 9))
    is_same = np.all(changes < 1.0e-6, axis=1)
    # NaN fits everything: a model without phases can become one of several phases
    changes = np.abs(identities / last_identities - 1.0)
    is_same &= ~np.any(changes > 1.0e-9, axis=1)
    for model, points in _get_parts(constitutive_model, material.num_points):
        new_state = _get_state(model, len(points))
        same = is_same[points]
        if np.any(same):
            new_state[same] = state[points[same], : new_state.shape[1]]
        _set_state(model, new_state)
    recover(constitutive_model, left[:, 0])

    forgotten = np.all(np.isnan(rotations), axis=1)  # made new on purpose
    if not np.any(is_same) and not np.all(forgotten):
        raise ValueError(
            "The Material remembers other crystals or another constitutive model at every point. "
            "Remove its field 'memory' to start from undeformed material. A constitutive model is the same if "
            "it is of the same class, starts from the same values and belongs to the same phase."
        )
    changed = ~is_same & ~forgotten  # what no model made new on purpose
    if np.any(changed):
        warnings.warn(
            f"{np.sum(changed)} of {len(is_same)} points have a new crystal or constitutive model. "
            "They start as new material, without stress or hardening. If they are the same crystals, give them "
            "the orientations of the last simulation."
        )
    strain, stress, thermal_strain, birth_strain = last
    stress[~is_same] = 0.0
    birth_strain[~is_same] = (strain - thermal_strain)[~is_same]
    return [Order2SymmetricTensor(t, "p") for t in last], identities


def identify(constitutive_model, num_points):
    """
    Two numbers for the constitutive model of each point, which must be initialized: one for its
    class and the values that it starts from, and one for its phase, or NaN if there are no phases.
    """
    identities = np.full((num_points, 2), np.nan)
    phases = getattr(constitutive_model, "phases", [None])
    parts = _get_parts(constitutive_model, num_points)
    for (model, points), phase in zip(parts, phases):
        state = _get_state(model, len(points))
        num_values = state.shape[1]
        seed = zlib.crc32(f"{type(model).__name__} {num_values}".encode())
        weights = np.random.default_rng(seed).random(num_values + 1)
        identities[points, 0] = weights[0] + np.nansum(state * weights[1:], axis=1)
        if phase is not None:
            identities[points, 1] = zlib.crc32(str(phase).encode())
    return identities


def soften(material, left):
    """
    Heat removed stored energy: of what is remembered at each point, the fraction ``left``
    remains. The next simulation starts from that.
    """
    if "memory" not in material.get_fields():
        return material
    memory = material.extract("memory").copy()
    memory.components[:, _LEFT] *= left
    return material.create_fields({"memory": memory})


def forget(material, points):
    """
    Make points new material, which starts without stress or hardening in its present shape,
    and with no stored energy.
    """
    if "stored_energy" in material.get_fields():
        stored = material.extract("stored_energy")
        energy = np.array(getattr(stored, "components", stored), dtype=float)
        if energy.ndim == 1 and np.any(energy[points]):
            energy[points] = 0.0
            if isinstance(stored, Scalar):
                energy = Scalar(energy, "p")
            material = material.create_fields({"stored_energy": energy})
    if "subgrain_radius" in material.get_fields():
        radius = np.array(material.extract("subgrain_radius"), dtype=float)
        radius[points] = 0.0
        material = material.create_fields({"subgrain_radius": radius})
    if "memory" not in material.get_fields():
        return material
    memory = material.extract("memory").copy()
    memory.components[points, _ROTATION] = np.nan
    return material.create_fields({"memory": memory})


def warn_if_unused(model, material):
    if "memory" in material.get_fields():
        warnings.warn(
            f"{type(model).__name__} doesn't use the memory of the Material. Its results are for undeformed material."
        )


def _get_parts(constitutive_model, num_points):
    """Constitutive models with their points. Multiphase has one for each phase."""
    models = getattr(constitutive_model, "models", [constitutive_model])
    indices = getattr(constitutive_model, "indices", [np.arange(num_points)])
    for model, points in zip(models, indices):
        if not hasattr(model, "memory"):
            raise ValueError(
                f"{type(model).__name__} can't be remembered: it has no list 'memory' of state variables."
            )
    return [(m, np.asarray(i)) for m, i in zip(models, indices)]


def recover(constitutive_model, left):
    """Keep the fraction ``left`` of the stored energy in an initialized constitutive model."""
    for model, points in _get_parts(constitutive_model, len(left)):
        elastic = getattr(model, "memory", None) == []
        if elastic or np.all(left[points] == 1.0):
            continue
        if not hasattr(model, "recover"):
            raise ValueError(
                f"{type(model).__name__} can't recover: it has no method 'recover'."
            )
        model.recover(left[points])


def _refresh_stored_energy(material, parts):
    """Keep the field stored_energy, if there is one, true to what was just remembered."""
    if "stored_energy" not in material.get_fields():
        return material
    energy = np.zeros(material.num_points)
    for model, points in parts:
        stored = model.state_variables.get("stored_energy")
        if stored is not None:
            energy[points] = stored.components
        elif model.memory:  # it hardens, but doesn't say what it stores
            return material.remove_field("stored_energy")
    return material.create_fields({"stored_energy": Scalar(energy, "p")})


def _get_variables(model, num_points):
    """What a constitutive model remembers, with a value at each point."""
    variables = [model.state_variables[name] for name in model.memory]
    return [v if "p" in v.dims_str else v.repeat(num_points) for v in variables]


def _get_state(model, num_points):
    variables = _get_variables(model, num_points)
    values = [v.components.reshape(num_points, -1) for v in variables]
    return np.hstack([np.empty((num_points, 0)), *values])


def _set_state(model, state):
    end = 0
    for name, variable in zip(model.memory, _get_variables(model, len(state))):
        start, end = end, end + variable.components[0].size
        values = state[:, start:end].reshape(variable.components.shape)
        model.state_variables[name] = type(variable)(values, variable.dims_str)
    model.update_state_variables()

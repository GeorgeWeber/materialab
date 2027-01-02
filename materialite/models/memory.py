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

So is the eigenstrain, if the run had one: a later run without one leaves it in the metal.

The temperature is remembered too, if the run had one. A later run starts from it: a
temperature_history or temperature field that begins elsewhere expands or shrinks the metal by
the difference, and without either, the metal stays at the temperature it has.

There is one rule. Where the crystal or its constitutive model changed since the last run, the
point is new material: it has no stress in its present shape, and the starting values of its
constitutive model, such as its yield stress. A model that makes new material, such as one that
grows or melts grains, says so with ``forget``, and the next run warns only of other changes, such
as new orientations that you gave by hand. A constitutive model that makes new material during a
run, such as Meltable, names the points in ``new_material()``.

The same rule holds for metal that the field ``solid`` adds to a point, such as when a pore is
filled: the metal that was there keeps its stress and hardening, and the new metal has none. A point
has one state, so it is the average of the old and new metal, by their shares. That is exact for
elasticity and approximate for hardening.

A constitutive model is the same if it is of the same class, starts from the same values and
belongs to the same phase. Its other properties may change, such as the stiffness if the next run
is at another temperature. A wrapper, such as Meltable, names the model inside it in ``wrapped``.
What is remembered is the state of that model, so a wrapper can be added or taken away between
runs. Transformable is the exception: what has turned is part of the Material's shape, and a
later run needs it with the same variants.

Two runs equal one run within the tolerances of the solver, if they take the same time steps. The
solver may need shorter steps in the second run, because it starts without the last step as a
first guess. A cropped Material is out of balance with its new surroundings, so its stresses
change in the next run. Changing the fields ``strain`` and ``stress`` has no effect.

A wrapper with state of its own, as Damageable has, adds the methods ``get_own_memory``, which
returns arrays with a row for each point, and ``set_own_memory``, which takes them side by side.
The state is found again by the class of the wrapper, so wrappers may change places between runs.
Where set_own_memory gets NaN, the earlier run did not have the wrapper, and it starts as it can.
New material has none of that state: it gets zeros. See
``materialite.models.small_strain_fft.wrapper``.

Heat can remove stored energy in between (see RecoveryModel). A constitutive model that supports
this has a method ``recover(left)``, which keeps that fraction of it at each point.

A constitutive model needs one line to be remembered: ``memory = [...]``, with the names of the
state variables that a time step starts from. ``update_state_variables`` must set all others that
change, such as old values. A model that keeps its state elsewhere, as ``FlowModel`` does, has the
methods ``get_memory`` and ``set_memory`` instead.
"""

import warnings
import zlib

import numpy as np
from materialite.models.damage import heal
from materialite.tensor import Order2SymmetricTensor, Scalar

# The memory of a point: strain, stress, thermal strain, birth strain (the strain, without the
# thermal strain, at which the point became new material), rotation matrix, constitutive model
# (see ``identify``), solid share, temperature (NaN if there was none), the number of columns for
# state variables of the model, the fraction of stored energy that heat has left (see
# ``soften``), those state variables, followed by NaN if others have more, and the state of any
# wrappers: for each, a number for its class, the number of its columns and the columns. The
# solver's eigenstrain is kept like that of a wrapper, if there is one
_ENDS = [6, 12, 18, 24, 33, 35, 36, 37, 38, 39]
_ROTATION = slice(24, 33)
_LEFT = 38


def write_memory(
    material,
    constitutive_model,
    identities,
    orientations,
    solid,
    strain,
    stress,
    thermal_strain,
    birth_strain,
    temperature=None,
    eigenstrain=None,
):
    model_state = _get_model_state(constitutive_model, material.num_points)
    state = get_state(constitutive_model, material.num_points)
    if eigenstrain is not None:  # of the solver, kept as a wrapper's state is
        label = np.tile([_EIGENSTRAIN, 6], (material.num_points, 1))
        state = np.hstack([state, label, eigenstrain.components])
    widths = np.full(material.num_points, model_state.shape[1])
    tensors = [t.components for t in (strain, stress, thermal_strain, birth_strain)]
    rotations = orientations.rotation_matrix.reshape(-1, 9)
    heat = np.broadcast_to(
        np.nan if temperature is None else temperature.components, material.num_points
    )
    left = np.ones(material.num_points)  # what is written has already recovered
    scalars = np.stack([solid, heat, widths, left], axis=1)
    memory = np.hstack([*tensors, rotations, identities, scalars, state])
    material = material.create_fields({"memory": Scalar(memory, "ps")})
    parts = _get_parts(constitutive_model, material.num_points)
    return _refresh_stored_energy(material, parts)


def read_memory(material, constitutive_model, orientations, solid, remember):
    """
    Give an initialized constitutive model the state that the Material remembers. Returns the last
    strain, stress, thermal strain, birth strain, temperature (None if it isn't known) and
    eigenstrain (None if there was none), or None
    if the Material has no memory, and what ``identify`` says about the model, or None if there is
    nothing to remember.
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
    *last, rotations, last_identities, last_solid, temperature, widths, left, state = (
        np.split(memory, _ENDS, axis=1)
    )
    width = int(widths.max())
    state, own_state = state[:, :width], state[:, width:]
    last_solid = last_solid[:, 0]
    temperature = temperature[:, 0]
    changes = np.abs(rotations - orientations.rotation_matrix.reshape(-1, 9))
    is_same = np.all(changes < 1.0e-6, axis=1)
    # NaN fits everything: a model without phases can become one of several phases
    changes = np.abs(identities / last_identities - 1.0)
    is_same &= ~np.any(changes > 1.0e-9, axis=1)
    forgotten = np.all(np.isnan(rotations), axis=1)  # made new on purpose
    if not np.any(is_same) and not np.all(forgotten):
        raise ValueError(
            "The Material remembers other crystals or another constitutive model at every point. "
            "Remove its field 'memory' to start from undeformed material. A constitutive model is the same if "
            "it is of the same class, starts from the same values and belongs to the same phase."
        )
    # The metal that is still there, as a share of each point, and of the metal in it now
    kept = np.where(is_same, np.minimum(solid, last_solid), 0.0)
    old = (kept / np.where(solid > 0, solid, 1.0))[:, np.newaxis]
    for model, points in _get_parts(constitutive_model, material.num_points):
        new_state = _get_state(model, len(points))
        share = old[points]
        stored = _columns(state[points], 0, new_state.shape[1])
        all_old, partly = share[:, 0] == 1, (share[:, 0] > 0) & (share[:, 0] < 1)
        new_state[all_old] = stored[all_old]
        new_state[partly] = (share * stored + (1.0 - share) * new_state)[partly]
        _set_state(model, new_state)
    recover(constitutive_model, left[:, 0])

    # New material has none of a wrapper's state, and NaN stands for what an earlier
    # run without the wrapper did not write
    blocks = _split_own_state(own_state)
    wrappers = {_tag(wrapper) for wrapper in _get_wrappers(constitutive_model)}
    for block in [] if _TURNED in wrappers else blocks.get(_TURNED, []):
        # what has turned can't be left out, as other state of a wrapper can
        if np.any(block[:, 2] * (old[:, 0] > 0) > 1.0e-9):
            raise ValueError(
                "The Material remembers lattices that have turned. Continue with "
                "Transformable and the same variants, or remove its field 'memory'."
            )
    eigenstrain = blocks.get(_EIGENSTRAIN, [None])[0]
    for wrapper in _get_wrappers(constitutive_model):
        size = _get_own_state(wrapper, material.num_points).shape[1]
        found = blocks.get(_tag(wrapper), [])
        stored = _columns(found.pop(0) if found else own_state[:, :0], 0, size)
        wrapper.set_own_memory(np.where(old > 0, old * stored, 0.0))

    changed = ~is_same & ~forgotten  # what no model made new on purpose
    if np.any(changed):
        warnings.warn(
            f"{np.sum(changed)} of {len(is_same)} points have a new crystal or constitutive model. "
            "They start as new material, without stress or hardening. If they are the same crystals, give them "
            "the orientations of the last simulation."
        )
    strain, stress, thermal_strain, birth_strain = last
    free_strain = (
        thermal_strain if eigenstrain is None else thermal_strain + eigenstrain
    )
    if eigenstrain is not None:
        eigenstrain = Order2SymmetricTensor(eigenstrain, "p")
    # Stress is an average over the point, so it only drops if metal was removed
    stress *= (kept / np.where(last_solid > 0, last_solid, 1.0))[:, np.newaxis]
    birth_strain[:] = old * birth_strain + (1.0 - old) * (strain - free_strain)
    last = [Order2SymmetricTensor(t, "p") for t in last]
    known = not np.any(np.isnan(temperature))
    temperature = Scalar(temperature, "p") if known else None
    return [*last, temperature, eigenstrain], identities


# A number for the block of the memory that holds the eigenstrain
_EIGENSTRAIN = float(zlib.crc32(b"eigenstrain"))
# and for that of Transformable, whose third column is the share turned
_TURNED = float(zlib.crc32(b"Transformable"))


def unwrap(constitutive_model):
    """The model inside any wrappers, such as Meltable."""
    while hasattr(constitutive_model, "wrapped"):
        constitutive_model = constitutive_model.wrapped
    return constitutive_model


def _get_wrappers(constitutive_model):
    """The wrappers that have state of their own, from the outside in."""
    wrappers = []
    while hasattr(constitutive_model, "wrapped"):
        # Of its own class: a wrapper also has what the models inside it have
        if hasattr(type(constitutive_model), "get_own_memory"):
            wrappers.append(constitutive_model)
        constitutive_model = constitutive_model.wrapped
    return wrappers


def _get_own_state(wrapper, num_points):
    values = [v.reshape(num_points, -1) for v in wrapper.get_own_memory()]
    return np.hstack(values)


def _tag(wrapper):
    """A number for the class of a wrapper, by which its state is found again."""
    return float(zlib.crc32(type(wrapper).__name__.encode()))


def _split_own_state(own_state):
    """The state of each wrapper, as a list of blocks for each tag."""
    blocks = dict()
    start = 0
    while start < own_state.shape[1]:
        tag, size = own_state[0, start : start + 2]
        if not (tag >= 1000 and tag == int(tag) and size >= 1 and size == int(size)):
            raise ValueError(
                "The Material remembers a wrapper, such as Damageable, in an older way. "
                "Remove its field 'memory' to start from undeformed material."
            )
        end = start + 2 + int(size)
        blocks.setdefault(tag, []).append(own_state[:, start + 2 : end])
        start = end
    return blocks


def identify(constitutive_model, num_points):
    """
    Two numbers for the constitutive model of each point, which must be initialized: one for its
    class and the values that it starts from, and one for its phase, or NaN if there are no phases.
    """
    constitutive_model = unwrap(constitutive_model)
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


def forget(material, points, melted=False):
    """
    Make points new material, which starts without stress or hardening in its present shape,
    and with no stored energy. Give melted=True if they melted, which also closes any crack
    there.
    """
    labels = set(material.get_fields())  # once, as it joins the regional fields to all points
    if "stored_energy" in labels:
        stored = material.extract("stored_energy")
        energy = np.array(getattr(stored, "components", stored), dtype=float)
        if energy.ndim == 1 and np.any(energy[points]):
            energy[points] = 0.0
            if isinstance(stored, Scalar):
                energy = Scalar(energy, "p")
            material = material.create_fields({"stored_energy": energy})
    if melted:
        material = heal(material, points)
    if "subgrain_radius" in labels:
        radius = np.array(material.extract("subgrain_radius"), dtype=float)
        radius[points] = 0.0
        material = material.create_fields({"subgrain_radius": radius})
    if "memory" not in labels:
        return material
    memory = material.extract("memory").copy()
    memory.components[points, _ROTATION] = np.nan
    return material.create_fields({"memory": memory})


def quantities(constitutive_model, num_points):
    """
    The quantities in the memory that a load cycle changes, each as its points and its columns:
    strain, stress, thermal strain, birth strain, and every remembered state variable of the
    constitutive model, which must be initialized. Rotations and identities don't change.
    """
    if _get_wrappers(constitutive_model):
        name = type(_get_wrappers(constitutive_model)[0]).__name__
        raise ValueError(f"load cycles can't be skipped with {name} yet")
    every_point = np.arange(num_points)
    found = [(every_point, slice(start, start + 6)) for start in [0] + _ENDS[:3]]
    for model, points in _get_parts(constitutive_model, num_points):
        end = _ENDS[-1]
        for values in _get_values(model, len(points)):
            start, end = end, end + values.shape[1]
            found.append((points, slice(start, end)))
    return found


def warn_if_unused(model, material):
    if "memory" in material.get_fields():
        warnings.warn(
            f"{type(model).__name__} doesn't use the memory of the Material. Its results are for undeformed material."
        )


def _columns(values, start, number):
    """number columns of a 2D array from start, NaN where it has none."""
    found = np.full((len(values), number), np.nan)
    part = values[:, start : start + number]
    found[:, : part.shape[1]] = part
    return found


def get_state(constitutive_model, num_points):
    """
    What a constitutive model remembers at each point, followed by NaN if others have more,
    and then by the state of any wrappers.
    """
    model_state = _get_model_state(constitutive_model, num_points)
    own = []
    for wrapper in _get_wrappers(constitutive_model):
        values = _get_own_state(wrapper, num_points)
        label = [_tag(wrapper), values.shape[1]]
        own += [np.tile(label, (num_points, 1)), values]
    return np.hstack([model_state, *own])


def _get_model_state(constitutive_model, num_points):
    parts = _get_parts(constitutive_model, num_points)
    states = [_get_state(model, len(points)) for model, points in parts]
    all_states = np.full((num_points, max(s.shape[1] for s in states)), np.nan)
    for (_, points), state in zip(parts, states):
        all_states[points, : state.shape[1]] = state
    return all_states


def set_state(constitutive_model, state):
    for model, points in _get_parts(constitutive_model, len(state)):
        _set_state(model, state[points])


def _get_parts(constitutive_model, num_points):
    """Constitutive models with their points. Multiphase has one for each phase."""
    constitutive_model = unwrap(constitutive_model)
    models = getattr(constitutive_model, "models", [constitutive_model])
    indices = getattr(constitutive_model, "indices", [np.arange(num_points)])
    for model, points in zip(models, indices):
        if not (hasattr(model, "memory") or hasattr(model, "get_memory")):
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
        stored = getattr(model, "state_variables", {}).get("stored_energy")
        if stored is not None:
            energy[points] = stored.components
        elif getattr(model, "memory", None) != []:  # it may harden, but doesn't say
            return material.remove_field("stored_energy")
    return material.create_fields({"stored_energy": Scalar(energy, "p")})


def _get_variables(model, num_points):
    """What a constitutive model remembers, with a value at each point."""
    variables = [model.state_variables[name] for name in model.memory]
    return [v if "p" in v.dims_str else v.repeat(num_points) for v in variables]


def _get_values(model, num_points):
    """What a constitutive model remembers, as an array (points, components) for each variable."""
    if hasattr(model, "get_memory"):
        return model.get_memory()
    variables = _get_variables(model, num_points)
    return [v.components.reshape(num_points, -1) for v in variables]


def _get_state(model, num_points):
    return np.hstack([np.empty((num_points, 0)), *_get_values(model, num_points)])


def _set_state(model, state):
    if hasattr(model, "set_memory"):
        model.set_memory(state)
        return
    end = 0
    for name, variable in zip(model.memory, _get_variables(model, len(state))):
        start, end = end, end + variable.components[0].size
        values = state[:, start:end].reshape(variable.components.shape)
        model.state_variables[name] = type(variable)(values, variable.dims_str)
    model.update_state_variables()

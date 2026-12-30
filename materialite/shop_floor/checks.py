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

"""What is wrong with a recipe, found before it runs and said in plain words."""

from dataclasses import dataclass
from pathlib import Path

from . import units
from .registry import STEPS, makers

LEVELS = ("error", "warning", "note")


@dataclass(frozen=True)
class Fix:
    """Something that one click can do: add a step before another one, or change settings of a step."""

    label: str
    step: str  # id of the step
    add: str = ""  # kind of the step to put in front of it
    change: tuple = ()  # ((setting, value), ...), of the new step if there is one


@dataclass(frozen=True)
class Problem:
    level: str
    text: str
    step: str = ""
    setting: str = ""
    fixes: tuple = ()


@dataclass(frozen=True)
class Machine:
    """What the recipe will run on. None: not known yet. Memory in bytes."""

    gpu: bool = None
    gpu_name: str = ""
    gpu_problem: str = ""
    gpu_free: int = None
    memory_free: int = None


@dataclass
class State:
    """What is known about the material after a step, without running it."""

    fields: dict
    shape: object = None


def walk(recipe):
    """The `State` after each step."""
    states, state = [], State({})
    for s in recipe.steps:
        state = after(s, state)
        states.append(state)
    return states


def after(s, state):
    step, given = s.step, s.settings
    fields = {} if step.starts else dict(state.fields)
    try:
        fields.update({f.name: f for f in step.makes(given)})
        shape = step.shape(given, None if step.starts else state.shape)
    except (KeyError, OSError, ValueError, TypeError):
        shape = None
    if s.kind == "remove":
        fields.pop(given["field"], None)
    return State(fields, shape)


def look(recipe, machine=Machine()):
    """All problems, those of the first step first."""
    if not recipe.steps:
        return [Problem("error", "The recipe is empty. Add a step that makes or opens a material.")]  # fmt: skip
    out, state, unread = [], State({}), False
    for n, s in enumerate(recipe.steps):
        out += _order(n, s, recipe)
        alone = _settings(s)
        missing = [p for p in alone if p.level == "error" and s.step.setting(p.setting).kind == "file"]  # fmt: skip
        if missing:  # nothing else can be said before the file is there
            out, unread, state = out + missing, True, after(s, state)
            continue
        out += alone
        if (n or s.step.starts) and not unread:
            out += _needs(s, state)
        if not any(p.level == "error" for p in alone):
            before = state if not s.step.starts else after(s, state)
            out += _together(s, before.shape)
            out += _resources(s, after(s, state).shape, machine)
        state = after(s, state)
    order = {level: n for n, level in enumerate(LEVELS)}
    place = {s.id: n for n, s in enumerate(recipe.steps)}
    return sorted(out, key=lambda p: (place.get(p.step, -1), order[p.level]))


def _order(n, s, recipe):
    if n == 0 and not s.step.starts:
        fix = Fix(f"Put '{STEPS['block'].title}' in front", s.id, add="block")
        yield Problem("error", "A recipe starts with a step that makes or opens a material.", s.id, fixes=(fix,))  # fmt: skip
    if n > 0 and s.step.starts:
        yield Problem("error", "This step makes a new material and would throw away the steps before it. Move it to the top or remove it.", s.id)  # fmt: skip


# ------------------------------------------------------------------------------------ one setting


def _settings(s):
    out = []
    for setting in s.step.settings:
        if setting.active(s.settings):
            out += [Problem(level, text, s.id, setting.name) for level, text in one(setting, s.settings[setting.name])]  # fmt: skip
    return out


def one(setting, value):
    """Problems of a single setting, as (level, text)."""
    if setting.kind == "file":
        return _file(setting, value)
    if setting.kind in ("text", "name", "field") and not value and ("",) != tuple(c[0] for c in setting.choices):  # fmt: skip
        return [("error", f"{setting.label}: something has to be entered.")]
    if setting.kind == "item" and not value and not setting.advanced:
        return [("note", f"{setting.label}: nothing chosen, so this part of the file is not read.")]  # fmt: skip
    if setting.kind == "item" and not value:
        return [("error", f"{setting.label}: the file has none, so it cannot be opened.")]  # fmt: skip
    if setting.kind not in ("number", "integer", "sizes", "place") or value is None:
        return []
    out = []
    for v in value if isinstance(value, list) else [value]:
        if setting.low is not None and v < setting.low:
            out.append(("error", f"{setting.label}: {_text(v, setting)} is too low; the lowest is {_text(setting.low, setting)}."))  # fmt: skip
        elif setting.high is not None and v > setting.high:
            out.append(("error", f"{setting.label}: {_text(v, setting)} is too high; the highest is {_text(setting.high, setting)}."))  # fmt: skip
        elif setting.usual and not setting.usual[0] <= v <= setting.usual[1]:
            out.append(("note", f"{setting.label}: {_text(v, setting)} is unusual; most are between {_text(setting.usual[0], setting)} and {_text(setting.usual[1], setting)}."))  # fmt: skip
    return out[:1]


def _text(value, setting):
    return units.text(value, setting.unit)


def _file(setting, value):
    endings = [e for e, _ in setting.choices]
    if not value:
        return [("error", "Choose a file.")]
    path = Path(value)
    try:
        there = path.is_file()
    except (OSError, ValueError):
        there = False
    if not there:
        return [("error", f"There is no file {value} on this computer.")]
    if endings and path.suffix.lower() not in endings:
        return [("warning", f"The name of the file ends with '{path.suffix}', not with {' or '.join(endings)}.")]  # fmt: skip
    return []


# --------------------------------------------------------------------------------- several of them


def _together(s, shape):
    try:
        return [Problem(level, text, s.id, setting) for level, setting, text in s.step.look(s.settings, shape)]  # fmt: skip
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        return []


def _needs(s, state):
    out = []
    for need in s.step.needs(s.settings):
        there = state.fields.get(need.name)
        if there is None:
            fixes = tuple(Fix(f"Add '{STEPS[k].title}' before it", s.id, add=k) for k in _useful(need, state))  # fmt: skip
            out.append(Problem("error", f"The field '{need.name}' is missing: {need.why}.", s.id, fixes=fixes[:2]))  # fmt: skip
        elif need.of and there.of != need.of:
            fixes = (Fix(f"Add '{STEPS['spins'].title}' before it", s.id, add="spins"),)
            out.append(Problem("error", f"The field '{need.name}' belongs to '{there.of or 'the voxels'}', and this step needs one orientation for every {need.of}.", s.id, fixes=fixes))  # fmt: skip
    for name in s.step.arrays:
        if name in state.fields and state.fields[name].wrapped:
            fix = Fix(f"Remove '{name}' before it", s.id, add="remove", change=(("field", name),))  # fmt: skip
            out.append(Problem("error", f"This model cannot read the field '{name}' as the step before has left it, and would stop with an error. It does not need the field, so remove it first.", s.id, fixes=(fix,)))  # fmt: skip
    seen, only = set(), []
    for p in out:  # one step may bring all that is missing
        kinds = {f.add for f in p.fixes}
        only.append(Problem(p.level, p.text, p.step, p.setting, tuple(f for f in p.fixes if f.add not in seen)))  # fmt: skip
        seen |= kinds
    return only


def _useful(need, state):
    """Steps that would make the missing field from what is there, the plainest first."""
    out = []
    for kind in makers(need.name):
        step = STEPS[kind]
        missing = [n.name for n in step.needs(step.defaults()) if n.name not in state.fields]  # fmt: skip
        if not missing and step.group in ("Make", "Change") and kind not in ("feature", "uniform"):  # fmt: skip
            out.append(kind)
    order = {"orientations": 0, "voronoi": 1, "spins": 2}
    if need.of == "spin":
        order["spins"] = -1
    return sorted(out, key=lambda k: order.get(k, 1)) or (["uniform"] if need.name == "phase" else [])  # fmt: skip


# ------------------------------------------------------------------------------------- the machine


def _resources(s, shape, machine):
    gpu = s.step.gpu(s.settings)
    if gpu and machine.gpu is False:
        fixes = ()
        if any(c.name == "device" for c in s.step.settings):
            fixes = (Fix("Calculate on the processor", s.id, change=(("device", "cpu"),)),)  # fmt: skip
        other = " 'Laser melting to grains, simple heat model' does without." if s.kind == "laser_grains" else ""  # fmt: skip
        yield Problem("error", f"This step needs an NVIDIA graphics card and none can be used here ({machine.gpu_problem or 'none found'}).{other}", s.id, fixes=fixes)  # fmt: skip
    if s.step.memory is None or shape is None:
        return
    needed = s.step.memory(s.settings, shape.points)
    free, where = (machine.gpu_free, "the graphics card") if gpu else (machine.memory_free, "this computer")  # fmt: skip
    if free and needed > 0.7 * free:
        level = "error" if needed > 3 * free else "warning"
        yield Problem(level, f"{units.plain(shape.points)} voxels need about {_gigabytes(needed)} of memory, and {where} has {_gigabytes(free)} free. Use fewer voxels.", s.id)  # fmt: skip


def _gigabytes(b):
    return f"{b / 2**30:.2g} GB"


def summary(problems):
    """One line for the bar at the bottom."""
    count = {level: sum(p.level == level for p in problems) for level in LEVELS}
    words = {"error": ("thing", "to put right"), "warning": ("warning", ""), "note": ("note", "")}  # fmt: skip
    parts = [f"{n} {words[k][0]}{'s' if n != 1 else ''} {words[k][1]}".strip() for k, n in count.items() if n]  # fmt: skip
    return ", ".join(parts) or "Ready to run"

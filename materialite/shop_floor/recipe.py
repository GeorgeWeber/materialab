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

"""A recipe: an ordered list of steps with their settings. Plain data, saved as JSON.

    recipe = Recipe("Pull test")
    recipe.add("block", size=[16, 16, 16])
    recipe.add("voronoi")
    recipe.save("pull.json")
    print(recipe.script())

A recipe file is only read as data. Names that are not in the registry are refused, never looked up.
Numbers are kept in the unit in which they are typed, and the file says which unit that is.
"""

import json
import math
import os
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

from . import files, units
from .registry import STEPS, Values
from .script import Script

FORMAT = "materialite recipe"
VERSION = 1


class RecipeError(ValueError):
    """A recipe file that cannot be used. The text is meant for the person who opened it."""


@dataclass
class RecipeStep:
    id: str
    kind: str
    settings: dict

    @property
    def step(self):
        return STEPS[self.kind]

    @property
    def values(self):
        return Values(self.step, self.settings)


@dataclass
class Recipe:
    name: str = "New recipe"
    about: str = ""
    steps: list = field(default_factory=list)
    _made: int = 0

    def add(self, kind, position=None, **settings):
        """Adds a step with its defaults, changed by `settings`. Returns it."""
        self._made += 1
        new = RecipeStep(f"s{self._made}", kind, STEPS[kind].defaults())
        for name, value in settings.items():
            new.settings[name] = check_type(new.step.setting(name), value)
        self.steps.insert(len(self.steps) if position is None else position, new)
        return new

    def find(self, id):
        for n, s in enumerate(self.steps):
            if s.id == id:
                return n, s
        raise KeyError(id)

    def until(self, number):
        """The first `number` steps as a recipe."""
        return Recipe(self.name, self.about, self.steps[:number], self._made)

    # ------------------------------------------------------------------------------------ the calls

    def calls(self):
        """The recorded calls, one section per step."""
        w = Script()
        for n, s in enumerate(self.steps, 1):
            w.section(f"{n}. {s.step.title}")
            s.step.build(w, s.values)
        return w

    def script(self):
        """The recipe as a Python script."""
        about = f" {self.about.strip()}" if self.about.strip() else ""
        header = f'"""{_plain(self.name)}.{_plain(about)}\n\nWritten by materialite.shop_floor. Lengths in m, times in s, stresses in MPa unless a comment says otherwise.\n"""\n'  # fmt: skip
        return self.calls().text(header + "\n", _to_look(self))

    # ----------------------------------------------------------------------------------------- file

    def to_dict(self):
        rows = []
        for s in self.steps:
            settings = {}
            for setting in s.step.settings:
                value = s.settings[setting.name]
                settings[setting.name] = (
                    [value, setting.unit] if setting.unit else value
                )
            rows.append({"step": s.kind, "settings": settings})
        return {"format": FORMAT, "version": VERSION, "name": self.name, "about": self.about, "steps": rows}  # fmt: skip

    def save(self, path):
        text = json.dumps(self.to_dict(), indent=1, ensure_ascii=False, allow_nan=False)
        path = Path(path)
        beside = path.with_name(path.name + ".part")
        beside.write_text(text + "\n", encoding="utf-8")
        os.replace(beside, path)

    @classmethod
    def load(cls, path):
        try:
            text = Path(path).read_text(encoding="utf-8")
        except OSError as problem:
            raise RecipeError(f"The file cannot be read: {problem.strerror}.") from None
        except UnicodeDecodeError:
            raise RecipeError("This is not a recipe: it is not a text file.") from None
        try:
            data = json.loads(text)
        except (json.JSONDecodeError, RecursionError):
            raise RecipeError("This is not a recipe: it is not a JSON file.") from None
        return cls.from_dict(data)

    @classmethod
    def from_dict(cls, data):
        if not isinstance(data, dict) or data.get("format") != FORMAT:
            raise RecipeError("This is not a recipe of Shop Floor.")
        if not isinstance(data.get("version"), int) or data["version"] > VERSION:
            raise RecipeError(f"This recipe was written by a newer version ({data.get('version')}).")  # fmt: skip
        name = readable(str(data.get("name", "")))[:200].strip() or "Recipe"
        out = cls(name, readable(str(data.get("about", "")), lines=True)[:2000])
        rows = data.get("steps")
        if not isinstance(rows, list):
            raise RecipeError("The recipe has no list of steps.")
        for n, row in enumerate(rows, 1):
            kind = row.get("step") if isinstance(row, dict) else None
            if not isinstance(kind, str) or kind not in STEPS:
                raise RecipeError(f"Step {n} is a '{kind}', which this version does not know.")  # fmt: skip
            given = row.get("settings", {})
            if not isinstance(given, dict):
                raise RecipeError(f"The settings of step {n} are not a list of names and values.")  # fmt: skip
            step = STEPS[kind]
            settings = {}
            for name, value in given.items():
                try:
                    setting = step.setting(name)
                except KeyError:
                    raise RecipeError(f"Step {n}, {step.title}: there is no setting '{name}' in this version.") from None  # fmt: skip
                try:
                    settings[name] = check_type(setting, _in_unit(setting, value))
                except OverflowError:
                    # a whole number with more digits than a float can hold
                    raise RecipeError(f"Step {n}, {step.title}, {setting.label}: a finite number is expected") from None  # fmt: skip
                except (ValueError, TypeError) as problem:
                    raise RecipeError(f"Step {n}, {step.title}, {setting.label}: {problem}") from None  # fmt: skip
            out.add(kind, **settings)
        return out


def _in_unit(setting, value):
    """The number of a pair [number, unit], converted if the unit is another one than that of the setting."""
    if not setting.unit:
        return value
    if not (isinstance(value, list) and len(value) == 2 and isinstance(value[1], str)):
        raise ValueError('a number and its unit are expected, like [5, "um"]')
    number, unit = value
    if unit == setting.unit:
        return number
    if unit not in units.UNITS or units.measures(unit) != units.measures(setting.unit):
        raise ValueError(f"the unit '{unit}' does not fit; expected {units.shown(setting.unit)}")  # fmt: skip
    if isinstance(number, list):
        return [units.convert(float(v), unit, setting.unit) for v in number]
    return units.convert(float(number), unit, setting.unit)


def check_type(setting, value):
    """The value as the type of the setting, or an error in plain words."""
    kind = setting.kind
    if kind == "switch":
        if not isinstance(value, bool):
            raise ValueError("yes or no is expected")
        return value
    if kind in ("text", "field", "file", "item", "name"):
        if value is None:
            return ""
        if not isinstance(value, str) or len(value) > 1000:
            raise ValueError("a text is expected")
        if readable(value) != value:
            raise ValueError("a text on one line is expected")
        # A recipe may come from somebody else, so these are refused before anything looks at the file
        if kind == "file" and files.is_elsewhere(value):
            raise ValueError("files on another computer are not opened; copy the file to this one, or give its folder a drive letter")  # fmt: skip
        if kind == "name" and not files.is_plain_name(value):
            raise ValueError("a plain file name is expected, without a folder")
        return value
    if kind == "choice":
        allowed = [c[0] for c in setting.choices]
        if value not in allowed or isinstance(value, bool) != isinstance(allowed[0], bool):  # fmt: skip
            raise ValueError(f"'{value}' is not one of: {', '.join(str(c[1]) for c in setting.choices)}")  # fmt: skip
        return value
    if kind in ("sizes", "place"):
        if not isinstance(value, (list, tuple)) or len(value) != 3:
            raise ValueError("three numbers are expected")
        return [_number(v, whole=kind == "sizes") for v in value]
    return _number(value, whole=kind == "integer")


def _number(value, whole):
    if isinstance(value, str):
        value = "".join(value.split())
        if "," in value:
            raise ValueError("use a point for decimals, and no commas")
        try:
            value = float(value)
        except ValueError:
            raise ValueError(f"'{value}' is not a number" if value else "a number is missing") from None  # fmt: skip
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError("a number is expected")
    try:
        finite = math.isfinite(value)
    except OverflowError:  # a whole number too large for a float
        finite = False
    if not finite:
        raise ValueError("a finite number is expected")
    if whole:
        if value != int(value):
            raise ValueError(f"a whole number is expected, not {value}")
        return int(value)
    return value


def readable(text, lines=False):
    """The text without characters that no file can hold or that end a line; lines: keep the ends of lines."""
    return "".join(c for c in text if (lines and c == "\n") or unicodedata.category(c) not in ("Cc", "Cs"))  # fmt: skip


def _plain(text):
    return text.replace("\\", "/").replace('"', "'")


def _to_look(recipe):
    """The end of the script: how to look at the result."""
    lines = ["# To look at the result:"]
    fields = []
    for s in recipe.steps:
        fields = [f.name for f in s.step.makes(s.settings)] or fields
        for r in s.step.results(s.settings):
            if hasattr(r, "x") and s is recipe.steps[-1]:
                lines.append(f"# import matplotlib.pyplot as plt; plt.plot({r.x[0]}, {r.y[0]}); plt.show()")  # fmt: skip
    if "orientation" in fields:
        lines.append('# material.run(add_ipf_colors_field).plot("ipf_color", kind="ipf_map")')  # fmt: skip
    for name in fields:
        if name == "orientation":
            continue
        component = ", component=2" if name in ("stress", "strain") else ""
        lines.append(f'# material.plot("{name}"{component})')
        break
    return "\n".join(lines) if len(lines) > 1 else ""

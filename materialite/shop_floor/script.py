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

"""Calls that are written down once and can then be run or printed.

    w = Script()
    Material = w.use("materialite", "Material")
    block = w.let("material", Material(dimensions=[8, 8, 8]))
    w.let("material", block.create_uniform_field("phase", 1))

    print(w.text())            # an ordinary Python script
    names = w.run()            # the same calls, carried out; names["material"]

Nothing is run from text: `run` walks through the recorded calls. A script can only reach the modules
that the code of a step names in `use`. A keyword called "**" stands for a dictionary of keywords.
"""

import importlib

WIDTH = 88


class Amount(float):
    """A number that remembers how it was given, for example 5e-05 from "50 µm"."""

    def __new__(cls, value, given=""):
        self = super().__new__(cls, value)
        self.given = given
        return self


class Expression:
    """Stands for a value that does not exist yet. Calls, attributes, items and arithmetic are recorded."""

    def __getattr__(self, name):
        if name.startswith("_"):
            raise AttributeError(name)
        return Attribute(self, name)

    def __call__(self, *args, **kwargs):
        return Call(self, args, kwargs)

    def __getitem__(self, key):
        return Item(self, key)

    def __mul__(self, other):
        return Operation("*", self, other)

    def __rmul__(self, other):
        return Operation("*", other, self)

    def __add__(self, other):
        return Operation("+", self, other)

    def __radd__(self, other):
        return Operation("+", other, self)

    def __sub__(self, other):
        return Operation("-", self, other)

    def __rsub__(self, other):
        return Operation("-", other, self)

    def __truediv__(self, other):
        return Operation("/", self, other)

    def __rtruediv__(self, other):
        return Operation("/", other, self)

    def __neg__(self):
        return Operation("-", None, self)

    def __bool__(self):
        raise TypeError(
            "a recorded value has no truth value yet; decide on settings instead"
        )

    def __iter__(self):
        raise TypeError("a recorded value cannot be looped over")

    __hash__ = object.__hash__


class Name(Expression):
    def __init__(self, name):
        self.__dict__["_name"] = name


class Attribute(Expression):
    def __init__(self, of, name):
        self.__dict__.update(_of=of, _attribute=name)


class Call(Expression):
    def __init__(self, function, args, kwargs):
        self.__dict__.update(_function=function, _args=args, _kwargs=kwargs)


class Item(Expression):
    def __init__(self, of, key):
        self.__dict__.update(_of=of, _key=key)


class Operation(Expression):
    def __init__(self, sign, left, right):
        self.__dict__.update(_sign=sign, _left=left, _right=right)


# ------------------------------------------------------------------------------------------ running


def value(thing, names):
    """Carries out what was recorded."""
    if isinstance(thing, Name):
        if thing._name not in names:
            raise NameError(f"{thing._name} is not known at this point")
        return names[thing._name]
    if isinstance(thing, Attribute):
        return getattr(value(thing._of, names), thing._attribute)
    if isinstance(thing, Call):
        given = {k: value(v, names) for k, v in thing._kwargs.items()}
        return value(thing._function, names)(
            *[value(a, names) for a in thing._args], **given.pop("**", {}), **given
        )
    if isinstance(thing, Item):
        return value(thing._of, names)[value(thing._key, names)]
    if isinstance(thing, Operation):
        right = value(thing._right, names)
        if thing._left is None:
            return -right
        left = value(thing._left, names)
        if thing._sign == "*":
            return left * right
        if thing._sign == "+":
            return left + right
        if thing._sign == "-":
            return left - right
        return left / right
    if isinstance(thing, Amount):
        return float(thing)
    if isinstance(thing, (list, tuple)):
        return type(thing)(value(v, names) for v in thing)
    if isinstance(thing, dict):
        return {k: value(v, names) for k, v in thing.items()}
    if isinstance(thing, slice):
        return slice(*(value(v, names) for v in (thing.start, thing.stop, thing.step)))
    if thing is None or isinstance(thing, (bool, int, float, str)):
        return thing
    raise TypeError(f"cannot run a {type(thing).__name__}")


# ----------------------------------------------------------------------------------------- printing


def _number(x):
    if isinstance(x, float) and not isinstance(x, bool):
        x = float(x)
        if x != x or x in (float("inf"), float("-inf")):
            return f'float("{x}")'
    return repr(x)


def _slice(s):
    if not isinstance(s, slice):
        return code(s)
    ends = ["" if v is None else code(v) for v in (s.start, s.stop)]
    return ":".join(ends + ([] if s.step is None else [code(s.step)]))


def _parts(thing):
    """Opening, list of (text, how it was given), closing, values, labels: for what can be spread over lines."""
    if isinstance(thing, Call):
        labels = [""] * len(thing._args) + ["**" if k == "**" else f"{k}=" for k in thing._kwargs]  # fmt: skip
        values = [*thing._args, *thing._kwargs.values()]
        rows = [(label + code(v), _given(v)) for label, v in zip(labels, values)]
        return code(thing._function) + "(", rows, ")", values, labels
    if isinstance(thing, dict):
        return "{", [(f"{k!r}: {code(v)}", _given(v)) for k, v in thing.items()], "}", list(thing.values()), [f"{k!r}: " for k in thing]  # fmt: skip
    if isinstance(thing, list):
        return "[", [(code(v), _given(v)) for v in thing], "]", thing, [""] * len(thing)
    return None


def _given(v):
    if isinstance(v, Amount):
        return v.given
    if isinstance(v, (list, tuple)) and v and all(isinstance(x, Amount) for x in v):
        given = [x.given for x in v]
        return given[0] + " each" if len(set(given)) == 1 else ", ".join(given)
    return ""


def code(thing):
    """One line of Python for a recorded value."""
    if isinstance(thing, Name):
        return thing._name
    if isinstance(thing, Attribute):
        return f"{_bracket(thing._of)}.{thing._attribute}"
    if isinstance(thing, Item):
        key = thing._key
        inside = ", ".join(map(_slice, key)) if isinstance(key, tuple) else _slice(key)
        return f"{_bracket(thing._of)}[{inside}]"
    if isinstance(thing, Operation):
        if thing._left is None:
            return "-" + _bracket(thing._right)
        return f"{_bracket(thing._left)} {thing._sign} {_bracket(thing._right)}"
    if isinstance(thing, tuple):
        return (
            "(" + ", ".join(map(code, thing)) + ("," if len(thing) == 1 else "") + ")"
        )
    parts = _parts(thing)
    if parts:
        return parts[0] + ", ".join(text for text, _ in parts[1]) + parts[2]
    if thing is None or isinstance(thing, (bool, int, float, str)):
        return _number(thing)
    raise TypeError(f"cannot print a {type(thing).__name__}")


def _bracket(thing):
    return f"({code(thing)})" if isinstance(thing, Operation) else code(thing)


def spread(thing, before="", indent=0, after=""):
    """Lines of Python for `before + thing + after`: one if it is short and has no units to explain."""
    pad = " " * indent
    line = pad + before + code(thing) + after
    parts = _parts(thing)
    explained = parts and any(given for _, given in parts[1])
    if parts and isinstance(thing, Call) and len(parts[1]) == 1 and explained and len(line) < WIDTH - 20:  # fmt: skip
        return [f"{line}  # {parts[1][0][1]}"]
    plain = not _any_given(thing) or _given(thing)
    if not parts or not parts[1] or (len(line) <= WIDTH and plain):
        return [line]
    opening, rows, closing, values, labels = parts
    lines = [pad + before + opening]
    for v, label, (_, given) in zip(values, labels, rows):
        inner = spread(v, label, indent + 4, ",")
        if given and len(inner) == 1:
            inner[0] += f"  # {given}"
        lines += inner
    return lines + [pad + closing + after]


def _any_given(thing):
    if isinstance(thing, Amount):
        return bool(thing.given)
    if isinstance(thing, Call):
        return any(map(_any_given, [*thing._args, *thing._kwargs.values()]))
    if isinstance(thing, dict):
        return any(map(_any_given, thing.values()))
    return isinstance(thing, (list, tuple)) and any(map(_any_given, thing))


# ------------------------------------------------------------------------------------------- script


class Script:
    """Imports and assignments, in order. `sections` are the steps; each starts with a comment."""

    material = Name("material")  # what every step gets and hands on

    def __init__(self):
        self.imports, self.sections = {}, []

    def section(self, title):
        self.sections.append((title, []))

    def use(self, module, name=None, alias=None):
        """Something to import. Returns its stand-in."""
        local = alias or name or module
        self.imports[local] = (module, name)
        return Name(local)

    def let(self, name, what, note=""):
        """name = what. Returns the stand-in for the name."""
        if not self.sections:
            self.section("")
        self.sections[-1][1].append((name, what, note))
        return Name(name)

    def text(self, header="", footer=""):
        lines = [header.rstrip()] if header else []
        plain = sorted((m, a) for a, (m, n) in self.imports.items() if n is None)
        lines += [f"import {m} as {a}" if a != m else f"import {m}" for m, a in plain]
        modules = {}
        for local, (module, name) in self.imports.items():
            if name is not None:
                modules.setdefault(module, []).append(
                    name if local == name else f"{name} as {local}"
                )
        if plain and modules:
            lines.append("")
        for module in sorted(modules):
            names = sorted(modules[module])
            line = f"from {module} import {', '.join(names)}"
            if len(line) > WIDTH:
                line = f"from {module} import (\n" + "".join(f"    {n},\n" for n in names) + ")"  # fmt: skip
            lines.append(line)
        for title, rows in self.sections:
            lines.append("")
            if title:
                lines.append(f"# {title}")
            for name, what, note in rows:
                if note:
                    lines.append(f"# {note}")
                lines += spread(what, f"{name} = " if name else "")
        if footer:
            lines += ["", footer.rstrip()]
        return "\n".join(lines) + "\n"

    def imported(self):
        """The real things behind the imports."""
        out = {}
        for local, (module, name) in self.imports.items():
            module = importlib.import_module(module)
            out[local] = module if name is None else getattr(module, name)
        return out

    def run_section(self, number, material=None, watch=None):
        """
        Carries out one section, which sees the imports, the material, and nothing of the others.

        watch(name, names) is called after each value that gets a name.
        """
        names = {**self.imported(), "material": material}
        for name, what, _ in self.sections[number][1]:
            result = value(what, names)
            if name:
                names[name] = result
                if watch is not None:
                    watch(name, names)
        return names

    def run(self):
        """Carries out everything. Returns all names of the last section."""
        names = {"material": None}
        for n in range(len(self.sections)):
            names = self.run_section(n, names["material"])
        return names

# Copyright 2026 Brodan Richter
#
# Licensed under the Apache License, Version 2.0 (the "License"); you may not use this
# file except in compliance with the License. You may obtain a copy of the License at
# http://www.apache.org/licenses/LICENSE-2.0.
#
# Unless required by applicable law or agreed to in writing, software distributed
# under the License is distributed on an "AS IS" BASIS, WITHOUT WARRANTIES OR
# CONDITIONS OF ANY KIND, either express or implied. See the License for the
# specific language governing permissions and limitations under the License.


"""
Heat Sheet: material properties and model constants that say where they came from.

A sheet is one JSON file for one material. Each record in it has a value, its units,
the range it is valid in, how it was obtained and a citation::

    in718 = load_sheet("IN718")                    # a shipped sheet, or a path to yours
    liquidus = in718["liquidus_temperature"]       # 1609.0, a plain float
    speed = in718.law("dendrite_growth_speed")     # speed(undercoolings) in m/s
    conditions = SolidificationConditions(source, liquidus_temperature=liquidus)
    print(in718.report(conditions))                # what was read, and its sources

What a sheet gives out is a plain float, array or function, so every model takes it
as it takes any number. The sheet remembers what was read from it, and ``report``
lists that with its sources.

A record is a constant (``value``), a table against temperature that is interpolated
linearly (``temperatures`` and ``values``), or a polynomial (``coefficients``, lowest
power first). Nothing in a sheet is ever executed. Outside its valid range a record
holds the value at the edge and warns with a count; ``"outside": "error"`` stops
instead and ``"outside": "nan"`` marks the points. Units are SI and are not
converted. Uncertainties are stored and reported, not propagated.

``origin`` says how a value was obtained:

measured
    Read from a measurement.
recommended
    From an evaluated compilation, such as a handbook.
calculated
    From theory or from other records.
fitted
    Calibrated with a model. ``applies_to`` names that model, because the value
    means little in another one.
assumed
    Chosen without a source. The note says why.
placeholder
    Stands in until a real value is found. It warns the first time it is read.

A sheet records where a number came from. It cannot show that the number is right.
"""

import json
import warnings
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

ORIGINS = ("measured", "recommended", "calculated", "fitted", "assumed", "placeholder")
_NEED_SOURCE = ("measured", "recommended", "calculated", "fitted")
_NEED_NOTE = ("assumed", "placeholder")
_OUTSIDE = ("warn", "error", "nan")
_SHAPES = ("value", "values", "coefficients")
_DATA = Path(__file__).parent / "data"

# Units that records with these names must have
UNITS = {
    "liquidus_temperature": "K",
    "solidus_temperature": "K",
    "heat_of_fusion": "J/kg",
    "density": "kg/m3",
    "liquid_density": "kg/m3",
    "specific_heat": "J/(kg K)",
    "liquid_specific_heat": "J/(kg K)",
    "thermal_conductivity": "W/(m K)",
    "liquid_thermal_conductivity": "W/(m K)",
    "thermal_diffusivity": "m2/s",
    "liquid_thermal_diffusivity": "m2/s",
    "dendrite_growth_speed": "m/s",
}


@dataclass(frozen=True)
class Record:
    """One value of a sheet with everything known about it."""

    name: str
    material: str
    units: str
    origin: str
    value: float = None
    temperatures: tuple = None
    values: tuple = None
    coefficients: tuple = None
    argument: str = "temperature"
    argument_units: str = "K"
    valid: tuple = None
    uncertainty: float = None
    relative_uncertainty: float = None
    source: str = None
    citation: str = None
    opened: bool = None
    where: str = None
    applies_to: tuple = ()
    outside: str = "warn"
    note: str = ""

    @property
    def kind(self):
        if self.value is not None:
            return "constant"
        return "table" if self.values is not None else "polynomial"

    @property
    def range(self):
        """Lowest and highest argument the record covers, or None if not stated."""
        if self.valid is not None:
            return self.valid
        if self.kind == "table":
            return (self.temperatures[0], self.temperatures[-1])
        return None


class Curve:
    """
    A record as a function of its argument, for arrays, lists or one number.

    ``num_asked`` and ``num_outside`` count the values it was asked for and how many
    of them were outside the valid range.
    """

    def __init__(self, record):
        self.record = record
        self.num_asked = 0
        self.num_outside = 0
        self._warned = False

    def __call__(self, argument):
        is_array = hasattr(argument, "clip") and hasattr(argument, "shape")
        x = argument if is_array else np.asarray(argument, dtype=float)
        limits = self.record.range
        outside = None
        if limits is not None:
            low, high = limits
            outside = (x < low) | (x > high)
            num_outside = int(outside.sum())
        self.num_asked += int(x.size)
        if outside is None or not num_outside:
            result = self.evaluate(x)
        else:
            self._meet_outside(num_outside, int(x.size))
            result = self.evaluate(x.clip(low, high))
            if self.record.outside == "nan":
                result = _module(x).where(outside, np.nan, result)
        return float(result) if np.isscalar(argument) else result

    def evaluate(self, x):
        """The value at x, without looking at the valid range."""
        record = self.record
        if record.kind == "constant":
            return x * 0.0 + record.value
        if record.kind == "table":
            return _module(x).interp(
                x,
                _module(x).asarray(record.temperatures),
                _module(x).asarray(record.values),
            )
        result = x * 0.0
        for coefficient in reversed(record.coefficients):
            result = result * x + coefficient
        return result

    def is_outside(self, low, high=None):
        """Whether an argument, or any part of a span of it, is outside the range."""
        limits = self.record.range
        high = low if high is None else high
        return limits is not None and bool(low < limits[0] or high > limits[1])

    def _meet_outside(self, num_outside, num_asked):
        record = self.record
        low, high = record.range
        units = record.argument_units
        counted = (
            f"{record.name} of {record.material} was asked at {num_outside} of "
            f"{num_asked} values outside {low:g} to {high:g} {units}."
        )
        if record.outside == "error":
            raise ValueError(counted)
        self.num_outside += num_outside
        if not self._warned:
            self._warned = True
            what = {"warn": "The value at the edge was used", "nan": "They are NaN"}
            warnings.warn(
                f"{counted} {what[record.outside]}. Later ones are counted in the "
                "report, without a warning.",
                stacklevel=4,
            )


class Sheet:
    """The records of one material. Make one with ``load_sheet``."""

    def __init__(self, material, records):
        self.material = material
        self._records = dict(records)
        self._curves = {}
        self._reads = []
        self._warned = set()

    def __contains__(self, name):
        return name in self._records

    def __iter__(self):
        return iter(self._records)

    def __getitem__(self, name):
        """The value of a constant, as a plain float."""
        record = self.record(name)
        if record.kind != "constant":
            raise ValueError(
                f"{name} of {self.material} depends on {record.argument}. Use "
                f"at('{name}', ...), mean('{name}', low, high) or law('{name}')."
            )
        return self._read(record, float(record.value), "")

    def record(self, name):
        """Everything known about a value: units, origin, range, citation, note."""
        if name not in self._records:
            raise KeyError(
                f"The sheet of {self.material} has no '{name}'. It has: "
                f"{', '.join(self._records)}."
            )
        return self._records[name]

    def at(self, name, argument):
        """The value at a temperature (or other argument), or at an array of them."""
        record = self.record(name)
        curve = self._curve(record)
        result = curve(argument)
        if not np.isscalar(argument):
            self._read(record, None, "at an array")
            return result
        how = f"at {argument:g} {record.argument_units}"
        return self._read(record, result, how + _mark(curve, argument))

    def mean(self, name, low, high):
        """The mean value between two temperatures (or other arguments), as a float."""
        record = self.record(name)
        curve = self._curve(record)
        low, high = float(low), float(high)
        if high < low:
            raise ValueError(
                f"The mean of {name} was asked from {low:g} to {high:g}. Give the "
                "lower end first."
            )
        how = f"mean {low:g} to {high:g} {record.argument_units}"
        how += _mark(curve, low, high)
        curve.num_asked += 1
        if curve.is_outside(low, high):
            curve._meet_outside(1, 1)
            if record.outside == "nan":
                return self._read(record, float("nan"), how)
        if high == low:
            return self._read(record, float(curve.evaluate(_hold(record, low))), how)
        edges = {low, high}
        edges |= {e for e in record.range or () if low < e < high}
        edges |= {t for t in record.temperatures or () if low < t < high}
        edges = sorted(edges)
        # Exact for each piece, which is a polynomial
        order = len(record.coefficients or (0, 0)) // 2 + 1
        nodes, weights = np.polynomial.legendre.leggauss(order)
        total = 0.0
        for start, end in zip(edges[:-1], edges[1:]):
            x = _hold(record, 0.5 * (end - start) * nodes + 0.5 * (end + start))
            total += 0.5 * (end - start) * np.sum(weights * curve.evaluate(x))
        return self._read(record, float(total / (high - low)), how)

    def law(self, name):
        """The record as a function, such as a growth speed for undercoolings."""
        record = self.record(name)
        curve = self._curve(record)
        self._read(record, curve, "function")
        return curve

    def replace(
        self,
        name,
        value,
        note="",
        origin="assumed",
        units=None,
        citation=None,
        applies_to=(),
    ):
        """
        A new sheet with one constant set by you. This sheet is not changed.

        Give a note for a value that is assumed or a placeholder, and the citation
        for any other origin. A fitted value also needs ``applies_to``, the names of
        the models it was fitted with.
        """
        if _is_number(value):
            value = float(value)
        old = self._records.get(name)
        units = units or (old.units if old else UNITS.get(name))
        sources = {}
        if citation is not None:
            sources = {"yours": {"citation": citation, "opened": True}}
        record = Record(
            name,
            self.material,
            units,
            origin,
            value=value,
            note=note,
            applies_to=tuple(applies_to),
            source="yours" if citation is not None else None,
            citation=citation,
            opened=True if citation is not None else None,
        )
        _check(record, sources)
        return Sheet(self.material, self._records | {name: record})

    def report(self, *models):
        """
        What was read from this sheet so far, with units, origin, range and source.

        Give the models that were built with the values, and the report also names
        the settings of the models that are equal to each value, and lists their
        other numbers as having no record.

        The report compares numbers. It does not know what a model did with them. A
        value that was changed before it reached a model, such as one multiplied by
        a factor, is not found. A setting that equals a value of the sheet by chance
        is listed as equal to it; a setting equal to more than one value read is
        flagged. Settings that are not plain numbers, such as arrays, other objects
        and functions that are not from the sheet, are listed as not checked.
        """
        return Report(self, models)

    def _curve(self, record):
        if record.name not in self._curves:
            self._curves[record.name] = Curve(record)
        return self._curves[record.name]

    def _read(self, record, value, how):
        if record.origin == "placeholder" and record.name not in self._warned:
            self._warned.add(record.name)
            warnings.warn(
                f"{record.name} of {self.material} is a placeholder, not a real "
                f"value. {record.note}",
                stacklevel=3,
            )
        read = (record.name, value, how)
        if not any(_is_same_read(read, earlier) for earlier in self._reads):
            self._reads.append(read)
        return value


class Report:
    """
    The values read from a sheet. Printing it gives a table.

    ``rows`` has one dict for each value read, with the settings of the models that
    are ``equal_to`` it. ``no_record`` has the numbers of the models that equal no
    value read, ``not_checked`` the settings that could not be compared, and
    ``notes`` what a reader should know.
    """

    def __init__(self, sheet, models):
        self.material = sheet.material
        settings, self.not_checked = [], []
        for model in models:
            _collect(type(model).__name__, model, settings, self.not_checked)
        matches = {}
        self.rows = []
        self.notes = []
        for name, value, how in sheet._reads:
            record = sheet.record(name)
            is_law = isinstance(value, Curve)
            places = [
                (i, label)
                for i, (label, setting) in enumerate(settings)
                if (setting is value if is_law else _equals(setting, value))
            ]
            for i, _ in places:
                matches.setdefault(i, []).append(name)
            self.rows.append(
                {
                    "name": name,
                    "value": record.kind if is_law else value,
                    "how": how,
                    "units": record.units,
                    "origin": record.origin,
                    "valid": record.range,
                    "uncertainty": _describe_uncertainty(record),
                    "source": _describe_source(record),
                    "source_key": record.source or "none",
                    "equal_to": [label for _, label in places],
                }
            )
            owners = {label.split(".")[0] for _, label in places}
            wrong = sorted(owners - {a.split(".")[0] for a in record.applies_to})
            if record.applies_to and wrong:
                self.notes.append(
                    f"{name} is for {', '.join(record.applies_to)}, and a setting "
                    f"of {', '.join(wrong)} is equal to it."
                )
            if record.origin in _NEED_NOTE:
                self.notes.append(f"{name} is {record.origin}. {record.note}")
            elif record.note:
                self.notes.append(f"{name}: {record.note}")
            curve = sheet._curves.get(name)
            if curve is not None and curve.num_outside:
                low, high = record.range
                self.notes.append(
                    f"{name} was asked at {curve.num_outside} of {curve.num_asked} "
                    f"values outside {low:g} to {high:g} {record.argument_units}."
                )
        for i, names in matches.items():
            names = list(dict.fromkeys(names))
            if len(names) > 1:
                self.notes.append(
                    f"{settings[i][0]} is equal to more than one value read: "
                    f"{', '.join(names)}. The report cannot tell which it is."
                )
        self.notes = list(dict.fromkeys(self.notes))
        self.no_record = [
            (label, setting)
            for i, (label, setting) in enumerate(settings)
            if i not in matches and not isinstance(setting, Curve)
        ]

    def __str__(self):
        header = ["name", "value", "units", "origin", "valid", "source", "equal to"]
        table = [header]
        for row in self.rows:
            value = row["value"]
            value = f"{value:g}" if isinstance(value, float) else (value or "")
            valid = row["valid"]
            table.append(
                [
                    row["name"],
                    " ".join(filter(None, [value, row["how"]])),
                    row["units"],
                    row["origin"],
                    "-" if valid is None else f"{valid[0]:g} to {valid[1]:g}",
                    row["source_key"],
                    ", ".join(row["equal_to"]) or "-",
                ]
            )
        widths = [max(len(line[i]) for line in table) for i in range(len(header))]
        lines = [f"Values read from the sheet of {self.material}", ""]
        for line in table:
            lines.append("  ".join(c.ljust(w) for c, w in zip(line, widths)).rstrip())
        if self.no_record:
            lines += ["", "No record (equal to no value read from the sheet)"]
            lines += [f"  {label} = {setting:g}" for label, setting in self.no_record]
        if self.not_checked:
            lines += ["", "Not checked (not plain numbers)"]
            lines += [f"  {label}: {kind}" for label, kind in self.not_checked]
        if self.notes:
            lines += ["", "Notes"] + [f"  {note}" for note in self.notes]
        sources = {
            r["source_key"]: r["source"] for r in self.rows if r["source"] != "none"
        }
        if sources:
            lines += ["", "Sources"] + [f"  {k}: {v}" for k, v in sources.items()]
        return "\n".join(lines)


def load_sheet(name_or_path):
    """
    Read the sheet of a material.

    Parameters
    ----------
    name_or_path : str or Path
        Name of a sheet that comes with the package, such as "IN718", or the path of a
        JSON file of your own in the same form.

    Returns
    -------
    Sheet
    """
    path = _DATA / f"{str(name_or_path).lower()}.json"
    if not path.exists():
        path = Path(name_or_path)
    if not path.exists():
        shipped = sorted(p.stem.upper() for p in _DATA.glob("*.json"))
        raise FileNotFoundError(
            f"No sheet '{name_or_path}': it is not a file, and the sheets that come "
            f"with the package are {', '.join(shipped)}."
        )
    with open(path) as file:
        contents = json.load(file)
    if not isinstance(contents, dict) or not isinstance(contents.get("material"), str):
        raise ValueError(f"The sheet {path} needs a 'material' with its name.")
    material = contents["material"]
    properties = contents.get("properties")
    sources = contents.get("sources", {})
    if not isinstance(properties, dict) or not isinstance(sources, dict):
        raise ValueError(
            f"The sheet of {material} needs 'properties', and its 'sources' must "
            "be listed by name."
        )
    for key, source in sources.items():
        if not isinstance(source, dict) or not isinstance(source.get("citation"), str):
            raise ValueError(f"The source '{key}' of {material} needs a citation.")
    records = {}
    for name, entry in properties.items():
        if not isinstance(entry, dict):
            raise ValueError(f"{name} of {material} must be a record with entries.")
        entry = {k: tuple(v) if isinstance(v, list) else v for k, v in entry.items()}
        unknown = set(entry) - set(_ENTRIES)
        if unknown:
            raise ValueError(
                f"{name} of {material} has unknown entries: {sorted(unknown)}."
            )
        record = Record(name=name, material=material, **entry)
        _check(record, sources)
        source = sources.get(record.source, {})
        records[name] = replace(
            record, citation=source.get("citation"), opened=source.get("opened")
        )
    return Sheet(material, records)


# Dicts, lists and tuples of a model with more entries are not looked into
_LONGEST = 50

# What a record in a file may have
_ENTRIES = (
    "units",
    "origin",
    "value",
    "temperatures",
    "values",
    "coefficients",
    "argument",
    "argument_units",
    "valid",
    "uncertainty",
    "relative_uncertainty",
    "source",
    "where",
    "applies_to",
    "outside",
    "note",
)
_TEXTS = ("units", "argument", "argument_units", "note")


def _check(record, sources):
    """Stop with a clear message if a record is not complete or contradicts itself."""
    name = f"{record.name} of {record.material}"
    shapes = [s for s in _SHAPES if getattr(record, s) is not None]
    if len(shapes) != 1:
        raise ValueError(f"{name} needs exactly one of {_SHAPES}, and has {shapes}.")
    if record.origin not in ORIGINS:
        raise ValueError(
            f"{name} has origin '{record.origin}'. It must be one of {ORIGINS}."
        )
    if record.outside not in _OUTSIDE:
        raise ValueError(
            f"{name} has outside '{record.outside}'. It must be one of {_OUTSIDE}."
        )
    for entry in _TEXTS:
        if not isinstance(getattr(record, entry), str):
            raise ValueError(f"{name} needs text for {entry}.")
    if not record.units:
        raise ValueError(f"{name} has no units. Write '-' for a pure number.")
    if record.units != UNITS.get(record.name, record.units):
        raise ValueError(
            f"{name} is in '{record.units}', but must be in '{UNITS[record.name]}'."
        )
    if record.value is not None and not _is_number(record.value):
        raise ValueError(f"{name} needs a number as its value.")
    for entry in ("temperatures", "values", "coefficients", "valid"):
        numbers = getattr(record, entry)
        if numbers is None:
            continue
        is_list = isinstance(numbers, (tuple, list)) and len(numbers) > 0
        if not is_list or not all(_is_number(n) for n in numbers):
            raise ValueError(f"{name} needs a list of numbers for {entry}.")
    for entry in ("uncertainty", "relative_uncertainty"):
        number = getattr(record, entry)
        if number is not None and not (_is_number(number) and number >= 0.0):
            raise ValueError(f"{name} needs a number that is not negative for {entry}.")
    if record.source is not None and record.source not in sources:
        raise ValueError(
            f"{name} names the source '{record.source}', which the sheet does not list."
        )
    if record.origin in _NEED_SOURCE and record.source is None:
        raise ValueError(
            f"{name} is {record.origin}, so it needs a source that the sheet lists."
        )
    if record.origin in _NEED_NOTE and not record.note:
        raise ValueError(
            f"{name} is {record.origin}, so it needs a note that says why."
        )
    is_names = isinstance(record.applies_to, (tuple, list)) and all(
        isinstance(a, str) and a for a in record.applies_to
    )
    if not is_names:
        raise ValueError(f"{name} needs a list of names for applies_to.")
    if record.origin == "fitted" and not record.applies_to:
        raise ValueError(
            f"{name} is fitted, so applies_to must name the model it was fitted with."
        )
    if record.valid is not None and not (
        len(record.valid) == 2 and record.valid[0] < record.valid[1]
    ):
        raise ValueError(f"{name} needs valid as [lowest, highest].")
    if record.kind == "table":
        temperatures = record.temperatures or ()
        if len(temperatures) != len(record.values) or len(temperatures) < 2:
            raise ValueError(
                f"{name} needs as many temperatures as values, and two or more."
            )
        if np.any(np.diff(temperatures) <= 0.0):
            raise ValueError(f"{name} needs temperatures that increase.")
    elif record.temperatures is not None:
        raise ValueError(f"{name} has temperatures, so it needs values for them.")


def _is_number(value):
    """A real, finite number. True, "1609" and NaN are not."""
    is_real = isinstance(value, (int, float, np.integer, np.floating))
    is_real = is_real and not isinstance(value, bool)
    return is_real and bool(np.isfinite(value))


def _module(x):
    if type(x).__module__.startswith("cupy"):
        import cupy

        return cupy
    return np


def _hold(record, x):
    """x, or the edge of the valid range where it is outside."""
    return x if record.range is None else np.clip(x, *record.range)


def _mark(curve, low, high=None):
    """Words for the report about a value that was asked outside the range."""
    if not curve.is_outside(low, high):
        return ""
    return ", NaN" if curve.record.outside == "nan" else ", held at the edge"


def _equals(setting, value):
    is_number = isinstance(value, float) and not isinstance(setting, Curve)
    return is_number and float(setting) == value


def _collect(label, setting, settings, not_checked, is_model=True, seen=None):
    """
    Sort what a model keeps into numbers and sheet functions, which can be compared
    with the sheet, and everything else, which cannot. Looks into dicts, lists and
    tuples, but not into long ones, which hold data and not settings.
    """
    seen = set() if seen is None else seen
    is_number = isinstance(setting, (int, float, np.number))
    if isinstance(setting, (bool, np.bool_, str, bytes, type(None))):
        return
    if isinstance(setting, Curve) or is_number:
        settings.append((label, setting))
        return
    if is_model and _attributes(setting) is not None:
        entries = [(f"{label}.{k}", e) for k, e in _attributes(setting).items()]
    elif isinstance(setting, dict):
        entries = [(f"{label}[{k!r}]", e) for k, e in setting.items()]
    elif isinstance(setting, (list, tuple)):
        entries = [(f"{label}[{i}]", e) for i, e in enumerate(setting)]
    else:
        not_checked.append((label, type(setting).__name__))
        return
    if id(setting) in seen:
        not_checked.append((label, f"{type(setting).__name__} that contains itself"))
    elif len(entries) > _LONGEST:
        kind = f"{type(setting).__name__} of {len(entries)}"
        not_checked.append((label, kind))
    else:
        for entry_label, entry in entries:
            _collect(
                entry_label, entry, settings, not_checked, False, seen | {id(setting)}
            )


def _is_same_read(read, earlier):
    """Whether a value was read before in the same way. NaN counts as equal to NaN."""
    (name, value, how), (earlier_name, earlier_value, _) = read, earlier
    if (name, how) != (earlier_name, earlier[2]):
        return False
    if isinstance(value, float) and isinstance(earlier_value, float):
        return value == earlier_value or (
            value != value and earlier_value != earlier_value
        )
    return value is earlier_value


def _attributes(model):
    """What an object keeps, by name, or None if that cannot be seen."""
    if hasattr(model, "__dict__"):
        return dict(vars(model))
    slots = [s for c in type(model).__mro__ for s in getattr(c, "__slots__", ())]
    if not slots:
        return None
    return {s: getattr(model, s) for s in slots if hasattr(model, s)}


def _describe_source(record):
    if record.citation is None:
        return "none"
    return record.citation + ("" if record.opened else " (not opened)")


def _describe_uncertainty(record):
    if record.uncertainty is not None:
        return f"{record.uncertainty:g} {record.units}"
    if record.relative_uncertainty is not None:
        return f"{100.0 * record.relative_uncertainty:g} %"
    return None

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
    Stands in until a real value is found. It warns whenever it is read.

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
    A record as a function of its argument, for NumPy or CuPy arrays or one number.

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
        self.num_asked += int(x.size)
        outside = None
        if limits is not None:
            low, high = limits
            outside = (x < low) | (x > high)
            num_outside = int(outside.sum())
            if num_outside:
                self._meet_outside(num_outside, int(x.size))
                x = x.clip(low, high)
            else:
                outside = None
        result = self.evaluate(x)
        if outside is not None and self.record.outside == "nan":
            result = result * 1.0
            result[outside] = np.nan
        return result if is_array else float(result)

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
        """The value at a temperature (or other argument) or an array of them."""
        record = self.record(name)
        result = self._curve(record)(argument)
        if np.isscalar(argument):
            how = f"at {argument:g} {record.argument_units}"
        else:
            how = "at an array"
        return self._finish(record, result, how)

    def mean(self, name, low, high):
        """The mean value between two temperatures (or other arguments), as a float."""
        record = self.record(name)
        curve = self._curve(record)
        limits = record.range
        edges = {float(low), float(high)}
        if limits is not None:
            if low < limits[0] or high > limits[1]:
                curve._meet_outside(1, 1)
            edges |= {e for e in limits if low < e < high}
        if record.kind == "table":
            edges |= {t for t in record.temperatures if low < t < high}
        edges = sorted(edges)
        if len(edges) == 1:
            return self._finish(record, float(curve(edges[0])), f"at {low:g}")
        # Exact for each piece, which is a polynomial
        order = len(record.coefficients or (0, 0)) // 2 + 1
        nodes, weights = np.polynomial.legendre.leggauss(order)
        total = 0.0
        for start, end in zip(edges[:-1], edges[1:]):
            x = 0.5 * (end - start) * nodes + 0.5 * (end + start)
            if limits is not None:
                x = x.clip(*limits)
            total += 0.5 * (end - start) * np.sum(weights * curve.evaluate(x))
        mean = float(total / (edges[-1] - edges[0]))
        how = f"mean {low:g} to {high:g} {record.argument_units}"
        return self._finish(record, mean, how)

    def law(self, name):
        """The record as a function, such as a growth speed for undercoolings."""
        record = self.record(name)
        curve = self._curve(record)
        self._read(record, curve, "function")
        return curve

    def replace(self, name, value, note, origin="assumed", units=None):
        """A new sheet with one constant set by you. This sheet is not changed."""
        old = self._records.get(name)
        units = units or (old.units if old else UNITS.get(name))
        record = Record(
            name, self.material, units, origin, value=float(value), note=note
        )
        _check(record, {})
        return Sheet(self.material, self._records | {name: record})

    def report(self, *models):
        """
        What was read from this sheet so far, with units, origin, range and source.

        Give the models that were built with the values, and the report also says
        which of their settings each value went to, and lists their other numbers as
        having no record. Values are traced by comparing numbers. A value that was
        changed before it reached a model, such as one multiplied by a factor, is not
        traced, and a setting that equals a value of the sheet by chance is taken for
        it.
        """
        return Report(self, models)

    def _curve(self, record):
        if record.name not in self._curves:
            self._curves[record.name] = Curve(record)
        return self._curves[record.name]

    def _finish(self, record, result, how):
        self._read(record, result if isinstance(result, float) else None, how)
        return result

    def _read(self, record, value, how):
        if record.origin == "placeholder" and record.name not in self._warned:
            self._warned.add(record.name)
            warnings.warn(
                f"{record.name} of {self.material} is a placeholder, not a real "
                f"value. {record.note}",
                stacklevel=4,
            )
        if (record.name, value, how) not in self._reads:
            self._reads.append((record.name, value, how))
        return value


class Report:
    """
    The values read from a sheet. ``rows`` has one dict for each, ``no_record`` the
    settings of the models that did not come from the sheet, and ``notes`` what a
    reader should know. Printing it gives a table.
    """

    def __init__(self, sheet, models):
        self.material = sheet.material
        settings = [s for model in models for s in _get_settings(model)]
        used = set()
        self.rows = []
        self.notes = []
        for name, value, how in sheet._reads:
            record = sheet.record(name)
            places = [
                (i, label, owner)
                for i, (label, owner, setting) in enumerate(settings)
                if (
                    setting is value
                    if callable(value)
                    else value is not None and setting == value
                )
            ]
            used |= {i for i, _, _ in places}
            self.rows.append(
                {
                    "name": name,
                    "value": value if not callable(value) else record.kind,
                    "how": how,
                    "units": record.units,
                    "origin": record.origin,
                    "valid": record.range,
                    "uncertainty": _describe_uncertainty(record),
                    "source": _describe_source(record),
                    "source_key": record.source or "none",
                    "used_as": [label for _, label, _ in places],
                }
            )
            wrong = sorted({o for _, _, o in places if o not in _owners(record)})
            if record.applies_to and wrong:
                self.notes.append(
                    f"{name} is for {', '.join(record.applies_to)}, and is used "
                    f"in {', '.join(wrong)}."
                )
            if record.origin in _NEED_NOTE:
                self.notes.append(f"{name} is {record.origin}. {record.note}")
            curve = sheet._curves.get(name)
            if curve is not None and curve.num_outside:
                low, high = record.range
                self.notes.append(
                    f"{name} was asked at {curve.num_outside} of {curve.num_asked} "
                    f"values outside {low:g} to {high:g} {record.argument_units}."
                )
        self.notes = list(dict.fromkeys(self.notes))
        self.no_record = [
            (label, setting)
            for i, (label, _, setting) in enumerate(settings)
            if i not in used and not callable(setting)
        ]

    def __str__(self):
        header = ["name", "value", "units", "origin", "valid", "source", "used as"]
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
                    ", ".join(row["used_as"]) or "-",
                ]
            )
        widths = [max(len(line[i]) for line in table) for i in range(len(header))]
        lines = [f"Values read from the sheet of {self.material}", ""]
        lines += [
            "  ".join(c.ljust(w) for c, w in zip(l, widths)).rstrip() for l in table
        ]
        if self.no_record:
            lines += ["", "No record (not from the sheet, or changed on the way)"]
            lines += [f"  {label} = {setting:g}" for label, setting in self.no_record]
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
    material = contents["material"]
    sources = contents.get("sources", {})
    records = {}
    for name, entry in contents["properties"].items():
        entry = {k: tuple(v) if isinstance(v, list) else v for k, v in entry.items()}
        unknown = set(entry) - set(Record.__dataclass_fields__)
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
    if not record.units:
        raise ValueError(f"{name} has no units. Write '-' for a pure number.")
    if record.units != UNITS.get(record.name, record.units):
        raise ValueError(
            f"{name} is in '{record.units}', but must be in '{UNITS[record.name]}'."
        )
    if record.origin in _NEED_SOURCE and record.source not in sources:
        raise ValueError(
            f"{name} is {record.origin}, so it needs a source that the sheet lists."
        )
    if record.source is not None and record.source not in sources:
        raise ValueError(
            f"{name} names the source '{record.source}', which the sheet does not list."
        )
    if record.origin in _NEED_NOTE and not record.note:
        raise ValueError(
            f"{name} is {record.origin}, so it needs a note that says why."
        )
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


def _module(x):
    if type(x).__module__.startswith("cupy"):
        import cupy

        return cupy
    return np


def _get_settings(model):
    """Numbers and functions that a model keeps, also those in its dicts."""
    owner = type(model).__name__
    for attribute, setting in vars(model).items():
        entries = setting.items() if isinstance(setting, dict) else [(None, setting)]
        for key, entry in entries:
            is_number = isinstance(entry, (int, float, np.number)) and not isinstance(
                entry, bool
            )
            if is_number or callable(entry):
                label = f"{owner}.{attribute}" + ("" if key is None else f"[{key!r}]")
                yield label, owner, entry


def _owners(record):
    return {place.split(".")[0] for place in record.applies_to}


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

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
lists that with its sources. ``in718.metal(at=1350)`` gives the thermal properties
together, per volume where the models want them so.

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

A source has a citation, a ``doi`` or ``url`` that the report prints as a link, and
may name the source that it ``quotes``, so that a value can be followed to where it
was first published. ``opened`` says whether that source itself was read.

A record may carry a ``sha256``, the fingerprint of its numbers, units, range,
origin, source and the citation and link of the source. Every record of the sheets that come with
the package has one. A record that no longer matches its fingerprint stops the
loading, because a constant that was changed without notice is the fault this module
is for, and a warning in a long run is easily missed. After a change that is meant,
``stamp_sheet`` or ``python -m materialite.heat_sheet stamp FILE`` renews it. The
fingerprint shows that a record was changed, not that it was right to begin with.

Loading a sheet never uses the network. ``check_sources``, or ``python -m
materialite.heat_sheet check IN718``, asks whether each DOI is still registered and
each link still opens.

A sheet records where a number came from. It cannot show that the number is right.
"""

import hashlib
import json
import re
import urllib.error
import urllib.request
import warnings
from dataclasses import dataclass, fields, replace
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
    sha256: str = None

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

    def __init__(self, material, records, sources=None):
        self.material = material
        self.sources = dict(sources or {})
        self._records = dict(records)
        self._curves = {}
        self._reads = {}
        self._more = {}
        self._products = {}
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
        how = f"at {argument:g} {record.argument_units}" + _mark(curve, argument)
        if not self._has_read(record, result, how):
            earlier = [r for r in self._reads.values() if r[0] == name and r[3]]
            if len(earlier) >= _MOST_READS:
                # A value at every time step: keep a count and the span, not each one
                count, low, high = self._more.get(name, (0, argument, argument))
                self._more[name] = (count + 1, min(low, argument), max(high, argument))
                return result
        return self._read(record, result, how, True)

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

    def metal(self, at):
        """
        The thermal properties at one temperature in K, for the ``metal`` of a heat source.

        Models that keep these constant take values from near the melting point, but the
        measurements often end below it: ``at=1350`` is inside of those of In718. Outside,
        the value at the edge is used, with a warning. The conductivity and specific heat
        are those of the solid. Heats per kg are multiplied by the ``density``, which is
        that of the sheet, often at room temperature. The solidus temperature and the heat
        of fusion are left out if the sheet has none.

        Returns
        -------
        materialite.models.Metal
        """
        from materialite.models.metal_and_beam import Metal

        def read(name):
            return self[name] if self.record(name).kind == "constant" else self.at(name, at)

        def read_all(names):
            """The values, and words for the report about how they were worked out."""
            curves = [self._curve(self.record(name)) for name in names]
            marks = {_mark(curve, at) for curve in curves if curve.record.kind != "constant"}
            varies = any(curve.record.kind != "constant" for curve in curves)
            how = f"at {at:g} K{max(marks, default='')}, " if varies else ""
            return [read(name) for name in names], how

        (heat, density), how = read_all(["specific_heat", "density"])
        heat = self._derive(
            "volumetric_specific_heat",
            heat * density,
            how + "specific_heat times density",
            "J/(m3 K)",
        )
        fusion = None
        if "heat_of_fusion" in self:
            (fusion, density), how = read_all(["heat_of_fusion", "density"])
            fusion = self._derive(
                "volumetric_heat_of_fusion",
                fusion * density,
                how + "heat_of_fusion times density",
                "J/m3",
            )
        metal = Metal(
            conductivity=read("thermal_conductivity"),
            volumetric_specific_heat=heat,
            liquidus_temperature=read("liquidus_temperature"),
            solidus_temperature=(
                read("solidus_temperature") if "solidus_temperature" in self else None
            ),
            heat_of_fusion=fusion,
        )
        _, how = read_all(["thermal_conductivity", "specific_heat", "density"])
        self._derive(
            "thermal_diffusivity",
            metal.diffusivity,
            how + "thermal_conductivity over specific_heat and density",
            "m2/s",
        )
        return metal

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
        key = f"{name}_source"
        sources = dict(self.sources)
        if citation is not None:
            sources[key] = {"citation": citation, "opened": True}
        record = Record(
            name,
            self.material,
            units,
            origin,
            value=value,
            note=note,
            applies_to=tuple(applies_to),
            source=key if citation is not None else None,
            citation=citation,
            opened=True if citation is not None else None,
        )
        _check(record, sources)
        return Sheet(self.material, self._records | {name: record}, sources)

    def report(self, *models):
        """
        What was read from this sheet so far, with units, origin, range and source.

        Give the models that were built with the values, and the report also names
        the settings of the models that are equal to each value, and lists their
        other numbers as having no record.

        The report compares numbers. It does not know what a model did with them. A
        value that was changed before it reached a model, such as one multiplied by
        a factor, is not found, unless ``metal`` changed it. A setting that equals a
        value of the sheet by chance is listed as equal to it; a setting equal to more
        than one value read is flagged. Settings that are not plain numbers, such as
        arrays, other objects and functions that are not from the sheet, are listed as
        not checked.
        """
        return Report(self, models)

    def _curve(self, record):
        if record.name not in self._curves:
            self._curves[record.name] = Curve(record)
        return self._curves[record.name]

    def _read(self, record, value, how, is_at=False):
        if record.origin == "placeholder" and record.name not in self._warned:
            self._warned.add(record.name)
            warnings.warn(
                f"{record.name} of {self.material} is a placeholder, not a real "
                f"value. {record.note}",
                stacklevel=3,
            )
        if not self._has_read(record, value, how):
            self._reads[_key(record, value, how)] = (record.name, value, how, is_at)
        return value

    def _derive(self, name, value, how, units):
        """Keep a value that was worked out from records, for the report."""
        self._products[name, value, how] = units
        return value

    def _has_read(self, record, value, how):
        return _key(record, value, how) in self._reads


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
        self._sources = sheet.sources
        settings, self.not_checked = [], []
        for model in models:
            _collect(type(model).__name__, model, settings, self.not_checked)
        matches = {}
        self.rows = []
        self.notes = []
        for name, value, how, _ in sheet._reads.values():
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
        for (name, value, how), units in sheet._products.items():
            # The records it comes from have rows of their own, with their sources
            places = [i for i, (_, own) in enumerate(settings) if _equals(own, value)]
            for i in places:
                matches.setdefault(i, []).append(name)
            row = dict.fromkeys(["valid", "uncertainty", "source"])
            row |= {"name": name, "value": value, "how": how, "units": units}
            row |= {"origin": "worked out", "source_key": "none"}
            self.rows.append(row | {"equal_to": [settings[i][0] for i in places]})
        for name, (count, low, high) in sheet._more.items():
            units = sheet.record(name).argument_units
            self.notes.append(
                f"{name} was read {count} more times at single values from {low:g} "
                f"to {high:g} {units}. They are not listed, and settings equal to "
                "them are under no record."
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
        keys = dict.fromkeys(r["source_key"] for r in self.rows)
        described = [_describe_chain(k, self._sources) for k in keys if k != "none"]
        if described:
            lines += ["", "Sources"] + [line for d in described for line in d]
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
    contents = _read_file(path)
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
        _check_source(key, source, sources, material)
    records = {}
    for name, entry in properties.items():
        if not isinstance(entry, dict):
            raise ValueError(f"{name} of {material} must be a record with entries.")
        entry = {k: tuple(v) if isinstance(v, list) else v for k, v in entry.items()}
        unknown = set(entry) - _ENTRIES
        if unknown:
            raise ValueError(
                f"{name} of {material} has unknown entries: {sorted(unknown)}."
            )
        record = Record(name=name, material=material, **entry)
        _check(record, sources)
        if record.sha256 is None and path.parent == _DATA:
            raise ValueError(
                f"{name} of {material} has no fingerprint, which every record of a "
                "sheet that comes with the package needs. Stamp it with python -m "
                f"materialite.heat_sheet stamp {path}"
            )
        if record.sha256 is not None and record.sha256 != fingerprint(record, sources):
            raise ValueError(
                f"{name} of {material} no longer matches its fingerprint: its "
                "value, units, range, origin, source, place in the source or the "
                "link of the source was changed after it was stamped. If the change "
                f"is meant, renew the fingerprint with stamp_sheet('{path}') or "
                f"python -m materialite.heat_sheet stamp {path}"
            )
        source = sources.get(record.source, {})
        records[name] = replace(
            record, citation=source.get("citation"), opened=source.get("opened")
        )
    return Sheet(material, records, sources)


def fingerprint(record, sources):
    """
    SHA-256 of what a record claims: its numbers, units, valid range, origin, what
    it applies to, what happens outside the range, its source and place in it, and
    the citation, link and quoted source of that source. Notes and uncertainties are
    not part of it. It shows that a record was changed, not that it is right.
    """
    source = sources.get(record.source) or {}
    claim = {
        "name": record.name,
        "units": record.units,
        "argument": [record.argument, record.argument_units],
        "origin": record.origin,
        "source": record.source,
        "where": record.where,
        "applies_to": list(record.applies_to),
        "outside": record.outside,
        "citation": source.get("citation"),
        "link": source.get("doi") or source.get("url"),
        "quotes": source.get("quotes"),
    }
    for entry in ("value", "temperatures", "values", "coefficients", "valid"):
        numbers = getattr(record, entry)
        if numbers is not None:
            is_list = isinstance(numbers, (tuple, list))
            numbers = [float(n) for n in numbers] if is_list else float(numbers)
        claim[entry] = numbers
    text = json.dumps(claim, sort_keys=True)
    return hashlib.sha256(text.encode()).hexdigest()


def stamp_sheet(path):
    """
    Write the fingerprint of every record into a sheet file of your own, after a
    change that is meant. Gives the names of the records whose fingerprint changed.
    """
    contents = _read_file(path)
    sources = contents.get("sources", {})
    changed = []
    for name, entry in contents["properties"].items():
        values = {k: v for k, v in entry.items() if k != "sha256"}
        record = Record(name=name, material=contents["material"], **values)
        _check(record, sources)
        new = fingerprint(record, sources)
        if entry.get("sha256") != new:
            changed.append(name)
        entry["sha256"] = new
    text = json.dumps(contents, indent=2, ensure_ascii=False)
    # Short lists of numbers and names on one line
    text = re.sub(
        r"\[\s+([^\[\]{}]*?)\s+\]",
        lambda match: "[" + re.sub(r"\s+", " ", match.group(1)) + "]",
        text,
    )
    Path(path).write_text(text + "\n", encoding="utf-8")
    return changed


def check_sources(name_or_path, timeout=20.0):
    """
    Ask the network whether the links of a sheet still hold. Loading a sheet never
    does this; it only happens when you call this function, or run
    ``python -m materialite.heat_sheet check IN718``.

    For every source it asks doi.org whether the DOI is registered, opens the url,
    and, where the sheet has the SHA-256 of a file, downloads the file and compares.

    Returns
    -------
    list of (source, link, status, detail)
        The status is "ok", "broken" (the DOI is not registered, the page is gone, or
        the file is not the one that was hashed) or "could not check" (no network, or
        the site refused or failed, which says nothing about the source).
    """
    results = []
    for key, source in load_sheet(name_or_path).sources.items():
        if source.get("doi"):
            link = f"https://doi.org/api/handles/{source['doi']}"
            status, detail = _fetch(link, timeout)[:2]
            results.append((key, _DOI + source["doi"], status, detail))
        if source.get("url"):
            status, detail = _fetch(source["url"], timeout)[:2]
            results.append((key, source["url"], status, detail))
        if source.get("file_sha256"):
            status, detail, content = _fetch(source["file_url"], timeout)
            if (
                status == "ok"
                and hashlib.sha256(content).hexdigest() != source["file_sha256"]
            ):
                status, detail = "broken", "the file is not the one that was hashed"
            results.append((key, source["file_url"], status, detail))
    return results


def _fetch(link, timeout):
    """Status, detail and content of a link. Only a clear "gone" counts as broken."""
    request = urllib.request.Request(link, headers={"User-Agent": "materialite"})
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            return "ok", "", response.read()
    except urllib.error.HTTPError as error:
        status = "broken" if error.code in (404, 410) else "could not check"
        return status, f"the site answered {error.code}", b""
    except Exception as error:
        return "could not check", f"{type(error).__name__}: {error}", b""


def _read_file(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def _check_source(key, source, sources, material):
    name = f"The source '{key}' of {material}"
    if not isinstance(source, dict) or not isinstance(source.get("citation"), str):
        raise ValueError(f"{name} needs a citation.")
    unknown = set(source) - set(_SOURCE_ENTRIES)
    if unknown:
        raise ValueError(f"{name} has unknown entries: {sorted(unknown)}.")
    for entry in ("doi", "url", "quotes", "note", "file_url", "file_sha256"):
        if entry in source and not (isinstance(source[entry], str) and source[entry]):
            raise ValueError(f"{name} needs text for {entry}.")
    if source.get("doi", "10.").startswith("10.") is False:
        raise ValueError(
            f"{name} needs a doi that starts with 10., without a link in front."
        )
    for entry in ("url", "file_url"):
        if not source.get(entry, "https://").startswith("https://"):
            raise ValueError(f"{name} needs an https link for {entry}.")
    if source.get("quotes", key) not in sources or source.get("quotes") == key:
        raise ValueError(
            f"{name} quotes '{source['quotes']}', which the sheet does not list."
        )
    if ("file_sha256" in source) != ("file_url" in source):
        raise ValueError(f"{name} needs file_url and file_sha256 together.")
    if not isinstance(source.get("opened", False), bool):
        raise ValueError(f"{name} needs true or false for opened.")


def _describe_chain(key, sources):
    """A source for the report, and below it the sources that it quotes in turn."""
    lines, seen, lead = [], set(), f"  {key}: "
    while key in sources and key not in seen:
        seen.add(key)
        source = sources[key]
        link = _DOI + source["doi"] if source.get("doi") else source.get("url", "")
        opened = "" if source.get("opened") else " (not opened)"
        lines.append(" ".join(filter(None, [lead + source["citation"] + opened, link])))
        key = source.get("quotes")
        lead = f"    which quotes {key}: "
    return lines


_DOI = "https://doi.org/"
_SOURCE_ENTRIES = (
    "citation",
    "doi",
    "url",
    "opened",
    "quotes",
    "note",
    "file_url",
    "file_sha256",
)

# Single values of one curve that the report lists; later ones are counted
_MOST_READS = 5

# Dicts, lists and tuples of a model with more entries are not looked into
_LONGEST = 50

# What a record in a file may have. The rest comes from the sheet and its sources
_ENTRIES = {field.name for field in fields(Record)}
_ENTRIES -= {"name", "material", "citation", "opened"}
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


def _key(record, value, how):
    """What tells one read from another. A NaN is the same read as another NaN."""
    is_nan = isinstance(value, float) and value != value
    return (
        record.name,
        how,
        "NaN" if is_nan else id(value) if callable(value) else value,
    )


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

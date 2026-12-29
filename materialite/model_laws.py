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
Test any function from Material to Material without looking inside it.

Every law here is one idea: a change that should not matter. Run the model on an
example, make the change to the example, run the model again, undo the change on
the answer, and the two answers should agree.

They are compared point by point. A model that uses random numbers may then fail
only because the change moved the luck around, so in that case the two ways are
run many times, and what the model did on average is compared instead: how many
points it changed, how much boundary it left between unlike neighbors, and the
means of its fields.
"""

import warnings
from dataclasses import dataclass

import numpy as np
from materialite.material import Material
from materialite.tensor import Orientation
from scipy.stats import ttest_ind

_COORDINATES = ["x", "y", "z", "x_id", "y_id", "z_id"]
# What the laws "turn" and "shift" do, for loads and paths that live in the model.
# TURN takes x to y, y to z and z to x. No axis changes sign, so a grid stays a grid
_TURN = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
TURN = Orientation(_TURN)
SHIFT = (7, 5, 3)  # points along x, y and z

# Law: (what it asks, what usually breaks it)
LAWS = {
    "repeat": (
        "the same input gives the same answer",
        "random numbers without a seed, or something kept on the model between calls",
    ),
    "keeps_inputs": (
        "the input, and fields the model does not use, are left alone",
        "writing into an array taken from the input, or building a new Material "
        "instead of adding fields to the one given",
    ),
    "shift": (
        "moving the material in space moves the answer with it",
        "something fixed in space (a laser path: see models=), x, y or z used where "
        "only distances matter, or a threshold exactly on grid points, where "
        "rounding decides",
    ),
    "turn": (
        "turning the material turns the answer",
        "a built-in direction (load, build or scan: see models=), a rule that treats "
        "x differently from y and z, random numbers drawn in the order of the points "
        "from a seed of the model's own, or a threshold exactly on grid points",
    ),
    "size": (
        "a bigger box of the same material, repeated, gives the same answer",
        "a total that should be per point (such as a number of flips per step), "
        "random numbers drawn in order rather than by place, or something that "
        "reaches further than a quarter of the example",
    ),
    "grid": (
        "a finer grid gives the same averages",
        "a length written in points instead of in space (grain size, smoothing "
        "radius, a laser built for one grid). A plain discretization error shrinks "
        "on a finer example",
    ),
    "time": (
        "a finer time step gives the same answer",
        "a count per step that should be per second, or a lagged update. A step that "
        "is only too large gives a difference that shrinks with a smaller one",
    ),
}
# These always carry some discretization error, so they get five times the tolerance
_DISCRETE = ("grid", "time")

_OWN_LAW = (
    "your change to the input does not change the answer",
    "the model uses something your change altered, such as what it should replace",
)

_RAISED = (
    "something in the model was built for one material (indices or sizes), or "
    "needs a field or a grid that the change does not keep"
)


@dataclass
class Result:
    law: str
    status: str  # "pass", "FAIL", "unclear" or "skipped"
    detail: str = ""
    example: str = ""


class Report(dict):
    """Results by law. Print it, or call assert_ok()."""

    note = ""

    @property
    def failures(self):
        return {name for name, result in self.items() if result.status == "FAIL"}

    def __str__(self):
        lines = [self.note] if self.note else []
        for name, result in self.items():
            asks, cause = LAWS.get(name, _OWN_LAW)
            lines.append(f"{result.status:7s} {name:12s} {asks}")
            for text in (result.detail, result.example):
                if text:
                    lines.append(f"{'':21s}{text}")
            if result.status == "FAIL":
                if result.detail.startswith("the model raised"):
                    cause = _RAISED
                lines.append(f"{'':21s}usual cause: {cause}")
        return "\n".join(lines)

    def assert_ok(self):
        assert not self.failures, "\n" + str(self)


def check_model(
    model,
    material,
    models=None,
    laws=None,
    skip=(),
    tolerance=0.01,
    runs=8,
    seed_label="seed",
):
    """
    Look for changes that should not matter to a model, and do.

    Parameters
    ----------
    model : callable
        Takes a Material and returns a Material with the same points: a Materialite
        model, or your own chain of them.
    material : Material
        A small example input. 8 to 16 points across is usually enough.
    models : dict, optional
        Law name to the model to run on the changed side, for what lives in the
        model and not in the material:

        "time": the same model with a smaller time step. Without it the law is
        skipped.

        "turn": the model with its loads and directions rotated by ``TURN``.

        "shift": the model with its positions (such as a laser path) moved by
        ``SHIFT`` points.
    laws : dict, optional
        Laws of your own. Each is a name and a function that changes the input in
        a way that should not change the answer.
    skip : collection of str, optional
        Laws that your model is not meant to obey.
    tolerance : float, default 0.01
        Largest relative difference to accept in values with decimals. Integer
        fields, such as grain IDs, must match exactly point by point. "grid" and
        "time" always carry some discretization error and get five times as much.
    runs : int, default 8
        Number of runs of each kind when averages are compared. A hint of a
        difference doubles it, up to four times as many.
    seed_label : str, default "seed"
        A field with this name is set to a different number in each run. A model
        that seeds its random numbers from it then gets new luck each time.

    Returns
    -------
    Report

    Notes
    -----
    A pass means that no difference was found with this example, not that there is
    none.
    """
    models, laws = dict(models or {}), dict(laws or {})
    unknown = (set(skip) | set(models)) - set(LAWS) - set(laws)
    if unknown:
        raise ValueError(f"unknown laws: {sorted(unknown)}")
    if set(laws) & set(LAWS):
        raise ValueError(f"already laws: {sorted(set(laws) & set(LAWS))}")
    checker = _Checker(model, material, models, laws, tolerance, runs, seed_label)
    report = Report()
    if checker.idle:
        report.note = (
            "Warning: with this example the model left every field as it was or made "
            "only uniform ones, so a pass says little, above all about space. Use an "
            "example in which the model has something to do."
        )
    for name in [*LAWS, *laws]:
        if name in skip:
            continue
        if name == "time" and name not in models:
            report[name] = Result(name, "skipped", 'needs models={"time": ...}')
            continue
        try:
            report[name] = checker.check(name)
        except Exception as error:  # a model that breaks on the change has failed
            detail = f"the model raised {type(error).__name__}: {error}"
            report[name] = Result(name, "FAIL", detail)
    return report


class _Checker:
    def __init__(self, model, material, models, laws, tolerance, runs, seed_label):
        self.model = model
        self.material = material
        self.models = models
        self.laws = laws
        self.tolerance = tolerance
        self.runs = runs
        self.seed_label = seed_label
        first = self._run(model, material, 0)
        if first.num_points != material.num_points or not np.allclose(
            first.min_corner, material.min_corner
        ):
            raise ValueError(
                "check_model needs a model that returns the points it was given."
            )
        self.fields = [
            name
            for name in first.get_fields().columns
            if name not in [*_COORDINATES, seed_label]
            and _values(first, name).dtype != object
        ]
        inputs = material.get_fields().columns
        # With orientations, materialite reads the other tensors in the crystal's
        # frame (a stiffness, say), so they stay as they are when the sample turns
        tensors = {f: material.extract(f) for f in inputs if f not in _COORDINATES}
        self.crystal = []
        if any(isinstance(v, Orientation) for v in tensors.values()):
            self.crystal = [
                f
                for f, v in tensors.items()
                if hasattr(v, "rotate") and not isinstance(v, Orientation)
            ]
        self.idle = all(
            (
                np.array_equal(_values(first, f), _values(material, f))
                if f in inputs
                else len(np.unique(_values(first, f), axis=0)) == 1
            )
            for f in self.fields
        )
        self.repeats = self._same(self._read(first), self._plain(material, 0))
        self.random = not self.repeats or not self._same(
            self._plain(material, 0), self._plain(material, 1)
        )

    def check(self, law):
        if law == "keeps_inputs":
            return self._keeps_inputs()
        if law == "size" and self._repeats_exactly(self.material):
            return Result(law, "pass", "point by point")
        original, changed = self._two_ways(law, self.material)
        defect = self._defect(law, original(0), changed(0))
        if not defect:
            return Result(law, "pass", "" if law == "grid" else "point by point")
        if self.random and law != "repeat":
            return self._compare_averages(law, original, changed)
        return Result(law, "FAIL", defect, self._smallest(law))

    def _two_ways(self, law, material):
        """Two functions of the run number that should give the same answer."""
        other = self.models.get(law, self.model)

        def way(model, material):
            return lambda run: self._read(self._run(model, material, run))

        plain = way(self.model, material)
        if law in self.laws:
            return plain, way(other, self.laws[law](material))
        if law in ("repeat", "time"):
            return plain, way(other, material)
        if law == "shift":
            moved = Material(
                material.dimensions,
                origin=material.origin + material.spacing * np.array(SHIFT),
                spacing=material.spacing,
            )
            return plain, way(other, _copy_fields(material, moved, lambda _, v: v))
        if law == "turn":
            turned = _turn(material, _TURN, (2, 0, 1), self.crystal)

            def turned_back(run):
                result = self._run(other, turned, run)
                back = _turn(result, _TURN.T, (1, 2, 0), self.crystal, self.fields)
                return self._read(back)

            return plain, turned_back
        if law == "size":
            border = max(2, int(material.dimensions.min()) // 4)

            def inside(model, width):
                run_box = way(model, _repeat(material, width, width))
                return lambda run: run_box(run).crop(width, material.dimensions)

            return inside(self.model, border), inside(other, 2 * border)
        return plain, way(other, _refine(material))

    def _run(self, model, material, run):
        if self.seed_label in material.get_fields():
            seeded = material.create_fields(
                {self.seed_label: np.full(material.num_points, run)}
            )
        else:
            seeded = material.create_uniform_field(self.seed_label, run)
        return model(seeded)

    def _plain(self, material, run):
        return self._read(self._run(self.model, material, run))

    def _read(self, material):
        fields = {f: _grid(material, f) for f in self.fields}
        return _Answer(fields, material.spacing)

    def _statistics(self, law, answer):
        """Name: (value, size to compare differences with)."""
        before = {
            f: _grid(self.material, f)
            for f in self.fields
            if f in self.material.get_fields()
        }
        return answer.statistics(before, per_length=law == "grid")

    def _same(self, a, b):
        return all(np.array_equal(a.fields[f], b.fields[f]) for f in self.fields)

    def _tolerance(self, law):
        return self.tolerance * (5 if law in _DISCRETE else 1)

    def _defect(self, law, a, b):
        """Empty if the answers agree, otherwise the worst difference in words."""
        if law == "grid":
            return self._average_defect(law, a, b)
        worst, text = 0.0, ""
        for name in self.fields:
            x, y = a.fields[name], b.fields[name]
            if x.shape != y.shape:
                return f"{name} has a different shape: {x.shape} and {y.shape}"
            if np.issubdtype(x.dtype, np.integer):
                size = np.mean(x != y)
                words = f"{name} differs at {size:.2%} of the points"
            else:
                scale = max(np.abs(x).max(), np.abs(y).max())
                size = np.abs(x - y).max() / scale if scale > 0 else 0.0
                size = size if size > self._tolerance(law) else 0.0
                words = f"{name} differs by up to {size:.1%} of its largest value"
            if size > worst:
                worst, text = size, words
        return text

    def _average_defect(self, law, a, b):
        a, b = self._statistics(law, a), self._statistics(law, b)
        worst, text = self._tolerance(law), ""
        for name, (x, scale) in a.items():
            y, other = b[name]
            size = max(scale, other)
            relative = abs(x - y) / size if size > 0 else 0.0
            if relative > worst:
                worst, text = relative, f"{name}: {x:.4g} becomes {y:.4g}"
        return text

    def _compare_averages(self, law, original, changed):
        samples = ([], [])
        count = self.runs
        tolerance = self._tolerance(law)
        while True:
            for sample, way in zip(samples, (original, changed)):
                for run in range(len(sample), count):
                    sample.append(self._statistics(law, way(run)))
            a, b = samples
            names = list(a[0])
            scales = np.array(
                [np.mean([max(x[n][1], y[n][1]) for x, y in zip(a, b)]) for n in names]
            )
            a, b = (
                np.array([[s[n][0] for n in names] for s in sample])
                for sample in samples
            )
            difference = np.abs(a.mean(0) - b.mean(0))
            scales = np.where(scales > 0, scales, np.maximum(difference, 1.0))
            relative = difference / scales
            spread = np.sqrt((a.var(0, ddof=1) + b.var(0, ddof=1)) / count)
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)  # equal samples
                p = ttest_ind(a, b, axis=0, equal_var=False).pvalue
            p = np.where(spread > 0, p, np.where(relative > tolerance, 0.0, 1.0))
            corrected = np.minimum(p * len(names), 1.0)
            real = (corrected < 0.001) & (relative > tolerance)
            # A hint of a difference is worth more runs before saying anything
            hint = np.any((p < 0.1) & (relative > tolerance))
            if np.any(real) or not hint or count >= 4 * self.runs:
                break
            count *= 2
        runs = f"{count} runs each way"
        if np.any(real):
            i = np.argmax(np.where(real, relative, -1))
            detail = (
                f"on average: {names[i]} {a[:, i].mean():.4g} becomes "
                f"{b[:, i].mean():.4g} (p = {corrected[i]:.1g}, {runs})"
            )
            return Result(law, "FAIL", detail)
        smallest = np.max(4.0 * spread / scales)
        detail = (
            f"on average: {runs} show no difference. A difference below about "
            f"{max(smallest, tolerance):.0%} would not be seen"
        )
        return Result(law, "unclear" if smallest > 0.25 else "pass", detail)

    def _keeps_inputs(self):
        marker = np.random.default_rng(0).random(self.material.num_points)
        material = self.material.create_fields({"unused_by_the_model": marker})
        names = list(material.get_fields().columns)
        before = {name: _values(material, name).copy() for name in names}
        result = self._run(self.model, material, 0)

        def fail(detail):
            return Result("keeps_inputs", "FAIL", detail)

        if list(material.get_fields().columns) != names:
            return fail("fields were added to or removed from the input")
        for name in names:
            if not _unchanged(_values(material, name), before[name]):
                return fail(f"the input's {name} was changed")
        if "unused_by_the_model" not in result.get_fields():
            return fail("an unused field was dropped")
        if not np.array_equal(result.extract("unused_by_the_model"), marker):
            return fail("an unused field was changed")
        return Result("keeps_inputs", "pass")

    def _repeats_exactly(self, material):
        """
        Whether two copies side by side give two copies of the answer, which holds
        for periodic models, such as a stress solver, and for local ones.
        """
        one = self._plain(material, 0)
        two = _repeat(material, 0, material.dimensions * [1, 0, 0])
        run = self._run(self.models.get("size", self.model), two, 0)
        both = {k: np.concatenate([v, v]) for k, v in one.fields.items()}
        return not self._defect("size", _Answer(both, one.spacing), self._read(run))

    def _smallest(self, law):
        """The smallest corner of the example that still breaks the law."""
        best = self.material
        for axis in (0, 1, 2):
            while best.dimensions[axis] >= 8:
                ends = best.dimensions - 1
                ends[axis] = best.dimensions[axis] // 2 - 1
                smaller = best.crop_by_id(**dict(zip("xyz", zip((0, 0, 0), ends))))
                if not self._breaks(law, smaller):
                    break
                best = smaller
        size = " x ".join(str(d) for d in best.dimensions)
        return f"smallest example that still breaks it: {size} points"

    def _breaks(self, law, material):
        if law == "grid":  # averages of a smaller example are a different question
            return False
        try:
            if law == "size" and self._repeats_exactly(material):
                return False
            original, changed = self._two_ways(law, material)
            a, b = original(0), changed(0)
        except (ValueError, IndexError):
            return False
        return bool(self._defect(law, a, b))


@dataclass
class _Answer:
    """Fields as arrays of shape (nx, ny, nz, components)."""

    fields: dict
    spacing: np.ndarray

    def crop(self, start, dimensions):
        index = tuple(slice(start, start + d) for d in dimensions)
        return _Answer({k: v[index] for k, v in self.fields.items()}, self.spacing)

    def statistics(self, before, per_length=False):
        """
        What the model did, in a few numbers. `before` holds the input fields. With
        per_length, the numbers do not depend on how fine the grid is.
        """
        out = {}
        spacing = self.spacing if per_length else np.ones(3)
        for name, v in self.fields.items():
            old = before.get(name)
            if old is not None and old.shape != v.shape:  # a refined grid
                for axis, n in enumerate(v.shape[:3]):
                    old = np.repeat(old, n // old.shape[axis], axis=axis)
            if np.issubdtype(v.dtype, np.integer):
                boundary = _boundary(v, spacing)
                out[f"boundary between unlike {name}"] = (boundary, boundary)
                if old is None:
                    continue
                changed = np.mean(v != old)
                out[f"share of points where {name} changed"] = (changed, changed)
                gained = boundary - _boundary(old, spacing)
                out[f"change of boundary between unlike {name}"] = (gained, boundary)
            else:
                size = np.sqrt(np.mean(v**2))
                for i, value in enumerate(v.mean(axis=(0, 1, 2))):
                    out[f"mean of {name}[{i}]"] = (value, size)
                out[f"spread of {name}"] = (v.std(), size)
                if old is not None:
                    moved = np.abs(v - old).mean()
                    out[f"mean change of {name}"] = (moved, moved)
        return out


def _boundary(values, spacing):
    """Area of the boundary between unlike neighbors, per unit volume."""
    faces = [
        np.count_nonzero(np.diff(values, axis=axis)) / spacing[axis]
        for axis in (0, 1, 2)
    ]
    return float(sum(faces)) / values[..., 0].size


def _unchanged(values, others):
    # NaN, such as the time of an event that did not happen, equals NaN
    are_numbers = all(np.issubdtype(v.dtype, np.inexact) for v in (values, others))
    return np.array_equal(values, others, equal_nan=are_numbers)


def _values(material, name):
    values = material.extract(name)
    values = getattr(values, "rotation_matrix", values)
    return np.asarray(getattr(values, "components", values))


def _grid(material, name):
    values = _values(material, name)
    ids = material.extract(["x_id", "y_id", "z_id"]).astype(int)
    grid = np.empty((*material.dimensions, values[0].size), values.dtype)
    grid[tuple((ids - ids.min(axis=0)).T)] = values.reshape(len(values), -1)
    return grid


def _copy_fields(source, target, change, names=None):
    """Put the fields of source, passed through change, onto the points of target."""
    for name in names or source.get_fields().columns.difference(_COORDINATES):
        data = change(name, source.extract(name))
        if not isinstance(data, np.ndarray):
            data = list(data)
        target = target.create_fields({name: data})
    return target


def _take(material, target, old_ids, change=lambda _, values: values, names=None):
    """Each point of target takes the fields of the point of material at old_ids."""
    ids = material.extract(["x_id", "y_id", "z_id"]).astype(int)
    index = np.empty(material.dimensions, dtype=int)
    index[tuple((ids - ids.min(axis=0)).T)] = np.arange(material.num_points)
    order = index[tuple(old_ids.T)]
    return _copy_fields(material, target, lambda n, v: change(n, v[order]), names)


def _turn(material, rotation, axes, crystal, names=None):
    """
    Turn the grid and everything on it, except the tensors in `crystal`. New axis i
    is old axis axes[i].
    """
    axes = list(axes)
    target = Material(
        material.dimensions[axes],
        origin=material.origin[axes],
        spacing=material.spacing[axes],
    )
    new_ids = target.extract(["x_id", "y_id", "z_id"]).astype(int)
    old_ids = np.empty_like(new_ids)
    old_ids[:, axes] = new_ids
    turn = Orientation(rotation)

    def rotate(name, values):
        if name in crystal:
            return values
        if isinstance(values, Orientation):
            matrices = np.einsum("ij, pjk -> pik", rotation, values.rotation_matrix)
            return Orientation(matrices, "p")
        return values.rotate(turn) if hasattr(values, "rotate") else values

    return _take(material, target, old_ids, rotate, names)


def _repeat(material, before, after):
    """Add points before and after along each axis, repeating the material."""
    target = Material(
        material.dimensions + before + after,
        origin=material.origin - before * material.spacing,
        spacing=material.spacing,
    )
    new_ids = target.extract(["x_id", "y_id", "z_id"]).astype(int)
    return _take(material, target, (new_ids - before) % material.dimensions)


def _refine(material):
    """Split every point into 2 x 2 x 2, each with the values of its parent."""
    target = Material(
        2 * material.dimensions,
        origin=material.origin - material.spacing / 4,
        spacing=material.spacing / 2,
    )
    new_ids = target.extract(["x_id", "y_id", "z_id"]).astype(int)
    return _take(material, target, new_ids // 2)

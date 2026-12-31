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

"""
Maps of the grains over a whole part, learned from small boxes.

``simulate_heat`` and ``GrainBox.grow`` simulate the grains in a few boxes of a part.
``measure_grains`` does that for several boxes and site densities and puts the results in
a table. ``GrainMaps`` learns from the table how the width, the shape and the texture of
the grains depend on the conditions of freezing, and fills in all points of a part.
"""

import copy
import multiprocessing
import pickle
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from numbers import Integral

import numpy as np
import pandas as pd
from numba import get_num_threads, set_num_threads
from scipy.linalg import cho_factor, cho_solve
from scipy.optimize import minimize

from materialite.core_sample.boxes import CONDITIONS, _have_room, get_conditions
from materialite.models.model import Model

#: What the maps show
QUANTITIES = "width", "elongation", "texture"
#: The ways to describe a quantity, from the simplest on: see ``GrainMaps``
FORMS = "density", "tilt", "power law", "linear", "smooth"
# Python allows no more on Windows
_MOST_PROCESSES = 61 if sys.platform == "win32" else sys.maxsize
_DENSITY = "log_site_density"
_COLUMNS = {
    "density": (_DENSITY,),
    "tilt": ("tilt", _DENSITY),
    "power law": ("log_gradient", "log_speed", _DENSITY),
    "linear": (*CONDITIONS, _DENSITY),
    "smooth": (*CONDITIONS, _DENSITY),
}


def measure_grains(
    boxes,
    model,
    site_densities=None,
    build="part",
    first_number=0,
    seed=0,
    num_processes=1,
):
    """
    Grow the grains in boxes and measure them, twice for each site density.

    One of the two starts from grains much narrower than those that grow, and the other
    from wider ones. Where the two agree, the grains have forgotten what they started
    from. Where they do not, the boxes need more layers to settle, and ``GrainMaps`` leaves
    them out. That happens when the site density is low, because then new grains hardly
    help the others to forget.

    Parameters
    ----------
    boxes : list of GrainBox
        From ``simulate_heat``.
    model : SolidificationModel
        The growth law and the nucleation.
    site_densities : array_like, optional
        Site densities in 1/m^3 to use in place of that of the model. With several, the
        maps can be made for any density between them.
    build : str, default "part"
        A name for the part and its scan. ``GrainMaps`` tests what it has learned on
        builds that it has not seen, so give each its own, and the same one to all boxes
        of the same build.
    first_number : int, default 0
        Number of the first box. For more boxes of a build, go on where its table ends.
    seed : int, default 0
        Seed of the first of the two. The other has the next one.
    num_processes : int, default 1
        How many simulations to run side by side. The table is the same with any number.
        One simulation uses few cores well, so on a computer with many, several are
        faster: see the notes.

    Returns
    -------
    pandas.DataFrame
        One row for each time that grains were grown: ``build``, ``box`` (its number),
        ``site_density``, the conditions of the box, ``measured_layers``, what
        ``GrainBox.measure`` gives, and ``is_settled``. Grains have settled if the widths
        of the two are at most 15 % apart and the elongations at most 20 %, on average
        over the boxes with that site density, and no more than 50 % in the box itself.
        Join the tables of several calls with ``pandas.concat``.

    Notes
    -----
    Each of the ``num_processes`` is a Python of its own, with its share of the threads,
    at least one each. Eight simulations took 484 s one after the other on a laptop with 24
    cores, 150 s with 4 processes and 108 s with 8. Each process needs memory for a box of
    its own.

    With more than one, put everything in a script but the imports and functions below
    ``if __name__ == "__main__":``. Each new Python runs the script again, and what stands
    above that line, such as a thermal map, is then done again in each. The growth law must
    be one that they can find: one from ``materialite.alloy.growth_law`` or a function in a
    file. A ``lambda`` or a function from a notebook does not work.

    An error in one simulation stops the others. From Python 3.14 on, those that run are
    ended at once. With older versions they finish first, and so do one or two that were
    already handed to a process.
    """
    if site_densities is None:
        site_densities = [model.site_density]
    if model.nucleation_undercooling is None:
        raise ValueError("The model needs a nucleation_undercooling for new grains.")
    is_whole = isinstance(num_processes, Integral) and not isinstance(
        num_processes, bool
    )
    if not is_whole or num_processes < 1:
        raise ValueError(
            f"num_processes should be a whole number of 1 or more, not {num_processes!r}."
        )
    rows, runs = [], []
    for number, box in enumerate(boxes, first_number):
        for density in np.atleast_1d(site_densities).astype(float):
            if not 0 < density < np.inf:
                raise ValueError("Site densities must be above zero.")
            this = copy.copy(model)
            this.site_density = density
            # Near the width that grains of In718 settle at with this density
            width = 14e-6 * (2.65e14 / density) ** 0.25
            row = {"build": build, "box": number, "site_density": density}
            row.update(box.conditions, measured_layers=box.measured_layers)
            for n, factor in enumerate((0.6, 1.7)):
                rows.append(row)
                runs.append((box, this, seed + n, factor * width))
    if not runs:
        raise ValueError("There must be at least one box and one site density.")
    if num_processes == 1:
        found = [_grow_and_measure(run) for run in runs]
    else:
        found = _run_side_by_side(runs, model, num_processes)
    rows = pd.DataFrame([{**row, **values} for row, values in zip(rows, found)])
    # One box alone scatters too much to tell
    is_settled = True
    for name, limit in (("width", 0.15), ("elongation", 0.2)):
        # A grain as long as the box has no end, and has not settled
        values = rows[name].where(np.isfinite(rows[name])).to_numpy()
        apart = np.abs(np.log(values[1::2] / values[::2]))
        apart = pd.Series(np.repeat(np.where(np.isnan(apart), np.inf, apart), 2))
        known = apart.where(np.isfinite(apart))
        mean = known.groupby(rows["site_density"]).transform("mean")
        is_settled &= (mean < np.log(1 + limit)) & (apart < np.log(1.5))
    return rows.assign(is_settled=is_settled)


def _grow_and_measure(run):
    box, model, seed, width = run
    return box.measure(
        box.grow(model, seed, width),
        grain_label=model.grain_label,
        orientation_label=model.orientation_label,
    )


def _run_side_by_side(runs, model, num_processes):
    """What ``_grow_and_measure`` gives for each of the runs, from several processes."""
    try:
        pickle.dumps(model)
    except Exception as error:
        raise ValueError(
            "The model cannot be sent to other processes. Use a growth law from "
            "materialite.alloy.growth_law or a function in a file, or num_processes=1."
        ) from error
    num_processes = max(min(num_processes, len(runs), _MOST_PROCESSES), 1)
    with ProcessPoolExecutor(
        num_processes,
        # The same on all systems. A copy of a process with threads can hang
        multiprocessing.get_context("spawn"),
        set_num_threads,
        (max(get_num_threads() // num_processes, 1),),
    ) as pool:
        try:
            running = [pool.submit(_catch_warnings, run) for run in runs]
            for each in as_completed(running):
                for warning in each.result()[1]:
                    warnings.warn_explicit(*warning)
        except BaseException as error:
            # Without this, all that were asked for would still run
            if hasattr(pool, "terminate_workers"):
                pool.terminate_workers()
            else:
                # Without waiting, the end of the ``with`` block would undo the canceling
                pool.shutdown(wait=True, cancel_futures=True)
            if not isinstance(error, BrokenProcessPool):
                raise
            raise RuntimeError(
                "The other processes stopped. Either their messages above say why, or one "
                "was killed, for example for lack of memory. When num_processes is above "
                "1, everything in a script but the imports and functions must stand below "
                'if __name__ == "__main__":, and the growth law cannot be a function from '
                "a notebook."
            ) from error
    return [each.result()[0] for each in running]


def _catch_warnings(run):
    """For another process, whose warnings would not reach the caller."""
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        values = _grow_and_measure(run)
    return values, [(str(w.message), w.category, w.filename, w.lineno) for w in caught]


class GrainMaps(Model):
    """
    Width, shape and texture of the grains at every point of a part.

    Parameters
    ----------
    grains : pandas.DataFrame
        What the grains in the boxes are like, from ``measure_grains``, for one or more
        builds. The more they differ in power, speed and shape, the more parts the maps
        are good for.
    site_density : float
        Number of places per m^3 at which new grains can start in the melt, for the maps.
        There is no default, because it is not known for In718 and the width hangs on it.
        It must be within the range of the boxes. See ``find_site_density``.
    forms : dict of str, optional
        One of ``FORMS`` for some of the ``QUANTITIES``. By default, the boxes decide.

    Attributes
    ----------
    forms : dict of str
        The form used for each quantity.
    scores : pandas.DataFrame
        The error of each form for each quantity on boxes that it was not fitted to, as
        the root of the mean square. For the width and the elongation it is that of the
        natural logarithm, so 0.1 is about 10 %.

    Notes
    -----
    The Material needs the fields of ``ThermalMap``. New fields, NaN in powder and where
    nothing is known:

    - ``grain_width`` in m, the mean distance between grain boundaries across the build
      direction; ``grain_elongation``, the same distance along the build direction over
      the width; and ``grain_texture``, 1 where all grains have a <100> direction along z
      and 0 without texture. See ``GrainBox.measure``.
    - ``grain_width_error``, ``grain_elongation_error`` and ``grain_texture_error``: one
      standard deviation of what a box at that point would give.
    - ``is_like_boxes``: 1 where each condition is within the range of the boxes, or
      beyond it by at most a tenth of the range, and where they are not combined in a way
      that is far from all boxes. For that, the Mahalanobis distance from the mean of the
      boxes is at most 3, or 1.1 times that of the furthest box. Elsewhere, with 0, the
      maps are a guess. Four or five boxes cover little, so with them much of a part has 0.
    - ``grain_site_density``: the site density that the maps are for.

    They are for the surroundings of a point, 0.2 mm wide and a few layers high, and not
    for single grains.

    **Forms.** Each quantity is described by one of these, from the simplest on:

    - ``density``: a power law of the site density, the same everywhere;
    - ``tilt``: a straight line in the tilt of the gradient, and in the logarithm of the
      site density;
    - ``power law``: of the site density, the thermal gradient and the front speed;
    - ``linear``: straight lines in all of these and the preheat;
    - ``smooth``: the linear form and a smooth function of all inputs on top, as a Gaussian
      process.

    A form that needs more inputs is used only if its error on boxes it has not seen is
    more than 5 % below that of the best simpler one. These are the boxes of one build
    after the other. With a single build it is one box after the other, and then the scores
    and the errors of the maps hold for that build alone: for another one they are too
    small. With a single site density in the table the maps are for that one alone.

    **Errors.** All forms have an error that differs from box to box and one from row to
    row, both from the likelihood of the data. If the errors on unseen boxes are larger
    than predicted, all of them are made larger by the same factor.

    **How well it works.** 46 boxes of In718 in six builds, from 150 W at 0.5 m/s to 370 W
    at 1.6 m/s, with blocks, walls, a wedge and pins, and site densities from 1.2e14 to
    1e15. Each build was predicted from the other five, which also chose the form. The
    errors, as in ``scores``:

    ==========  ============  ====  =========  ======  ======
    Quantity    density only  tilt  power law  linear  smooth
    ==========  ============  ====  =========  ======  ======
    width       0.09          0.08  0.08       0.09    0.10
    elongation  0.16          0.08  0.16       0.09    0.08
    texture     0.19          0.12  0.19       0.12    0.11
    ==========  ============  ====  =========  ======  ======

    So the width hangs on the site density and hardly on the place in a part. The shape and
    the texture follow the tilt of the gradient: the closer it is to the build direction,
    the longer the grains and the stronger the texture. The gradient and the speed of the
    front do not help there. A straight line in the tilt is enough for the shape, and the
    smooth form is only a little better for the texture. Growing the grains of a box again
    with another seed changes the three by about 0.06, 0.03 and 0.05.

    These errors are against simulated boxes and not against measured grains. The widths
    depend on the growth law and the nucleation of the ``SolidificationModel``, which need
    calibration. Without it, use the maps to compare places.
    """

    # Scatter that each condition of the boxes has at least, as a share of its range
    _FLOOR = 0.2
    # With few boxes all are about equally far from their mean, and closer than this
    _LEAST_LIMIT = 3.0

    def __init__(self, grains, site_density, forms=None):
        if not 0 < site_density < np.inf:
            raise ValueError("The site density must be above zero.")
        missing = {"build", "box", "site_density", *CONDITIONS, *QUANTITIES} - set(
            grains
        )
        if missing:
            raise ValueError(
                f"The table of grains has no {', '.join(sorted(missing))}."
            )
        forms = dict(forms or {})
        if not set(forms) <= set(QUANTITIES) or not set(forms.values()) <= set(FORMS):
            raise ValueError(
                f"forms must give one of {FORMS} for each of {QUANTITIES}."
            )
        grains = self._leave_out_unsettled(grains)
        low, high = grains["site_density"].min(), grains["site_density"].max()
        if not low * 0.999 <= site_density <= high * 1.001:
            raise ValueError(
                f"The site density must be from {low:.3g} to {high:.3g} per m^3, as in "
                "the boxes whose grains have settled."
            )
        self.site_density = float(site_density)
        layers = np.unique(grains.get("measured_layers", 4))
        if len(layers) > 1:
            raise ValueError("All boxes need the same number of measured layers.")
        self._layers = int(layers[0])
        if not np.isfinite(grains[[*CONDITIONS, *QUANTITIES]].to_numpy(float)).all():
            raise ValueError("The table of grains has values that are not finite.")
        spans = grains.groupby(["build", "box"])[list(CONDITIONS)].agg(np.ptp)
        is_mixed = (spans > 1e-6).any(axis=1)
        if is_mixed.any():
            build, box = spans.index[is_mixed][0]
            raise ValueError(
                f"Box {box} of build {build!r} has more than one set of conditions. Give "
                "boxes of the same build different numbers, with first_number in "
                "measure_grains, and different builds different names."
            )
        # The times that grains were grown in the same box count as one
        keys = ["build", "box", "site_density"]
        names = [*CONDITIONS, *QUANTITIES]
        table = grains.groupby(keys, as_index=False)[names].mean()
        table[_DENSITY] = np.log10(table["site_density"])
        self._table = table
        boxes = table.groupby(["build", "box"])
        self._boxes = boxes.ngroup().to_numpy()
        if self._boxes.max() < 3:
            raise ValueError("The maps need boxes at four or more spots.")
        conditions = boxes[list(CONDITIONS)].first().to_numpy()
        self._range = np.array([conditions.min(axis=0), conditions.max(axis=0)])
        self._center = conditions.mean(axis=0)
        # In units of the range. The floor keeps the distance from being about nothing but
        # chance with few boxes, and from being blind where two conditions are the same
        size = np.maximum(self._range[1] - self._range[0], 1e-9)
        apart = (conditions - self._center) / size
        covariance = apart.T @ apart / len(apart) + self._FLOOR**2 * np.eye(len(size))
        self._metric = np.linalg.inv(covariance) / np.outer(size, size)
        furthest = self._get_distances(conditions).max()
        self._limit = max(1.1 * furthest, self._LEAST_LIMIT)
        builds = table.groupby("build").ngroup().to_numpy()
        self._groups = builds if builds.max() >= 1 else self._boxes
        self._choose(forms)

    @staticmethod
    def _leave_out_unsettled(grains):
        if "is_settled" not in grains:
            return grains
        is_settled = grains["is_settled"].astype(bool)
        if not is_settled.any():
            raise ValueError("In no box have the grains settled. Use more layers.")
        if not is_settled.all():
            densities = grains["site_density"][~is_settled].unique()
            listed = ", ".join(f"{density:.3g}" for density in np.sort(densities))
            warnings.warn(
                f"{np.sum(~is_settled)} of {len(grains)} rows are left out, because their "
                f"grains have not settled. Their site densities are {listed} per m^3.",
                stacklevel=3,
            )
        return grains[is_settled]

    def _choose(self, forms):
        self.forms, self._fits, scores = {}, {}, []
        for name in QUANTITIES:
            values = _transform(name, self._table[name].to_numpy(dtype=float))
            best = None
            for form in [forms[name]] if name in forms else FORMS:
                fit = _Fit(
                    self._get_inputs(self._table, form), values, self._boxes, form
                )
                error, factor = self._test(fit, values)
                scores.append({"quantity": name, "form": form, "error": error})
                if best is None or error < 0.95 * best[0]:
                    best = error, factor, form, fit
            _, factor, self.forms[name], self._fits[name] = best
            self._fits[name].factor = factor
        scores = pd.DataFrame(scores)
        self.scores = scores.pivot(index="quantity", columns="form", values="error")
        self.scores = self.scores.reindex(QUANTITIES)
        self.scores = self.scores[[form for form in FORMS if form in self.scores]]

    def _get_distances(self, conditions):
        """Mahalanobis distances from the mean of the boxes."""
        apart = conditions - self._center
        return np.sqrt(np.maximum(np.sum(apart @ self._metric * apart, axis=1), 0))

    def _get_inputs(self, table, form):
        return np.column_stack([np.asarray(table[name]) for name in _COLUMNS[form]])

    def _test(self, fit, values):
        """The error for boxes that were left out, and how much larger it is than it
        should be."""
        errors, expected = np.empty((2, len(values)))
        for group in np.unique(self._groups):
            out = self._groups == group
            part = fit.refit(~out)
            guess, expected[out] = part.predict(fit.inputs[out])
            errors[out] = guess - values[out]
        factor = np.sqrt(np.mean((errors / expected) ** 2))
        return np.sqrt(np.mean(errors**2)), max(factor, 1.0)

    def run(self, material):
        values, known = self._read(material)
        fields = {}
        for name in QUANTITIES:
            guess, error = self._predict(name, values, self.site_density)
            if name != "texture":
                guess = np.exp(guess)
                error = guess * error
            for label, each in ((name, guess), (f"{name}_error", error)):
                fields[f"grain_{label}"] = np.full(material.num_points, np.nan)
                fields[f"grain_{label}"][known] = each
        margin = 0.1 * (self._range[1] - self._range[0])
        is_like = np.all(
            (values >= self._range[0] - margin) & (values <= self._range[1] + margin),
            axis=1,
        )
        is_like &= self._get_distances(values) <= self._limit
        fields["is_like_boxes"] = np.zeros(material.num_points, dtype=int)
        fields["is_like_boxes"][known] = is_like
        fields["grain_site_density"] = np.where(known, self.site_density, np.nan)
        if known.any() and not is_like.all():
            warnings.warn(
                f"At {np.mean(~is_like):.0%} of the points the conditions are outside "
                "those of the boxes. They have 0 in the field is_like_boxes. Add boxes at "
                "the spots of next_spots.",
                stacklevel=3,
            )
        return material.create_fields(fields)

    def find_site_density(self, material, width, where=None):
        """
        The site density with which the maps have a measured width of grains.

        Parameters
        ----------
        material : Material
            The part in which it was measured, with the fields of ``ThermalMap``.
        width : float
            Mean distance in m between grain boundaries along lines across the build
            direction.
        where : array_like of bool, optional
            The points of the part where it was measured. By default, all.

        Returns
        -------
        float
            In 1/m^3, for the parameter ``site_density``.
        """
        values, known = self._read(material)
        if where is not None:
            values = values[np.asarray(where, dtype=bool)[known]]
        if not len(values):
            raise ValueError("No point there has known conditions.")
        values = values[:: 1 + len(values) // 5000]
        low, high = self._table["site_density"].agg(["min", "max"])
        densities = np.geomspace(low, high, 41)
        # As many boundaries as in all points together
        widths = [
            1 / np.mean(np.exp(-self._predict("width", values, density)[0]))
            for density in densities
        ]
        if not min(widths) <= width <= max(widths):
            raise ValueError(
                f"The boxes only have widths from {min(widths) * 1e6:.3g} to "
                f"{max(widths) * 1e6:.3g} um there."
            )
        steps = np.diff(widths)
        if not (np.all(steps < 0) or np.all(steps > 0)):
            raise ValueError(
                "The width does not only rise or only fall with the site density, so more "
                "than one density can give it."
            )
        order = np.argsort(widths)
        return float(
            np.exp(np.interp(np.log(width), np.log(widths)[order], np.log(densities)[order]))
        )  # fmt: skip

    def next_spots(self, material, number=1, width=280e-6, layers=(4, 4, 3), seed=0):
        """
        The spots of a part at which more boxes would help the maps most.

        Each is the one after which the errors of the maps are smallest on average over
        the part, in all three quantities, with the ones before it already there. The
        errors are those of the ``linear`` form for all quantities, so that the boxes also
        cover conditions that the maps do not depend on so far. The boxes do not overlap.

        Parameters
        ----------
        material : Material
            The part with the fields of ``ThermalMap``.
        number : int, default 1
            How many spots.
        width : float, default 280e-6
            Width of the boxes in m.
        layers : tuple of int, default (4, 4, 3)
            Layers of the boxes, as for ``simulate_heat``.
        seed : int, default 0
            Of the points of the part that are looked at, if it has many.

        Returns
        -------
        ndarray, shape (number, 3)
            Positions in m.
        """
        values, known = self._read(material)
        positions = np.asarray(material.extract(["x", "y", "z"]), dtype=float)[known]
        has_room = np.flatnonzero(_have_room(material, positions, layers))
        if len(has_room) < number:
            raise ValueError("Too few points have room for the layers of a box.")
        random = np.random.default_rng(seed)
        spots = random.permutation(has_room)[: max(400, number)]
        others = random.permutation(len(values))[:600]
        inputs = [self._fill("linear", values[ids]) for ids in (spots, others)]
        gains = []
        for name in QUANTITIES:
            known = _transform(name, self._table[name].to_numpy(dtype=float))
            table = self._get_inputs(self._table, "linear")
            fit = _Fit(table, known, self._boxes, "linear")
            gains.append(fit.get_covariances(*inputs))
        chosen = []
        is_free = np.ones(len(spots), dtype=bool)
        size = np.array([width, width, sum(layers) * material.spacing[2]])
        for _ in range(number):
            if not is_free.any():
                raise ValueError(f"There is only room for {len(chosen)} boxes.")
            total = 0
            for between, across, own in gains:
                gain = across**2 / (np.diag(between) + own)[:, None]
                total = total + gain.mean(axis=1)
            best = int(np.argmax(np.where(is_free, total, -np.inf)))
            chosen.append(best)
            apart = np.abs(positions[spots] - positions[spots[best]])
            is_free &= np.any(apart > size * (1 - 1e-9), axis=1)
            for n, (between, across, own) in enumerate(gains):
                share = between[:, best] / (between[best, best] + own)
                gains[n] = (
                    between - np.outer(share, between[best]),
                    across - np.outer(share, across[best]),
                    own,
                )
        return positions[spots[chosen]]

    def _read(self, material):
        """The conditions where they are known, and where that is."""
        conditions = get_conditions(material, layers=self._layers)
        values = np.column_stack([conditions[label] for label in CONDITIONS])
        known = np.isfinite(values).all(axis=1)
        return values[known], known

    def _fill(self, form, values, site_density=None):
        """The inputs of a form for some conditions."""
        density = self.site_density if site_density is None else site_density
        table = dict(zip(CONDITIONS, values.T))
        table[_DENSITY] = np.full(len(values), np.log10(density))
        return self._get_inputs(table, form)

    def _predict(self, name, values, site_density):
        fit = self._fits[name]
        guess, error = np.empty((2, len(values)))
        for start in range(0, len(values), 20000):
            part = slice(start, start + 20000)
            guess[part], error[part] = fit.predict(
                self._fill(self.forms[name], values[part], site_density)
            )
        return guess, error * fit.factor


def _transform(name, values):
    return values if name == "texture" else np.log(values)


def _find_used(inputs):
    """The inputs that are not the same everywhere, which would tell nothing."""
    return np.ptp(inputs, axis=0) > 1e-9 * np.maximum(np.abs(inputs).max(axis=0), 1)


class _Fit:
    """
    A linear trend, for some forms with a smooth function on top, and an error for each
    box and for each row, all as one Gaussian process.

    Its settings are the logarithms of the size of the smooth part, the lengths over which
    it changes for each input, and the sizes of the two errors. All are in units of the
    spread of the data. The most likely ones are used, with a weak preference for a smooth
    part that changes slowly.
    """

    # Variance of the coefficients of the trend beforehand: hardly any limit
    _LOOSE = 100.0

    def __init__(self, inputs, values, boxes, form):
        self.inputs, self.values, self.boxes, self.form = inputs, values, boxes, form
        self._used = _find_used(inputs)
        self._middle, self._spread = inputs.mean(axis=0), inputs.std(axis=0)
        self._level, self._size = values.mean(), max(values.std(), 1e-12)
        self.factor = 1.0
        self._x = self._scale(inputs)
        self._y = (values - self._level) / self._size
        count = self._x.shape[1] if form == "smooth" else 0
        self._middles = np.array([-0.5] * bool(count) + [1.1] * count + [-1.0, -1.0])
        limits = [(-5, 2)] * bool(count) + [(-1, 5)] * count + [(-5, 1), (-4, 1)]
        starts = [self._middles]
        if count:
            starts += [
                np.array([-2.0] + [2.0] * count + [-1.0, -1.5]),
                np.array([0.0] + [0.3] * count + [-1.5, -1.5]),
            ]
        results = [
            minimize(self._get_cost, each, method="L-BFGS-B", bounds=limits)
            for each in starts
        ]
        self._settings = min(results, key=lambda result: result.fun).x
        self._factor = cho_factor(self._get_matrix(self._settings), lower=True)
        self._weights = cho_solve(self._factor, self._y)

    def refit(self, chosen):
        """The same form for some of the rows."""
        inputs, values = self.inputs[chosen], self.values[chosen]
        return _Fit(inputs, values, self.boxes[chosen], self.form)

    def _scale(self, inputs):
        used = self._used
        return (inputs[:, used] - self._middle[used]) / self._spread[used]

    def _get_shared(self, a, b, settings):
        """How the values at two sets of points vary together, without the errors."""
        shared = self._LOOSE * (1 + a @ b.T)
        if self.form == "smooth":
            lengths = np.exp(settings[1:-2])
            a, b = a / lengths, b / lengths
            apart = np.sum(a**2, axis=1)[:, None] + np.sum(b**2, axis=1) - 2 * a @ b.T
            shared += np.exp(2 * settings[0] - 0.5 * np.maximum(apart, 0))
        return shared

    def _get_matrix(self, settings):
        matrix = self._get_shared(self._x, self._x, settings)
        matrix += np.exp(2 * settings[-2]) * (self.boxes[:, None] == self.boxes)
        matrix[np.diag_indices_from(matrix)] += np.exp(2 * settings[-1])
        return matrix

    def _get_cost(self, settings):
        try:
            factor = cho_factor(self._get_matrix(settings), lower=True)
        except np.linalg.LinAlgError:
            return 1e9
        cost = 0.5 * self._y @ cho_solve(factor, self._y)
        cost += np.sum(np.log(np.diag(factor[0])))
        return cost + 0.5 * np.sum((settings - self._middles) ** 2)

    def _get_own(self):
        """Variance of what only one box and one row have."""
        return np.sum(np.exp(2 * self._settings[-2:]))

    def predict(self, inputs):
        """The values at new places, and their errors."""
        x = self._scale(inputs)
        shared = self._get_shared(x, self._x, self._settings)
        variance = self._LOOSE * (1 + np.sum(x**2, axis=1)) + self._get_own()
        if self.form == "smooth":
            variance += np.exp(2 * self._settings[0])
        variance -= np.sum(shared * cho_solve(self._factor, shared.T).T, axis=1)
        guess = self._level + self._size * (shared @ self._weights)
        return guess, self._size * np.sqrt(np.maximum(variance, 1e-12))

    def get_covariances(self, spots, others):
        """How the errors vary together among spots, and between them and other places, and
        the variance that only a box has. In units of the spread of the data."""
        a, b = self._scale(spots), self._scale(others)
        known = self._get_shared(a, self._x, self._settings)
        share = cho_solve(self._factor, known.T)
        between = self._get_shared(a, a, self._settings) - known @ share
        across = self._get_shared(b, a, self._settings)
        across -= self._get_shared(b, self._x, self._settings) @ share
        return between, across.T, self._get_own()

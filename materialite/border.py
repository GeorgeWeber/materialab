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

"""
Calculate a small window of a large material, and get the answer that a calculation
of the whole material would give there.

A window needs some of the material around it, its border. Write M for the whole
material, f for a model, and crop(M, w) for the part of M in window w. A border m is
wide enough when

    crop(f(M), w) = crop(f(crop(M, w + m)), w)

``find_border`` measures the smallest such m for any model, without ever running the
whole material, and ``Bordered`` uses it.

Why the whole material is not needed: with keyed random numbers (``KeyedRandom``) the
luck beyond the border is independent of the luck within it. A material with the same
luck within the border and any other luck beyond it is therefore exactly as likely as
the true one, and the average difference between the window calculated alone and the
window calculated inside such a stand-in is the average error of the window.

It also gives a limit. If two stand-ins differ from each other at a fraction g of the
points, on average, then any method that uses only the material within the border is
wrong at g/2 of the points or more, because it cannot agree with both.
"""

from dataclasses import dataclass

import numpy as np
from materialite.material import Material
from materialite.models import Model


class Bordered(Model):
    """
    Run a model on a material plus a border, and return only the material.

    Parameters
    ----------
    model : callable
        Takes a Material and returns a Material with the same points.
    border : int or array-like
        Points to add on every side, or one number each for x, y, and z, or an array
        with shape (3, 2) for the low and high sides of x, y, and z.
    """

    def __init__(self, model, border):
        self.model = model
        self.border = _get_sides(border)

    def run(self, material):
        bordered = add_border(material, self.border)
        result = self.model(bordered)
        if not _is_same_grid(result, bordered):
            raise ValueError(
                "The model did not return a material with the points it was given, so the border cannot be removed. Crop or resample the result afterwards, not in the model."
            )
        low = self.border[:, 0]
        ranges = zip(low, low + material.dimensions - 1)
        return result.crop_by_id(**dict(zip("xyz", ranges)))


@dataclass
class BorderSearch:
    """
    Result of ``find_border``. Print it for a summary in words.

    Attributes
    ----------
    border : int or None
        Width of the border in points, or None if no border was wide enough.
    errors : dict
        For each border that was tried, the difference in each window.
    check : array or None
        Differences for `border` in new windows that had no part in choosing it.
    limit : float or None
        If no border was wide enough: the least average error of any method that
        uses only the material within the widest border.
    message : str
        What was found, and why.
    labels : list of str
        Fields that were compared. The border may be too narrow for other fields.
    """

    border: int | None
    errors: dict
    check: np.ndarray | None
    limit: float | None
    message: str
    labels: list

    def __str__(self):
        return self.message


def find_border(
    model,
    window,
    label,
    relative_tolerance=0.0,
    first_border=2,
    max_border=32,
    num_windows=4,
    num_checks=20,
    sides=1,
    compare=None,
    seed_label="seed",
    verbose=False,
):
    """
    Find how much of the surrounding material a window needs.

    The model can be anything that takes a Material and returns a Material, such as a
    Materialite model or a function that runs several of them. It has to create its
    fields from the coordinates and the field of seeds, so that it can also create
    the material around the window.

    Parameters
    ----------
    model : callable
        Takes a Material and returns a Material with the same points.
    window : Material
        The part of interest. Any fields must be uniform, so that they can be
        continued outside.
    label : str or list of str
        Field or fields of the result to compare. The border is wide enough for all
        of them, but maybe not for other fields.
    relative_tolerance : float, default 0.0
        Largest difference to accept in any window, as a fraction and not in the units
        of the field. See `compare`. The default asks for the same value at every
        point.
    first_border, max_border : int
        Smallest and largest border to try, in points.
    num_windows : int, default 4
        Number of windows, each with its own luck, used to choose the border.
    num_checks : int, default 20
        Number of new windows used to check the border. If any of them has a larger
        difference than the relative_tolerance, a wider border is checked in new windows.
    sides : int or array-like, default 1
        Relative width of the border on each side, in any form that ``Bordered``
        takes. For example, [1, 1, 0] adds no border along z.
    compare : callable, optional
        Function of the two sets of values that returns their difference. The default
        is the fraction of points that differ for integers (such as grain IDs), and
        otherwise the average size of the difference divided by the average size of
        the values. Single points can differ by more than this average.
    seed_label : str, default "seed"
        Name of the field of seeds.
    verbose : bool, default False
        If True, print the average difference for each border when it is known.

    Returns
    -------
    BorderSearch

    Notes
    -----
    No difference in n windows is not proof that there never is one. It means, with
    95% confidence, that less than about 3 in n such windows have a difference. Use
    more checks, or a wider border, where that matters.

    Examples
    --------
    >>> def grains(material):
    ...     material = material.run(VoronoiGrains(grain_size=5))
    ...     return material.run(GrainCoarseningModel(sweeps=20))
    >>> window = Material([16, 16, 16]).create_uniform_field("seed", 1)
    >>> search = find_border(grains, window, "grain")
    >>> print(search)
    >>> material = window.run(Bordered(grains, search.border))
    """
    if compare is None and relative_tolerance >= 1:
        raise ValueError(
            "relative_tolerance is a fraction, such as 0.01 for 1%, and is not in the units of the field."
        )
    sides = _get_sides(sides)
    seeds = _new_seeds(window, seed_label)
    names = " and ".join(_to_list(label))

    def run(material, border):
        # Calculate the window inside a material that has the given border
        result = material.run(Bordered(model, border * sides))
        return _get_values(result, label)

    # Widen: a window with twice the border stands in for the whole material
    windows = [
        window.create_uniform_field(seed_label, next(seeds)) for _ in range(num_windows)
    ]
    errors = {}

    def record(border, answers, references):
        errors[border] = np.array(
            [_compare(*a, compare) for a in zip(answers, references)]
        )
        if verbose:
            print(f"border {border}: difference {errors[border].mean():.2g}")

    border, answers = first_border, [run(w, first_border) for w in windows]
    while True:
        wider = [run(w, 2 * border) for w in windows]
        record(border, answers, wider)
        if errors[border].max() <= relative_tolerance or 2 * border > max_border:
            break
        border, answers = 2 * border, wider

    # Narrow: every smaller border can be compared with the same answers
    low, high = border // 2 if border > first_border else -1, border
    while errors[border].max() <= relative_tolerance and high - low > 1:
        middle = (low + high) // 2
        record(middle, [run(w, middle) for w in windows], wider)
        if errors[middle].max() <= relative_tolerance:
            high = middle
        else:
            low = middle
    errors = dict(sorted(errors.items()))

    # Check in new windows, and add to the border if they find something
    found = errors[border].max() <= relative_tolerance
    border = high
    while found and border <= max_border:
        check = check_border(
            model,
            window.create_uniform_field(seed_label, next(seeds)),
            label,
            border,
            num_checks,
            sides,
            compare,
            seed_label,
        )
        if check.max() <= relative_tolerance:
            message = f"A border of {border} points is wide enough for {names}. In {num_checks} new windows of {window.num_points} points, the {_describe(compare)} is {_format(check.max(), compare)} at most. Larger differences in fewer than about {1 - 0.05 ** (1 / num_checks):.0%} of windows could have been missed. Use a larger num_checks to find them."
            return BorderSearch(border, errors, check, None, message, _to_list(label))
        errors[border] = np.append(errors.get(border, []), check)
        border += max(1, border // 8)

    return _explain_failure(
        model,
        windows,
        label,
        relative_tolerance,
        errors,
        sides,
        compare,
        seeds,
        seed_label,
    )


def check_border(
    model,
    window,
    label,
    border,
    num_windows=4,
    sides=1,
    compare=None,
    seed_label="seed",
):
    """
    Measure the error that a border leaves, in new windows.

    Each window is calculated alone and inside a stand-in for the whole material,
    which has the same luck within the border and other luck beyond it. The average
    difference is an unbiased estimate of the average error compared with a whole
    material of the size of the stand-in, which has twice the border (and at least one
    more point than the border).

    The parameters are those of ``find_border``.

    Returns
    -------
    numpy.ndarray, shape (num_windows,)
        The difference in each window.
    """
    sides = _get_sides(sides)
    seeds = _new_seeds(window, seed_label)
    errors = []
    for _ in range(num_windows):
        window = window.create_uniform_field(seed_label, next(seeds))
        alone = _get_values(window.run(Bordered(model, border * sides)), label)
        stand_in = _run_stand_in(
            model, window, label, border, sides, next(seeds), seed_label
        )
        errors.append(_compare(alone, stand_in, compare))
    return np.array(errors)


def add_border(material, border):
    """
    Add points around a material, and continue its uniform fields into them.

    Parameters
    ----------
    material : Material
        Material whose fields, other than its coordinates, are all uniform.
    border : int or array-like
        Number of points to add, in any form that ``Bordered`` takes.

    Returns
    -------
    Material
    """
    border = _get_sides(border)
    result = Material(
        dimensions=material.dimensions + border.sum(axis=1),
        origin=material.origin - border[:, 0] * material.spacing,
        spacing=material.spacing,
    )
    fields = material.get_fields()
    for label in fields.columns.difference(result.get_fields().columns):
        if fields[label].nunique() != 1:
            raise ValueError(
                f"The field {label} is not uniform, so its values outside the material are unknown. Create it in the model instead."
            )
        result = result.create_uniform_field(label, fields[label].iloc[0])
    return result


def _run_stand_in(model, window, label, border, sides, outer_seed, seed_label):
    extra = max(border, 1) * sides

    def run_with_other_luck_outside(material):
        ids = material.extract(["x_id", "y_id", "z_id"])
        last = material.dimensions - 1 - extra[:, 1]
        is_inside = np.all((ids >= extra[:, 0]) & (ids <= last), axis=1)
        seeds = np.where(is_inside, material.extract(seed_label), outer_seed)
        return model(material.create_fields({seed_label: seeds}))

    whole = Bordered(run_with_other_luck_outside, border * sides + extra)
    return _get_values(window.run(whole), label)


def _explain_failure(
    model, windows, label, relative_tolerance, errors, sides, compare, seeds, seed_label
):
    border = max(errors)
    error = errors[border].mean()
    window = windows[0]
    alone = [
        _get_values(window.run(Bordered(model, border * sides)), label)
        for _ in range(2)
    ]
    labels = _to_list(label)
    if _compare(*alone, compare) > 0.1 * error:
        message = "No border works, because the model gives different answers for the same material. Key its random numbers to place (see KeyedRandom)."
        return BorderSearch(None, errors, None, None, message, labels)

    pairs = [
        [
            _run_stand_in(model, w, label, border, sides, next(seeds), seed_label)
            for _ in range(2)
        ]
        for w in windows
    ]
    between_stand_ins = np.mean([_compare(*pair, compare) for pair in pairs])
    limit = between_stand_ins / 2
    message = f"No border up to {border} points is wide enough for {' and '.join(labels)}. At {border} points, the {_describe(compare)} is still {_format(error, compare)}, and {_format(errors[border].max(), compare)} in the worst window"
    rate = _get_rate(errors)
    if rate > 0.25 and relative_tolerance > 0:
        needed = border * (errors[border].max() / relative_tolerance) ** (1 / rate)
        message += f". It is falling. If it keeps falling at this rate, a border of about {needed:.2g} points would reach {_format(relative_tolerance, compare)}."
    elif rate > 0.25:
        message += ". It is falling. Try a larger max_border, or accept a small difference with relative_tolerance."
    elif between_stand_ins < 0.1 * error:
        message += f", but only {_format(between_stand_ins, compare)} when the size of the box stays the same. The answer depends on the box and not on the material around the window. Look for random numbers that are not keyed to place, and for totals that should be per point."
    else:
        message += f", and a wider border has stopped helping. The model does not forget what is far away. Any method that uses only this much of the surroundings is wrong by at least {_format(limit, compare)} on average."
    if between_stand_ins >= 0.1 * error and _is_changed_everywhere(pairs):
        message += f" Changing only the material more than {border} points away changed the whole window, so a step uses the whole volume, such as a mean, a maximum, or a stress solver."
    return BorderSearch(None, errors, None, limit, message, labels)


def _is_changed_everywhere(pairs):
    # A change far away reaches the whole window at once, in at least one of the pairs
    changed = []
    for fields, references in pairs:
        for values, reference in zip(fields, references):
            values, reference = [v.reshape(len(v), -1) for v in (values, reference)]
            change = np.not_equal(values, reference)
            if np.issubdtype(reference.dtype, np.floating):
                change = np.abs(values - reference) > 1.0e-10 * np.abs(reference).max()
            changed.append(change.any(axis=1).mean())
    return max(changed) > 0.9


def _get_rate(errors):
    # Exponent p of a power law, error = c * border^-p, through the widest two borders
    borders = sorted(errors)[-2:]
    if len(borders) < 2:
        return np.inf
    means = [max(errors[b].mean(), 1.0e-300) for b in borders]
    return np.log(means[0] / means[1]) / np.log(borders[1] / borders[0])


def _get_sides(border):
    border = np.asarray(border)
    border = border[:, np.newaxis] if border.shape == (3,) else border
    return np.broadcast_to(border, (3, 2))


def _new_seeds(window, seed_label):
    # The first seed is that of the window itself
    has_seed = seed_label in window.get_fields()
    seed = int(window.extract(seed_label)[0]) if has_seed else 0
    yield seed
    rng = np.random.default_rng(abs(seed))
    while True:
        yield int(rng.integers(2**62))


def _is_same_grid(result, material):
    if not isinstance(result, Material):
        raise TypeError(
            f"The model returned {type(result).__name__}. It has to return a Material."
        )
    return np.array_equal(result.dimensions, material.dimensions) and np.allclose(
        result.min_corner,
        material.min_corner,
        rtol=0,
        atol=1.0e-3 * material.spacing.max(),
    )


def _describe(compare):
    if compare is None:
        return "average difference (of points for integers, and of the average size of the values otherwise)"
    return "difference"


def _format(difference, compare):
    return f"{100 * difference:.2g}%" if compare is None else f"{difference:.2g}"


def _to_list(label):
    return [label] if isinstance(label, str) else list(label)


def _get_values(material, label):
    return [_get_components(material, k) for k in _to_list(label)]


def _get_components(material, label):
    values = material.extract(label)
    values = getattr(values, "rotation_matrix", values)
    return np.asarray(getattr(values, "components", values))


def _compare(fields, references, compare=None):
    # The largest difference of any field
    compare = compare or _compare_field
    return max(compare(*values) for values in zip(fields, references))


def _compare_field(values, reference):
    if not np.issubdtype(reference.dtype, np.floating):
        is_different = values != reference
        return np.mean(is_different.reshape(len(reference), -1).any(axis=1))
    difference = (values - reference).reshape(len(reference), -1)
    size = np.linalg.norm(reference.reshape(len(reference), -1), axis=1).mean()
    difference = np.linalg.norm(difference, axis=1).mean()
    # Differences this small are only rounding
    return 0.0 if difference < 1.0e-12 * size else difference / max(size, 1.0e-300)

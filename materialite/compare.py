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
Do two groups of Materials differ, or are they two samples of the same thing?

Two simulations of the same process never give the same grains, and grain numbers mean
nothing. So ``compare_materials`` describes each sample by averages that don't depend on where
things are, and then asks whether the two groups differ more than samples within a group do.

For every field, it needs one thing: how different two points are. For a field of regions
(e.g., grains), they are in the same region or not. For a field of values (e.g., stress), it is
the size of the difference. The average over all pairs of points at a given distance and
direction describes the pattern of a field: sizes, shapes, directions, and arrangement. The
average product of two such differences describes how two fields are linked.

Whether groups differ is decided by shuffling (a permutation test): if they are the same, it
doesn't matter which sample belongs to which group. This makes no assumption about how the
averages are distributed. Two ways to measure the distance between groups are combined:
the energy distance [1] and Hotelling's distance with shrinkage [2]. The most significant one
counts, compared with the most significant one after each shuffle [3].

What it can't see: anything that only differs when three or more points are compared at once,
such as grains that get wider in +z and grains that get wider in -z.

[1]: G.J. Szekely, M.L. Rizzo. Energy statistics: A class of statistics based on distances.
     Journal of Statistical Planning and Inference, 2013, 143(8):1249-1272.
[2]: L.S. Chen, D. Paul, R.L. Prentice, P. Wang. A regularized Hotelling's T2 test for pathway
     analysis in proteomic studies. Journal of the American Statistical Association, 2011,
     106(496):1345-1360.
[3]: P.H. Westfall, S.S. Young. Resampling-based multiple testing. Wiley, 1993.
"""

from dataclasses import dataclass
from itertools import combinations, product
from math import comb

import numpy as np
from materialite.material import Material
from materialite.tensor import Orientation

# One of each pair of opposite directions to the 26 nearest neighbors
_DIRECTIONS = [d for d in product((0, 1, -1), repeat=3) if d > (0, 0, 0)]
_STEPS = (1, 2, 3, 5, 8)
_QUANTILES = (0.01, 0.1, 0.9, 0.99)
_SHRINKAGE = 0.1


def compare_materials(
    first,
    second,
    values=(),
    regions=(),
    block=None,
    significance=0.01,
    num_shuffles=10000,
    rng=None,
):
    """
    Test whether two groups of Materials differ by more than chance.

    Parameters
    ----------
    first, second : Material or list of Material
        Samples of each group, such as runs with different seeds. All need the same dimensions
        and spacing. Use about 10 samples per group: with 5, only large differences can reach
        p < 0.01. One sample can be compared with many, such as one measurement with 150
        simulations. With ``block``, a single Material is cut into blocks, which are its samples.
    values : str or list of str
        Fields whose values mean something, such as stress, temperature, or a phase fraction.
        Tensors are compared component by component, in the axes of the Material.
    regions : str or list of str
        Fields whose values are only names, such as grain numbers.
    block : int or list of int, optional
        Number of points per side of a block, if a group is a single Material. Neighboring
        blocks share grains, so they aren't independent: with blocks 3 to 5 grains wide, wrong
        answers were up to 3 times as common as ``significance``. Separate runs are better.
    significance : float, default 0.01
        If the groups are the same, the chance to call them different anyway.
    num_shuffles : int, default 10000
        More shuffles can show smaller p-values.
    rng : numpy.random.Generator, optional
        Random number generator for the shuffles. The default always gives the same answer.

    Returns
    -------
    Comparison
        Print it to read the answer, or use ``different`` and ``p_value``.
    """
    values = [values] if isinstance(values, str) else list(values)
    regions = [regions] if isinstance(regions, str) else list(regions)
    if not values and not regions:
        raise ValueError("Give at least one field to compare, in values or regions")
    rng = np.random.default_rng(0) if rng is None else rng

    groups = [_read_samples(g, values + regions, block) for g in (first, second)]
    num_samples = [len(g) for g in groups]
    smallest_p_value = 1.0 / min(comb(sum(num_samples), num_samples[0]), num_shuffles)
    if smallest_p_value >= significance:
        raise ValueError(
            f"With {num_samples[0]} and {num_samples[1]} samples and {num_shuffles} shuffles, p can't be below "
            f"{smallest_p_value:.2g}, so no difference would ever be found. Use more samples, "
            "or give a block size to cut a single Material into blocks"
        )
    _check_grids(groups)
    numbers = [[_describe(s.fields, values, regions) for s in g] for g in groups]
    aspects = {}
    for aspect in numbers[0][0]:
        x, y = (np.array([list(s[aspect].values()) for s in g]) for g in numbers)
        aspects[aspect] = (list(numbers[0][0][aspect]), x[..., 0], y[..., 0], x[..., 1])

    weights = _shuffle(*num_samples, num_shuffles, rng)
    tests = {a: _test(np.vstack(aspects[a][1:3]), weights) for a in aspects}
    best = np.min([t for t in tests.values()], axis=0)
    p_values = {a: float(np.mean(best <= t[0] + 1.0e-12)) for a, t in tests.items()}
    results = {a: _explain(p_values[a], *aspects[a]) for a in aspects}
    return Comparison(min(p_values.values()), significance, num_samples, results)


@dataclass
class Aspect:
    """Result for one aspect of the Materials, such as the values or the pattern of a field."""

    p_value: float
    number: str  # the average that differs most, compared with its scatter
    first: float
    second: float
    scatter: float  # typical difference between two samples of the same group
    could_miss: float  # relative difference that could go unnoticed


@dataclass
class Comparison:
    p_value: float  # chance of a difference like this if the groups are the same
    significance: float
    num_samples: list
    aspects: dict

    @property
    def different(self):
        return self.p_value < self.significance

    def __str__(self):
        n, m = self.num_samples
        answer = "Different" if self.different else "No difference found"
        lines = [f"{answer} (p = {self.p_value:.2g}, {n} and {m} samples)"]
        width = max(len(a) for a in self.aspects)
        for name, aspect in self.aspects.items():
            if aspect.p_value < self.significance:
                text = f"{aspect.number}: {aspect.first:.4g} and {aspect.second:.4g}"
            else:
                text = f"no difference found, could miss one below about {aspect.could_miss:.0%}"
            lines.append(f"  {name:{width}s}  p = {aspect.p_value:<7.2g} {text}")
        return "\n".join(lines)


@dataclass
class _Sample:
    fields: dict  # arrays of shape (nx, ny, nz, number of components)
    spacing: np.ndarray


def _read_samples(group, labels, block):
    materials = [group] if isinstance(group, Material) else list(group)
    samples = []
    for material in materials:
        shape = tuple(int(n) for n in material.dimensions)
        fields = {n: _read_field(material, n).reshape(*shape, -1) for n in labels}
        samples.append(_Sample(fields, np.asarray(material.spacing, dtype=float)))
    if len(samples) == 1 and block is not None:
        return _cut(samples[0], block)
    return samples


def _read_field(material, label):
    field = material.extract(label)
    if isinstance(field, Orientation):
        raise ValueError(
            f"{label} is an orientation, which can't be compared yet, because symmetry gives a crystal several orientations"
        )
    array = np.asarray(getattr(field, "components", field))
    if array.dtype.kind == "f" and not np.all(np.isfinite(array)):
        raise ValueError(f"{label} has values that are not finite")
    return array


def _cut(sample, block):
    shape = next(iter(sample.fields.values())).shape[:3]
    block = np.minimum(np.broadcast_to(block, 3), shape)
    starts = product(*[range(0, n - b + 1, b) for n, b in zip(shape, block)])
    slices = [tuple(slice(i, i + b) for i, b in zip(s, block)) for s in starts]
    return [
        _Sample({k: v[s] for k, v in sample.fields.items()}, sample.spacing)
        for s in slices
    ]


def _check_grids(groups):
    first = groups[0][0]
    for sample in [s for g in groups for s in g]:
        for label, field in sample.fields.items():
            if field.shape != first.fields[label].shape:
                raise ValueError(
                    f"All samples need the same dimensions, but {label} has shapes {first.fields[label].shape} and {field.shape}"
                )
        if not np.allclose(sample.spacing, first.spacing):
            raise ValueError(
                f"All samples need the same spacing, not {first.spacing} and {sample.spacing}"
            )


def _describe(fields, values, regions):
    """Averages of one sample: {aspect: {name: (average, size to compare it with)}}."""
    aspects = {}
    size = {n: np.sqrt((fields[n] ** 2.0).sum(-1).mean()) or 1.0 for n in values}
    points = {n: fields[n].reshape(-1, fields[n].shape[-1]) for n in values}
    for n in values:
        out = aspects[f"values of {n}"] = {}
        names = _component_names(n, points[n].shape[1])
        for name, average in zip(names, points[n].mean(axis=0)):
            out[f"average {name}"] = (average, size[n])
        for name, spread in zip(names, points[n].std(axis=0)):
            out[f"spread of {name}"] = (spread, size[n])
        for q, row in zip(_QUANTILES, np.quantile(points[n], _QUANTILES, axis=0)):
            for name, value in zip(names, row):
                out[f"{q:.0%} of points have {name} below"] = (value, size[n])

    labels = [*regions, *values]
    for n in labels:
        aspects[f"pattern of {n}"] = {}
    for n, m in combinations(labels, 2):
        aspects[f"link of {n} and {m}"] = {}
    for n, m in combinations(values, 2):
        names = [_component_names(k, points[k].shape[1]) for k in (n, m)]
        aspects[f"link of {n} and {m}"].update(
            _covariances(points[n], points[m], *names, size[n] * size[m])
        )

    shape = np.array(next(iter(fields.values())).shape[:3])
    for direction, step in product(_DIRECTIONS, _STEPS):
        offset = np.array(direction) * step
        if np.any(np.abs(offset) > shape // 2):
            continue
        where = f"for points {step} apart along {list(direction)}"
        difference = {}
        for n in labels:
            a, b = _pairs(fields[n], offset)
            if n in values:
                difference[n] = np.sqrt(((a - b) ** 2.0).sum(axis=-1))
            else:
                difference[n] = np.any(a != b, axis=-1).astype(float)
            average = difference[n].mean()
            name = f"difference of {n}" if n in values else f"share in unlike {n}"
            aspects[f"pattern of {n}"][f"{name} {where}"] = (average, average)
        for n, m in combinations(labels, 2):
            average = (difference[n] * difference[m]).mean()
            aspects[f"link of {n} and {m}"][f"product of differences {where}"] = (
                average,
                average,
            )
    return {k: v for k, v in aspects.items() if v}


def _component_names(label, num_components):
    if num_components == 1:
        return [label]
    return [f"{label}[{i}]" for i in range(num_components)]


def _covariances(x, y, x_names, y_names, size):
    covariances = (x - x.mean(axis=0)).T @ (y - y.mean(axis=0)) / len(x)
    indices = product(range(x.shape[1]), range(y.shape[1]))
    return {
        f"covariance of {x_names[i]} and {y_names[j]}": (covariances[i, j], size)
        for i, j in indices
    }


def _pairs(field, offset):
    start = tuple(slice(max(0, -o), n - max(0, o)) for o, n in zip(offset, field.shape))
    end = tuple(slice(max(0, o), n - max(0, -o)) for o, n in zip(offset, field.shape))
    return field[start], field[end]


def _shuffle(n, m, num_shuffles, rng):
    """Weights that give the difference of the groups' averages. The first row isn't shuffled."""
    in_first = np.arange(n + m) < n
    shuffled = [in_first] + [rng.permutation(in_first) for _ in range(num_shuffles)]
    return np.where(shuffled, 1.0 / n, -1.0 / m)


def _test(numbers, weights):
    """P-value of each shuffle, for the more significant of two distances between the groups."""
    # Everything here treats all samples alike, which the test needs to be exact
    centered = numbers - numbers.mean(axis=0)
    scatter = centered.std(axis=0)
    varies = scatter > 1.0e-9 * np.maximum(np.abs(numbers).max(axis=0), 1.0e-300)
    if not np.any(varies):
        return np.ones(len(weights))
    x = centered[:, varies] / scatter[varies]
    products = x @ x.T
    squares = np.diag(products)
    distances = np.sqrt(np.maximum(squares[:, None] + squares - 2.0 * products, 0.0))
    energy = -np.einsum("si, ij, sj -> s", weights, distances, weights, optimize=True)

    # Distance after rescaling with (covariance + shrinkage), written with products of samples
    shrinkage = _SHRINKAGE * np.trace(products) / len(x)
    projected = weights @ products
    inverse = np.linalg.inv(products + shrinkage * np.eye(len(x)))
    hotelling = np.einsum("si, si -> s", projected, weights) - np.einsum(
        "si, ij, sj -> s", projected, inverse, projected, optimize=True
    )
    return np.minimum(_p_values(energy), _p_values(hotelling))


def _p_values(distances):
    tolerance = 1.0e-10 * np.abs(distances).max()
    position = np.searchsorted(np.sort(distances), distances - tolerance)
    return 1.0 - position / len(distances)


def _explain(p_value, names, x, y, sizes):
    difference = np.abs(x.mean(axis=0) - y.mean(axis=0))
    squares = len(x) * x.var(axis=0) + len(y) * y.var(axis=0)
    variance = squares / (len(x) + len(y) - 2)
    error = np.sqrt(variance * (1.0 / len(x) + 1.0 / len(y)))
    tiny = np.finfo(float).tiny
    size = np.maximum(np.abs(sizes).mean(axis=0), tiny)
    i = np.argmax(difference / np.maximum(error, 1.0e-12 * size))
    # Rough: a difference in one average is usually noticed from 4 standard errors
    could_miss = np.max(4.0 * error / size)
    return Aspect(
        p_value,
        names[i],
        float(x[:, i].mean()),
        float(y[:, i].mean()),
        float(np.sqrt(2.0 * variance[i])),
        float(could_miss),
    )

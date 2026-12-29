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


import warnings
from dataclasses import dataclass
from itertools import product

import numpy as np
import pyvista as pv
from materialite.luck import reroll
from materialite.material import Material
from materialite.tensor import Orientation
from scipy.stats import t as student_t


class Part:
    """
    A material too big to calculate, calculated only where it is cropped.

    Cropping the part gives the same Material as calculating all of it and then cropping
    the result.

    Parameters
    ----------
    shape : str or pyvista.PolyData, optional
        A closed surface, or a file with one, such as an STL. The default is a solid
        block without end.
    spacing : float, default 1
        Distance between points, in the units of the shape.
    seed : int, default 0
        Another seed gives another part, with other luck.

    Examples
    --------
    >>> def process(material):
    ...     material = material.create_voronoi(material.num_points / 125)
    ...     return material.assign_random_orientations()
    >>> part = Part("nozzle.stl", spacing=0.05).run(process)  # nothing is calculated yet
    >>> region = part.crop(x=[28, 29], y=[0, 1], z=[60, 61])  # an ordinary Material
    """

    def __init__(self, shape=None, spacing=1, seed=0):
        if shape is not None and not isinstance(shape, pv.PolyData):
            shape = pv.read(shape)
        if shape is not None and shape.n_open_edges:
            raise ValueError("The surface of the shape must be closed.")
        self.shape = shape
        self.spacing = spacing
        self.seed = seed
        self._steps = []

    def run(self, model, **kwargs):
        """Add a step, any function from Material to Material. It runs on each crop."""
        part = Part(self.shape, self.spacing, self.seed)
        part._steps = self._steps + [(model, kwargs)]
        return part

    def crop(self, x, y, z):
        """
        Calculate the points in these ranges, including both ends.

        The region is calculated with more and more of its surroundings, until what is
        added acts on every side of the calculated box, but no longer on the region. One
        more growth has to confirm that.

        A step that feels the whole box, such as a simulation of stress, raises an
        error. Crop first, then run it on the Material. Do the same with a step that uses
        the maximum of a field in the whole box, because that isn't always noticed.

        Parameters
        ----------
        x, y, z : tuple
            Coordinate ranges (min, max) for each direction.

        Returns
        -------
        Material
        """
        ends = np.array([x, y, z]) / self.spacing
        first = np.ceil(ends[:, 0] - 1e-6).astype(int)
        last = np.floor(ends[:, 1] + 1e-6).astype(int)
        share = np.mean(self._check_inside(first, last))
        if share == 0:
            raise ValueError(f"The region is outside the shape. {self._describe()}")
        if share < 1:
            warnings.warn(
                f"Only {share:.0%} of the region is inside the shape. The field 'inside' shows where."
            )
        if not self._steps:
            return self._calculate(first, last)

        border, times_same, settled = 4, 0, False
        box = self._calculate(first - border, last + border)
        for new_border in (6, 6, 9, 13, 19, 28, 42, 60):
            new_box = self._calculate(first - new_border, last + new_border)
            changes = _get_changes(box, _trim(new_box, new_border - border))
            changed = sum(changes.values())
            _check_that_steps_are_local(changes)
            if new_border == border:
                if np.any(changed):
                    raise ValueError(
                        "A step gives another result each time it runs. Its random numbers have to come from the luck of the points (see reroll)."
                    )
                continue
            is_same = not np.any(changed[(slice(border, -border),) * 3])
            times_same = times_same + 1 if is_same else 0
            box, border = new_box, new_border
            if settled and is_same:
                break
            settled = is_same and all(
                changed.take(side, axis).any() for axis in range(3) for side in (0, -1)
            )
        else:
            if times_same < 2:  # steps that don't look around never reach the sides
                raise ValueError(
                    f"The region still changes with a border of {border} points. Its grains may be much larger than the region. Or a step may depend on the size of the box, such as with a fixed number of grains, or use the same random numbers in any box."
                )
        return _trim(box, border)

    def sample(self, num_regions, size, seed=0):
        """
        Crop cubes at random places fully inside the shape, one after another.

        Parameters
        ----------
        num_regions : int
            Number of cubes. They can overlap.
        size : float
            Length of the sides.
        seed : int, default 0
            Another seed gives other places in the same part.

        Yields
        ------
        Material
        """
        for place in self._find_places(num_regions, size, seed):
            yield self.crop(*place)

    def measure(self, function, within=0.01, sizes=(8, 16, 32, 64), seed=0):
        """
        Measure a property of the part, with an error bar.

        The property is calculated for cubes at random places in the part, for more of
        them and for larger ones, until the error is small enough. The error covers

        - chance, because no two cubes have the same grains, and
        - the size of the cubes, because each is cut out of its surroundings. To see what
          that does, every cube is also calculated as eight blocks. The difference is
          taken to shrink with each further doubling of the size, up to the size of the
          part, as fast as it has been seen to shrink, but at most by half.

        So a maximum gets a large error, because it keeps growing with the size.

        The error does not cover the model, the spacing of the points, places too close to
        the surface for a cube, or something so rare that hardly any cube contains it.

        Parameters
        ----------
        function : callable
            Takes a Material and returns a number, or an array such as a curve.
        within : float, default 0.01
            Error to reach, as a fraction of the value, or of the largest one in an array.
        sizes : tuple of int, default (8, 16, 32, 64)
            Widths of the cubes to try, in points, each twice the one before.
        seed : int, default 0
            Another seed gives cubes at other places in the same part.

        Returns
        -------
        Measurement
            The property is within ``value`` +- ``error``, with 95% confidence.

        Examples
        --------
        >>> def get_stiffness(material):
        ...     material = material.run(pull)  # such as SmallStrainFFT
        ...     return material.extract("stress").cartesian[:, 2, 2].mean() / 0.001
        >>> print(part.measure(get_stiffness, within=0.02))  # doctest: +SKIP
        227.6 +- 4.1 (12 cubes, 16 points wide)
        """
        width = np.cbrt(self.shape.volume) / self.spacing if self.shape else 1e6
        sizes = [size for size in sizes if self._has_place(size)] or sizes[:1]
        effects = None
        for size in sizes:
            doublings_left = max(1, int(np.ceil(np.log2(width / size))))
            values, last_effects, effects = [], effects, []
            for region in self.sample(64, (size - 1) * self.spacing, [seed, size]):
                values.append(function(region))
                blocks = [function(block) for block in _cut_into_blocks(region)]
                effects.append(values[-1] - np.mean(blocks, axis=0))
                if not np.all(np.isfinite(effects[-1])):
                    raise ValueError(f"The property is not finite: {values[-1]}")
                if len(values) < 8:
                    continue
                value, chance, from_size = _estimate(
                    values, effects, last_effects, doublings_left
                )
                result = Measurement(value, chance + from_size, size, len(values))
                goal = within * np.max(np.abs(value))
                # If many cubes agree exactly, they are too small to hold what matters
                many_agree = len(np.unique(values, axis=0)) <= len(values) / 2
                is_last = size == sizes[-1]
                if np.max(result.error) <= goal and (is_last or not many_agree):
                    return result
                error_of_64 = chance * np.sqrt(len(values) / 64) + from_size
                if len(values) >= 16 and not is_last and np.max(error_of_64) > goal:
                    break  # more cubes of this size won't be enough
        reason = "more cubes are needed"
        if np.max(from_size) > goal / 2:
            reason = "it changes with the size of the cubes, as a maximum does"
        warnings.warn(f"The property is not known to within {within:.2g}: {reason}.")
        return result

    def _has_place(self, size):
        try:
            return bool(list(self._find_places(1, (size - 1) * self.spacing, 0)))
        except ValueError:
            return False

    def _find_places(self, num_regions, size, seed):
        rng = np.random.default_rng(seed)
        num_steps = int(np.floor(size / self.spacing + 1e-6))
        bounds = self.shape.bounds if self.shape else [0, 1e6 * self.spacing] * 3
        low, high = np.reshape(bounds, (3, 2)).T / self.spacing
        room = high - low - num_steps
        num_tries = 1000 if np.all(room > -1e-6) else 0
        for _ in range(num_regions):
            for _ in range(num_tries):
                first = np.round(low + rng.random(3) * room).astype(int)
                if np.all(self._check_inside(first, first + num_steps)):
                    break
            else:
                raise ValueError(f"No place for this cube. {self._describe()}")
            yield np.transpose([first, first + num_steps]) * self.spacing

    def _describe(self):
        bounds = np.round(self.shape.bounds, 3).tolist() if self.shape else "none"
        return f"Bounds of the shape (x, y, z): {bounds}. Spacing: {self.spacing}. Are they in the same units?"

    def _calculate(self, first, last):
        material = Material(
            dimensions=last - first + 1,
            spacing=[self.spacing] * 3,
            origin=first * self.spacing,
        )
        luck = reroll(0.0, self.seed)
        for axis, start in zip("xyz", first):
            luck = reroll(luck, material.extract(f"{axis}_id") + start)
        material = material.create_fields(
            {"luck": luck, "inside": self._check_inside(first, last)}
        )
        points = material.extract(["x", "y", "z"])
        for model, kwargs in self._steps:
            material = material.run(model, **kwargs)
        if not np.array_equal(material.extract(["x", "y", "z"]), points):
            raise ValueError("A step changed the points. Do that after cropping.")
        return material

    def _check_inside(self, first, last):
        dimensions = np.maximum(last - first + 1, 0)
        if not 1 < np.prod(dimensions, dtype=float) < 1e9:
            raise ValueError(f"The region has {dimensions} points. {self._describe()}")
        if self.shape is None:
            return True
        box = pv.ImageData(spacing=[self.spacing] * 3)
        box.extent = np.transpose([first, last]).ravel()
        mask = self.shape.voxelize_binary_mask(reference_volume=box)["mask"]
        return mask.reshape(last[::-1] - first[::-1] + 1).T.ravel().astype(bool)


@dataclass
class Measurement:
    """
    A property of a part: ``value`` +- ``error``, with 95% confidence.

    It comes from ``num_regions`` cubes, ``size`` points wide.
    """

    value: float
    error: float
    size: int
    num_regions: int

    def __str__(self):
        return f"{self.value:.4g} +- {self.error:.2g} ({self.num_regions} cubes, {self.size} points wide)"


def _estimate(values, effects, last_effects, doublings_left):
    """
    Get the value and the two parts of its error, from chance and from the size.

    The effects are what each cube gains by not being cut into blocks of half its size.
    The last effects are those of the cubes half as large.
    """
    effect, margin = _average(effects)
    ratio = np.ones_like(effect)
    if last_effects is not None:
        last_effect, last_margin = _average(last_effects)
        smallest = np.abs(last_effect) - last_margin
        largest = np.abs(effect) + margin
        np.divide(largest, smallest, out=ratio, where=smallest > 0)
    ratio = np.clip(ratio, 0.5, 1)
    left = sum(ratio**i for i in range(1, doublings_left + 1))
    # The truth is between the values as they are and the values with all that is left
    ends = [_average(values), _average(np.array(values) + left * np.array(effects))]
    low = np.min([value - margin for value, margin in ends], axis=0)
    high = np.max([value + margin for value, margin in ends], axis=0)
    from_size = np.abs(left * effect) / 2
    return (low + high) / 2, (high - low) / 2 - from_size, from_size


def _average(values):
    # With the margin for 95% confidence
    n = len(values)
    margin = student_t.ppf(0.975, n - 1) * np.std(values, axis=0, ddof=1) / np.sqrt(n)
    return np.mean(values, axis=0), margin


def _cut_into_blocks(region):
    half = region.dimensions[0] // 2
    for corner in product((0, half), repeat=3):
        yield region.crop_by_id(*[(i, i + half - 1) for i in corner])


def _trim(material, num_layers):
    return material.crop_by_id(
        *[(num_layers, n - 1 - num_layers) for n in material.dimensions]
    )


def _check_that_steps_are_local(changes):
    for label, change in changes.items():
        # The points of a new grain change together. With stress, each changes on its own
        if len(np.unique(change)) > 0.99 * change.size:
            raise ValueError(
                f"The field '{label}' changes at every point if the box around the region grows. A step feels the whole box, as a simulation of stress does. Crop first, then run it: part.crop(...).run(step)."
            )


def _get_changes(old, new):
    # Change of each field at each point, relative to the size of the field
    changes = {}
    for label in new.get_fields().columns:
        a, b = [_get_array(m, label).reshape(m.num_points, -1) for m in (old, new)]
        if b.dtype.kind == "f":
            a, b = [np.nan_to_num(v, posinf=0.0, neginf=0.0) for v in (a, b)]
            size = np.sqrt(np.mean(np.sum(b**2, axis=1))) or 1.0
            change = np.linalg.norm(a - b, axis=1) / size
            change[change < 1e-9] = 0.0  # rounding errors
        else:
            change = np.any(a != b, axis=1).astype(float)
        changes[label] = change.reshape(old.dimensions)
    return changes


def _get_array(material, label):
    field = material.extract(label)
    if isinstance(field, Orientation):
        return field.rotation_matrix
    return getattr(field, "components", field)

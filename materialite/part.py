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

import numpy as np
import pyvista as pv
from materialite.luck import reroll
from materialite.material import Material
from materialite.tensor import Orientation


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
        rng = np.random.default_rng(seed)
        num_steps = int(np.floor(size / self.spacing + 1e-6))
        bounds = self.shape.bounds if self.shape else [0, 1e6 * self.spacing] * 3
        low, high = np.reshape(bounds, (3, 2)).T / self.spacing
        high = np.maximum(high - num_steps, low)
        for _ in range(num_regions):
            for _ in range(1000):
                first = np.round(rng.uniform(low, high)).astype(int)
                if np.all(self._check_inside(first, first + num_steps)):
                    break
            else:
                raise ValueError(f"No place for this cube. {self._describe()}")
            yield self.crop(*np.transpose([first, first + num_steps]) * self.spacing)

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

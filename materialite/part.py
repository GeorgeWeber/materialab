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

    def crop(self, x, y, z, border=None, tolerance=1.0e-9):
        """
        Calculate the points in these ranges, including both ends.

        The region is calculated with more and more of its surroundings, until what is
        added acts on every side of the calculated box, but no longer on the region.

        Parameters
        ----------
        x, y, z : tuple
            Coordinate ranges (min, max) for each direction.
        border : int, optional
            Calculate only once, with this many points around the region.
        tolerance : float, default 1e-9
            Largest change of the region to accept: the root-mean-square change of each
            field over its root-mean-square value. A new label counts as a change of 1.

        Returns
        -------
        Material
        """
        ends = np.array([x, y, z]) / self.spacing
        first = np.ceil(ends[:, 0] - 1e-6).astype(int)
        last = np.floor(ends[:, 1] + 1e-6).astype(int)
        if not self._steps:
            border = 0
        if border is not None:
            return _trim(self._calculate(first - border, last + border), border)

        border, times_settled, last_changes = 4, 0, {}
        box = self._calculate(first - border, last + border)
        repeated = self._calculate(first - border, last + border)
        if any(np.any(v > tolerance) for v in _get_changes(box, repeated).values()):
            raise ValueError(
                "A step gives another result each time it runs. Its random numbers have to come from the luck of the points (see reroll)."
            )
        for new_border in (6, 9, 13, 19, 28, 42):
            new_box = self._calculate(first - new_border, last + new_border)
            changes = _get_changes(box, _trim(new_box, new_border - border))
            total = sum(changes.values())
            reaches_all_sides = all(
                np.any(total.take(side, axis) > tolerance)
                for axis in range(3)
                for side in (0, -1)
            )
            inner = (slice(border, -border),) * 3
            changes = {k: np.sqrt(np.mean(v[inner] ** 2)) for k, v in changes.items()}
            changes = {k: f"{v:.2g}" for k, v in changes.items() if v > tolerance}
            is_settled = not changes
            times_settled = times_settled + 1 if is_settled else 0
            last_changes = changes or last_changes
            box, border = new_box, new_border
            if is_settled and reaches_all_sides:
                return _trim(box, border)
        if times_settled >= 2:  # such as steps that don't look at the surroundings
            return _trim(box, border)
        raise ValueError(
            f"The region did not settle within a border of {border} points. Last changes: {last_changes}. Set tolerance if they are small enough. Otherwise, a step may depend on the whole box, such as on its mean, or use the same random numbers in any box."
        )

    def sample(self, num_regions, size, seed=0, **kwargs):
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
        **kwargs
            Passed to ``crop``.

        Yields
        ------
        Material
        """
        rng = np.random.default_rng(seed)
        solid = Part(self.shape, self.spacing)
        bounds = self.shape.bounds if self.shape else [0, 1e6 * self.spacing] * 3
        low, high = np.reshape(bounds, (3, 2)).T / self.spacing
        for _ in range(num_regions):
            for _ in range(1000):
                corner = np.round(rng.uniform(low, high - size / self.spacing))
                corner = corner * self.spacing
                place = np.column_stack([corner, corner + size])
                if np.all(solid.crop(*place).extract("inside")):
                    break
            else:
                raise ValueError("Found no place where the cube is inside the shape.")
            yield self.crop(*place, **kwargs)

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


def _get_changes(old, new):
    # Change of each field at each point, relative to the size of the field
    changes = {}
    for label in new.get_fields().columns:
        a, b = [_get_array(m, label).reshape(m.num_points, -1) for m in (old, new)]
        if b.dtype.kind == "f":
            a, b = [np.nan_to_num(v, posinf=0.0, neginf=0.0) for v in (a, b)]
            size = np.sqrt(np.mean(np.sum(b**2, axis=1))) or 1.0
            change = np.linalg.norm(a - b, axis=1) / size
        else:
            change = np.any(a != b, axis=1).astype(float)
        changes[label] = change.reshape(old.dimensions)
    return changes


def _get_array(material, label):
    field = material.extract(label)
    if isinstance(field, Orientation):
        return field.rotation_matrix
    return getattr(field, "components", field)

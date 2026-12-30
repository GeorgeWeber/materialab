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
    the result, or an error. See ``crop`` for the steps that this holds for.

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

        The region is calculated with more and more of its surroundings. In the field
        ``known``, steps such as create_voronoi and GrainCoarseningModel mark which points
        nothing outside the box can change. The region is ready when all of it is known,
        so it is exact. The same goes for steps that only look at each point by itself.

        Any other step, such as a filter that you wrote, is only checked: the region must
        stay the same in three larger boxes in a row. A step that feels the whole box
        raises an error this way, for example a simulation of stress. But the check can
        miss a step that uses one number from the whole box, such as the mean or the
        maximum of a field. In a test with 13 of these, about 1 in 20 crops was wrong
        without an error. Crop first, then run such a step on the Material.

        Point numbers such as ``z_id`` count from the corner of the box, not of the part.
        So a step with ``z_id < 8`` for a plate gives a wrong result without an error. Use
        the position instead: ``z < 0.4``.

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
            return self._calculate(first, last).remove_field("known")

        old, num_quiet = None, 0
        for i, border in enumerate((2, 7, 12, 19, 30, 43, 60)):
            # Each box has another center and other point numbers, also if these are
            # divided by 2, 3 or 4, so that a step that uses them doesn't go unnoticed
            extra = 3 * (i % 2)
            low, high = first - border, last + border + extra
            box = self._calculate(low, high)
            new = box.crop_by_id(
                *[(border, n - 1 - border - extra) for n in box.dimensions]
            )
            new.state["seed"] = self.seed
            if old is not None:
                if not np.allclose(
                    box.state["rates"],
                    old_box.state["rates"],
                    0,
                    1 / old_box.num_points,
                ):
                    raise ValueError(
                        "A step uses a fixed number of grains or flip attempts. It has to follow from the number of points, such as material.num_points / 125."
                    )
                changes = _get_changes(old, new)
                _check_that_steps_are_local(changes)
                if i == 1 and _get_changes(box, self._calculate(low, high)):
                    raise ValueError(
                        "A step gives another result each time it runs. Its random numbers have to come from the luck of the points (see reroll)."
                    )
                known = old.extract("known")
                is_quiet = not any(np.any(c[known]) for c in changes.values())
                num_quiet = num_quiet + 1 if is_quiet else 0
                if np.all(known) and num_quiet >= 3:
                    return new.remove_field("known")
            old_box, old = box, new
        raise ValueError(
            f"The region still depends on points more than {border} points away. Its grains may be much larger than the region, or grow for a long time. Or a step uses a number that depends on the box."
        )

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
        luck, positions = reroll(0.0, self.seed), {}
        for axis, start in zip("xyz", first):
            index = material.extract(f"{axis}_id") + start
            luck = reroll(luck, index)
            # Rounded in the same way in every box, also right at a limit such as z < 0.4
            positions[axis] = index * self.spacing
        # Steps that look at other points mark what may depend on points outside the box
        material = material.create_fields(
            positions
            | {
                "luck": luck,
                "inside": self._check_inside(first, last),
                "known": np.ones(material.num_points, dtype=bool),
            }
        )
        material.state = {"seed": self.seed, "rates": []}
        points = material.extract(["x", "y", "z"])
        for model, kwargs in self._steps:
            material = material.run(model, **kwargs)
        if not np.array_equal(material.extract(["x", "y", "z"]), points):
            raise ValueError("A step changed the points. Do that after cropping.")
        if "known" not in material.get_fields():
            raise ValueError("A step removed the field 'known'. Part needs it.")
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


def _check_that_steps_are_local(changes):
    for label, change in changes.items():
        # The points of a new grain change together. With stress, each changes on its own
        if len(np.unique(change)) > 0.99 * change.size:
            raise ValueError(
                f"The field '{label}' changes at every point if the box around the region grows. A step feels the whole box, as a simulation of stress does. Crop first, then run it: part.crop(...).run(step)."
            )


def _get_changes(old, new):
    # Change at each point of each field that changes, relative to the size of the field
    changes = {}
    for label in new.get_fields().columns.drop("known"):
        a, b = [_get_array(m, label).reshape(m.num_points, -1) for m in (old, new)]
        if b.dtype.kind == "f":
            a, b = [np.nan_to_num(v, posinf=0.0, neginf=0.0) for v in (a, b)]
            size = np.sqrt(np.mean(np.sum(b**2, axis=1))) or 1.0
            change = np.linalg.norm(a - b, axis=1) / size
            change[change < 1e-9] = 0.0  # rounding errors
        else:
            change = np.any(a != b, axis=1).astype(float)
        if np.any(change):
            changes[label] = change
    return changes


def _get_array(material, label):
    field = material.extract(label)
    if isinstance(field, Orientation):
        return field.rotation_matrix
    return getattr(field, "components", field)

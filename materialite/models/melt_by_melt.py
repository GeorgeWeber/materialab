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

"""Grow the grains of one melt after the other, each from what the ones before it left.

Hot Swap and the boxes of Core Sample both do this with ``SolidificationModel``.
"""

import copy
import re
import warnings

import numpy as np

from materialite.material import Material
from materialite.tensor import Orientation

_NUMBER = re.compile(r"\d+(?:\.\d+)?(?:e[+-]?\d+)?")


def grow_melt(
    model, grains, rotations, liquidus_time, cooling_rate, spacing, origin, seed=None
):
    """
    Grow the grains in a block with one melt and what is around it.

    Parameters
    ----------
    model : SolidificationModel
        Its labels and its ``seed`` are not used, and it is not changed.
    grains : ndarray of int, shape (nx, ny, nz)
        Which row of ``rotations`` each solid point has. Below 0 where there is nothing
        to grow from, such as powder and metal that is still liquid. That of a melted
        point is not used.
    rotations : ndarray, shape (n, 3, 3)
        The rotation matrices of all grains, also of those outside of the block.
    liquidus_time, cooling_rate : ndarray, shape (nx, ny, nz)
        As the fields of ``SolidificationConditions``. NaN where nothing melted.
    spacing : float
        In m.
    origin : array_like, shape (3,)
        Position in m of the first point of the block.
    seed : int, optional
        For nucleation.

    Returns
    -------
    froze : ndarray of bool, shape (nx, ny, nz)
        The melted points that a grain reached.
    grown : ndarray of int, shape (froze.sum(),)
        The grain of each of them.
    capture_time : ndarray, shape (froze.sum(),)
        When it reached them.
    new_rotations : ndarray, shape (m, 3, 3)
        Those of new grains, which are numbered on from the last row of ``rotations``.
    """
    melted = np.isfinite(liquidus_time)
    is_metal = grains >= 0
    # A table of the grains in the block is faster than an orientation for each point
    around = np.where(is_metal & ~melted, grains, 0)
    used, local = np.unique(around, return_inverse=True)
    material = Material(
        dimensions=list(melted.shape), spacing=[spacing] * 3, origin=origin
    )
    material = material.create_fields(
        {
            "grain": local.ravel(),
            "solid": np.where(is_metal | melted, 1.0, 0.0).ravel(),
            "liquidus_time": liquidus_time.ravel(),
            "cooling_rate": np.where(melted, cooling_rate, np.nan).ravel(),
        }
    ).create_regional_fields(
        "grain",
        {
            "grain": np.arange(len(used)),
            "orientation": Orientation(rotations[used], "p"),
        },
    )
    model = copy.copy(model)
    model.grain_label, model.orientation_label = "grain", "orientation"
    model.seed = seed
    new = model.run(material)
    table = new.extract_regional_field("grain")["orientation"].to_numpy()[len(used) :]
    new_rotations = np.empty((0, 3, 3))
    if len(table):
        new_rotations = np.array([orientation.rotation_matrix for orientation in table])
    numbers = np.append(used, len(rotations) + np.arange(len(table)))
    capture_time = new.fields["capture_time"].to_numpy()
    froze = melted.ravel() & np.isfinite(capture_time)
    grown = numbers[new.fields["grain"].to_numpy()[froze]]
    return froze.reshape(melted.shape), grown, capture_time[froze], new_rotations


class GatheredWarnings:
    """
    The warnings of many runs of a model, to show each kind of them once.

    The runs often say the same with other numbers. Run the model in a ``with`` block,
    as often as needed, and call ``show`` at the end.
    """

    def __init__(self):
        self._kinds = {}

    def __enter__(self):
        self._catcher = warnings.catch_warnings(record=True)
        self._caught = self._catcher.__enter__()
        warnings.simplefilter("always")

    def __exit__(self, *error):
        self._catcher.__exit__(*error)
        for warning in self._caught:
            kind = warning.category, _NUMBER.sub("", str(warning.message))
            self._kinds.setdefault(kind, []).append(warning)
        # They hold a module, which would keep the model from being copied or pickled
        del self._catcher, self._caught

    def show(self):
        """
        Give the worst warning of each kind, and forget them all.

        That is the one with the largest numbers, or with the smallest ones if the
        warning says that something is less than it should be.
        """
        gathered, self._kinds = self._kinds, {}
        for alike in gathered.values():
            is_low = "less than" in str(alike[0].message)
            worst = (min if is_low else max)(alike, key=_get_numbers)
            message = str(worst.message)
            if len(alike) > 1:
                message += (
                    f" (The model said this {len(alike)} times. This is the one with "
                    f"the {'smallest' if is_low else 'largest'} numbers.)"
                )
            # An empty registry, so that a second simulation says it again
            warnings.warn_explicit(
                message, worst.category, worst.filename, worst.lineno, registry={}
            )


def _get_numbers(warning):
    return [float(number) for number in _NUMBER.findall(str(warning.message))]

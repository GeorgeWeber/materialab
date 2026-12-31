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

"""Fields of tensors in which points with the same value share one tensor."""

import numpy as np


def share_elements(tensor, rows):
    """
    A field that gives each point one of the elements of a tensor or an ``Orientation``.

    A Material keeps a tensor field as one small object for each point. To make a
    million of them takes about a second and a few hundred MB. Where many points have the
    same value, such as those of a grain, one object is enough for all of them.
    ``Material`` does the same with the fields that belong to regions.

    The objects are read-only, because to write into one would change all points that
    share it. To change values, ``extract`` the field and create it again.

    Parameters
    ----------
    tensor : Tensor or Orientation
        The values, with one dimension.
    rows : array of int, shape (num_points,)
        Which of them each point has.

    Returns
    -------
    ndarray of object, shape (num_points,)
        For ``Material.create_fields``. ``Material.extract`` gives a tensor as usual.
    """
    elements = np.empty(tensor.shape[0], dtype=object)
    # One by one, because NumPy would look for numbers inside of them
    for row, element in enumerate(tensor):
        for values in vars(element).values():
            if isinstance(values, np.ndarray):
                values.flags.writeable = False
        elements[row] = element
    return elements[rows]

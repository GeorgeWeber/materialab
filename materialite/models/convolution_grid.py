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


"""The grid of the convolution models, which may reach past the sides of the Material."""

import numpy as np
from scipy.interpolate import RegularGridInterpolator


def extend_sideways(material, temperature_label, x_margins, y_margins):
    """Coordinates and temperature on a grid that is wider than the Material.

    Outside of the Material the coordinates go on with its spacing, also along an axis
    with one point. The temperature there is that of the nearest point in the Material.

    Parameters
    ----------
    material : Material
    temperature_label : str
    x_margins, y_margins : sequence of two int
        Points to add before the first and after the last one, along x and y.

    Returns
    -------
    x, y, z : array, of shape (nx, 1, 1), (1, ny, 1) and (1, 1, nz)
    temperature : array, shape (nx, ny, nz)
    """

    def get_grid(label):
        return material.fields[label].to_numpy().reshape(material.dimensions)

    x_id, y_id = get_grid("x_id")[:, 0, 0], get_grid("y_id")[0, :, 0]
    new_x_id, new_y_id = _extend(x_id, x_margins), _extend(y_id, y_margins)

    def interpolate(values, new_x_id, new_y_id):
        # Nothing is added along z, so a whole column of points goes at once
        get_columns = RegularGridInterpolator(
            (x_id, y_id), values, method="linear", bounds_error=False, fill_value=None
        )
        columns = np.meshgrid(new_x_id, new_y_id, indexing="ij")
        return get_columns(np.stack(columns, axis=-1))

    # One line of points is enough for each coordinate
    dx, dy, _ = material.spacing
    x = get_grid("x")[0, 0, 0] + (new_x_id[:, None, None] - x_id[0]) * dx
    y = get_grid("y")[0, 0, 0] + (new_y_id[None, :, None] - y_id[0]) * dy
    z = interpolate(get_grid("z"), new_x_id[:1], new_y_id[:1])
    # Extrapolating a hot spot gives values below zero or far too high
    inside_x = np.clip(new_x_id, x_id[0], x_id[-1])
    inside_y = np.clip(new_y_id, y_id[0], y_id[-1])
    return x, y, z, interpolate(get_grid(temperature_label), inside_x, inside_y)


def _extend(numbers, margins):
    first, last = numbers[0], numbers[-1]
    before = np.arange(first - margins[0], first)
    after = np.arange(last + 1, last + 1 + margins[1])
    return np.concatenate((before, numbers, after))

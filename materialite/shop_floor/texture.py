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

"""Pole figures of cubic crystals, with the peaks that chance alone would give."""

import base64
import io
from functools import lru_cache

import numpy as np

POLES = {
    "100": [[1, 0, 0], [0, 1, 0], [0, 0, 1]],
    "110": [[1, 1, 0], [1, -1, 0], [1, 0, 1], [1, 0, -1], [0, 1, 1], [0, 1, -1]],
    "111": [[1, 1, 1], [1, 1, -1], [1, -1, 1], [-1, 1, 1]],
}
SIZE = 61  # pixels across a figure
HALF_WIDTH = 10.0  # [deg] of the smoothing, at half of its height
TRIES = 20  # sets of random orientations to compare with
MANY = 20_000  # grains from which on chance makes no peaks worth a word


@lru_cache(maxsize=1)
def _disc():
    """
    Directions of the pixels, the pixel to use for each one, and the smoothing.

    The projection keeps areas, so every pixel stands for the same share of all
    directions, and random orientations give 1 everywhere.
    """
    edge = (np.arange(SIZE) + 0.5) / SIZE * 2 - 1
    x, y = np.meshgrid(edge, edge, indexing="ij")
    square = x**2 + y**2
    inside = square <= 1
    planar = np.column_stack([x[inside], y[inside]])
    square = square[inside]
    directions = np.column_stack([planar * np.sqrt(2 - square)[:, None], 1 - square])
    # A pole near the rim can fall into a pixel whose middle is outside of the disc
    everywhere = np.column_stack([x.ravel(), y.ravel()])
    nearest = np.array([np.argmin(((p - planar) ** 2).sum(1)) for p in everywhere])
    sharpness = np.log(2) / (1 - np.cos(np.radians(HALF_WIDTH)))
    # A pole has no sign, so the far side of the sphere counts too
    smooth = np.exp(sharpness * (np.abs(directions @ directions.T) - 1))
    return inside, nearest, smooth / smooth.sum(axis=1, keepdims=True)


def pole_density(rotations, weights, family):
    """Density of the poles of a family in each pixel, in multiples of random."""
    _, nearest, smooth = _disc()
    crystal = np.array(POLES[family], dtype=float)
    crystal /= np.linalg.norm(crystal, axis=1, keepdims=True)
    poles = np.einsum("nij,pj->npi", rotations, crystal).reshape(-1, 3)
    poles = np.where(poles[:, 2:] < 0, -poles, poles)
    planar = poles[:, :2] / np.sqrt(1 + poles[:, 2:])
    pixel = np.clip(((planar + 1) / 2 * SIZE).astype(int), 0, SIZE - 1)
    pixel = nearest[pixel[:, 0] * SIZE + pixel[:, 1]]
    count = np.bincount(pixel, np.repeat(weights, len(crystal)), len(smooth))
    return smooth @ (count / count.sum() * len(smooth))


def _picture(density, highest):
    """The figure as a PNG: x to the right, y up, z towards the viewer."""
    from matplotlib import colormaps
    from PIL import Image

    inside = _disc()[0]
    colours = np.zeros((SIZE, SIZE, 4), np.uint8)
    colours[inside] = colormaps["viridis"](density / highest, bytes=True)
    picture = Image.fromarray(colours.transpose(1, 0, 2)[::-1])
    picture = picture.resize((3 * SIZE, 3 * SIZE), Image.Resampling.NEAREST)
    out = io.BytesIO()
    picture.save(out, "PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def look(orientations, where=None):
    """
    Pole figures of the voxels ``where`` is true, as plain data, or None if there are
    none.

    A few grains make peaks by chance. So the same grains, each with its own volume,
    also get random orientations, and ``chance`` is the highest peak of ``TRIES`` such
    sets.
    """
    rotations = np.asarray(orientations.rotation_matrix)
    if where is not None:
        rotations = rotations[where]
    if not len(rotations):
        return None
    flat = np.ascontiguousarray(rotations.reshape(-1, 9)) + 0.0
    rows = flat.view([("", flat.dtype)] * 9).reshape(-1)
    _, first, count = np.unique(rows, return_index=True, return_counts=True)
    rotations = rotations[first]
    density = {k: pole_density(rotations, count, k) for k in POLES}
    highest = max(d.max() for d in density.values())
    chance = None
    if len(first) <= MANY:
        rng = np.random.default_rng(0)
        chance = max(_random_peak(count, rng) for _ in range(TRIES))
    return dict(
        grains=len(first),
        highest=float(highest),
        chance=None if chance is None else float(chance),
        figures=[
            dict(name=k, peak=float(d.max()), image=_picture(d, highest))
            for k, d in density.items()
        ],
    )


def _random_peak(weights, rng):
    from scipy.spatial.transform import Rotation

    rotations = Rotation.random(len(weights), random_state=rng).as_matrix()
    return max(pole_density(rotations, weights, k).max() for k in POLES)

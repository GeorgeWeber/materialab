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

"""
Every grain of a small part.

``GrainBox`` keeps the times of all layers in memory, which a part of a cubic millimeter has
no room for. ``grow_part`` works on a fine grid that is only as high as the laser melts, and
moves up with the build. The grains are in a file, so metal that is done leaves the memory.
"""

import copy
from pathlib import Path

import numpy as np

from materialite.core_sample.boxes import GrainBox, _grow_pass, _start_grains, _Watcher
from materialite.material import Material
from materialite.models.melt_by_melt import GatheredWarnings
from materialite.tensor import Orientation

_FILES = "grain.npy", "layer.npy", "grid.npz"


def grow_part(
    part, thermal_map, model, folder, spacing=2.5e-6, seed=0, start_width=15e-6
):
    """
    Grow all grains of a small part, one pass of the laser after the other.

    The heat is that of ``thermal_map``, as in ``simulate_heat``, and the grains grow as in
    ``GrainBox.grow``: each pass from what the one before has left. Only the layers that the
    laser can still melt are worked on at a time. The notes say how the result differs from
    that of one box as large as the part.

    Parameters
    ----------
    part : Material
        The part, as for the map. Its field "solid" says where there is metal.
    thermal_map : ThermalMap
        Its ``layers_above`` sets how deep the grid goes: that many layers below the one
        that is scanned. If the laser melts deeper than that, there is an error.
    model : SolidificationModel
        The growth law and the nucleation. Its ``seed`` is not used, because each pass gets
        one of its own.
    folder : str or Path
        Where the files go. It is made if it is not there. It must not have the result of
        another run in it.
    spacing : float, default 2.5e-6
        Distance in m between the points. It is made a little smaller, so that a layer is a
        whole number of points high.
    seed : int, default 0
        Seed of the starting grains and of nucleation.
    start_width : float, default 15e-6
        Width in m of the grains in the base plate, as the cube root of their mean volume.

    Returns
    -------
    GrownPart

    Notes
    -----
    The files take 6 bytes for each point, or 0.5 GB for a cubic millimeter with points
    2.5 um apart and the base plate under it. Nearly all of the time is for the grains, and
    it goes with the volume and steeply with the spacing. A cubic millimeter took 13 minutes
    with points 5 um apart and over an hour with 2.5 um, on 8 threads. Try a few layers
    first.

    No grain grows in from the sides. Powder has no grain, and neither has metal of the part
    that never melted.

    A few melted points can stay without a grain too, because liquid was all around them
    when they froze and a later pass did not melt them again. Their ``grain`` is -1 and their
    ``layer`` is not, which tells them from powder. In ``GrownPart.cut`` they have a ``solid``
    of 0, like a pore. Small test parts had up to 7 of them, and most had none.

    One box as large as the part gives the same grains but for two things. In the box, metal
    that no grain reached counts as solid, with the first of the starting grains, which
    later passes can grow from. And rounding decides where two grains reach a point nearly
    together: when the box was moved by 1e-16 m, up to 0.1 % of the points got another grain.
    """
    folder = Path(folder)
    there = [name for name in _FILES if (folder / name).exists()]
    if there:
        what = "the result of another run"
        if _FILES[-1] not in there:
            what = "files of a run that did not finish or is still going"
        raise FileExistsError(
            f"{folder} has {what} ({', '.join(there)}). Give another folder, or delete "
            "these files."
        )
    size = np.asarray(part.spacing, dtype=float)
    if not 0 < spacing <= size.min():
        raise ValueError("The spacing must be above zero, and not above that of the part.")
    growing = _Growing(part, thermal_map, model, folder, spacing, seed, start_width)
    model = copy.copy(thermal_map)
    model._watchers = growing.watchers
    model.run(part)
    return growing.finish()


class GrownPart:
    """
    All grains of a part, from ``grow_part``.

    The grains stay on disk, and only what is asked for is read. ``GrownPart(folder)`` opens
    the result of an earlier run. Windows does not delete the files while a ``GrownPart`` has
    them open.

    Attributes
    ----------
    grain : ndarray of int, shape (nx, ny, nz)
        Number of the grain of each point, or -1 where there is none.
    layer : ndarray of int, shape (nx, ny, nz)
        The layer of the part whose scan melted each point for the last time, or -1. Layers
        count from 0.
    rotations : ndarray, shape (n, 3, 3)
        Rotation matrix of each grain, by its number. Some of the numbers have no points
        left, since later passes melted them.
    spacing : float
        Distance between the points in m.
    origin : ndarray
        Position of the first point in m. The lowest points are in the base plate.
    bottom : float
        Height in m at which the part begins.
    """

    def __init__(self, folder):
        folder = Path(folder)
        # The last file is written when all grains have grown
        if not (folder / _FILES[-1]).exists():
            if (folder / _FILES[0]).exists():
                raise ValueError(
                    f"The run of grow_part in {folder} did not finish, or is still going."
                )
            raise FileNotFoundError(f"{folder} has no result of grow_part.")
        self.grain, self.layer = [
            np.load(folder / name, mmap_mode="r") for name in _FILES[:2]
        ]
        with np.load(folder / _FILES[2]) as grid:
            self.rotations, self.origin = grid["rotations"], grid["origin"]
            self.spacing, self.bottom = float(grid["spacing"]), float(grid["bottom"])

    def cut(self, low=(None, None, None), high=(None, None, None)):
        """
        A block of the part as a Material.

        Parameters
        ----------
        low, high : sequence of float
            Lowest and highest x, y and z of the block in m. None stands for the end of the
            part, and for z the lowest is its bottom, above the base plate. A whole part of
            many points may not fit into memory.

        Returns
        -------
        Material
            With the fields ``grain``, ``orientation``, ``solid`` and ``layer``. Grains have
            the same numbers in all blocks. Points without a grain have the number -1.
        """
        if any(np.shape(limits) != (3,) for limits in (low, high)):
            raise ValueError("Give three limits, for x, y and z. Each of them can be None.")
        low = [self.bottom if k == 2 and a is None else a for k, a in enumerate(low)]
        window = []
        for a, b, origin, n in zip(low, high, self.origin, self.grain.shape):
            # Points whose middle is in the block, with room for rounding
            first = 0 if a is None else np.ceil((a - origin) / self.spacing - 1e-6)
            last = n if b is None else np.floor((b - origin) / self.spacing + 1e-6) + 1
            window.append(slice(int(max(first, 0)), int(min(last, n))))
        window = tuple(window)
        if any(each.stop <= each.start for each in window):
            raise ValueError("There are no points of the part in this block.")
        grain = np.array(self.grain[window], dtype=np.int64, order="C")
        used = np.unique(grain)
        # Points without a grain get the axes of the Material
        rotations = np.where((used < 0)[:, None, None], np.eye(3), self.rotations[used])
        return (
            Material(
                dimensions=list(grain.shape),
                spacing=[self.spacing] * 3,
                origin=[o + w.start * self.spacing for o, w in zip(self.origin, window)],
            )
            .create_fields(
                {
                    "grain": grain.ravel(),
                    "solid": (grain >= 0).astype(np.int64).ravel(),
                    "layer": np.array(self.layer[window], dtype=np.int64).ravel(),
                }
            )
            .create_regional_fields(
                "grain", {"grain": used, "orientation": Orientation(rotations, "p")}
            )
        )

    def get_volumes(self):
        """The volume of each grain in m^3, by its number, without the base plate."""
        first = int(round((self.bottom - self.origin[2]) / self.spacing + 0.5))
        counts = np.zeros(len(self.rotations), dtype=np.int64)
        for k in range(first, self.grain.shape[2]):
            plane = self.grain[:, :, k]
            counts += np.bincount(plane[plane >= 0], minlength=len(counts))
        return counts * self.spacing**3


class _Growing:
    """The grains of a part while they grow, from one layer to the next."""

    def __init__(self, part, thermal_map, model, folder, spacing, seed, start_width):
        size = np.asarray(part.spacing, dtype=float)
        corner = np.asarray(part.origin, dtype=float) - size / 2
        self._points = int(np.ceil(size[2] / spacing - 1e-6))  # in each layer
        self._spacing = size[2] / self._points
        # How many layers the grid goes down, and a plane of points that stays solid
        below = int(np.ceil(max(thermal_map.layers_above, 1)))
        self._depth = below * self._points + 1
        width = size[:2] * part.dimensions[:2]
        across = np.maximum(np.rint(width / self._spacing).astype(int), 1)
        origin = corner + np.append(width / 2, 0.0)
        origin[:2] -= (across - 1) / 2 * self._spacing
        origin[2] += (0.5 - self._depth) * self._spacing
        self._origin, self._bottom = origin, corner[2]
        height = self._depth + self._points
        self.watchers = []
        for layer in range(int(part.dimensions[2])):
            lowest = origin + [0, 0, layer * size[2]]
            grid = self._spacing, lowest, (*across, height)
            self.watchers.append(_LayerWatcher(layer, corner, grid, self._add_layer))
            self.watchers[-1].liquidus = np.float32(
                thermal_map.liquidus_temperature - thermal_map.initial_temperature
            )
        self._model, self._folder = model, folder
        self._random = np.random.default_rng(seed)
        self._messages = GatheredWarnings()
        folder.mkdir(parents=True, exist_ok=True)
        shape = *across.tolist(), self._depth + self._points * len(self.watchers)
        # Planes one after the other, so that the file is read and written at one place
        self._grain, self._layer = [
            np.lib.format.open_memmap(
                folder / name, "w+", dtype=dtype, shape=shape, fortran_order=True
            )
            for name, dtype in zip(_FILES, (np.int32, np.int16))
        ]
        for k in range(shape[2]):
            self._grain[:, :, k] = self._layer[:, :, k] = -1
        # The base plate
        axes = [o + np.arange(n) * self._spacing for o, n in zip(origin, shape)]
        axes[2] = axes[2][: self._depth]
        plate = np.ones((*across, self._depth), dtype=bool)
        grains, self._rotations = _start_grains(axes, plate, start_width, self._random)
        self._grain[:, :, : self._depth] = grains

    def _add_layer(self, layer, box):
        """Grow the grains of the passes of a layer. The box has the grid around it."""
        for number, points, times, rates, liquid in box.passes:
            places = np.unravel_index(points, box.metal.shape)
            liquid = np.unravel_index(liquid, box.metal.shape)
            if places[2].min() == 0:
                raise ValueError(
                    f"The laser melts deeper than {self._depth - 1} points below layer "
                    f"{layer}, where the grid ends. Give the ThermalMap more layers_above."
                )
            # From the grid around the layer to that of the part
            up = layer * self._points
            places, liquid = [(x, y, z + up) for x, y, z in (places, liquid)]
            with self._messages:
                window, time, _, new_rotations = _grow_pass(
                    self._model,
                    (self._grain, None, self._rotations),
                    places,
                    times,
                    rates,
                    liquid,
                    (self._spacing, self._origin),
                    int(self._random.integers(2**31)),
                )
            self._rotations = np.concatenate([self._rotations, new_rotations])
            self._layer[window][np.isfinite(time)] = number
        self._grain.flush()
        self._layer.flush()

    def finish(self):
        self._messages.show()
        np.savez(
            self._folder / _FILES[2],
            rotations=self._rotations,
            spacing=self._spacing,
            origin=self._origin,
            bottom=self._bottom,
        )
        del self._grain, self._layer
        return GrownPart(self._folder)


class _LayerWatcher(_Watcher):
    """Follows the temperature around one layer, as wide as the part, and then hands the
    passes of the laser over."""

    def __init__(self, layer, corner, grid, hand_over):
        spacing, origin, shape = grid
        self.first = self.last = layer
        self._corner, self._is_ready = corner, False
        # Only its points and passes are used. Its metal is found when the layer starts
        metal = np.broadcast_to(False, shape)
        self.box = GrainBox(None, spacing, origin, metal, None, None)
        self._hand_over = hand_over

    def end_layer(self):
        hand_over = self._hand_over
        super().end_layer()
        box = self.box
        hand_over(self.first, box)
        # The next layer has its own
        self.box = None

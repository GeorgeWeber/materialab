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

"""The 3D picture: one window with room for two blocks that turn together."""

import numpy as np
import pyvista as pv
from matplotlib import colormaps

from . import bridge

BACKGROUND = "#f4f5f6"
LIQUID = (45, 45, 48)
FEW = np.array([[37, 125, 224], [244, 114, 48], [0, 148, 119], [150, 90, 200], [230, 180, 30], [110, 110, 110],
                [200, 60, 90], [90, 190, 230], [120, 90, 60], [170, 200, 80]], np.uint8)  # fmt: skip


def label_colours(values, few):
    """One colour per number. few: the distinct numbers if there are so few that a legend can list them."""
    if few is not None:
        table = {v: FEW[n % len(FEW)] for n, v in enumerate(few)}
        out = np.zeros((*values.shape, 3), np.uint8)
        for v, c in table.items():
            out[values == v] = c
        return out
    # a fixed shuffle: the same number has the same colour in every picture
    h = values.astype(np.uint64) * np.uint64(0x9E3779B97F4A7C15)
    h ^= h >> np.uint64(29)
    h *= np.uint64(0xBF58476D1CE4E5B9)
    h ^= h >> np.uint64(32)
    hue = (h & np.uint64(0xFFFF)).astype(float) / 0xFFFF
    sat = 0.35 + 0.45 * ((h >> np.uint64(16)) & np.uint64(0xFF)).astype(float) / 0xFF
    val = 0.62 + 0.35 * ((h >> np.uint64(24)) & np.uint64(0xFF)).astype(float) / 0xFF
    k = (np.array([5.0, 3.0, 1.0]) + 6.0 * hue[..., None]) % 6.0
    rgb = val[..., None] * (1 - sat[..., None] * np.clip(np.minimum(k, 4.0 - k), 0.0, 1.0))  # fmt: skip
    return (255 * rgb).astype(np.uint8)


def colour_map(low, high):
    """Name of the map and its range: one that has a middle if the numbers lie on both sides of zero."""
    if low < 0.0 < high and min(-low, high) > 0.05 * max(-low, high):
        end = max(-low, high)
        return "coolwarm", -end, end
    if low == high:
        return "viridis", low, low + (abs(low) or 1.0)
    return "viridis", low, high


def css_gradient(name):
    stops = colormaps[name](np.linspace(0, 1, 12))[:, :3]
    return "linear-gradient(to right, " + ", ".join("rgb({:.0f},{:.0f},{:.0f})".format(*(255 * c)) for c in stops) + ")"  # fmt: skip


def visible_faces(there, values, spacing, corner):
    """The faces between voxels that are there and voxels that are not, each with the value of its voxel.

    there, values: (x, y, z). corner: number of the first voxel in x, y, z.
    """
    points, shown = [], []
    for axis in range(3):
        edge = [(1, 1) if a == axis else (0, 0) for a in range(3)]
        full = np.pad(there, edge)
        ahead = np.take(full, range(1, full.shape[axis]), axis)
        at = np.argwhere(np.take(full, range(full.shape[axis] - 1), axis) != ahead)
        owner = at.copy()
        owner[:, axis] -= ~ahead[
            tuple(at.T)
        ]  # the voxel behind the face, if the one ahead is missing
        shown.append(values[tuple(owner.T)])
        one, two = np.eye(3, dtype=int)[[a for a in range(3) if a != axis]]
        points.append(at[:, None] + np.array([0 * one, one, one + two, two]))
    points = (np.concatenate(points).reshape(-1, 3) + np.array(corner)) * np.array(spacing)  # fmt: skip
    n = len(points) // 4
    faces = np.column_stack([np.full(n, 4), np.arange(4 * n).reshape(-1, 4)])
    mesh = pv.PolyData(points.astype(np.float32), faces.ravel())
    mesh.cell_data["shown"] = np.concatenate(shown)
    return mesh


class Scene:
    """Two places, 0 and 1. `put` fills one, `clear` empties it; the first fills the window if it is alone."""

    def __init__(self):
        self.plotter = pv.Plotter(shape=(1, 2), off_screen=True, border=False)
        self.grids = [None, None]
        for n in (0, 1):
            self.plotter.subplot(0, n)
            self.plotter.set_background(BACKGROUND)
            self.plotter.add_axes(line_width=3, color="#333333")
        self.plotter.link_views()
        self._viewports()
        self._seen = None, False

    def _viewports(self):
        a, b = self.plotter.renderers[0], self.plotter.renderers[1]
        both = self.grids[1] is not None
        a.SetViewport(0.0, 0.0, 0.5 if both else 1.0, 1.0)
        b.SetViewport(0.5, 0.0, 1.0, 1.0) if both else b.SetViewport(0.9999, 0.9999, 1.0, 1.0)  # fmt: skip
        b.SetDraw(both)
        b.show_axes() if both else b.hide_axes()

    def put(self, place, snapshot, folder, field, part, cut=((0, 100),) * 3, limits=None, few=None):  # fmt: skip
        """Shows one part of a field. cut: what to keep of x, y, z in percent."""
        dims = snapshot["dimensions"]
        array = bridge.load(folder, part["file"])
        grid = pv.ImageData(
            dimensions=[d + 1 for d in dims],
            spacing=[1e6 * s for s in snapshot["spacing"]],
        )
        rgb = field["kind"] in ("rgb", "label")
        if field["kind"] == "label":
            array = label_colours(array, few)
            if few is None and field["name"] == "spin":
                array[bridge.load(folder, part["file"]) == 0] = LIQUID
        shape = (*dims, 3) if rgb else tuple(dims)
        # materialite counts z fastest, VTK x
        order = (2, 1, 0, 3) if rgb else (2, 1, 0)
        grid.cell_data["shown"] = array.reshape(shape).transpose(order).reshape(-1, 3) if rgb else array.reshape(shape).transpose(order).ravel()  # fmt: skip
        extent = []
        for d, (low, high) in zip(dims, cut):
            a = min(int(round(low / 100 * d)), d - 1)
            extent += [a, max(int(round(high / 100 * d)), a + 1)]
        inside = grid.extract_subset(extent) if extent != [e for d in dims for e in (0, d)] else grid  # fmt: skip
        self.plotter.subplot(0, place)
        look = dict(scalars="shown", rgb=True) if rgb else dict(scalars="shown", cmap=limits[0], clim=limits[1:], show_scalar_bar=False)  # fmt: skip
        block = inside
        if (
            field["kind"] == "number" and part["bad"]
        ):  # a voxel without a number is not drawn
            some = tuple(slice(*extent[2 * a : 2 * a + 2]) for a in range(3))
            values = array.reshape(shape)[some]
            if np.isfinite(values).any():
                block = visible_faces(np.isfinite(values), values, grid.spacing, extent[::2])  # fmt: skip
        self.plotter.add_mesh(block, name=f"block{place}", lighting=False, interpolate_before_map=False, reset_camera=False, **look)  # fmt: skip
        self.plotter.add_mesh(inside.outline(), name=f"edge{place}", color="#222222", line_width=2, reset_camera=False)  # fmt: skip
        self.plotter.add_mesh(grid.outline(), name=f"frame{place}", color="#9a9a9a", line_width=1, reset_camera=False)  # fmt: skip
        self.grids[place] = grid
        self._viewports()

    def settle(self):
        """After `put` and `clear`: another block is looked at from the corner, one more or less is made to fit."""
        size, both = self.grids[0].bounds, self.grids[1] is not None
        before, self._seen = self._seen, (size, both)
        if size != before[0]:
            self.look_from("corner")
        elif both != before[1]:
            self._fit()

    def clear(self, place):
        if self.grids[place] is None:
            return
        self.plotter.subplot(0, place)
        for name in ("block", "edge", "frame"):
            self.plotter.remove_actor(f"{name}{place}", reset_camera=False)
        self.grids[place] = None
        self._viewports()

    def look_from(self, where):
        """x, y, z: along that axis. corner: from above, at an angle."""
        self.plotter.subplot(0, 0)
        grid = self.grids[0]
        if grid is None:
            return
        directions = {"corner": ((1.0, -1.35, 0.9), (0, 0, 1)), "x": ((1, 0, 0), (0, 0, 1)), "y": ((0, -1, 0), (0, 0, 1)), "z": ((0, 0, 1), (0, 1, 0))}  # fmt: skip
        away, up = directions[where]
        centre = np.array(grid.center)
        self.plotter.camera.focal_point = centre
        self.plotter.camera.position = centre + np.array(away, float) * grid.length
        self.plotter.camera.up = up
        self.plotter.reset_camera(bounds=grid.bounds)
        self._fit()

    def _fit(self):
        """Turns the zoom so that all corners of the block fill most of the picture."""
        bounds, share = self.grids[0].bounds, 0.9 if self.grids[1] is None else 0.76
        width, height = self.plotter.render_window.GetSize()
        left, _, right, _ = self.plotter.renderers[0].GetViewport()
        aspect = max(width * (right - left), 1.0) / max(height, 1.0)
        m = self.plotter.camera.GetCompositeProjectionTransformMatrix(aspect, -1, 1)
        corners = np.array([[bounds[i], bounds[j], bounds[k], 1.0] for i in (0, 1) for j in (2, 3) for k in (4, 5)])  # fmt: skip
        flat = corners @ np.array([[m.GetElement(r, c) for c in range(4)] for r in range(4)]).T  # fmt: skip
        self.plotter.camera.zoom(share / np.abs(flat[:, :2] / flat[:, 3:]).max())

    def zoom(self, factor):
        self.plotter.subplot(0, 0)
        self.plotter.camera.zoom(factor)

    def turn(self, right=0.0, up=0.0):
        camera = self.plotter.camera
        camera.Azimuth(right)
        if abs(camera.elevation + up) < 89.0:
            camera.Elevation(up)
        for r in self.plotter.renderers:
            r.ResetCameraClippingRange()


def save_vti(snapshot, folder, path):
    """All fields of a step as one file for ParaView. Lengths in metres, numbers with single precision."""
    dims = snapshot["dimensions"]
    grid = pv.ImageData(dimensions=[d + 1 for d in dims], spacing=snapshot["spacing"],
                        origin=[o - s / 2 for o, s in zip(snapshot["origin"], snapshot["spacing"])])  # fmt: skip
    for field in snapshot["fields"]:
        for part in field["parts"]:
            array = bridge.load(folder, part["file"])
            unit = f" [{field['unit']}]" if field["unit"] else ""
            name = " ".join(filter(None, (field["name"], part["name"]))) + unit
            shape = (*dims, *array.shape[1:])
            order = (2, 1, 0, 3)[: len(shape)]
            grid.cell_data[name] = array.reshape(shape).transpose(order).reshape(-1, *array.shape[1:])  # fmt: skip
    grid.save(path)

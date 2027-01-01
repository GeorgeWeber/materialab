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

"""Pictures of a Material. Call ``Material.plot``, which describes the arguments.

A picture is the faces between the voxels that are there and those that are not, drawn by
a small rasterizer, so that it needs no display or graphics card and is the same on every
machine.
"""

import warnings
from io import BytesIO
from pathlib import Path

import numpy as np
import pyvista as pv
from matplotlib import colormaps
from matplotlib import pyplot as plt
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.figure import Figure
from matplotlib.patches import Patch
from numba import njit
from PIL import Image

from materialite.functions import displacement_from_strain
from materialite.get_ipf_colors import (
    _get_ipf_boundary,
    _get_ipf_colors_from_fundamental_points,
    get_ipf_colors,
)
from materialite.tensor import Order2SymmetricTensor, Order2Tensor, Orientation, Vector

_AXES = "xyz"
_SYMMETRIC = ["xx", "yy", "zz", "yz", "xz", "xy"]
_VIEWS = {"x": (1, 0, 0), "y": (0, -1, 0), "z": (0, 0, 1), "corner": (1, -1.35, 0.9)}
_NAMED = ("grain", "phase", "spin", "region", "feature")  # fields of identities
# Paul Tol's light colors, made to be told apart by color blind readers too
_FIRST = np.array(
    [[119, 170, 221], [238, 136, 102], [238, 221, 136], [255, 170, 187],
     [153, 221, 255], [68, 187, 153], [187, 204, 51], [170, 170, 0]]
) / 255  # fmt: skip
_INK = np.array([0.11, 0.11, 0.13])
_LIQUID = np.array([0.20, 0.19, 0.20])
_UNKNOWN = np.array([0.78, 0.78, 0.78])
_BROKEN = 0.9  # damage from which a point is drawn as part of a crack
_PIXELS = 1260  # longest side of a still picture (4.2 inches); a movie has half
_SAMPLES = 2  # per pixel and direction, for smooth edges


class Picture(tuple):
    """``(figure, axes)``. Prints nothing when it ends a notebook cell."""

    def _ipython_display_(self):
        pass


def plot(
    material,
    label,
    component,
    kind,
    colormap,
    show_grid,
    show_edges,
    color_lims,
    opacity,
    mask,
    cut,
    deformed,
    boundaries,
    view,
    time,
    direction,
    unit_cell,
    save,
    ax,
    interactive,
):
    kind = kind.lower()
    if kind not in ("voxel", "voxelnode", "point", "ipf_map"):
        raise ValueError(f"{kind} is not a valid plot kind")
    column = _columns(material)
    values, what, name = _read(
        column, label, component, kind, colormap, color_lims, direction, unit_cell
    )
    if kind in ("point", "voxelnode") or opacity < 1:
        if (cut, deformed, save, ax) not in [(False, None, None, None)]:
            raise ValueError(
                "cut, deformed, save and ax do not work with opacity below 1 or with "
                "the kinds point and voxelnode."
            )
        shown = None if mask is None else _numbers(column, mask)[:, 0].astype(bool)
        return _plot_points(
            material, values[:, time], kind, colormap, color_lims, opacity,
            show_grid, show_edges, shown, name,
        )  # fmt: skip

    suffix = Path(save).suffix.lower() if save is not None else ""
    if suffix in (".mp4", ".mov", ".avi"):
        raise ValueError("Save a movie as .gif or .webp")
    movie = suffix in (".gif", ".webp")

    # Which voxels are there: not pores, not cracks, not masked or cut away
    dims = tuple(int(n) for n in material.dimensions)
    names = material.get_fields().columns
    notes = []  # what the picture must say besides its colors
    hidden = []  # (which voxels are there, what to say about the others)
    if "solid" in names and label != "solid" and "temperature" not in label:
        solid = _numbers(column, "solid") >= 0.5
        hidden.append((solid, "not drawn: points that are not solid"))
    if "damage" in names and label != "damage":
        whole = _numbers(column, "damage") < _BROKEN  # cracks may grow in time
        hidden.append((whole, f"not drawn: cracks (damage ≥ {_BROKEN})"))
    if mask is not None:
        hidden.append((_numbers(column, mask).astype(bool), None))
    corners = _corners(material)
    shift, factor = None, None
    if deformed not in (None, False):
        shift, factor = _displacement(material, column, names, deformed)

    # The field drawn sets the clock; if it was kept once, the others may set it
    num_times = values.shape[1]
    if num_times == 1:
        lengths = [flags.shape[1] for flags, _ in hidden]
        num_times = max(lengths + [1 if shift is None else len(shift)])
    if movie and num_times == 1:
        raise ValueError(
            f"{label} has one time. Make a movie of a field that a run kept with "
            "output_times."
        )
    times = range(num_times) if movie else [range(num_times)[time]]
    present = np.ones((material.num_points, num_times), bool)
    for flags, note in hidden:
        flags = _at(flags, np.arange(num_times))
        present &= flags
        if note and not flags[:, times].all():
            notes.append(note)
    if (present == present[:, :1]).all():
        present = present[:, :1]  # then one surface serves all times
    # One color scale for all the times that are drawn
    paint, key = _paint(
        _at(values[present.any(1)], times), what, label, colormap, color_lims,
        unit_cell, direction, kind,
    )  # fmt: skip

    flat = dims.count(1) == 1  # a 2D map is seen from the front
    toward, right, up = _camera(_AXES[dims.index(1)] if flat else view)
    if cut is not False and cut is not None:
        present = present & ~_cut_away(material, cut, toward).reshape(-1, 1)

    surfaces = {}

    def surface(t):
        """Faces and their voxels at a time."""
        t = min(t, present.shape[1] - 1)
        if t not in surfaces:
            if not present[:, t].any():
                raise ValueError("There is nothing to show: every point is hidden.")
            surfaces[t] = _faces(present[:, t].reshape(dims))
        return surfaces[t]

    ids = _line_ids(column, names, label, values, what, boundaries, present, dims)
    if boundaries not in (None, False, True) and not isinstance(boundaries, str):
        reached = _at(values, times) >= boundaries
        if reached.any() and not reached.all():  # only a line that is there
            notes.append(f"line: {name} = {boundaries:g}")
    if what == "label" and label.startswith("spin") and np.any(_at(values, times) == 0):
        notes.append("black: liquid (spin 0)")
    frames = [
        corners if shift is None else corners + factor * shift[min(t, len(shift) - 1)]
        for t in times
    ]
    frames = [points.reshape(-1, 3) for points in frames]

    if interactive:
        faces, owner = surface(times[0])
        return _turnable(
            frames[0], faces, paint(_at(values, times[0]))[owner], show_edges,
            show_grid, toward, up,
        )  # fmt: skip

    # One window onto all times, so that a movie does not jump
    box = np.vstack([corners.reshape(-1, 3)] + frames)
    seen_box = np.stack([box @ right, box @ up], 1)
    low, high = seen_box.min(0), seen_box.max(0)
    pixels = _PIXELS // 2 if movie else _PIXELS
    scale = pixels / (high - low).max()
    margin = 0 if flat else int(0.09 * pixels)  # for the axes, at the bottom left
    thin = margin // 4
    width, height = (int(n) + margin + thin for n in np.ceil((high - low) * scale))

    def to_pixels(points):
        x = (points @ right - low[0]) * scale + margin
        y = (high[1] - points @ up) * scale + thin
        return np.stack([x, y], -1)

    def image(i):
        t = times[i]
        faces, owner = surface(t)
        line_ids = ids(t)
        return _render(
            frames[i], faces, paint(_at(values, t))[owner],
            None if line_ids is None else line_ids[owner],
            to_pixels, (height, width), toward,
            shaded=not flat,
            id_strength=0.5 if what == "number" else 0.85,
            show_edges=show_edges,
            data=what != "label",
        )  # fmt: skip

    own_figure = ax is None
    if own_figure:
        inches = 4.2 / max(width, height)  # for each pixel
        figsize = (
            max(width * inches, 2.0) + 1.1,
            max(height * inches, 2.6) + 0.5 * flat,
        )
        if movie:
            fig = Figure(figsize=figsize, layout="constrained")
            ax = fig.subplots()
        else:
            fig, ax = plt.subplots(figsize=figsize, layout="constrained")
    else:
        fig = ax.figure

    first = image(0)
    if flat:
        a, b = [i for i in range(3) if dims[i] > 1]
        lowest, highest = box.min(0), box.max(0)
        extent = [lowest[a], highest[a], lowest[b], highest[b]]
        picture = ax.imshow(first, extent=extent)
        ax.set_xlabel(_AXES[a])
        ax.set_ylabel(_AXES[b])
        ax.locator_params(axis="x", nbins=max(int(4 * width / max(width, height)), 2))
        ax.locator_params(axis="y", nbins=max(int(6 * height / max(width, height)), 2))
        ax.spines[["top", "right"]].set_visible(False)
    else:
        picture = ax.imshow(first, extent=[0, width, height, 0])
        ax.set_axis_off()
        _draw_triad(ax, right, up, height, margin, max(width, height))
        if shift is not None:
            _draw_outline(ax, corners, to_pixels)
    key(fig, ax, name, flat)
    if show_grid and not flat:
        ends = zip(_AXES, material.origin, material.origin + material.sizes)
        notes.append(",  ".join(f"{a}: {i:g} to {j:g}" for a, i, j in ends))
    if factor is not None:
        words = "shape to scale" if factor == 1 else f"shape exaggerated {factor:g}×"
        notes.append(words)
    if notes:  # below a block, above a map: never on the data
        ax.annotate(
            "\n".join(notes), (1, 1 if flat else 0), xycoords="axes fraction",
            ha="right", va="bottom" if flat else "top", fontsize="small", color="0.25",
        )  # fmt: skip

    if movie:
        stored = material.state.get("time_history")
        timed = stored is not None and len(stored) == num_times
        clock = ax.annotate("", (0, 1), xycoords="axes fraction", va="top")

        def frame(i):
            picture.set_data(image(i) if i else first)
            clock.set_text(f"t = {stored[i]:.4g}" if timed else f"{i + 1}/{num_times}")
            return fig

        _save_movie(save, frame, len(times))
    elif save is not None:
        fig.savefig(save, dpi=300, bbox_inches="tight")
        if own_figure:
            plt.close(fig)
    elif own_figure:
        plt.show()
    return Picture((fig, ax))


def _save_movie(path, frame, count):
    """The figure as it is after each ``frame(i)``, as a GIF or WebP file."""
    stills = []
    for i in range(count):
        page = BytesIO()
        frame(i).savefig(page, format="png", dpi=130)
        still = Image.open(page).convert("RGB")
        if Path(path).suffix.lower() == ".gif":  # 256 colors: dither, and keep white
            colors = np.reshape(still.quantize(255).getpalette(), (-1, 3))[:255]
            colors[(colors > 247).all(1)] = 255  # or the page turns faintly gray
            palette = Image.new("P", (1, 1))
            palette.putpalette([*colors.ravel().tolist(), 255, 255, 255])
            still = still.quantize(palette=palette, dither=Image.Dither.FLOYDSTEINBERG)
        stills.append(still)
    stills[0].save(
        path,
        save_all=True,
        append_images=stills[1:],
        duration=[150] * (count - 1) + [1200],
        loop=0,
        lossless=True,  # of use to WebP
    )


def _at(array, times):
    """Values at a time or times of the picture. A field kept once stays as it is."""
    return array[:, np.minimum(times, array.shape[1] - 1)]


def _columns(material):
    """A function that gives a field as a list in the order (x, y, z) of the grid."""
    fields = material.get_fields()
    order = np.lexsort([fields[f"{a}_id"] for a in "zyx"])

    def column(name):
        if name not in fields:
            raise TypeError(f"{name} not found in fields")
        data = fields[name].to_list()
        return [data[i] for i in order]

    return column


def _numbers(column, name):
    """The numbers of a field, (points, times)."""
    return _read(column, name, None, "voxel", "gray", None, None, None)[0]


def _read(column, label, component, kind, colormap, color_lims, direction, unit_cell):
    """
    One value for each point and time, what the values are ("number", "label" or
    "color"), and their name.
    """
    data = column(label)
    first = data[0]
    name = label.replace("_", " ")

    if isinstance(first, Orientation):
        with np.errstate(invalid="ignore"):  # rounding can leave a channel NaN
            colors = get_ipf_colors(
                direction, Orientation.from_list(data), unit_cell or "cubic"
            )
        return colors[:, None], "color", name

    if hasattr(first, "dims_str"):
        tensor = type(first).from_list(data)
        symmetric = isinstance(first, Order2SymmetricTensor)
        array = tensor.stress_voigt if symmetric else tensor.components
        dims = tensor.dims_str
        array = (
            np.moveaxis(array, dims.index("t"), 1) if "t" in dims else array[:, None]
        )
    else:
        array = np.array(data)[:, None]

    if kind == "ipf_map":
        return array, "color", name

    if isinstance(first, Order2SymmetricTensor) and array.ndim == 3:
        if component in (None, "mises"):
            normal, shear = array[..., :3], array[..., 3:]
            deviator = normal - normal.mean(-1, keepdims=True)
            squared = (deviator**2).sum(-1) + 2 * (shear**2).sum(-1)
            if "strain" in label:
                return np.sqrt(2 / 3 * squared), "number", f"equivalent {name}"
            return np.sqrt(3 / 2 * squared), "number", f"von Mises {name}"
        if component == "mean":
            return array[..., :3].mean(-1), "number", f"mean {name}"
        if isinstance(component, str):
            component = _SYMMETRIC.index(component)
        name = f"{name} {_SYMMETRIC[int(np.ravel(component)[0])]}"
    elif isinstance(first, Order2Tensor) and isinstance(component, str):
        name = f"{name} {component}"
        component = [_AXES.index(c) for c in component]
    elif isinstance(first, Vector) and array.ndim == 3:
        if component is None:
            return np.linalg.norm(array, axis=-1), "number", f"{name} magnitude"
        if isinstance(component, str):
            component = _AXES.index(component)
        name = f"{name} {_AXES[int(np.ravel(component)[0])]}"
    elif component is not None:
        name = f"{name} [{', '.join(str(c) for c in np.ravel(component))}]"

    if component is not None:
        array = array[(slice(None), slice(None), *np.ravel(component))]
    if array.ndim > 2:
        raise ValueError(
            "Tried to plot a field with multiple dimensions. "
            "You may need to specify a component."
        )

    # Identities are True and False, words, and the whole numbers of fields named so
    identity = array.dtype.kind in "bUSO" or (
        any(word in label for word in _NAMED)
        and np.all((array == np.round(array)) | np.isnan(array))
    )
    if identity and colormap is None and color_lims is None:
        return array, "label", name
    return array, "number", name


def _paint(shown, what, label, colormap, color_lims, unit_cell, direction, kind):
    """A function from values to colors, and one that explains the colors in a figure."""
    if what == "color":

        def paint(values):
            rgb = np.clip(values.astype(float), 0, 1)
            unknown = np.isnan(rgb).all(-1)
            rgb = np.nan_to_num(rgb)
            rgb[unknown] = _UNKNOWN
            return rgb

        def key(fig, ax, name, flat):
            if kind != "ipf_map" or unit_cell is not None:
                left = 1.07 if flat else 1.03
                _draw_ipf_key(ax, unit_cell or "cubic", direction, left)

    elif what == "label":
        liquid = 0 if label.startswith("spin") else None  # a spin of 0 marks liquid
        words = np.unique(shown.astype(str)) if shown.dtype.kind in "USO" else None

        def paint(values):
            codes = values
            if words is not None:
                codes = np.searchsorted(words, values.astype(str))
            rgb = _label_colors(codes)
            if liquid is not None:
                rgb[codes == liquid] = _LIQUID
            return rgb

        def key(fig, ax, name, flat):
            values = np.unique(shown.astype(str) if words is not None else shown)
            values = values[values == values]  # leaves out NaN
            if len(values) <= 10:
                patches = [
                    Patch(color=c, label=f"{v:g}" if values.dtype.kind == "f" else v)
                    for v, c in zip(values, paint(values))
                ]
                ax.legend(handles=patches, title=name, loc="center left",
                          bbox_to_anchor=(1.0, 0.5), frameon=False)  # fmt: skip

    else:
        numbers = shown.astype(float)
        numbers = numbers[np.isfinite(numbers)]
        low, high = (numbers.min(), numbers.max()) if numbers.size else (0.0, 1.0)
        signed = low < 0 < high and min(-low, high) > 0.02 * max(-low, high)
        if color_lims is not None:
            low, high = color_lims
            signed = low < 0 < high
        elif signed:
            high = max(-low, high)
            low = -high
        if high - low <= 1e-9 * max(abs(low), abs(high)):  # the same everywhere
            half = 0.5 * abs(low) or 0.5
            low, high = low - half, high + half
        if colormap is None:
            # plasma is dark blue when cold, not black, so that the shape still shows
            sequential = "plasma" if "temperature" in label else "viridis"
            colormap = "coolwarm" if signed else sequential
        norm = TwoSlopeNorm(0, low, high) if signed else Normalize(low, high)

        def paint(values):
            values = values.astype(float)
            rgb = colormaps[colormap](norm(values))[:, :3]
            rgb[~np.isfinite(values)] = _UNKNOWN
            return rgb

        def key(fig, ax, name, flat):
            fig.colorbar(ScalarMappable(norm, colormap), ax=ax, label=name,
                         shrink=0.75, aspect=25)  # fmt: skip

    return paint, key


def _label_colors(values):
    """
    A calm color for each whole number, the same in every picture. The first eight are
    chosen; after them, numbers that follow each other get hues far apart (golden angle)
    at lightnesses that do not repeat with the hues, in OKLab.
    """
    finite = np.isfinite(values.astype(float))
    ids = np.where(finite, values, 0).astype(np.int64)
    hue = 2 * np.pi * ((ids * 0.6180339887498949 + 0.69) % 1)
    lightness = 0.59 + 0.25 * ((ids * 0.7548776662466927) % 1)
    lab = np.stack([lightness, 0.095 * np.cos(hue), 0.095 * np.sin(hue)], -1)
    # OKLab to linear sRGB (B. Ottosson, https://bottosson.github.io/posts/oklab/)
    lms = lab @ [[1, 1, 1], [0.39634, -0.10556, -0.08948], [0.21580, -0.06385, -1.29149]]  # fmt: skip
    rgb = lms**3 @ [[4.07674, -1.26844, -0.00420], [-3.30771, 2.60976, -0.70342], [0.23097, -0.34132, 1.70761]]  # fmt: skip
    rgb = np.clip(rgb, 0, 1)
    rgb = np.where(rgb <= 0.0031308, 12.92 * rgb, 1.055 * rgb ** (1 / 2.4) - 0.055)
    first = (ids >= 0) & (ids < len(_FIRST))
    rgb[first] = _FIRST[ids[first]]
    rgb[~finite] = _UNKNOWN
    return rgb


def _line_ids(column, names, label, values, what, boundaries, present, dims):
    """
    A function from the time to a number for each voxel, or None. Lines are drawn
    where the number changes.
    """
    source = None
    if boundaries is False:
        pass
    elif isinstance(boundaries, str):
        source = _numbers(column, boundaries)
    elif boundaries is not None and boundaries is not True:
        if what != "number":
            raise ValueError("A value for boundaries needs a field of numbers.")
        source = values >= boundaries  # a capped temperature reaches, not passes
    elif what != "label" and "temperature" not in label and label != "solid":
        grains = next((f for f in ("grain", "spin") if f in names), None)
        source = None if grains is None else _numbers(column, grains)
    if source is None and boundaries is not False:
        if what == "label":
            source = values
        elif what == "color":  # no grains to go by: where the color changes
            source = np.round(255 * np.nan_to_num(values)) @ [65536, 256, 1]

    def ids(t):
        if source is None:
            return None
        now = _at(source, t)
        if now.dtype.kind == "f":
            now = np.nan_to_num(now)
        now = np.unique(now, return_inverse=True)[1]
        if boundaries is None:
            # Noise has no grains, and lines would hide all of it
            there = _at(present, t).reshape(dims)
            changed = [
                np.diff(now.reshape(dims), axis=a)[np.diff(there * 1, axis=a) == 0]
                for a in range(3)
            ]
            if np.mean(np.concatenate(changed) != 0) > 0.4:
                return None
        return now

    return ids


def _camera(view):
    """Unit vectors toward the viewer, to the right and up."""
    toward = np.array(_VIEWS[view] if isinstance(view, str) else view, float)
    toward /= np.linalg.norm(toward)
    sky = (0, 0, 1) if abs(toward[2]) < 0.99 else (0, 1, 0)
    right = np.cross(sky, toward)
    right /= np.linalg.norm(right)
    return toward, right, np.cross(toward, right)


def _cut_away(material, cut, toward):
    """The points on the viewer's side of the planes that ``cut`` gives."""
    if cut is True:
        cut = material.origin + (material.dimensions - 1) * material.spacing / 2
    removed = np.full(tuple(material.dimensions), any(v is not None for v in cut))
    for axis, value in enumerate(cut):
        if value is not None:
            steps = np.arange(material.dimensions[axis])
            where = material.origin[axis] + steps * material.spacing[axis]
            beyond = where > value if toward[axis] >= 0 else where < value
            removed &= np.expand_dims(beyond, [a for a in range(3) if a != axis])
    return removed


def _corners(material):
    """Positions of the voxel corners, (x+1, y+1, z+1, 3). Points are voxel centers."""
    spacing = np.where(material.spacing > 0, material.spacing, 1.0)
    index = np.moveaxis(np.indices(tuple(material.dimensions + 1)), 0, -1)
    return material.origin + (index - 0.5) * spacing


def _displacement(material, column, names, deformed):
    """Displacement of the corners, (times, x+1, y+1, z+1, 3), and its exaggeration."""
    dims = tuple(int(n) for n in material.dimensions)
    label = "displacement" if "displacement" in names else "strain"
    if label not in names:
        raise ValueError("A deformed picture needs a field displacement or strain.")
    data = column(label)
    tensor = type(data[0]).from_list(data)
    array = tensor.components
    t = tensor.dims_str.find("t")
    array = np.moveaxis(array, t, 0) if t >= 0 else array[None]
    if label == "strain":
        array = np.stack(
            [
                displacement_from_strain(
                    Order2SymmetricTensor(strain), dims, material.spacing
                ).components
                for strain in array
            ]
        )
    array = array - array.mean(1, keepdims=True)  # no rigid motion
    array = array.reshape((-1,) + dims + (3,))
    # Values are at voxel centers: extend them by one voxel, then average to corners
    widths = [(0, 0)] + [(1, 1)] * 3 + [(0, 0)]
    array = np.pad(array, widths, "reflect", reflect_type="odd")
    for axis in (1, 2, 3):
        n = array.shape[axis]
        array = (array.take(range(n - 1), axis) + array.take(range(1, n), axis)) / 2

    largest = np.linalg.norm(array, axis=-1).max()
    block = (material.dimensions * material.spacing).max()
    still = largest <= 1e-9 * block
    if still and np.any(tensor.components != 0):
        warnings.warn(
            "The block does not move. Displacement is found only for the strain of a "
            "periodic block, such as that of SmallStrainFFT."
        )
    if deformed is True:  # the largest motion becomes about a tenth of the block
        factor = 1.0 if still else max(0.1 * block / largest, 1.0)
        power = 10.0 ** np.floor(np.log10(factor))
        deformed = max(m * power for m in (1, 2, 5) if m * power <= 1.0001 * factor)
    return array, float(deformed)


def _faces(there):
    """
    The faces between voxels that are there and voxels that are not: the four corners of
    each (indices into the flat array of corners, counterclockwise from outside) and the
    voxel that it belongs to.
    """
    shape = tuple(n + 1 for n in there.shape)
    corner_index = np.arange(np.prod(shape)).reshape(shape)
    quads, owners = [], []
    for axis in range(3):
        for side in (0, 1):
            neighbor = np.roll(there, 1 - 2 * side, axis)
            edge = [slice(None)] * 3
            edge[axis] = -side  # the layer that has no neighbor on this side
            neighbor[tuple(edge)] = False
            voxels = np.argwhere(there & ~neighbor)
            offsets = np.zeros((4, 3), int)
            offsets[:, axis] = side
            offsets[:, (axis + 1) % 3] = [0, 1, 1, 0]
            offsets[:, (axis + 2) % 3] = [0, 0, 1, 1]
            points = voxels[:, None] + offsets[:: 2 * side - 1]
            quads.append(corner_index[tuple(np.moveaxis(points, -1, 0))])
            owners.append(np.ravel_multi_index(voxels.T, there.shape))
    return np.concatenate(quads), np.concatenate(owners)


@njit
def _rasterize(xy, depth, height, width):
    """The face seen at each sample, -1 where there is none."""
    seen = np.full((height, width), -1, np.int64)
    near = np.full((height, width), -np.inf)
    for f in range(xy.shape[0]):
        for i, j, k in ((0, 1, 2), (0, 2, 3)):
            x0, y0 = xy[f, i]
            x1, y1 = xy[f, j]
            x2, y2 = xy[f, k]
            area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
            if abs(area) < 1e-12:
                continue
            top = max(int(min(y0, y1, y2) - 0.5), 0)
            left = max(int(min(x0, x1, x2) - 0.5), 0)
            for row in range(top, min(int(max(y0, y1, y2) + 1), height)):
                for col in range(left, min(int(max(x0, x1, x2) + 1), width)):
                    x, y = col + 0.5, row + 0.5
                    w1 = ((x - x0) * (y2 - y0) - (x2 - x0) * (y - y0)) / area
                    w2 = ((x1 - x0) * (y - y0) - (x - x0) * (y1 - y0)) / area
                    if w1 < -1e-9 or w2 < -1e-9 or w1 + w2 > 1 + 1e-9:
                        continue
                    z = depth[f, i] + w1 * (depth[f, j] - depth[f, i])
                    z += w2 * (depth[f, k] - depth[f, i])
                    if z > near[row, col]:
                        near[row, col] = z
                        seen[row, col] = f
    return seen


def _render(
    points, faces, colors, ids, to_pixels, shape, toward,
    shaded, id_strength, show_edges, data,
):  # fmt: skip
    """The picture as a (height, width, 4) array with a clear background."""
    p = points[faces]
    normals = np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 1])
    normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-300)
    front = normals @ toward > 1e-6
    faces, colors, normals = faces[front], colors[front], normals[front]
    ids = None if ids is None else ids[front]
    if shaded:  # a little light from above, so that the sides are told apart
        light = np.array([0.25, -0.5, 0.85]) / np.linalg.norm([0.25, -0.5, 0.85])
        shade = np.clip(0.74 + 0.31 * normals @ light, 0.62, 1)
        if data:  # colors that stand for values must still read as those values
            shade = 1 - 0.28 * (1 - shade)
        colors = colors * shade[:, None]

    height, width = shape[0] * _SAMPLES, shape[1] * _SAMPLES
    xy = _SAMPLES * to_pixels(points)[faces]
    seen = _rasterize(xy, (points @ toward)[faces], height, width)
    there = seen >= 0
    rgb = np.where(there[..., None], colors[seen], 0.0)

    # Lines run where two neighboring samples differ
    outlines, between_ids, between_faces = np.zeros((3,) + seen.shape, bool)
    for here, next_ in ((np.s_[:-1], np.s_[1:]), (np.s_[:, :-1], np.s_[:, 1:])):
        p, q = seen[here], seen[next_]
        both = (p >= 0) & (q >= 0) & (p != q)
        turned = np.einsum("...i,...i", normals[p], normals[q]) < 0.8
        # Faces side by side in the picture but not in space: one is behind the other
        apart = both.copy()
        apart[both] = ~(faces[p[both]][:, :, None] == faces[q[both]][:, None]).any(
            (1, 2)
        )
        outlines[here] |= (both & turned) | apart | ((p >= 0) != (q >= 0))
        between_faces[here] |= both
        if ids is not None:
            between_ids[here] |= both & (ids[p] != ids[q])
    for lines, strength, thickness in (
        (between_faces & show_edges, 0.35, _SAMPLES),
        (between_ids, id_strength, _SAMPLES + 1),
        (outlines, 0.75, _SAMPLES + 1),
    ):
        for _ in range(thickness - 1):
            lines[1:] |= lines[:-1].copy()
            lines[:, 1:] |= lines[:, :-1].copy()
        lines &= there
        rgb[lines] += strength * (_INK - rgb[lines])

    # Average the samples of each pixel
    samples = np.dstack([rgb, there]).reshape(shape[0], _SAMPLES, shape[1], _SAMPLES, 4)
    rgba = samples.mean((1, 3))
    rgba[..., :3] /= np.maximum(rgba[..., 3:], 1e-9)
    return np.clip(rgba, 0, 1)


def _draw_triad(ax, right, up, height, margin, longest):
    start = np.array([0.7 * margin, height - 0.7 * margin])
    arrow = dict(arrowstyle="-|>", color="0.2", lw=0.9, shrinkA=0, shrinkB=0)
    for i, axis in enumerate(_AXES):
        step = 0.07 * longest * np.array([right[i], -up[i]])
        if np.linalg.norm(step) < 0.007 * longest:  # points at the viewer
            continue
        ax.annotate("", start + step, start, arrowprops=arrow, annotation_clip=False)
        ax.annotate(axis, start + 1.35 * step, ha="center", va="center", color="0.2",
                    annotation_clip=False)  # fmt: skip


def _draw_outline(ax, corners, to_pixels):
    """The shape before it deformed, drawn faintly behind the picture."""
    ends = corners[np.ix_([0, -1], [0, -1], [0, -1])]
    for axis in range(3):
        for edge in np.moveaxis(ends, axis, 0).reshape(2, 4, 3).transpose(1, 0, 2):
            ax.plot(*to_pixels(edge).T, color="0.6", lw=0.7, ls="--", zorder=-1)


def _draw_ipf_key(ax, unit_cell, direction, left):
    """The color of each crystal direction that points along ``direction``."""
    hexagonal = unit_cell.lower() in ("hcp", "hexagonal")
    right, top = _get_ipf_boundary(unit_cell).max(0)
    x, y = np.meshgrid(
        np.linspace(0, right, 400), np.linspace(0, top, int(400 * top / right))
    )
    # Back from the stereographic projection
    polar, azimuth = 2 * np.arctan(np.hypot(x, y)), np.arctan2(y, x)
    sine = np.sin(polar)
    d = np.stack([sine * np.cos(azimuth), sine * np.sin(azimuth), np.cos(polar)], -1)
    d = d.reshape(-1, 3)
    if hexagonal:
        inside = (np.arctan2(d[:, 1], d[:, 0]) <= np.pi / 6 + 1e-9) & (d[:, 2] >= 0)
        corners = {
            "0001": (0, 0),
            r"$2\bar{1}\bar{1}0$": (1, 0),
            r"$10\bar{1}0$": (3**0.5 / 2, 0.5),
        }
    else:
        inside = (d[:, 2] >= d[:, 0] - 1e-9) & (d[:, 0] >= d[:, 1] - 1e-9)
        end = 1 / (1 + 3**0.5)
        corners = {"001": (0, 0), "101": (2**0.5 - 1, 0), "111": (end, end)}
    with np.errstate(invalid="ignore"):  # outside the triangle there is no color
        rgb = _get_ipf_colors_from_fundamental_points(d, unit_cell)
    key = ax.inset_axes([left, 0.32, 0.34, 0.34])
    key.set_anchor("W")  # against the picture, however wide the box
    key.imshow(
        np.c_[np.nan_to_num(rgb), inside].reshape(*x.shape, 4),
        origin="lower",
        extent=[0, right, 0, top],
    )
    key.set_axis_off()
    for text, (px, py) in corners.items():
        key.annotate(
            text, (px, py), xytext=(0, -3 if py == 0 else 3), textcoords="offset points",
            ha="center", va="top" if py == 0 else "bottom", fontsize="small",
        )  # fmt: skip
    along = next(
        (a for i, a in enumerate(_AXES) if np.allclose(direction, np.eye(3)[i])),
        "(" + ", ".join(f"{v:g}" for v in np.array(direction, float)) + ")",
    )
    key.set_title(f"crystal direction\nalong {along}", fontsize="small", pad=12)


def _turnable(points, faces, colors, show_edges, show_grid, toward, up):
    """The same blocks in a PyVista window."""
    mesh = pv.PolyData(points, np.column_stack([np.full(len(faces), 4), faces]).ravel())
    mesh.cell_data["color"] = colors
    plotter = pv.Plotter()
    plotter.set_background("white")
    plotter.add_mesh(mesh, scalars="color", rgb=True, show_edges=show_edges)
    plotter.add_axes(color="black")
    if show_grid:
        plotter.show_grid(color="black")
    center = points.mean(0)
    plotter.camera_position = [center + 3 * np.ptp(points) * toward, center, up]
    plotter.reset_camera()
    plotter.show()


def _plot_points(
    material, values, kind, colormap, color_lims, opacity, show_grid, show_edges,
    shown, name,
):  # fmt: skip
    """Point clouds, values at voxel nodes and see-through blocks, drawn by PyVista."""
    index = np.indices(tuple(material.dimensions)).reshape(3, -1).T
    order = np.lexsort(index.T)  # PyVista counts x fastest
    look = dict(
        cmap=colormap or "viridis",
        clim=color_lims,
        show_grid=show_grid,
        opacity=opacity,
        scalar_bar_args=dict(title=name, vertical=True, interactive=True),
    )
    if kind == "point":
        positions = material.origin + index[order] * material.spacing
        cloud = pv.PolyData(positions.astype(np.float32))
        cloud[name] = values[order]
        if shown is not None:
            cloud = cloud.extract_points(shown[order])
        cloud.plot(render_points_as_spheres=True, **look)
        return
    grid = pv.ImageData()
    grid.spacing = material.spacing
    if kind == "voxelnode":
        grid.dimensions = material.dimensions
        grid.origin = material.origin
        grid.point_data[name] = values[order]
    else:
        grid.dimensions = material.dimensions + 1
        grid.origin = list(material.origin - material.spacing / 2)
        grid.cell_data[name] = values[order]
        if shown is not None:
            grid = grid.extract_cells(shown[order])
    grid.plot(show_edges=show_edges, **look)

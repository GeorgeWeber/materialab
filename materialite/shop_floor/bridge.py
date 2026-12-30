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

"""The only file that reads a `Material`: turns its fields into plain arrays with a description.

If the way in which materialite keeps fields changes, this is the file to change. (Making and changing fields
is done by the calls of the steps, which are those of a user's script.)
"""

import hashlib
import os
from pathlib import Path

import numpy as np

COORDINATES = ("x", "y", "z", "x_id", "y_id", "z_id")
SHEARS = {"yz": (1, 2), "xz": (0, 2), "xy": (0, 1)}


def snapshot(material, folder, known=None):
    """Writes every field to `folder` and returns what is there, as plain data.

    known: {name: registry.Field}, for units and meanings. Arrays are named after their content, so a field
    that several steps share is stored once. Numbers are kept with single precision: this is for looking.
    """
    folder, known = Path(folder), known or {}
    folder.mkdir(parents=True, exist_ok=True)
    fields, skipped = [], []
    for name in material.get_fields().columns:
        if name in COORDINATES:
            continue
        what = known.get(name)
        values = material.extract(name)
        parts, kind, note = _parts(name, values, what.kind if what else "")
        if not parts:
            skipped.append(f"{name} ({note})")
            continue
        out = []
        for part, array in parts:
            array = np.ascontiguousarray(array)
            row = {"name": part, "file": _store(array, folder)}
            if kind == "number":
                finite = array[np.isfinite(array)]
                row.update(low=float(finite.min()), high=float(finite.max()), mean=float(finite.mean(dtype=float))) if finite.size else row.update(low=0.0, high=0.0, mean=0.0)  # fmt: skip
                row["bad"] = int(array.size - finite.size)
                if finite.size:  # a few extreme voxels would leave one colour for the rest
                    row["most"] = [float(v) for v in np.percentile(finite, (1, 99))]
            elif kind == "label":
                distinct = np.unique(array)
                row.update(low=int(distinct[0]), high=int(distinct[-1]), count=len(distinct))  # fmt: skip
            out.append(row)
        fields.append(dict(name=name, kind=kind, unit=what.unit if what else "", meaning=what.meaning if what else "", note=note, parts=out))  # fmt: skip
    return dict(
        dimensions=[int(v) for v in material.dimensions],
        spacing=[float(v) for v in material.spacing],
        origin=[float(v) for v in material.origin],
        fields=fields,
        skipped=skipped,
    )


def _store(array, folder):
    digest = hashlib.sha1(array.tobytes() + str((array.dtype, array.shape)).encode())
    path = folder / f"{digest.hexdigest()[:16]}.npy"
    if not path.exists():
        beside = path.with_suffix(".part")
        with open(beside, "wb") as f:
            np.save(f, array, allow_pickle=False)
        os.replace(beside, path)
    return path.name


def load(folder, name):
    """An array that `snapshot` has written."""
    if Path(name).name != name:
        raise ValueError(f"not the name of an array: {name}")
    return np.load(Path(folder) / name, allow_pickle=False)


# ------------------------------------------------------------------------------------ kinds of field


def _parts(name, values, kind):
    """[(name of the part, array)], kind, note. The last axis of an rgb array holds the colour."""
    type_ = type(values).__name__
    if type_ == "Orientation":
        return _colours(values), "rgb", ""
    dims = getattr(values, "dims_str", None)
    note = ""
    if dims is not None:
        if "s" in dims or type_ == "Order4SymmetricTensor":
            return [], "", "has too many components to show"
        if type_ in ("Order2SymmetricTensor", "Order2Tensor"):
            array = np.asarray(values.cartesian)
        else:
            array = np.asarray(values.components)
        if "t" in dims:
            array = array[:, -1]
            note = "at the last moment"
        if type_ in ("Order2SymmetricTensor", "Order2Tensor"):
            return _tensor(name, array), "number", note
        if type_ == "Vector":
            size = np.linalg.norm(array, axis=1)
            return _single([("length", size), *zip("xyz", array.T)]), "number", note
        return _single([("", array.reshape(len(array)))]), "number", note
    array = np.asarray(values)
    if array.dtype.kind in "biu" and array.ndim == 1:
        return ([("", array.astype(np.int32))], "label", "") if kind == "label" or not kind else (_single([("", array)]), "number", "")  # fmt: skip
    if array.dtype.kind == "f" and array.ndim == 1:
        if kind == "label" and np.array_equal(array, np.round(array)):
            return [("", array.astype(np.int32))], "label", ""
        return _single([("", array)]), "number", ""
    if array.dtype.kind == "f" and array.ndim == 2 and array.shape[1] == 3 and kind == "rgb":  # fmt: skip
        return [("", _bytes(array))], "rgb", ""
    return [], "", "of a kind that cannot be shown"


def _single(parts):
    return [(name, np.asarray(a, dtype=np.float32)) for name, a in parts]


def _tensor(name, full):
    """Size and components of tensors (points, 3, 3)."""
    trace = np.trace(full, axis1=1, axis2=2)
    deviator = full - trace[:, None, None] / 3.0 * np.eye(3)
    square = np.einsum("pij,pij->p", deviator, deviator)
    if "stress" in name:
        first = [("von Mises", np.sqrt(1.5 * square)), ("mean", trace / 3.0)]
    elif "strain" in name:
        first = [("equivalent", np.sqrt(square / 1.5))]
    else:
        first = [("size", np.sqrt(np.einsum("pij,pij->p", full, full)))]
    normal = [(a + a, full[:, n, n]) for n, a in enumerate("xyz")]
    return _single(first + normal + [(k, full[:, i, j]) for k, (i, j) in SHEARS.items()])  # fmt: skip


# -------------------------------------------------------------------------------- orientation colours

CELLS = {"cubic": ("001", "101", "111"), "hcp": ("0001", "2-1-10", "10-10")}


def _bytes(colours):
    return np.round(np.clip(colours, 0.0, 1.0) * 255).astype(np.uint8)


def _colours(orientations):
    from materialite import get_ipf_colors

    out = []
    for cell in CELLS:
        for axis, direction in zip("xyz", np.eye(3)):
            colours = get_ipf_colors(direction, orientations, cell)
            out.append((f"{axis} {cell}", _bytes(colours)))
    return out


def ipf_key(cell, size=132):
    """The coloured triangle that explains orientation colours: a PNG as bytes, and its corners.

    Made with the colour function of materialite, so key and picture cannot differ. Corners are
    (label, x, y) with x and y as shares of the width and height, from the top left.
    """
    import io

    from PIL import Image

    from materialite import get_ipf_colors

    s, r = 1 / np.sqrt(2.0), 1 / np.sqrt(3.0)
    corners = {"cubic": np.array([[0, 0, 1], [s, 0, s], [r, r, r]]),
               "hcp": np.array([[0, 0, 1], [1, 0, 0], [np.sqrt(0.75), 0.5, 0]])}[cell]  # fmt: skip

    def flat(d):
        """Stereographic projection."""
        return d[..., :2] / (1.0 + d[..., 2:])

    width = flat(corners)[:, 0].max()
    height = flat(corners)[:, 1].max() if cell == "hcp" else flat(corners)[2, 1]
    pixel = width / size
    x, y = np.meshgrid((np.arange(size) + 0.5) * pixel, (np.arange(int(np.ceil(height / pixel)))[::-1] + 0.5) * pixel)  # fmt: skip
    square = x**2 + y**2
    d = np.stack([2 * x, 2 * y, 1 - square], axis=-1) / (1 + square)[..., None]
    if cell == "cubic":
        inside = (d[..., 0] <= d[..., 2]) & (d[..., 1] <= d[..., 0])
    else:
        inside = (d[..., 2] >= 0) & (y <= x * np.tan(np.pi / 6))
    colours = np.zeros((*x.shape, 4), np.uint8)
    chosen = d[inside]
    colours[inside, :3] = _bytes(get_ipf_colors([0, 0, 1], _turned_to(chosen), cell))
    colours[inside, 3] = 255
    out = io.BytesIO()
    Image.fromarray(colours).save(out, "PNG")
    places = [(label, float(px / width), float(1 - py / height)) for label, (px, py) in zip(CELLS[cell], flat(corners))]  # fmt: skip
    return out.getvalue(), places


def _turned_to(directions):
    """Orientations whose crystal direction along z of the block is the given one."""
    from materialite import Orientation

    z = directions / np.linalg.norm(directions, axis=1, keepdims=True)
    helper = np.where(np.abs(z[:, :1]) < 0.9, [[1.0, 0, 0]], [[0, 1.0, 0]])
    x = np.cross(helper, z)
    x /= np.linalg.norm(x, axis=1, keepdims=True)
    matrices = np.stack([x, np.cross(z, x), z], axis=1)
    return Orientation.from_rotation_matrix(matrices)

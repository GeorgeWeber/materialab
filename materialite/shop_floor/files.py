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

"""A quick look into files, for the forms and the checks. The reading itself is left to `materialite.importers`."""

import functools
from pathlib import Path


def is_elsewhere(path):
    """
    Whether Windows would ask another computer for this path, as in \\\\host\\share.

    Only looking whether such a file exists already sends the name of the user to that computer.
    """
    path = path.strip().replace("/", "\\")
    return path.startswith(("\\\\", "\\??\\"))


def is_plain_name(name):
    """Whether this is the name of a file without a folder."""
    return bool(name.strip(" .")) and not any(c in name for c in '/\\:*?"<>|')


def _stamp(path):
    try:
        s = Path(path).stat()
        return s.st_mtime_ns, s.st_size
    except (OSError, ValueError):
        return None


def _remembered(look):
    """Looks again only when the file has changed."""
    cached = functools.lru_cache(maxsize=32)(lambda path, stamp, *more: look(path, *more))  # fmt: skip

    @functools.wraps(look)
    def wrapped(path, *more):
        return cached(str(path), _stamp(path), *more)

    return wrapped


@_remembered
def dream3d_contents(path):
    """{"geometry": groups, "grains": arrays of whole numbers, "angles": arrays of three numbers, "sizes": {group: ...}}"""
    out = {"geometry": [], "grains": [], "angles": [], "sizes": {}}
    if not path or not Path(path).is_file():
        return out
    import h5py

    try:
        with h5py.File(path, "r") as f:
            f.visititems(lambda name, item: _sort(name, item, out, h5py))
            cells = {d for d, _ in out["sizes"].values()}
            for kind in ("grains", "angles"):
                out[kind] = [n for n in out[kind] if tuple(f[n].shape[2::-1]) in cells]
    except (OSError, RuntimeError, KeyError):
        pass
    return out


def _sort(name, item, out, h5py):
    if isinstance(item, h5py.Group):
        if all(k in item for k in ("DIMENSIONS", "ORIGIN", "SPACING")):
            out["geometry"].append(name)
            size = tuple(int(v) for v in item["DIMENSIONS"][:])
            out["sizes"][name] = size, tuple(float(v) for v in item["SPACING"][:])
    elif item.ndim == 4:
        if item.shape[3] == 1 and item.dtype.kind in "iu":
            out["grains"].append(name)
        if item.shape[3] == 3 and item.dtype.kind == "f":
            out["angles"].append(name)


def guess(names, ending=""):
    """The first name with this ending, otherwise the first if nothing was asked for."""
    fitting = [n for n in names if n.endswith(ending)]
    return fitting[0] if fitting else ""


@_remembered
def evpfft_shape(path):
    """Size of the grid. The format counts x fastest, so the last line has the largest position."""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            f.seek(max(f.tell() - 400, 0))
            lines = [r.split() for r in f.read().decode("ascii").splitlines() if r.strip()]  # fmt: skip
        size = tuple(int(float(lines[-1][c])) for c in (3, 4, 5))
        return size if min(size) > 0 else None
    except (OSError, ValueError, IndexError, UnicodeDecodeError):
        return None


@_remembered
def spparks_shape(path, skip):
    """Size of the grid. SPPARKS may write the sites in any order, so all of them are read, unless the file is large."""
    import pandas as pd

    try:
        if Path(path).stat().st_size > 3e8:
            return None
        sites = pd.read_csv(path, sep=" ", header=None, skiprows=skip, usecols=[2, 3, 4], dtype=float)  # fmt: skip
        return tuple(int(n) for n in sites.max() - sites.min() + 1)
    except (OSError, ValueError, UnicodeDecodeError):
        return None
